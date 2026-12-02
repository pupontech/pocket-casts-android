package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import au.com.shiftyjelly.pocketcasts.repositories.fingerprint.FingerprintTimingManager
import au.com.shiftyjelly.pocketcasts.repositories.shownotes.ShowNotesManager
import au.com.shiftyjelly.pocketcasts.repositories.transcript.TranscriptManager
import au.com.shiftyjelly.pocketcasts.servers.shownotes.ShowNotesState
import dagger.Lazy
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.RandomAccessFile
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import okio.ByteString.Companion.encodeUtf8
import timber.log.Timber

@Singleton
class AdSkipAnalysis @Inject constructor(
    @ApplicationContext private val context: Context,
    private val model: EnglishAdSpeechModel,
    private val showNotesManager: Lazy<ShowNotesManager>,
    private val transcriptManager: Lazy<TranscriptManager>,
    private val fingerprintTimingManager: Lazy<FingerprintTimingManager>,
    private val llmAdClassifier: LlmAdClassifier,
    private val adSkipPreferences: AdSkipPreferences,
) {
    private val registry = ConcurrentHashMap<String, ActiveScan>()
    private val transcriptCache by lazy { TranscriptClassificationCache(cacheDirectory(), MAX_CACHE_ENTRIES) }
    private val backgroundMutex = Mutex()
    private val foregroundActive = MutableStateFlow(0)

    @Volatile
    private var legacyCleanupDone = false

    val modelState: StateFlow<EnglishAdSpeechModel.State> = model.state

    suspend fun fastIntervals(
        podcastUuid: String?,
        episodeUuid: String,
        episodeDurationMs: Long,
    ): List<AdSkipInterval> = fastAnalysis(
        podcastUuid = podcastUuid,
        episodeUuid = episodeUuid,
        episodeDurationMs = episodeDurationMs,
    ).intervals

    /**
     * Fast pre-pass that works on BOTH streamed and downloaded episodes:
     * 1. Triggers show-notes loading (populating server/JSON chapters and transcript URLs), bounded by timeout.
     * 2. Parses show-notes timestamped sponsor entries (Podcast Addict style).
     * 3. Analyzes Pocket Casts' timestamped transcript if available, skipping heavy local Vosk when
     *    a full timed transcript already covers the episode.
     */
    suspend fun fastAnalysis(
        podcastUuid: String?,
        episodeUuid: String,
        episodeDurationMs: Long,
    ): FastAdAnalysisResult = withContext(Dispatchers.IO) {
        val showNotesSponsorIntervals = if (!podcastUuid.isNullOrBlank()) {
            runCatching {
                withTimeoutOrNull(SHOW_NOTES_TIMEOUT_MS) {
                    when (val state = showNotesManager.get().loadShowNotes(podcastUuid, episodeUuid)) {
                        is ShowNotesState.Loaded -> SponsorChapterDetector.extractSponsorIntervalsFromShowNotes(
                            showNotesHtml = state.showNotes,
                            episodeDurationMs = episodeDurationMs,
                        )

                        else -> emptyList()
                    }
                }.orEmpty()
            }.getOrElse { emptyList() }
        } else {
            emptyList()
        }

        val transcriptResult = detectTranscriptAds(episodeUuid, episodeDurationMs)

        if (showNotesSponsorIntervals.isNotEmpty()) {
            Timber.i(
                "AdSkipAnalysis: show-notes timestamps for %s -> %d sponsor interval(s)",
                episodeUuid,
                showNotesSponsorIntervals.size,
            )
        }
        if (transcriptResult.intervals.isNotEmpty()) {
            Timber.i(
                "AdSkipAnalysis: transcript pre-pass for %s -> %d interval(s): %s",
                episodeUuid,
                transcriptResult.intervals.size,
                transcriptResult.intervals.joinToString { "${it.startMs}..${it.endMs}ms" },
            )
        }
        FastAdAnalysisResult(
            intervals = mergeAdSkipIntervals(showNotesSponsorIntervals + transcriptResult.intervals),
            hasFullTimedTranscript = transcriptResult.hasFullTimedTranscript,
            transcriptIsGenerated = transcriptResult.isGenerated,
            shouldSkipLocalTranscription = transcriptResult.shouldSkipLocalTranscription,
        )
    }

    private suspend fun detectTranscriptAds(
        episodeUuid: String,
        episodeDurationMs: Long,
    ): TranscriptAdResult {
        val transcript = EpisodeTranscriptAdSource.loadTranscriptQuickly(
            transcriptManager = transcriptManager.get(),
            episodeUuid = episodeUuid,
        ) ?: return TranscriptAdResult.Empty

        val segments = EpisodeTranscriptAdSource.extractTimedSegments(transcript.entries)
        if (segments.isEmpty()) return TranscriptAdResult.Empty

        val config = adSkipPreferences.getLlmConfig()
        val key = transcriptCacheKey(episodeUuid, segments, config)
        val referenceIntervals = transcriptCache.getOrClassify(key) {
            if (config.isConfigured) llmAdClassifier.classify(segments, config) else AdDetector.detect(segments)
        } ?: AdDetector.detect(segments)

        val timing = fingerprintTimingManager.get()
        fun playbackTime(referenceMs: Long): Long = if (timing.activeEpisodeUuid == episodeUuid) timing.playbackTimeMs(referenceMs / 1000.0)?.toLong() ?: referenceMs else referenceMs

        val hasFullCoverage = EpisodeTranscriptAdSource.hasFullTranscriptCoverage(segments, episodeDurationMs)
        return TranscriptAdResult(
            intervals = referenceIntervals.mapNotNull { interval ->
                val start = playbackTime(interval.startMs)
                val end = playbackTime(interval.endMs)
                if (end > start) interval.copy(startMs = start, endMs = end) else null
            },
            hasFullTimedTranscript = hasFullCoverage,
            isGenerated = transcript.isGenerated,
        )
    }

    /** Enqueues the post-download scan through WorkManager so it runs under battery/background constraints. */
    fun enqueueBackgroundScan(episodeUuid: String, file: File, podcastUuid: String? = null) {
        AdSkipScanWorker.enqueue(context, episodeUuid, file.path, podcastUuid)
    }

    /**
     * Foreground scan for the currently-playing download. Attaches to any in-flight scan for the same file
     * instead of re-transcribing, and is prioritized over queued background scans.
     */
    suspend fun intervals(
        file: File,
        onProgress: (Int) -> Unit = {},
        onPartialIntervals: (List<AdSkipInterval>) -> Unit = {},
        startHintMs: Long = 0L,
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        cleanupLegacyCachesOnce()
        val config = adSkipPreferences.getLlmConfig()
        val cacheKey = audioCacheKey(file, config)
        val cacheEntry = cacheFileFor(cacheKey)
        val cached = AdSkipCache.read(cacheEntry)
        if (cached != null) {
            touchCacheEntry(cacheEntry)
            onProgress(100)
            return@withContext cached
        }

        foregroundActive.update { it + 1 }
        try {
            scanInternal(file, cacheKey, config, background = false, startHintMs, onProgress, onPartialIntervals)
        } finally {
            foregroundActive.update { it - 1 }
        }
    }

    /** Serialized, low-priority scan that yields to foreground scans before starting. */
    suspend fun backgroundScan(file: File): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        cleanupLegacyCachesOnce()
        if (!file.isFile || !file.canRead()) return@withContext emptyList()
        val config = adSkipPreferences.getLlmConfig()
        val cacheKey = audioCacheKey(file, config)
        if (AdSkipCache.read(cacheFileFor(cacheKey)) != null) return@withContext emptyList()
        if (registry[cacheKey]?.result?.isActive == true) return@withContext emptyList()

        backgroundMutex.withLock {
            foregroundActive.first { it == 0 }
            scanInternal(file, cacheKey, config, background = true, startHintMs = 0L, onProgress = {}, onPartialIntervals = {})
        }
    }

    private suspend fun scanInternal(
        file: File,
        cacheKey: String,
        config: LlmConfig,
        background: Boolean,
        startHintMs: Long,
        onProgress: (Int) -> Unit,
        onPartialIntervals: (List<AdSkipInterval>) -> Unit,
    ): List<AdSkipInterval> {
        val existing = registry[cacheKey]
        if (existing != null && existing.result.isActive) {
            return attachTo(existing, onProgress, onPartialIntervals)
        }

        val progress = MutableStateFlow(0)
        val partials = MutableSharedFlow<List<AdSkipInterval>>(replay = 1, extraBufferCapacity = 64)
        val result = CompletableDeferred<List<AdSkipInterval>>()
        val scan = ActiveScan(progress, partials, result)
        val previous = registry.putIfAbsent(cacheKey, scan)
        if (previous != null && previous.result.isActive) {
            return attachTo(previous, onProgress, onPartialIntervals)
        }

        try {
            onProgress(0)
            val intervals = performScan(
                file = file,
                cacheKey = cacheKey,
                config = config,
                background = background,
                startHintMs = startHintMs,
                progress = progress,
                partials = partials,
                onProgress = onProgress,
                onPartialIntervals = onPartialIntervals,
            )
            result.complete(intervals)
            return intervals
        } catch (error: CancellationException) {
            result.cancel(error)
            throw error
        } catch (error: Throwable) {
            result.completeExceptionally(error)
            throw error
        } finally {
            registry.remove(cacheKey, scan)
        }
    }

    private suspend fun performScan(
        file: File,
        cacheKey: String,
        config: LlmConfig,
        background: Boolean,
        startHintMs: Long,
        progress: MutableStateFlow<Int>,
        partials: MutableSharedFlow<List<AdSkipInterval>>,
        onProgress: (Int) -> Unit,
        onPartialIntervals: (List<AdSkipInterval>) -> Unit,
    ): List<AdSkipInterval> {
        val partialLock = Any()
        var accumulatedPartials = emptyList<AdSkipInterval>()

        fun reportProgress(value: Int) {
            progress.value = value
            onProgress(value)
        }

        fun reportPartials(newlyDetected: List<AdSkipInterval>) {
            val cumulative = synchronized(partialLock) {
                val merged = mergeAdSkipIntervals(accumulatedPartials + newlyDetected)
                if (merged == accumulatedPartials) return
                accumulatedPartials = merged
                merged
            }
            partials.tryEmit(cumulative)
            onPartialIntervals(cumulative)
        }

        val modelDir = model.directory()
        val transcript = DownloadedAudioTranscriber.transcribe(
            file = file,
            modelDir = modelDir,
            background = background,
            startHintMs = startHintMs,
            onProgress = { reportProgress(it) },
            onPartialSegments = { segments, silenceRangesMs ->
                val detected = AdDetector.detect(segments, silenceRangesMs)
                if (detected.isNotEmpty()) reportPartials(detected)
            },
        )
        val llmDetected = llmAdClassifier.classify(transcript.segments, config)
        val detected = llmDetected ?: AdDetector.detect(transcript.segments, transcript.silenceRangesMs)
        Timber.i(
            "AdSkipAnalysis: transcribed %s (%d words, %d silences, source=%s) -> %d interval(s): %s",
            file.name,
            transcript.segments.size,
            transcript.silenceRangesMs.size,
            if (llmDetected != null) "llm" else "local",
            detected.size,
            detected.joinToString { "${it.startMs}..${it.endMs}ms(return=${it.hasReturnCue})" },
        )
        AdSkipCache.write(cacheFileFor(cacheKey), detected)
        AdSkipCache.prune(cacheDirectory(), MAX_CACHE_ENTRIES)
        return detected
    }

    private fun audioCacheKey(file: File, config: LlmConfig): String = "audio-v2-${fastAdSkipFingerprint(file)}-${classifierIdentity(config).encodeUtf8().sha256().hex()}"

    private suspend fun attachTo(
        scan: ActiveScan,
        onProgress: (Int) -> Unit,
        onPartialIntervals: (List<AdSkipInterval>) -> Unit,
    ): List<AdSkipInterval> = coroutineScope {
        val progressJob = launch { scan.progress.collect { onProgress(it) } }
        val partialsJob = launch { scan.partials.collect { onPartialIntervals(it) } }
        try {
            scan.result.await()
        } finally {
            progressJob.cancel()
            partialsJob.cancel()
        }
    }

    private fun cacheDirectory(): File = File(context.noBackupFilesDir, CACHE_DIR_NAME)

    private fun cacheFileFor(fingerprint: String): File = File(cacheDirectory(), fingerprint)

    private fun touchCacheEntry(entry: File) {
        runCatching { entry.setLastModified(System.currentTimeMillis()) }
    }

    private fun cleanupLegacyCachesOnce() {
        if (legacyCleanupDone) return
        synchronized(this) {
            if (legacyCleanupDone) return
            for (version in 1..4) {
                File(context.cacheDir, "ad-skip-v$version").deleteRecursively()
            }
            legacyCleanupDone = true
        }
    }

    private class ActiveScan(
        val progress: MutableStateFlow<Int>,
        val partials: MutableSharedFlow<List<AdSkipInterval>>,
        val result: CompletableDeferred<List<AdSkipInterval>>,
    )

    private companion object {
        const val CACHE_DIR_NAME = "ad-skip-v5"
        const val MAX_CACHE_ENTRIES = 500
        const val SHOW_NOTES_TIMEOUT_MS = 4_000L
    }
}

/** Merges overlapping ad intervals (used to combine show-notes and transcript detections). */
internal fun mergeAdSkipIntervals(intervals: List<AdSkipInterval>): List<AdSkipInterval> {
    val sorted = intervals.filter { it.endMs > it.startMs }.sortedBy { it.startMs }
    val merged = mutableListOf<AdSkipInterval>()
    for (interval in sorted) {
        val previous = merged.lastOrNull()
        if (previous != null && interval.startMs <= previous.endMs) {
            merged[merged.lastIndex] = previous.union(interval)
        } else {
            merged += interval
        }
    }
    return merged
}

private const val FINGERPRINT_CHUNK_SIZE = 64 * 1024

/** Fast, cheap file fingerprint: file size plus SHA-256 of the first/middle/last 64 KB. */
internal fun fastAdSkipFingerprint(file: File): String {
    val size = file.length()
    val digest = MessageDigest.getInstance("SHA-256")
    val buffer = ByteArray(FINGERPRINT_CHUNK_SIZE)
    RandomAccessFile(file, "r").use { raf ->
        digest.update(readFingerprintChunk(raf, 0L, buffer))
        if (size > FINGERPRINT_CHUNK_SIZE * 2L) {
            digest.update(readFingerprintChunk(raf, (size - FINGERPRINT_CHUNK_SIZE) / 2L, buffer))
        }
        digest.update(readFingerprintChunk(raf, (size - FINGERPRINT_CHUNK_SIZE).coerceAtLeast(0L), buffer))
    }
    val hash = digest.digest().joinToString("") { byte -> "%02x".format(byte.toInt() and 0xff) }
    return "${size.toString(16)}-$hash"
}

private fun readFingerprintChunk(raf: RandomAccessFile, offset: Long, buffer: ByteArray): ByteArray {
    raf.seek(offset)
    val read = raf.read(buffer)
    if (read <= 0) return ByteArray(0)
    return buffer.copyOf(read)
}

/** Persistent on-device skip-map cache backed by the app's no-backup directory. */
internal object AdSkipCache {
    fun read(entry: File): List<AdSkipInterval>? {
        if (!entry.isFile) return null
        if (entry.length() < 4) return null
        return try {
            readIntervals(entry)
        } catch (_: java.io.IOException) {
            null
        }
    }

    private fun readIntervals(entry: File): List<AdSkipInterval>? = DataInputStream(entry.inputStream().buffered()).use { input ->
        val count = input.readInt()
        if (count < 0 || entry.length() != 4L + count * 17L) return@use null
        List(count) { AdSkipInterval(input.readLong(), input.readLong(), input.readBoolean()) }
    }

    fun write(entry: File, intervals: List<AdSkipInterval>) {
        val directory = requireNotNull(entry.parentFile)
        directory.mkdirs()
        val staging = File.createTempFile("intervals", ".tmp", directory)
        try {
            DataOutputStream(staging.outputStream().buffered()).use { output ->
                output.writeInt(intervals.size)
                for (interval in intervals) {
                    output.writeLong(interval.startMs)
                    output.writeLong(interval.endMs)
                    output.writeBoolean(interval.hasReturnCue)
                }
            }
            staging.renameTo(entry)
        } finally {
            staging.delete()
        }
    }

    fun prune(directory: File, maxEntries: Int) {
        val files = directory.listFiles { file -> file.isFile && !file.name.endsWith(".tmp") } ?: return
        if (files.size <= maxEntries) return
        files.sortedByDescending { it.lastModified() }
            .drop(maxEntries)
            .forEach { it.delete() }
    }
}
