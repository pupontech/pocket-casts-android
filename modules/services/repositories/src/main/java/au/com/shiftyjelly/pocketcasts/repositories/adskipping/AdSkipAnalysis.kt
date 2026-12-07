package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.AsrChunkCheckpointStore
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.PlayheadHint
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
import java.util.concurrent.atomic.AtomicInteger
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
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
    private val checkpointStore by lazy { AsrChunkCheckpointStore(asrCheckpointDirectory()) }
    private val backgroundMutex = Mutex()
    private val foregroundActive = MutableStateFlow(0)
    private val cacheWriteCount = AtomicInteger(0)

    internal var transcribeOverride: (
        suspend (
            file: File,
            modelDir: File,
            background: Boolean,
            playheadHint: PlayheadHint,
            checkpointStore: AsrChunkCheckpointStore,
            fingerprint: String,
            onTranscriptReady: (DownloadedAudioTranscriber.TranscriptionResult) -> Unit,
            onProgress: (Int) -> Unit,
            onPartialSegments: (List<AdSpeechSegment>, List<LongRange>) -> Unit,
        ) -> DownloadedAudioTranscriber.TranscriptionResult
    )? = null

    @Volatile
    private var legacyCleanupDone = false

    val modelState: StateFlow<EnglishAdSpeechModel.State> = model.state

    val fingerprintMappingVersion: StateFlow<Long>
        get() = fingerprintTimingManager.get().mappingVersion

    suspend fun fastIntervals(
        podcastUuid: String?,
        episodeUuid: String,
        episodeDurationMs: Long,
        episodeContext: EpisodeAdContext? = null,
    ): List<AdSkipInterval> = fastAnalysis(
        podcastUuid = podcastUuid,
        episodeUuid = episodeUuid,
        episodeDurationMs = episodeDurationMs,
        episodeContext = episodeContext,
    ).intervals

    /**
     * Fast pre-pass that works on BOTH streamed and downloaded episodes:
     * 1. Loads show notes (populating server/JSON chapters & transcript URLs) bounded by timeout.
     * 2. Parses show-notes timestamped sponsor entries.
     * 3. Analyzes Pocket Casts' timestamped transcript if available, failing fast when no transcript
     *    exists after show notes settle, and skipping heavy local ASR when coverage matches the audio.
     */
    suspend fun fastAnalysis(
        podcastUuid: String?,
        episodeUuid: String,
        episodeDurationMs: Long,
        episodeContext: EpisodeAdContext? = null,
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

        // Show notes have already settled into Room; use a short availability timeout so episodes
        // without transcripts never stall 1.5s before starting local ASR.
        val availabilityTimeout = if (!podcastUuid.isNullOrBlank()) {
            EpisodeTranscriptAdSource.FAST_AVAILABILITY_TIMEOUT_MS
        } else {
            500L
        }
        val transcriptResult = detectTranscriptAds(
            episodeUuid = episodeUuid,
            episodeDurationMs = episodeDurationMs,
            availabilityTimeoutMs = availabilityTimeout,
            episodeContext = episodeContext,
        )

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
            referenceTranscriptIntervals = transcriptResult.referenceIntervals,
            showNotesIntervals = showNotesSponsorIntervals,
        )
    }

    /**
     * Re-maps reference-time transcript ad intervals onto the listener's actual playback timeline
     * using Pocket Casts' local [FingerprintTimingManager] mapping whenever anchors are active.
     */
    fun remapReferenceIntervals(
        episodeUuid: String,
        referenceIntervals: List<AdSkipInterval>,
    ): List<AdSkipInterval> {
        if (referenceIntervals.isEmpty()) return emptyList()
        val timing = fingerprintTimingManager.get()
        if (timing.activeEpisodeUuid != episodeUuid || timing.mappingSnapshot.isEmpty()) {
            return referenceIntervals
        }
        return referenceIntervals.mapNotNull { interval ->
            val start = timing.playbackTimeMs(interval.startMs / 1000.0)?.toLong() ?: interval.startMs
            val end = timing.playbackTimeMs(interval.endMs / 1000.0)?.toLong() ?: interval.endMs
            if (end > start) interval.copy(startMs = start, endMs = end) else null
        }
    }

    /**
     * Detects playback windows where Pocket Casts' local audio fingerprint mapping shows a
     * dynamically inserted audio gap (playback advanced >= 15 s more than reference audio).
     */
    fun currentDaiInsertionGaps(episodeUuid: String): List<LongRange> {
        val timing = fingerprintTimingManager.get()
        if (timing.activeEpisodeUuid != episodeUuid) return emptyList()
        return detectDaiInsertionGaps(timing.mappingSnapshot)
    }

    /**
     * Targeted ASR + classification of ONLY the specified DAI gap windows (e.g. 30-180 s each)
     * instead of transcribing the full episode.
     */
    suspend fun scanDaiWindows(
        file: File,
        windowsMs: List<LongRange>,
        episodeContext: EpisodeAdContext? = null,
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        if (windowsMs.isEmpty() || !file.isFile || !file.canRead()) return@withContext emptyList()
        if (!model.isInstalled()) return@withContext emptyList()
        val modelDir = model.directory()
        val config = adSkipPreferences.getLlmConfig()
        val results = mutableListOf<AdSkipInterval>()
        for (window in windowsMs) {
            currentCoroutineContext().ensureActive()
            if (window.last <= window.first) continue
            val transcript = DownloadedAudioTranscriber.transcribeWindow(
                file = file,
                modelDir = modelDir,
                windowStartMs = window.first,
                windowEndMs = window.last,
                background = false,
            )
            if (transcript.segments.isEmpty()) continue
            val llmDetected = if (config.isConfigured) {
                llmAdClassifier.classify(
                    segments = transcript.segments,
                    config = config,
                    silenceRangesMs = transcript.silenceRangesMs,
                    episodeContext = episodeContext,
                )
            } else {
                null
            }
            val detected = llmDetected ?: AdDetector.detect(transcript.segments, transcript.silenceRangesMs)
            results += detected
        }
        mergeAdSkipIntervals(results)
    }

    private suspend fun detectTranscriptAds(
        episodeUuid: String,
        episodeDurationMs: Long,
        availabilityTimeoutMs: Long,
        episodeContext: EpisodeAdContext?,
    ): TranscriptAdResult {
        val transcript = EpisodeTranscriptAdSource.loadTranscriptQuickly(
            transcriptManager = transcriptManager.get(),
            episodeUuid = episodeUuid,
            availabilityTimeoutMs = availabilityTimeoutMs,
        ) ?: return TranscriptAdResult.Empty

        val segments = EpisodeTranscriptAdSource.extractTimedSegments(transcript.entries)
        if (segments.isEmpty()) return TranscriptAdResult.Empty

        val config = adSkipPreferences.getLlmConfig()
        val key = transcriptCacheKey(episodeUuid, segments, config)
        val referenceIntervals = transcriptCache.getOrClassify(key) {
            if (config.isConfigured) {
                llmAdClassifier.classify(segments, config, episodeContext = episodeContext)
            } else {
                AdDetector.detect(segments)
            }
        } ?: AdDetector.detect(segments)

        val mappedIntervals = remapReferenceIntervals(episodeUuid, referenceIntervals)
        val hasFullCoverage = EpisodeTranscriptAdSource.hasFullTranscriptCoverage(segments, episodeDurationMs)
        val hasDurationMismatch = episodeDurationMs > 0L && hasTranscriptDurationDrift(segments, episodeDurationMs)
        return TranscriptAdResult(
            intervals = mappedIntervals,
            referenceIntervals = referenceIntervals,
            hasFullTimedTranscript = hasFullCoverage,
            isGenerated = transcript.isGenerated,
            hasDurationMismatch = hasDurationMismatch,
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
        episodeContext: EpisodeAdContext? = null,
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        cleanupLegacyCachesOnce()
        val config = adSkipPreferences.getLlmConfig()
        val fingerprint = fastAdSkipFingerprint(file)
        val cacheKey = audioCacheKey(fingerprint, config)
        val cacheEntry = cacheFileFor(cacheKey)
        val cached = AdSkipCache.read(cacheEntry)
        if (cached != null) {
            touchCacheEntry(cacheEntry)
            onProgress(100)
            return@withContext cached
        }

        foregroundActive.update { it + 1 }
        try {
            scanInternal(
                file = file,
                fingerprint = fingerprint,
                cacheKey = cacheKey,
                config = config,
                background = false,
                startHintMs = startHintMs,
                episodeContext = episodeContext,
                onProgress = onProgress,
                onPartialIntervals = onPartialIntervals,
            )
        } finally {
            foregroundActive.update { it - 1 }
        }
    }

    /** Serialized, low-priority scan that yields to foreground scans before starting. */
    suspend fun backgroundScan(
        file: File,
        episodeContext: EpisodeAdContext? = null,
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        cleanupLegacyCachesOnce()
        if (!file.isFile || !file.canRead()) return@withContext emptyList()
        val config = adSkipPreferences.getLlmConfig()
        val fingerprint = fastAdSkipFingerprint(file)
        val cacheKey = audioCacheKey(fingerprint, config)
        if (AdSkipCache.read(cacheFileFor(cacheKey)) != null) return@withContext emptyList()
        if (registry[cacheKey]?.result?.isActive == true) return@withContext emptyList()

        backgroundMutex.withLock {
            foregroundActive.first { it == 0 }
            scanInternal(
                file = file,
                fingerprint = fingerprint,
                cacheKey = cacheKey,
                config = config,
                background = true,
                startHintMs = 0L,
                episodeContext = episodeContext,
                onProgress = {},
                onPartialIntervals = {},
            )
        }
    }

    private suspend fun scanInternal(
        file: File,
        fingerprint: String,
        cacheKey: String,
        config: LlmConfig,
        background: Boolean,
        startHintMs: Long,
        episodeContext: EpisodeAdContext?,
        onProgress: (Int) -> Unit,
        onPartialIntervals: (List<AdSkipInterval>) -> Unit,
    ): List<AdSkipInterval> {
        while (true) {
            currentCoroutineContext().ensureActive()
            // Re-check disk cache in case a just-finished owner already populated it.
            AdSkipCache.read(cacheFileFor(cacheKey))?.let { cached ->
                touchCacheEntry(cacheFileFor(cacheKey))
                onProgress(100)
                return cached
            }

            val progress = MutableStateFlow(0)
            val partials = MutableSharedFlow<List<AdSkipInterval>>(replay = 1, extraBufferCapacity = 64)
            val result = CompletableDeferred<List<AdSkipInterval>>()
            val playheadHint = PlayheadHint(startHintMs)
            val scan = ActiveScan(progress, partials, result, playheadHint)
            val previous = registry.putIfAbsent(cacheKey, scan)
            if (previous != null) {
                if (!background) {
                    previous.playheadHint.promote(startHintMs)
                }
                try {
                    return attachTo(previous, onProgress, onPartialIntervals)
                } catch (_: CancellationException) {
                    currentCoroutineContext().ensureActive()
                    // The previous owner was cancelled (e.g. episode switched); take over cleanly.
                    registry.remove(cacheKey, previous)
                    continue
                }
            }

            try {
                onProgress(0)
                val intervals = performScan(
                    file = file,
                    fingerprint = fingerprint,
                    cacheKey = cacheKey,
                    config = config,
                    background = background,
                    playheadHint = playheadHint,
                    episodeContext = episodeContext,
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
    }

    private suspend fun performScan(
        file: File,
        fingerprint: String,
        cacheKey: String,
        config: LlmConfig,
        background: Boolean,
        playheadHint: PlayheadHint,
        episodeContext: EpisodeAdContext?,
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

        val asrCacheEntry = asrCacheFileFor(fingerprint)
        val cachedTranscript = AsrTranscriptCache.read(asrCacheEntry)
        val transcript = if (cachedTranscript != null) {
            touchCacheEntry(asrCacheEntry)
            reportProgress(95)
            cachedTranscript
        } else {
            val modelDir = model.directory()
            val persistTranscript: (DownloadedAudioTranscriber.TranscriptionResult) -> Unit = { fresh ->
                runCatching {
                    AsrTranscriptCache.write(asrCacheEntry, fresh)
                    AdSkipCache.prune(asrCacheDirectory(), MAX_ASR_CACHE_ENTRIES)
                }
            }
            val partialHandler: (List<AdSpeechSegment>, List<LongRange>) -> Unit = { segments, silenceRangesMs ->
                val detected = AdDetector.detect(segments, silenceRangesMs)
                if (detected.isNotEmpty()) reportPartials(detected)
            }
            val override = transcribeOverride
            if (override != null) {
                override(
                    file,
                    modelDir,
                    background,
                    playheadHint,
                    checkpointStore,
                    fingerprint,
                    persistTranscript,
                    ::reportProgress,
                    partialHandler,
                )
            } else {
                DownloadedAudioTranscriber.transcribe(
                    file = file,
                    modelDir = modelDir,
                    startHintMs = playheadHint.currentHintMs(),
                    background = background,
                    playheadHint = playheadHint,
                    checkpointStore = checkpointStore,
                    checkpointFingerprint = fingerprint,
                    checkpointModelVersion = activeModelVersionId(),
                    onTranscriptReady = persistTranscript,
                    onProgress = { reportProgress(it) },
                    onPartialSegments = partialHandler,
                )
            }
        }

        val llmDetected = if (config.isConfigured) {
            llmAdClassifier.classify(
                segments = transcript.segments,
                config = config,
                silenceRangesMs = transcript.silenceRangesMs,
                episodeContext = episodeContext,
            )
        } else {
            null
        }
        val detected = llmDetected ?: AdDetector.detect(transcript.segments, transcript.silenceRangesMs)
        Timber.i(
            "AdSkipAnalysis: analyzed %s (%d words, %d silences, asrCache=%s, source=%s) -> %d interval(s): %s",
            file.name,
            transcript.segments.size,
            transcript.silenceRangesMs.size,
            cachedTranscript != null,
            if (llmDetected != null) "llm" else "local",
            detected.size,
            detected.joinToString { "${it.startMs}..${it.endMs}ms(return=${it.hasReturnCue})" },
        )

        // Never poison the LLM cache key with a local fallback when the LLM failed transiently.
        val writeKey = if (config.isConfigured && llmDetected == null) {
            audioCacheKey(fingerprint, config.copy(enabled = false))
        } else {
            cacheKey
        }
        AdSkipCache.write(cacheFileFor(writeKey), detected)
        if (cacheWriteCount.incrementAndGet() % PRUNE_EVERY_N_WRITES == 0) {
            AdSkipCache.prune(cacheDirectory(), MAX_CACHE_ENTRIES)
        }
        reportProgress(100)
        return detected
    }

    private fun activeModelVersionId(): String = adSkipPreferences.getAsrModelPreset().versionId

    private fun audioCacheKey(fingerprint: String, config: LlmConfig): String = "audio-v3-${activeModelVersionId()}-$fingerprint-${classifierIdentity(config).encodeUtf8().sha256().hex()}"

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

    private fun asrCacheDirectory(): File = File(cacheDirectory(), ASR_CACHE_SUBDIR)

    private fun asrCheckpointDirectory(): File = File(cacheDirectory(), ASR_CHECKPOINT_SUBDIR)

    private fun cacheFileFor(fingerprint: String): File = File(cacheDirectory(), fingerprint)

    private fun asrCacheFileFor(fingerprint: String): File = File(asrCacheDirectory(), "asr-${activeModelVersionId()}-$fingerprint.gz")

    private fun touchCacheEntry(entry: File) {
        runCatching { entry.setLastModified(System.currentTimeMillis()) }
    }

    private fun cleanupLegacyCachesOnce() {
        if (legacyCleanupDone) return
        synchronized(this) {
            if (legacyCleanupDone) return
            for (version in 1..5) {
                File(context.cacheDir, "ad-skip-v$version").deleteRecursively()
                File(context.noBackupFilesDir, "ad-skip-v$version").deleteRecursively()
            }
            legacyCleanupDone = true
        }
    }

    private class ActiveScan(
        val progress: MutableStateFlow<Int>,
        val partials: MutableSharedFlow<List<AdSkipInterval>>,
        val result: CompletableDeferred<List<AdSkipInterval>>,
        val playheadHint: PlayheadHint,
    )

    private companion object {
        const val CACHE_DIR_NAME = "ad-skip-v6"
        const val ASR_CACHE_SUBDIR = "asr"
        const val ASR_CHECKPOINT_SUBDIR = "asr-checkpoints"
        const val MAX_CACHE_ENTRIES = 500
        const val MAX_ASR_CACHE_ENTRIES = 12
        const val PRUNE_EVERY_N_WRITES = 16
        const val SHOW_NOTES_TIMEOUT_MS = 4_000L
    }
}

private const val DAI_GAP_MIN_INJECTED_SEC = 15.0
private const val DAI_GAP_MAX_PLAYBACK_SEC = 360.0
private const val DURATION_DRIFT_THRESHOLD_MS = 20_000L

internal fun hasTranscriptDurationDrift(
    segments: List<AdSpeechSegment>,
    episodeDurationMs: Long,
): Boolean {
    if (segments.isEmpty() || episodeDurationMs <= 0L) return false
    val maxEndMs = segments.maxOf { it.endMs }
    return kotlin.math.abs(episodeDurationMs - maxEndMs) > DURATION_DRIFT_THRESHOLD_MS
}

/**
 * Extracts playback intervals where [FingerprintTimingManager] anchors show dynamically inserted
 * audio not present in Pocket Casts' reference copy (playback advanced >= 15 s more than reference).
 */
internal fun detectDaiInsertionGaps(
    entries: List<FingerprintTimingManager.TimeMappingEntry>,
): List<LongRange> {
    if (entries.size < 2) return emptyList()
    val sorted = entries.sortedBy { it.playbackTime }
    val gaps = mutableListOf<LongRange>()
    for (i in 0 until sorted.lastIndex) {
        val prev = sorted[i]
        val next = sorted[i + 1]
        val playbackDeltaSec = next.playbackTime - prev.playbackTime
        val referenceDeltaSec = next.referenceTime - prev.referenceTime
        val injectedSec = playbackDeltaSec - referenceDeltaSec
        if (injectedSec >= DAI_GAP_MIN_INJECTED_SEC &&
            playbackDeltaSec in DAI_GAP_MIN_INJECTED_SEC..DAI_GAP_MAX_PLAYBACK_SEC
        ) {
            val startMs = (prev.playbackTime * 1000.0).toLong().coerceAtLeast(0L)
            val endMs = (next.playbackTime * 1000.0).toLong()
            if (endMs > startMs) {
                gaps += startMs..endMs
            }
        }
    }
    return gaps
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
    private const val MAGIC = 0x50434137 // "PCA7"
    private const val FORMAT_VERSION = 7

    fun read(entry: File): List<AdSkipInterval>? = readClassified(entry)?.toAdSkipIntervals()

    fun readClassified(entry: File): List<ClassifiedAdInterval>? {
        if (!entry.isFile) return null
        if (entry.length() < 4) return null
        return try {
            readVersioned(entry) ?: readLegacyIntervals(entry)?.map { it.toClassifiedAdInterval() }
        } catch (_: Exception) {
            null
        }
    }

    private fun readVersioned(entry: File): List<ClassifiedAdInterval>? = DataInputStream(entry.inputStream().buffered()).use { input ->
        if (entry.length() < 12 || input.readInt() != MAGIC || input.readInt() != FORMAT_VERSION) return@use null
        val count = input.readInt()
        if (count < 0 || count > 100_000) return@use null
        val intervals = List(count) {
            val start = input.readLong()
            val end = input.readLong()
            val returnCue = input.readBoolean()
            val provenance = AdDetectionProvenance.values().getOrNull(input.readUnsignedByte()) ?: return@use null
            val action = AdPlaybackAction.values().getOrNull(input.readUnsignedByte()) ?: return@use null
            ClassifiedAdInterval(start, end, returnCue, provenance, action, input.readDouble(), input.readDouble())
        }
        if (input.read() != -1) return@use null
        intervals
    }

    private fun readLegacyIntervals(entry: File): List<AdSkipInterval>? = DataInputStream(entry.inputStream().buffered()).use { input ->
        val count = input.readInt()
        if (count < 0 || count > 100_000 || entry.length() != 4L + count * 17L) return@use null
        List(count) { AdSkipInterval(input.readLong(), input.readLong(), input.readBoolean()) }
    }

    fun write(entry: File, intervals: List<AdSkipInterval>) = writeClassified(entry, intervals.map { it.toClassifiedAdInterval() })

    fun writeClassified(entry: File, intervals: List<ClassifiedAdInterval>) {
        val directory = requireNotNull(entry.parentFile)
        directory.mkdirs()
        val staging = File.createTempFile("intervals", ".tmp", directory)
        try {
            DataOutputStream(staging.outputStream().buffered()).use { output ->
                output.writeInt(MAGIC)
                output.writeInt(FORMAT_VERSION)
                output.writeInt(intervals.size)
                for (interval in intervals) {
                    output.writeLong(interval.startMs)
                    output.writeLong(interval.endMs)
                    output.writeBoolean(interval.hasReturnCue)
                    output.writeByte(interval.provenance.ordinal)
                    output.writeByte(interval.playbackAction.ordinal)
                    output.writeDouble(interval.confidence)
                    output.writeDouble(interval.timingConfidence)
                }
            }
            if (!staging.renameTo(entry)) {
                entry.delete()
                staging.renameTo(entry)
            }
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
