package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import android.system.Os
import android.system.OsConstants
import au.com.shiftyjelly.pocketcasts.coroutines.di.ApplicationScope
import au.com.shiftyjelly.pocketcasts.models.to.Transcript
import au.com.shiftyjelly.pocketcasts.models.to.TranscriptEntry
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import au.com.shiftyjelly.pocketcasts.repositories.fingerprint.FingerprintTimingManager
import au.com.shiftyjelly.pocketcasts.repositories.shownotes.ShowNotesManager
import au.com.shiftyjelly.pocketcasts.repositories.transcript.TranscriptManager
import au.com.shiftyjelly.pocketcasts.servers.shownotes.ShowNotesState
import au.com.shiftyjelly.pocketcasts.utils.featureflag.Feature
import au.com.shiftyjelly.pocketcasts.utils.featureflag.FeatureFlag
import dagger.Lazy
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.InputStream
import java.security.MessageDigest
import javax.inject.Inject
import javax.inject.Singleton
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import timber.log.Timber

@Singleton
class AdSkipAnalysis @Inject constructor(
    @ApplicationContext private val context: Context,
    private val model: EnglishAdSpeechModel,
    private val showNotesManager: Lazy<ShowNotesManager>,
    private val transcriptManager: Lazy<TranscriptManager>,
    private val fingerprintTimingManager: Lazy<FingerprintTimingManager>,
    @ApplicationScope private val applicationScope: CoroutineScope,
) {
    private val mutex = Mutex()

    val modelState: StateFlow<EnglishAdSpeechModel.State> = model.state

    /**
     * Fast pre-pass (< 1s) that works on BOTH streamed and downloaded episodes:
     * 1. Triggers show-notes loading (populating server/JSON chapters and transcript URLs).
     * 2. Parses show-notes timestamped sponsor entries (Podcast Addict style).
     * 3. Analyzes Pocket Casts' timestamped transcript if available.
     */
    suspend fun fastIntervals(
        podcastUuid: String?,
        episodeUuid: String,
        episodeDurationMs: Long,
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        val showNotesSponsorIntervals = if (!podcastUuid.isNullOrBlank()) {
            runCatching {
                when (val state = showNotesManager.get().loadShowNotes(podcastUuid, episodeUuid)) {
                    is ShowNotesState.Loaded -> SponsorChapterDetector.extractSponsorIntervalsFromShowNotes(
                        showNotesHtml = state.showNotes,
                        episodeDurationMs = episodeDurationMs,
                    )
                    else -> emptyList()
                }
            }.getOrElse { emptyList() }
        } else {
            emptyList()
        }
        if (showNotesSponsorIntervals.isNotEmpty()) {
            Timber.i(
                "AdSkipAnalysis: show-notes timestamps for %s -> %d sponsor interval(s)",
                episodeUuid,
                showNotesSponsorIntervals.size,
            )
            return@withContext showNotesSponsorIntervals
        }

        val transcript = runCatching {
            val manager = transcriptManager.get()
            (manager.loadTranscript(episodeUuid) as? Transcript.Text)
                ?: manager.loadGeneratedTranscript(episodeUuid)
        }.getOrNull() ?: return@withContext emptyList()

        val fp = fingerprintTimingManager.get().takeIf { it.activeEpisodeUuid == episodeUuid }
        val segments = transcript.entries.flatMap { entry ->
            when (entry) {
                is TranscriptEntry.Text -> {
                    if (entry.words.isNotEmpty()) {
                        entry.words.mapNotNull { w ->
                            if (w.startTimeMs >= 0L && w.endTimeMs > w.startTimeMs && w.text.isNotBlank()) {
                                val start = fp?.playbackTimeMs(w.startTimeMs / 1000.0)?.toLong() ?: w.startTimeMs
                                val end = fp?.playbackTimeMs(w.endTimeMs / 1000.0)?.toLong() ?: w.endTimeMs
                                if (end > start) AdSpeechSegment(start, end, w.text) else null
                            } else {
                                null
                            }
                        }
                    } else if (entry.startTimeMs >= 0L && entry.endTimeMs > entry.startTimeMs && entry.value.isNotBlank()) {
                        val start = fp?.playbackTimeMs(entry.startTimeMs / 1000.0)?.toLong() ?: entry.startTimeMs
                        val end = fp?.playbackTimeMs(entry.endTimeMs / 1000.0)?.toLong() ?: entry.endTimeMs
                        if (end > start) listOf(AdSpeechSegment(start, end, entry.value)) else emptyList()
                    } else {
                        emptyList()
                    }
                }
                else -> emptyList()
            }
        }
        if (segments.isEmpty()) return@withContext emptyList()
        val detected = AdDetector.detect(segments)
        Timber.i(
            "AdSkipAnalysis: transcript pre-pass for %s (%d segments) -> %d interval(s): %s",
            episodeUuid,
            segments.size,
            detected.size,
            detected.joinToString { "${it.startMs}..${it.endMs}ms" },
        )
        detected
    }

    /** Enqueues a serialized post-download background scan (Podcast Addict style) so skips are ready before playback. */
    fun enqueueBackgroundScan(file: File) {
        if (!FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)) return
        if (model.state.value !is EnglishAdSpeechModel.State.Installed) return
        if (!file.isFile || !file.canRead()) return
        applicationScope.launch(Dispatchers.IO) {
            try {
                intervals(file)
            } catch (error: CancellationException) {
                throw error
            } catch (error: Throwable) {
                Timber.w(error, "Background ad scan skipped for %s", file.name)
            }
        }
    }

    suspend fun intervals(
        file: File,
        onProgress: (Int) -> Unit = {},
        onPartialIntervals: (List<AdSkipInterval>) -> Unit = {},
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        mutex.withLock {
            // Downloads can be replaced while queued. Hash and decode the same open inode.
            file.inputStream().use { source ->
                val opened = Os.fstat(source.fd)
                val cache = File(context.cacheDir, CACHE_DIR_NAME)
                val entry = File(cache, source.digest())
                val cached = readIntervals(entry)
                val intervals = cached ?: run {
                    Os.lseek(source.fd, 0L, OsConstants.SEEK_SET)
                    val modelDir = model.directory()
                    val transcript = DownloadedAudioTranscriber.transcribe(
                        source = source.fd,
                        modelDir = modelDir,
                        onProgress = onProgress,
                        onPartialSegments = { partial ->
                            val partialDetected = AdDetector.detect(partial)
                            if (partialDetected.isNotEmpty()) {
                                onPartialIntervals(partialDetected)
                            }
                        },
                    )
                    val detected = AdDetector.detect(transcript)
                    Timber.i(
                        "AdSkipAnalysis: transcribed %s (%d words) -> %d interval(s): %s",
                        file.name,
                        transcript.size,
                        detected.size,
                        detected.joinToString { "${it.startMs}..${it.endMs}ms(return=${it.hasReturnCue})" },
                    )
                    detected
                }
                if (cached != null) {
                    Timber.i(
                        "AdSkipAnalysis: cache hit for %s -> %d interval(s): %s",
                        file.name,
                        cached.size,
                        cached.joinToString { "${it.startMs}..${it.endMs}ms(return=${it.hasReturnCue})" },
                    )
                }
                val current = Os.stat(file.absolutePath)
                if (current.st_ino != opened.st_ino || current.st_dev != opened.st_dev ||
                    current.st_size != opened.st_size || current.st_mtime != opened.st_mtime
                ) {
                    return@withLock emptyList()
                }
                if (cached == null) writeIntervals(entry, intervals)
                intervals
            }
        }
    }

    private companion object {
        const val CACHE_DIR_NAME = "ad-skip-v4"
    }

    private suspend fun InputStream.digest(): String {
        val sha = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(64 * 1024)
        while (true) {
            coroutineContext.ensureActive()
            val count = read(buffer)
            if (count < 0) break
            sha.update(buffer, 0, count)
        }
        return sha.digest().joinToString("") { "%02x".format(it) }
    }

    private fun readIntervals(entry: File): List<AdSkipInterval>? {
        if (!entry.isFile) return null
        if (entry.length() < 4) return null
        return DataInputStream(entry.inputStream().buffered()).use { input ->
            val count = input.readInt()
            if (count < 0 || entry.length() != 4L + count * 17L) return null
            List(count) { AdSkipInterval(input.readLong(), input.readLong(), input.readBoolean()) }
        }
    }

    private fun writeIntervals(entry: File, intervals: List<AdSkipInterval>) {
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
}
