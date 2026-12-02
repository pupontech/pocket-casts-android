package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import au.com.shiftyjelly.pocketcasts.models.to.Transcript
import au.com.shiftyjelly.pocketcasts.models.to.TranscriptEntry
import au.com.shiftyjelly.pocketcasts.repositories.transcript.TranscriptManager
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withTimeoutOrNull

internal data class TranscriptAdResult(
    val intervals: List<AdSkipInterval>,
    val hasFullTimedTranscript: Boolean,
    val isGenerated: Boolean,
) {
    /**
     * Skip heavy local Vosk transcription when Pocket Casts already supplied a full timestamped
     * transcript that either:
     * - was server-generated from the audio itself ([isGenerated]), or
     * - already yielded ad intervals from the transcript text.
     *
     * If a publisher-supplied transcript has zero detected ads, keep local Vosk enabled so
     * dynamically inserted ads (DAI) not present in the static publisher transcript are still caught.
     */
    val shouldSkipLocalTranscription: Boolean
        get() = hasFullTimedTranscript && (isGenerated || intervals.isNotEmpty())

    companion object {
        val Empty = TranscriptAdResult(
            intervals = emptyList(),
            hasFullTimedTranscript = false,
            isGenerated = false,
        )
    }
}

data class FastAdAnalysisResult(
    val intervals: List<AdSkipInterval>,
    val hasFullTimedTranscript: Boolean,
    val transcriptIsGenerated: Boolean,
    val shouldSkipLocalTranscription: Boolean,
)

internal object EpisodeTranscriptAdSource {
    private const val AVAILABILITY_TIMEOUT_MS = 1_500L
    private const val LOAD_TIMEOUT_MS = 6_000L
    private const val GENERATED_CHECK_TIMEOUT_MS = 500L
    private const val MIN_FULL_TRANSCRIPT_SEGMENTS = 20
    private const val MAX_UNCOVERED_GAP_MS = 30_000L
    private const val MIN_DURATION_COVERAGE_RATIO = 0.65

    /**
     * Bounded lookup against [TranscriptManager].
     *
     * [TranscriptManager.loadTranscript] waits up to 60 seconds internally when no transcript row
     * exists in the DB, so we guard it with [TranscriptManager.observeIsTranscriptAvailable] and
     * short timeouts to avoid ever stalling local audio analysis.
     */
    suspend fun loadTranscriptQuickly(
        transcriptManager: TranscriptManager,
        episodeUuid: String,
        availabilityTimeoutMs: Long = AVAILABILITY_TIMEOUT_MS,
        loadTimeoutMs: Long = LOAD_TIMEOUT_MS,
    ): Transcript.Text? {
        return try {
            val isAvailable = withTimeoutOrNull(availabilityTimeoutMs) {
                transcriptManager.observeIsTranscriptAvailable(episodeUuid).first { it }
            } == true
            if (!isAvailable) return null

            val primary = withTimeoutOrNull(loadTimeoutMs) {
                transcriptManager.loadTranscript(episodeUuid) as? Transcript.Text
            }
            if (primary != null) return primary

            val hasGenerated = withTimeoutOrNull(GENERATED_CHECK_TIMEOUT_MS) {
                transcriptManager.observeIsGeneratedTranscriptAvailable(episodeUuid).first()
            } == true
            if (!hasGenerated) return null

            withTimeoutOrNull(loadTimeoutMs) {
                transcriptManager.loadGeneratedTranscript(episodeUuid)
            }
        } catch (error: CancellationException) {
            throw error
        } catch (_: Exception) {
            null
        }
    }

    fun extractTimedSegments(
        entries: List<TranscriptEntry>,
        mapSecondsToPlaybackMs: ((Double) -> Long?)? = null,
    ): List<AdSpeechSegment> {
        return entries.flatMap { entry ->
            when (entry) {
                is TranscriptEntry.Text -> {
                    if (entry.words.isNotEmpty()) {
                        entry.words.mapNotNull { word ->
                            toSegment(
                                startTimeMs = word.startTimeMs,
                                endTimeMs = word.endTimeMs,
                                text = word.text,
                                mapSecondsToPlaybackMs = mapSecondsToPlaybackMs,
                            )
                        }
                    } else {
                        listOfNotNull(
                            toSegment(
                                startTimeMs = entry.startTimeMs,
                                endTimeMs = entry.endTimeMs,
                                text = entry.value,
                                mapSecondsToPlaybackMs = mapSecondsToPlaybackMs,
                            ),
                        )
                    }
                }

                else -> emptyList()
            }
        }
    }

    fun hasFullTranscriptCoverage(
        segments: List<AdSpeechSegment>,
        episodeDurationMs: Long,
    ): Boolean {
        if (episodeDurationMs <= 0 || segments.size < MIN_FULL_TRANSCRIPT_SEGMENTS) return false
        val maxGap = minOf(MAX_UNCOVERED_GAP_MS, episodeDurationMs / 10)
        var coveredMs = 0L
        var lastEnd = 0L
        for (segment in segments.sortedBy { it.startMs }) {
            val start = segment.startMs.coerceAtLeast(0)
            val end = segment.endMs.coerceAtMost(episodeDurationMs)
            if (end <= start || end <= lastEnd) continue
            if (start - lastEnd > maxGap) return false
            coveredMs += end - maxOf(lastEnd, start)
            lastEnd = end
        }
        return episodeDurationMs - lastEnd <= maxGap && coveredMs >= episodeDurationMs * MIN_DURATION_COVERAGE_RATIO
    }

    private fun toSegment(
        startTimeMs: Long,
        endTimeMs: Long,
        text: String,
        mapSecondsToPlaybackMs: ((Double) -> Long?)?,
    ): AdSpeechSegment? {
        if (startTimeMs < 0L || endTimeMs <= startTimeMs || text.isBlank()) return null
        val start = mapSecondsToPlaybackMs?.invoke(startTimeMs / 1000.0) ?: startTimeMs
        val end = mapSecondsToPlaybackMs?.invoke(endTimeMs / 1000.0) ?: endTimeMs
        return if (end > start) AdSpeechSegment(start, end, text) else null
    }
}
