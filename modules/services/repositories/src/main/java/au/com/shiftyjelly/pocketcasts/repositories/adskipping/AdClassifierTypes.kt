package au.com.shiftyjelly.pocketcasts.repositories.adskipping

enum class AdDetectionProvenance { RULES, LOCAL_CLASSIFIER, CLOUD_LLM, SHOW_NOTES, CHAPTER }

enum class AdPlaybackAction { SUGGEST_ONLY, AUTO_ELIGIBLE }

data class ClassifiedAdInterval(
    val startMs: Long,
    val endMs: Long,
    val hasReturnCue: Boolean,
    val provenance: AdDetectionProvenance,
    val playbackAction: AdPlaybackAction,
    val confidence: Double = 0.0,
    val timingConfidence: Double = 0.0,
) {
    init {
        require(startMs >= 0 && endMs > startMs)
        require(confidence in 0.0..1.0 && timingConfidence in 0.0..1.0)
    }

    fun toAdSkipInterval() = AdSkipInterval(
        startMs,
        endMs,
        hasReturnCue && playbackAction == AdPlaybackAction.AUTO_ELIGIBLE,
        playbackAction,
    )
}

fun AdSkipInterval.toClassifiedAdInterval(
    provenance: AdDetectionProvenance = AdDetectionProvenance.RULES,
): ClassifiedAdInterval = ClassifiedAdInterval(
    startMs,
    endMs,
    hasReturnCue && playbackAction == AdPlaybackAction.AUTO_ELIGIBLE,
    provenance,
    playbackAction,
    confidence = 1.0,
    timingConfidence = 1.0,
)

/** Merges only intervals with the same safety action, so suggestions can never widen auto bounds. */
fun mergeClassifiedIntervals(intervals: List<ClassifiedAdInterval>): List<ClassifiedAdInterval> {
    val safe = intervals.map { interval ->
        if (interval.provenance == AdDetectionProvenance.LOCAL_CLASSIFIER) {
            interval.copy(hasReturnCue = false, playbackAction = AdPlaybackAction.SUGGEST_ONLY)
        } else {
            interval
        }
    }
    val autoIntervals = safe.filter { it.playbackAction == AdPlaybackAction.AUTO_ELIGIBLE }
    val suggestions = safe.filter { it.playbackAction == AdPlaybackAction.SUGGEST_ONLY }.flatMap { suggestion ->
        var pieces = listOf(suggestion.startMs to suggestion.endMs)
        for (auto in autoIntervals) {
            pieces = pieces.flatMap { piece ->
                val (startMs, endMs) = piece
                if (auto.startMs >= endMs || auto.endMs <= startMs) {
                    listOf(piece)
                } else {
                    buildList {
                        if (startMs < auto.startMs) add(startMs to minOf(endMs, auto.startMs))
                        if (auto.endMs < endMs) add(maxOf(startMs, auto.endMs) to endMs)
                    }
                }
            }
        }
        pieces.filter { it.second > it.first }.map { piece ->
            suggestion.copy(startMs = piece.first, endMs = piece.second)
        }
    }
    return (autoIntervals + suggestions).sortedWith(compareBy<ClassifiedAdInterval> { it.startMs }.thenBy { it.endMs })
        .fold(mutableListOf()) { result, current ->
            val previous = result.lastOrNull()
            if (previous != null && previous.playbackAction == current.playbackAction &&
                previous.provenance == current.provenance && current.startMs <= previous.endMs
            ) {
                result[result.lastIndex] = previous.copy(
                    endMs = maxOf(previous.endMs, current.endMs),
                    hasReturnCue = previous.hasReturnCue || current.hasReturnCue,
                    confidence = maxOf(previous.confidence, current.confidence),
                    timingConfidence = minOf(previous.timingConfidence, current.timingConfidence),
                )
            } else {
                result += current
            }
            result
        }
}

fun List<ClassifiedAdInterval>.toAdSkipIntervals(): List<AdSkipInterval> = map { it.toAdSkipInterval() }
