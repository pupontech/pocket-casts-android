package au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve

import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSpeechSegment
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.NumberedUtterance
import kotlin.math.abs

/**
 * Windowing, playhead prioritization, chapter exclusion, and span post-processing ported from
 * SponsorSieve's MIT-licensed `src/sponsorsieve/windows.py` and `src/sponsorsieve/spans.py`,
 * extended with directional silence-edge and chapter-boundary snapping for Dimensity 1080.
 */
internal object SponsorSieveSpanDecoder {
    const val DEFAULT_THRESHOLD = 0.5
    const val D1080_THRESHOLD = 0.6
    const val DEFAULT_MAX_GAP_SEC = 8.0
    const val DEFAULT_MIN_LENGTH_SEC = 20.0
    const val DEFAULT_SMOOTH = 1
    const val DEFAULT_SILENCE_SNAP_WINDOW_MS = 3_000L
    const val D1080_SMOOTH_WINDOW_MS = 3_500L
    const val D1080_SHORT_MIN_LENGTH_SEC = 10.0
    const val D1080_SHORT_SPAN_MIN_PROB = 0.75

    private const val COARSE_SEGMENT_MS = 2_500L
    private const val MAX_PHRASE_MS = 2_000L
    private const val MAX_PHRASE_WORDS = 8
    private const val PHRASE_PAUSE_MS = 500L
    private const val SELF_PROMO_MIN_PROB = 0.75
    private val wordPattern = Regex("\\S+")

    fun buildPhraseUnits(
        segments: List<AdSpeechSegment>,
        silenceRangesMs: List<LongRange> = emptyList(),
    ): List<NumberedUtterance> {
        val ordered = segments
            .filter { it.startMs >= 0L && it.endMs > it.startMs && it.text.isNotBlank() }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        if (ordered.isEmpty()) return emptyList()
        val durations = LongArray(ordered.size) { ordered[it].endMs - ordered[it].startMs }.apply { sort() }
        val middle = durations.size / 2
        val lower = durations[(durations.size - 1) / 2]
        val median = lower + (durations[middle] - lower) / 2
        if (median >= COARSE_SEGMENT_MS) {
            return ordered.mapIndexed { index, segment ->
                NumberedUtterance(index, segment.startMs, segment.endMs, segment.text.trim())
            }
        }

        val silences = silenceRangesMs.filter { it.last - it.first >= PHRASE_PAUSE_MS }.sortedBy { it.first }
        val units = mutableListOf<NumberedUtterance>()
        val phrase = StringBuilder()
        var wordCount = 0
        var startMs = 0L
        var endMs = 0L
        var silenceIndex = 0
        for (segment in ordered) {
            val text = segment.text.trim()
            val words = wordPattern.findAll(text).count()
            while (silenceIndex < silences.size && silences[silenceIndex].last < endMs) silenceIndex++
            val nextSilence = silences.getOrNull(silenceIndex)
            val hasPause = segment.startMs - endMs >= PHRASE_PAUSE_MS ||
                (segment.startMs >= endMs && nextSilence != null && nextSilence.first <= segment.startMs)
            val exceedsLimits = maxOf(endMs, segment.endMs) - startMs > MAX_PHRASE_MS ||
                wordCount + words > MAX_PHRASE_WORDS
            if (phrase.isNotEmpty() && (hasPause || phrase.last() in ".?!" || exceedsLimits)) {
                units += NumberedUtterance(units.size, startMs, endMs, phrase.toString())
                phrase.clear()
                wordCount = 0
            }
            if (phrase.isEmpty()) {
                startMs = segment.startMs
                endMs = segment.endMs
            } else {
                phrase.append(' ')
                endMs = maxOf(endMs, segment.endMs)
            }
            phrase.append(text)
            wordCount += words
        }
        units += NumberedUtterance(units.size, startMs, endMs, phrase.toString())
        return units
    }

    fun windowStarts(
        totalTokens: Int,
        windowBody: Int,
        stride: Int,
    ): List<Int> {
        if (totalTokens <= windowBody) return listOf(0)
        val starts = mutableListOf<Int>()
        var start = 0
        while (start < totalTokens - windowBody) {
            starts += start
            start += stride
        }
        starts += totalTokens - windowBody
        return starts
    }

    /**
     * Orders window start indices outward from [startHintMs] (`center, +1, -1, +2, -2, ...`)
     * so upcoming ads near the listener's playhead are surfaced immediately during streaming.
     */
    fun orderWindowStartsAroundPlayhead(
        starts: List<Int>,
        windowBody: Int,
        tokenOwner: IntArray,
        utterances: List<NumberedUtterance>,
        startHintMs: Long,
    ): List<Int> {
        if (starts.size <= 1 || startHintMs <= 0L || tokenOwner.isEmpty() || utterances.isEmpty()) {
            return starts
        }
        val centerIndex = starts
            .indexOfFirst { start ->
                val end = minOf(tokenOwner.size, start + windowBody) - 1
                if (end < start) return@indexOfFirst false
                val windowEndMs = utterances[tokenOwner[end]].endMs
                windowEndMs >= startHintMs
            }.takeIf { it >= 0 } ?: starts.lastIndex

        val ordered = ArrayList<Int>(starts.size)
        ordered += starts[centerIndex]
        var offset = 1
        while (ordered.size < starts.size) {
            val forward = centerIndex + offset
            if (forward < starts.size) ordered += starts[forward]
            val backward = centerIndex - offset
            if (backward >= 0) ordered += starts[backward]
            offset++
        }
        return ordered
    }

    /**
     * Returns true when every utterance overlapped by `[start, end)` falls completely inside
     * [excludedRangesMs] (e.g. already-deselected sponsor chapters), allowing ONNX to skip it.
     */
    fun isWindowExcluded(
        start: Int,
        end: Int,
        tokenOwner: IntArray,
        utterances: List<NumberedUtterance>,
        excludedRangesMs: List<LongRange>,
    ): Boolean {
        if (excludedRangesMs.isEmpty() || start >= end || end > tokenOwner.size) return false
        val firstUtt = tokenOwner[start]
        val lastUtt = tokenOwner[end - 1]
        for (uIdx in firstUtt..lastUtt) {
            val u = utterances[uIdx]
            val covered = excludedRangesMs.any { range -> u.startMs >= range.first && u.endMs <= range.last }
            if (!covered) return false
        }
        return true
    }

    fun segmentAdProbs(
        owner: IntArray,
        tokenAdProbs: DoubleArray,
        segmentCount: Int,
    ): DoubleArray {
        val sums = DoubleArray(segmentCount)
        val counts = IntArray(segmentCount)
        for (i in owner.indices) {
            val seg = owner[i]
            sums[seg] += tokenAdProbs[i]
            counts[seg]++
        }
        return DoubleArray(segmentCount) { i ->
            if (counts[i] > 0) sums[i] / counts[i] else 0.0
        }
    }

    fun decodeSpans(
        utterances: List<NumberedUtterance>,
        adProbs: DoubleArray,
        threshold: Double = DEFAULT_THRESHOLD,
        maxGapSec: Double = DEFAULT_MAX_GAP_SEC,
        minLengthSec: Double = DEFAULT_MIN_LENGTH_SEC,
        smooth: Int = DEFAULT_SMOOTH,
        silenceRangesMs: List<LongRange> = emptyList(),
        chapterBoundariesMs: List<Long> = emptyList(),
        silenceSnapWindowMs: Long = 0L,
        smoothWindowMs: Long? = null,
        shortMinLengthSec: Double? = null,
        shortSpanMinProb: Double = D1080_SHORT_SPAN_MIN_PROB,
        selfPromoProbs: DoubleArray? = null,
    ): List<AdSkipInterval> {
        require(utterances.size == adProbs.size) { "utterances and probs differ in length" }
        require(selfPromoProbs == null || selfPromoProbs.size == adProbs.size) {
            "self-promo and ad probs differ in length"
        }
        val n = adProbs.size
        if (n == 0) return emptyList()

        val smoothed = if (smoothWindowMs != null) {
            smoothByTime(utterances, adProbs, smoothWindowMs)
        } else if (smooth > 0) {
            DoubleArray(n) { i ->
                val lo = maxOf(0, i - smooth)
                val hi = minOf(n, i + smooth + 1)
                var sum = 0.0
                for (j in lo until hi) sum += adProbs[j]
                sum / (hi - lo)
            }
        } else {
            adProbs
        }

        val maxGapMs = Math.round(maxGapSec * 1000.0)
        val minLengthMs = Math.round(minLengthSec * 1000.0)
        val shortMinLengthMs = shortMinLengthSec?.let { Math.round(it * 1000.0) }

        fun isEligible(
            durationMs: Long,
            mean: Double,
        ): Boolean = durationMs >= minLengthMs ||
            (shortMinLengthMs != null && durationMs >= shortMinLengthMs && mean >= shortSpanMinProb)

        val spans = mutableListOf<Span>()
        for (i in 0 until n) {
            val flag = (smoothed[i] >= threshold) || (adProbs[i] >= threshold && smoothed[i] >= threshold * 0.75)
            if (!flag) continue
            val u = utterances[i]
            val previous = spans.lastOrNull()
            if (previous != null && u.startMs - previous.endMs <= maxGapMs) {
                previous.endMs = if (smoothWindowMs != null) maxOf(previous.endMs, u.endMs) else u.endMs
                previous.lastUnit = i
            } else {
                spans += Span(u.startMs, u.endMs, i, i)
            }
        }
        val filtered = spans.filter { span ->
            if (shortMinLengthMs != null) {
                // Count units between positive predictions, including any low-confidence units bridged by maxGapMs.
                var sum = 0.0
                for (i in span.firstUnit..span.lastUnit) sum += adProbs[i]
                span.meanProb = sum / (span.lastUnit - span.firstUnit + 1)
            }
            isEligible(span.endMs - span.startMs, span.meanProb)
        }
        val result = ArrayList<AdSkipInterval>(filtered.size)
        for (index in filtered.indices) {
            val span = filtered[index]
            var startMs = span.startMs
            var endMs = span.endMs
            val prevEnd = result.lastOrNull()?.endMs ?: 0L
            val nextStart = filtered.getOrNull(index + 1)?.startMs ?: Long.MAX_VALUE
            if (selfPromoProbs != null) {
                // Only extend an eligible ad, by at most one short adjacent phrase on each edge.
                val before = utterances.getOrNull(span.firstUnit - 1)
                if (before != null && selfPromoProbs[span.firstUnit - 1] >= SELF_PROMO_MIN_PROB &&
                    before.startMs >= prevEnd && startMs - before.endMs in 0L..PHRASE_PAUSE_MS &&
                    startMs - before.startMs <= MAX_PHRASE_MS
                ) {
                    startMs = before.startMs
                }
                val after = utterances.getOrNull(span.lastUnit + 1)
                if (after != null && selfPromoProbs[span.lastUnit + 1] >= SELF_PROMO_MIN_PROB &&
                    after.endMs <= nextStart && after.startMs - endMs in 0L..PHRASE_PAUSE_MS &&
                    after.endMs - endMs <= MAX_PHRASE_MS
                ) {
                    endMs = after.endMs
                }
            }
            if (silenceSnapWindowMs > 0L && (silenceRangesMs.isNotEmpty() || chapterBoundariesMs.isNotEmpty())) {
                // Ad start snaps to silence end (speech resuming) or a nearby chapter edge.
                val snappedStart = nearestBoundary(
                    targetMs = startMs,
                    minMs = prevEnd,
                    maxMs = endMs - 1L,
                    silences = silenceRangesMs,
                    useSilenceEnd = true,
                    chapterBoundariesMs = chapterBoundariesMs,
                    windowMs = silenceSnapWindowMs,
                )
                // Ad end snaps to silence start (speech ending) or a nearby chapter edge.
                val snappedEnd = nearestBoundary(
                    targetMs = endMs,
                    minMs = snappedStart + 1L,
                    maxMs = nextStart,
                    silences = silenceRangesMs,
                    useSilenceEnd = false,
                    chapterBoundariesMs = chapterBoundariesMs,
                    windowMs = silenceSnapWindowMs,
                )
                if (isEligible(snappedEnd - snappedStart, span.meanProb)) {
                    startMs = snappedStart
                    endMs = snappedEnd
                }
            }
            result += AdSkipInterval(
                startMs = startMs,
                endMs = endMs,
                hasReturnCue = false,
            )
        }
        return result
    }

    private class Span(
        val startMs: Long,
        var endMs: Long,
        val firstUnit: Int,
        var lastUnit: Int,
        var meanProb: Double = 0.0,
    )

    private fun smoothByTime(
        utterances: List<NumberedUtterance>,
        adProbs: DoubleArray,
        windowMs: Long,
    ): DoubleArray {
        if (windowMs <= 0L) return adProbs
        val midpoints = LongArray(utterances.size) { i ->
            val unit = utterances[i]
            unit.startMs + (unit.endMs - unit.startMs) / 2
        }
        val indices = midpoints.indices
        // Overlapping cues can start in order while their midpoints are out of order.
        val order = if ((1 until midpoints.size).any { midpoints[it] < midpoints[it - 1] }) {
            indices.sortedBy { midpoints[it] }.toIntArray()
        } else {
            IntArray(midpoints.size) { it }
        }
        val radius = windowMs / 2
        val smoothed = DoubleArray(adProbs.size)
        var left = 0
        var right = 0
        var sum = 0.0
        for (index in order) {
            val center = midpoints[index]
            while (right < order.size && midpoints[order[right]] - center <= radius) {
                sum += adProbs[order[right++]]
            }
            while (center - midpoints[order[left]] > radius) {
                sum -= adProbs[order[left++]]
            }
            smoothed[index] = sum / (right - left)
        }
        return smoothed
    }

    private fun nearestBoundary(
        targetMs: Long,
        minMs: Long,
        maxMs: Long,
        silences: List<LongRange>,
        useSilenceEnd: Boolean,
        chapterBoundariesMs: List<Long>,
        windowMs: Long,
    ): Long {
        if (minMs > maxMs) return targetMs
        var best = targetMs
        var bestDist = Long.MAX_VALUE
        for (range in silences) {
            val candidate = if (useSilenceEnd) range.last else range.first
            if (candidate in minMs..maxMs) {
                val dist = abs(candidate - targetMs)
                if (dist <= windowMs && dist < bestDist) {
                    bestDist = dist
                    best = candidate
                }
            }
        }
        for (boundary in chapterBoundariesMs) {
            if (boundary in minMs..maxMs) {
                val dist = abs(boundary - targetMs)
                if (dist <= windowMs && dist < bestDist) {
                    bestDist = dist
                    best = boundary
                }
            }
        }
        return best
    }
}
