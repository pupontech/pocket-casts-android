package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import kotlin.math.abs

/** Sponsor-only port of SponsorSkipperNet's MIT-licensed asymmetric boundary/offset decoder. */
internal object SponsorSegmentDecoder {
    fun decode(
        frames: FloatArray,
        boundaries: FloatArray,
        offsets: FloatArray,
        video: FloatArray,
        durationSec: Double,
        threshold: Double = 0.85,
    ): List<AdSkipInterval> {
        val count = frames.size / 5
        require(boundaries.size == count * 10 && offsets.size == count * 10 && video.size == 5)
        require(frames.all { it.isFinite() } && boundaries.all { it.isFinite() } && offsets.all { it.isFinite() })
        if (count == 0 || video[0] < minOf(0.25, threshold * 0.5)) return emptyList()
        val probs = DoubleArray(count) { frames[it * 5].toDouble() }
        val smooth = DoubleArray(count) { i ->
            if (count < 3) {
                probs[i]
            } else {
                (if (i > 0) probs[i - 1] * 0.2 else 0.0) + probs[i] * 0.6 +
                    (if (i + 1 < count) probs[i + 1] * 0.2 else 0.0)
            }
        }
        val startBoundary = DoubleArray(count) { boundaries[it * 10].toDouble() }
        val endBoundary = DoubleArray(count) { boundaries[it * 10 + 1].toDouble() }
        val raw = mutableListOf<IntRange>()
        var lastEnd = -1
        for (i in 0 until count) {
            if (i <= lastEnd || smooth[i] < threshold) continue
            var start = i
            var end = i
            while (start > 0 && smooth[start - 1] >= threshold * 0.80) start--
            while (end + 1 < count && smooth[end + 1] >= threshold * 0.68) end++
            if (raw.isNotEmpty() && start <= raw.last().last + 1) {
                raw[raw.lastIndex] = raw.last().first..maxOf(raw.last().last, end)
            } else {
                raw += start..end
            }
            lastEnd = end
        }
        val split = mutableListOf<IntRange>()
        for (span in raw) {
            val end = span.last
            var start = span.first
            if (end - start + 1 >= 50) {
                var scan = start + 24
                while (scan <= end - 24) {
                    if (endBoundary[scan] >= 0.45 &&
                        endBoundary[scan] >= maximum(endBoundary, maxOf(start + 1, scan - 2), minOf(end, scan + 3)) - 1e-6
                    ) {
                        val ks0 = scan + 1
                        val ks1 = minOf(end - 24 + 1, scan + 12 + 1)
                        if (ks1 > ks0) {
                            val next = peak(startBoundary, ks0, ks1)
                            if (startBoundary[next] >= 0.45) {
                                val valley = (scan..next).minOf { smooth[it] }
                                val strong = endBoundary[scan] >= 0.65 && startBoundary[next] >= 0.65
                                if (valley < threshold * 0.95 || strong) {
                                    split += start..scan
                                    start = next
                                    scan = start + 24
                                    continue
                                }
                            }
                        }
                    }
                    scan++
                }
            }
            split += start..end
        }
        val merged = mutableListOf<IntRange>()
        for (span in split) {
            val previous = merged.lastOrNull()
            if (previous != null && span.first - previous.last - 1 <= 10) {
                val hasEnd = maximum(endBoundary, maxOf(0, previous.last - 1), minOf(count, span.first + 1)) >= 0.5
                val hasStart = maximum(startBoundary, maxOf(0, previous.last), minOf(count, span.first + 2)) >= 0.5
                if (!(hasEnd && hasStart)) {
                    merged[merged.lastIndex] = previous.first..span.last
                    continue
                }
            }
            merged += span
        }
        return merged.mapNotNull { span ->
            val s = span.first
            val e = span.last
            val rawStart = s * 0.25
            val rawEnd = (e + 1) * 0.25
            val startLo = maxOf(0, s - 16)
            val startHi = minOf(count, minOf(e - 8 + 1, s + 40 + 1))
            val endLo = maxOf(0, maxOf(s + 8, e - 32))
            val endHi = minOf(count, e + 20 + 1)
            val startPeak = if (startHi > startLo) peak(startBoundary, startLo, startHi) else -1
            val endPeak = if (endHi > endLo) peak(endBoundary, endLo, endHi) else -1
            var voters = span.filter { probs[it] >= maxOf(threshold * 0.68, threshold * 0.85) }
            if (voters.isEmpty()) voters = span.toList()
            val voteStart = median(voters.map { (it + 0.5) * 0.25 - offsets[it * 10] }, voters.map { probs[it] })
            val voteEnd = median(voters.map { (it + 0.5) * 0.25 + offsets[it * 10 + 1] }, voters.map { probs[it] })
            val start = boundaryTime(startBoundary, startPeak, voteStart)
                ?: (0.65 * minOf(maxOf(voteStart, rawStart - 5.0), rawEnd - 6.0) + 0.35 * rawStart)
            val clippedStart = start.coerceIn(0.0, durationSec)
            val end = boundaryTime(endBoundary, endPeak, voteEnd)
                ?: (0.65 * voteEnd.coerceIn(clippedStart + 6.0, maxOf(clippedStart + 6.0, rawEnd + 5.0)) + 0.35 * rawEnd)
            val clippedEnd = end.coerceIn(clippedStart, durationSec)
            if (clippedEnd - clippedStart < 6.0) {
                null
            } else {
                AdSkipInterval(
                    startMs = (Math.rint(clippedStart * 100) * 10).toLong(),
                    endMs = (Math.rint(clippedEnd * 100) * 10).toLong(),
                    hasReturnCue = false,
                )
            }
        }
    }

    private fun boundaryTime(probs: DoubleArray, index: Int, vote: Double): Double? {
        if (index < 0 || probs[index] < 0.25) return null
        var sum = 0.0
        var weighted = 0.0
        for (i in maxOf(0, index - 2)..minOf(probs.lastIndex, index + 2)) {
            val weight = (probs[i] - 0.12).coerceAtLeast(0.0)
            sum += weight
            weighted += i * weight
        }
        val time = ((if (sum <= 1e-6) index.toDouble() else weighted / sum) + 0.5) * 0.25
        val strong = probs[index] >= 0.45
        val ratio = if (strong) 0.70 else 0.55
        return if (abs(time - vote) <= if (strong) 6.0 else 10.0) ratio * time + (1 - ratio) * vote else time
    }

    private fun median(values: List<Double>, weights: List<Double>): Double {
        val order = values.indices.sortedBy { values[it] }
        val half = weights.sumOf { it.coerceAtLeast(1e-6) } * 0.5
        var total = 0.0
        for (i in order) {
            total += weights[i].coerceAtLeast(1e-6)
            if (total >= half) return values[i]
        }
        return values[order.last()]
    }

    private fun maximum(values: DoubleArray, start: Int, end: Int): Double = if (end > start) (start until end).maxOf { values[it] } else 0.0

    private fun peak(values: DoubleArray, start: Int, end: Int): Int {
        var best = start
        for (i in start + 1 until end) if (values[i] > values[best]) best = i
        return best
    }
}
