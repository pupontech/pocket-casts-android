package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import com.squareup.moshi.JsonClass
import com.squareup.moshi.Moshi
import java.io.File
import timber.log.Timber

/** Summary of an offline shadow comparison. This record never participates in playback decisions. */
@JsonClass(generateAdapter = true)
data class ShadowComparisonSummary(
    val episodeFingerprint: String,
    val primarySource: String,
    val shadowVersion: String,
    val primaryCount: Int,
    val shadowCount: Int,
    val overlapMs: Long,
    val primaryOnlyMs: Long,
    val shadowOnlyMs: Long,
    val shadowLatencyMs: Long,
    val recordedAtMs: Long,
)

/** Compares and stores classifier results for evaluation without changing playback behavior. */
class AdClassifierShadowRecorder(
    private val directory: File,
    private val maxEntries: Int = DEFAULT_MAX_ENTRIES,
    private val clock: () -> Long = System::currentTimeMillis,
) {
    private val jsonAdapter = Moshi.Builder().build().adapter(ShadowComparisonSummary::class.java)

    init {
        require(maxEntries > 0) { "maxEntries must be positive" }
    }

    val recordsFile: File get() = File(directory, FILE_NAME)

    fun record(
        episodeFingerprint: String,
        primarySource: String,
        shadowVersion: String,
        primaryIntervals: List<AdSkipInterval>,
        shadowIntervals: List<AdSkipInterval>,
        shadowLatencyMs: Long,
    ): ShadowComparisonSummary {
        val primary = normalizedRanges(primaryIntervals)
        val shadow = normalizedRanges(shadowIntervals)
        val overlapMs = intersectionLength(primary, shadow)
        val primaryLength = totalLength(primary)
        val shadowLength = totalLength(shadow)
        val summary = ShadowComparisonSummary(
            episodeFingerprint = episodeFingerprint,
            primarySource = primarySource,
            shadowVersion = shadowVersion,
            primaryCount = primaryIntervals.size,
            shadowCount = shadowIntervals.size,
            overlapMs = overlapMs,
            primaryOnlyMs = primaryLength - overlapMs,
            shadowOnlyMs = shadowLength - overlapMs,
            shadowLatencyMs = shadowLatencyMs,
            recordedAtMs = clock(),
        )
        append(summary)
        Timber.i(
            "Ad classifier shadow: source=%s version=%s overlap=%dms primaryOnly=%dms shadowOnly=%dms latency=%dms",
            primarySource,
            shadowVersion,
            summary.overlapMs,
            summary.primaryOnlyMs,
            summary.shadowOnlyMs,
            shadowLatencyMs,
        )
        return summary
    }

    /** Returns the currently retained JSONL records in chronological append order. */
    fun readRecords(): List<ShadowComparisonSummary> {
        if (!recordsFile.isFile) return emptyList()
        return recordsFile.readLines().mapNotNull { line ->
            runCatching { jsonAdapter.fromJson(line) }.getOrNull()
        }
    }

    private fun append(summary: ShadowComparisonSummary) {
        check(directory.exists() || directory.mkdirs()) { "Could not create shadow recorder directory" }
        val retained = readRecords().takeLast(maxEntries - 1)
        val lines = retained.map(::toJsonLine) + toJsonLine(summary)
        val temporary = File(directory, "$FILE_NAME.tmp")
        temporary.writeText(lines.joinToString(separator = "\n", postfix = "\n"))
        if (!temporary.renameTo(recordsFile)) {
            recordsFile.writeText(temporary.readText())
            check(temporary.delete()) { "Could not remove temporary shadow recorder file" }
        }
    }

    private fun toJsonLine(summary: ShadowComparisonSummary): String = jsonAdapter.toJson(summary)

    private data class Range(val start: Long, val end: Long)

    private fun normalizedRanges(intervals: List<AdSkipInterval>): List<Range> {
        val sorted = intervals.asSequence()
            .filter { it.endMs > it.startMs }
            .map { Range(it.startMs, it.endMs) }
            .sortedBy { it.start }
            .toList()
        val merged = mutableListOf<Range>()
        for (range in sorted) {
            val previous = merged.lastOrNull()
            if (previous != null && range.start <= previous.end) {
                merged[merged.lastIndex] = Range(previous.start, maxOf(previous.end, range.end))
            } else {
                merged += range
            }
        }
        return merged
    }

    private fun intersectionLength(first: List<Range>, second: List<Range>): Long {
        var firstIndex = 0
        var secondIndex = 0
        var overlap = 0L
        while (firstIndex < first.size && secondIndex < second.size) {
            val left = first[firstIndex]
            val right = second[secondIndex]
            overlap += (minOf(left.end, right.end) - maxOf(left.start, right.start)).coerceAtLeast(0)
            if (left.end <= right.end) firstIndex++ else secondIndex++
        }
        return overlap
    }

    private fun totalLength(ranges: List<Range>): Long = ranges.sumOf { it.end - it.start }

    companion object {
        const val DEFAULT_MAX_ENTRIES = 200
        private const val FILE_NAME = "shadow_eval.jsonl"
    }
}
