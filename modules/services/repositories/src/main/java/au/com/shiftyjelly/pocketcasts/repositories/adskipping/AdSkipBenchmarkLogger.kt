package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import timber.log.Timber

/** Emits benchmark lines consumed by scripts/ad_classifier/benchmarks/benchmark_report.py. */
object AdSkipBenchmarkLogger {
    private val validPhases = setOf("cold_asr", "cached_asr", "transcript", "classify")

    fun formatLine(
        phase: String,
        source: String,
        durationMs: Long,
        audioDurationMs: Long,
        intervals: Int,
        classifier: String,
    ): String {
        require(phase in validPhases) { "Unsupported benchmark phase: $phase" }
        require(durationMs >= 0 && audioDurationMs >= 0 && intervals >= 0) { "Benchmark metrics must be non-negative" }
        return "AdSkipBench: phase=$phase source=${source.sanitize()} duration_ms=$durationMs " +
            "audio_duration_ms=$audioDurationMs intervals=$intervals classifier=${classifier.sanitize()}"
    }

    fun log(
        phase: String,
        source: String,
        durationMs: Long,
        audioDurationMs: Long,
        intervals: Int,
        classifier: String,
    ) {
        Timber.i(formatLine(phase, source, durationMs, audioDurationMs, intervals, classifier))
    }

    private fun String.sanitize(): String = replace(Regex("\\s+"), "_")
}
