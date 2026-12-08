package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import org.junit.Assert.assertEquals
import org.junit.Test

class AdSkipBenchmarkLoggerTest {
    @Test
    fun `formats structured benchmark tag`() {
        assertEquals(
            "AdSkipBench: phase=cold_asr source=dai_window duration_ms=125 audio_duration_ms=30000 " +
                "intervals=2 classifier=llm_v1",
            AdSkipBenchmarkLogger.formatLine(
                phase = "cold_asr",
                source = "dai window",
                durationMs = 125,
                audioDurationMs = 30_000,
                intervals = 2,
                classifier = "llm v1",
            ),
        )
    }
}
