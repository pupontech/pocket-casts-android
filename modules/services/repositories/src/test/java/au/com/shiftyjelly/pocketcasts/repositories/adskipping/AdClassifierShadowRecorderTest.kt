package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class AdClassifierShadowRecorderTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun `compares merged unsorted ranges using half-open millisecond lengths`() {
        val recorder = recorder()
        val result = recorder.record(
            episodeFingerprint = "episode",
            primarySource = "rules",
            shadowVersion = "v1",
            primaryIntervals = listOf(interval(20, 40), interval(0, 15), interval(10, 25)),
            shadowIntervals = listOf(interval(30, 50), interval(5, 12)),
            shadowLatencyMs = 17,
        )

        assertEquals(3, result.primaryCount)
        assertEquals(2, result.shadowCount)
        assertEquals(17L, result.overlapMs)
        assertEquals(23L, result.primaryOnlyMs)
        assertEquals(10L, result.shadowOnlyMs)
    }

    @Test
    fun `empty intervals have zero duration`() {
        val result = recorder().record("ep", "rules", "v1", emptyList(), listOf(interval(2, 2)), 0)

        assertEquals(0, result.overlapMs)
        assertEquals(0, result.primaryOnlyMs)
        assertEquals(0, result.shadowOnlyMs)
        assertEquals(1, result.shadowCount)
    }

    @Test
    fun `persists jsonl and reads summaries back`() {
        val recorder = recorder()
        val expected = recorder.record("fingerprint-1", "rules", "linear-2", listOf(interval(1, 8)), listOf(interval(3, 10)), 42)

        assertTrue(File(temporaryFolder.root, "shadow_eval.jsonl").readText().contains("\"episodeFingerprint\":\"fingerprint-1\""))
        assertEquals(listOf(expected), recorder.readRecords())
    }

    @Test
    fun `trims oldest records to configured maximum`() {
        val recorder = recorder(maxEntries = 3)
        repeat(5) { index ->
            recorder.record("ep-$index", "rules", "v1", emptyList(), emptyList(), index.toLong())
        }

        assertEquals(listOf("ep-2", "ep-3", "ep-4"), recorder.readRecords().map { it.episodeFingerprint })
        assertEquals(3, File(temporaryFolder.root, "shadow_eval.jsonl").readLines().size)
    }

    private fun recorder(maxEntries: Int = 200) = AdClassifierShadowRecorder(temporaryFolder.root, maxEntries) { 123L }

    private fun interval(start: Long, end: Long) = AdSkipInterval(start, end, hasReturnCue = false)
}
