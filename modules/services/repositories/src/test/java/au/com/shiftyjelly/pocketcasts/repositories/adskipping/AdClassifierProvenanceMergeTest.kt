package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test

class AdClassifierProvenanceMergeTest {
    @Test
    fun `local suggestion overlapping auto rules cannot widen or inherit return cue`() {
        val rules = ClassifiedAdInterval(
            10_000,
            20_000,
            true,
            AdDetectionProvenance.RULES,
            AdPlaybackAction.AUTO_ELIGIBLE,
        )
        val local = ClassifiedAdInterval(
            5_000,
            25_000,
            true,
            AdDetectionProvenance.LOCAL_CLASSIFIER,
            AdPlaybackAction.AUTO_ELIGIBLE,
        )
        val merged = mergeClassifiedIntervals(listOf(local, rules))
        assertEquals(3, merged.size)
        assertEquals(
            10_000L..20_000L,
            merged.first { it.provenance == AdDetectionProvenance.RULES }.let { it.startMs..it.endMs },
        )
        val suggestions = merged.filter { it.provenance == AdDetectionProvenance.LOCAL_CLASSIFIER }
        assertEquals(listOf(5_000L..10_000L, 20_000L..25_000L), suggestions.map { it.startMs..it.endMs })
        suggestions.forEach { suggestion ->
            assertEquals(AdPlaybackAction.SUGGEST_ONLY, suggestion.playbackAction)
            assertFalse(suggestion.hasReturnCue)
            assertFalse(suggestion.toAdSkipInterval().hasReturnCue)
        }
    }
}
