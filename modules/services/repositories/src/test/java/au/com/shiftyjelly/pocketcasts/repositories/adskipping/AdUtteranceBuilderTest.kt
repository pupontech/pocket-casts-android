package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import org.junit.Assert.assertEquals
import org.junit.Test

class AdUtteranceBuilderTest {
    @Test
    fun `matches grouping used by the LLM classifier`() {
        val segments = (0 until 18).map { index ->
            AdSpeechSegment(index * 600L, index * 600L + 400L, if (index == 8) "word." else "word$index")
        }
        val silences = listOf(5_200L..6_000L)
        val utterances = AdUtteranceBuilder.build(segments, silences)
        assertEquals(groupUtterances(segments, silences), utterances)
        assertEquals(
            listOf(
                NumberedUtterance(0, 0, 5_200, (0..8).joinToString(" ") { if (it == 8) "word." else "word$it" }),
                NumberedUtterance(1, 5_400, 10_600, (9..17).joinToString(" ") { "word$it" }),
            ),
            utterances,
        )
    }
}
