package au.com.shiftyjelly.pocketcasts.transcripts.ui

import au.com.shiftyjelly.pocketcasts.models.to.Transcript
import au.com.shiftyjelly.pocketcasts.models.to.TranscriptEntry
import org.junit.Assert.assertEquals
import org.junit.Test

class MinusPodHighlightTest {
    private val transcript = Transcript.TextPreview.copy(
        usesMinusPodTimeline = true,
        entries = listOf(
            TranscriptEntry.Text("First", 100, 500),
            TranscriptEntry.Speaker("Speaker"),
            TranscriptEntry.Text("Second", 600, 900),
        ),
    )

    @Test
    fun `follows cut audio in both directions and clears gaps`() {
        assertEquals(2, minusPodHighlight(transcript, 700, true, 0).entryIndex)
        assertEquals(0, minusPodHighlight(transcript, 200, true, 2).entryIndex)
        assertEquals(HighlightState(), minusPodHighlight(transcript, 550, true, 2))
        assertEquals(HighlightState(), minusPodHighlight(transcript, 950, true, 2))
    }

    @Test
    fun `requires matching audio and a timed MinusPod transcript`() {
        assertEquals(HighlightState(), minusPodHighlight(transcript, 700, false, 2))
        val original = transcript.copy(usesMinusPodTimeline = false)
        assertEquals(HighlightState(), minusPodHighlight(original, 700, true, 2))
        assertEquals(HighlightState(), minusPodHighlight(transcript, null, true, 2))
    }
}
