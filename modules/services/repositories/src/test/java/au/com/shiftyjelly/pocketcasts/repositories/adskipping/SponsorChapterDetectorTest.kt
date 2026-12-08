package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import au.com.shiftyjelly.pocketcasts.models.to.Chapter
import au.com.shiftyjelly.pocketcasts.models.to.Chapters
import kotlin.time.Duration.Companion.minutes
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SponsorChapterDetectorTest {
    @Test
    fun `matches common sponsor and ad chapter titles`() {
        val sponsorTitles = listOf(
            "Sponsor",
            "Sponsors",
            "Sponsor: BetterHelp",
            "Sponsor - Squarespace",
            "[Sponsor] AG1",
            "(Ad) ExpressVPN",
            "Ad Break",
            "Sponsored Segment",
            "Sponsored by Acme",
            "Our Sponsors",
            "Today's Sponsor: Linear",
            "Mid-roll Ad",
            "Commercial Break",
            "Brought to you by Shopify",
            "Paid Promotion",
            "Advertisement",
            "Sponsor thanks",
            "Sponsors thank you",
            "Sponsor shoutout",
            "Sponsor time",
            "Word from our sponsor",
            "Ad time",
        )
        sponsorTitles.forEach { title ->
            assertTrue("Expected sponsor chapter: $title", SponsorChapterDetector.isSponsorChapter(title))
        }
    }

    @Test
    fun `does not match ordinary editorial chapter titles`() {
        val editorialTitles = listOf(
            "Intro",
            "How Sponsorships Work",
            "The Economics of Advertising",
            "Adobe Photoshop Updates",
            "Bad Advice",
            "Adventure Time",
            "Admin Panel Redesign",
            "Outro",
        )
        editorialTitles.forEach { title ->
            assertFalse("Unexpected sponsor match: $title", SponsorChapterDetector.isSponsorChapter(title))
        }
    }

    @Test
    fun `deselects only sponsor chapters and preserves regular chapters`() {
        val chapters = Chapters(
            items = listOf(
                Chapter(title = "Intro", startTime = 0.minutes, endTime = 5.minutes, index = 0, uiIndex = 1),
                Chapter(title = "Sponsor: Acme", startTime = 5.minutes, endTime = 7.minutes, index = 1, uiIndex = 2),
                Chapter(title = "Main Topic", startTime = 7.minutes, endTime = 20.minutes, index = 2, uiIndex = 3),
                Chapter(title = "Ad Break", startTime = 20.minutes, endTime = 22.minutes, index = 3, uiIndex = 4),
                Chapter(title = "Outro", startTime = 22.minutes, endTime = 25.minutes, index = 4, uiIndex = 5),
            ),
        )

        val (updated, count) = SponsorChapterDetector.deselectSponsorChapters(chapters)

        assertEquals(2, count)
        assertEquals(listOf(true, false, true, false, true), updated.map { it.selected })
    }

    @Test
    fun `does not deselect all chapters when every chapter matches`() {
        val chapters = Chapters(
            items = listOf(
                Chapter(title = "Sponsor: One", startTime = 0.minutes, endTime = 2.minutes, index = 0, uiIndex = 1),
                Chapter(title = "Sponsor: Two", startTime = 2.minutes, endTime = 4.minutes, index = 1, uiIndex = 2),
            ),
        )

        val (updated, count) = SponsorChapterDetector.deselectSponsorChapters(chapters)

        assertEquals(0, count)
        assertEquals(listOf(true, true), updated.map { it.selected })
    }

    @Test
    fun `extracts sponsor intervals from show notes timestamps`() {
        val html = """
            <p>00:00 Intro</p>
            <p>05:30 Sponsor: BetterHelp</p>
            <p>07:00 Deep Dive</p>
            <p>[22:15] Ad Break</p>
            <p>[23:45] Wrap Up</p>
        """.trimIndent()

        val intervals = SponsorChapterDetector.extractSponsorIntervalsFromShowNotes(
            showNotesHtml = html,
            episodeDurationMs = 30 * 60 * 1000L,
        )

        assertEquals(
            listOf(
                AdSkipInterval(330_000L, 420_000L, hasReturnCue = true),
                AdSkipInterval(1_335_000L, 1_425_000L, hasReturnCue = true),
            ),
            intervals,
        )
    }

    @Test
    fun `drops short digit only trailing markers so sponsor boundary reaches next real chapter`() {
        val html = """
            <p>00:00 Intro</p>
            <p>Sponsor: Acme 05:00</p>
            <p>123 09:00</p>
            <p>Deep Dive 11:00</p>
        """.trimIndent()

        val intervals = SponsorChapterDetector.extractSponsorIntervalsFromShowNotes(
            showNotesHtml = html,
            episodeDurationMs = 20 * 60 * 1000L,
        )

        assertEquals(
            listOf(AdSkipInterval(300_000L, 660_000L, hasReturnCue = true)),
            intervals,
        )
    }

    @Test
    fun `keeps short non digit markers like dai without treating them as sponsors`() {
        val html = """
            <p>00:00 Intro</p>
            <p>Sponsor: Acme 05:00</p>
            <p>DAI 07:00</p>
            <p>Deep Dive 11:00</p>
        """.trimIndent()

        val intervals = SponsorChapterDetector.extractSponsorIntervalsFromShowNotes(
            showNotesHtml = html,
            episodeDurationMs = 20 * 60 * 1000L,
        )

        assertEquals(
            listOf(AdSkipInterval(300_000L, 420_000L, hasReturnCue = true)),
            intervals,
        )
    }

    @Test
    fun `decodes curly apostrophe html entities and caps open ended trailing sponsor`() {
        val html = """
            <p>00:00 Intro</p>
            <p>05:00 Today&#8217;s Sponsor &mdash; Acme</p>
            <p>06:30 Main Show</p>
            <p>15:00 Sponsor: Trailing Unbounded</p>
        """.trimIndent()

        // Trailing sponsor runs 15:00..25:00 (10 min unbounded) and must NOT be auto-skipped;
        // bounded 05:00..06:30 with HTML entities MUST be detected.
        val intervals = SponsorChapterDetector.extractSponsorIntervalsFromShowNotes(
            showNotesHtml = html,
            episodeDurationMs = 25 * 60 * 1000L,
        )

        assertEquals(
            listOf(AdSkipInterval(300_000L, 390_000L, hasReturnCue = true)),
            intervals,
        )
    }
}
