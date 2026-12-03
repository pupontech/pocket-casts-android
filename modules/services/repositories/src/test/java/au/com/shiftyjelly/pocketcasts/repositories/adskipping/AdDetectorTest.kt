package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import org.junit.Assert.assertEquals
import org.junit.Test

class AdDetectorTest {
    @Test
    fun `requires both sponsor and call to action and ends at return anchor`() {
        val segments = listOf(
            AdSpeechSegment(10_000, 12_000, "This episode is sponsored by Acme."),
            AdSpeechSegment(12_000, 15_000, "Use the code PODCAST for 20% off."),
            AdSpeechSegment(15_000, 17_000, "And now, back to the show."),
        )

        assertEquals(listOf(AdSkipInterval(10_000, 15_000, hasReturnCue = true)), AdDetector.detect(segments))
    }

    @Test
    fun `reports sponsor and call to action without return anchor as uncertain`() {
        val segments = listOf(
            AdSpeechSegment(1_000, 2_000, "A word from our sponsor Acme."),
            AdSpeechSegment(2_000, 4_000, "Visit acme dot com and sign up at checkout."),
        )

        assertEquals(listOf(AdSkipInterval(1_000, 4_000, hasReturnCue = false)), AdDetector.detect(segments))
    }

    @Test
    fun `does not classify sponsor mention alone or cta alone`() {
        val sponsorOnly = listOf(AdSpeechSegment(0, 1_000, "Our sponsor is Acme."))
        val offerOnly = listOf(AdSpeechSegment(1_000, 2_000, "Use the code FRIENDS."))

        assertEquals(emptyList<AdSkipInterval>(), AdDetector.detect(sponsorOnly))
        assertEquals(emptyList<AdSkipInterval>(), AdDetector.detect(offerOnly))
    }

    @Test
    fun `ignores invalid timestamps and sorts unordered input`() {
        val segments = listOf(
            AdSpeechSegment(7_000, 8_000, "Back to the conversation."),
            AdSpeechSegment(3_000, 3_000, "This episode is sponsored by Acme."),
            AdSpeechSegment(1_000, 2_000, "This episode is sponsored by Acme."),
            AdSpeechSegment(2_000, 4_000, "Use the code ACME."),
        )

        assertEquals(listOf(AdSkipInterval(1_000, 7_000, hasReturnCue = true)), AdDetector.detect(segments))
    }

    @Test
    fun `does not bridge a call to action beyond three minute candidate window`() {
        val segments = listOf(
            AdSpeechSegment(1_000, 2_000, "Sponsored by Acme."),
            AdSpeechSegment(182_000, 183_000, "Use the code ACME."),
        )

        assertEquals(emptyList<AdSkipInterval>(), AdDetector.detect(segments))
    }

    @Test
    fun `matches transcript delivered as one timestamped word per segment`() {
        val words = listOf(
            "This" to 10_000L,
            "episode" to 10_200L,
            "is" to 10_450L,
            "sponsored" to 10_600L,
            "by" to 10_950L,
            "Acme." to 11_100L,
            "Use" to 12_000L,
            "the" to 12_200L,
            "code" to 12_350L,
            "PODCAST" to 12_600L,
            "for" to 13_000L,
            "20%" to 13_200L,
            "off." to 13_500L,
            "Now," to 14_000L,
            "back" to 14_250L,
            "to" to 14_500L,
            "the" to 14_650L,
            "show." to 14_850L,
        ).map { (word, start) -> AdSpeechSegment(start, start + 120, word) }

        assertEquals(listOf(AdSkipInterval(10_000, 14_000, hasReturnCue = true)), AdDetector.detect(words))
    }

    @Test
    fun `does not treat a cta after return to show as part of the ad`() {
        val segments = listOf(
            AdSpeechSegment(1_000, 2_000, "Sponsored by Acme."),
            AdSpeechSegment(2_000, 3_000, "Back to the show."),
            AdSpeechSegment(3_000, 4_000, "Use the code ACME."),
        )

        assertEquals(emptyList<AdSkipInterval>(), AdDetector.detect(segments))
    }

    @Test
    fun `does not join transcript fragments across a long discontinuity`() {
        val segments = listOf(
            AdSpeechSegment(1_000, 2_000, "Sponsored by Acme."),
            AdSpeechSegment(30_000, 31_000, "Use the code ACME."),
        )

        assertEquals(emptyList<AdSkipInterval>(), AdDetector.detect(segments))
    }

    @Test
    fun `bridges sponsor intro and cta across a ten second ad music jingle`() {
        val segments = listOf(
            AdSpeechSegment(10_000, 13_000, "We'll be right back after a quick word from our sponsors."),
            AdSpeechSegment(23_500, 27_000, "Visit acme dot com slash podcast and use promo code save."),
        )

        assertEquals(
            listOf(AdSkipInterval(10_000, 27_000, hasReturnCue = false)),
            AdDetector.detect(segments),
        )
    }

    @Test
    fun `does not drop valid ad when a return cue appears minutes later in the episode`() {
        val segments = listOf(
            AdSpeechSegment(10_000, 12_000, "This episode is sponsored by Acme."),
            AdSpeechSegment(12_500, 16_000, "Use promo code SAVE for twenty percent off."),
            AdSpeechSegment(30_000, 32_000, "Main interview continues here."),
            AdSpeechSegment(260_000, 262_000, "Welcome back everyone."),
        )

        assertEquals(
            listOf(AdSkipInterval(10_000, 16_000, hasReturnCue = false)),
            AdDetector.detect(segments),
        )
    }

    @Test
    fun `does not snap silence past a word-level return cue`() {
        val words = listOf(
            "sponsored" to 1_000L,
            "by" to 1_300L,
            "acme" to 1_600L,
            "use" to 2_000L,
            "promo" to 2_300L,
            "code" to 2_600L,
            "save" to 2_900L,
            "welcome" to 4_000L,
            "back" to 4_300L,
            "everyone" to 4_600L,
        ).map { (word, start) -> AdSpeechSegment(start, start + 250L, word) }
        val silenceAfterReturn = listOf(5_500L..6_500L)

        // End must stop at "welcome back" (4_000ms), never snapping past it to 5_500ms.
        assertEquals(
            listOf(AdSkipInterval(1_000, 4_000, hasReturnCue = true)),
            AdDetector.detect(words, silenceAfterReturn),
        )
    }

    @Test
    fun `snaps coarse llm intervals to nearby silence boundaries without overlapping`() {
        val intervals = listOf(
            AdSkipInterval(10_000, 40_000, hasReturnCue = true),
            AdSkipInterval(42_000, 70_000, hasReturnCue = true),
        )
        val silences = listOf(8_500L..9_400L, 40_800L..41_600L, 68_500L..69_400L)

        val snapped = AdDetector.snapIntervalsToSilence(intervals, silences)

        assertEquals(
            listOf(
                AdSkipInterval(9_400, 40_800, hasReturnCue = true),
                AdSkipInterval(41_600, 68_500, hasReturnCue = true),
            ),
            snapped,
        )
    }

    @Test
    fun `matches spoken vosk wording without punctuation or digits`() {
        val segments = listOf(
            AdSpeechSegment(10_000, 12_000, "this episode is brought to you by better help"),
            AdSpeechSegment(12_100, 14_500, "head to better help dot com slash podcast"),
            AdSpeechSegment(14_600, 16_000, "and get twenty percent off your first month"),
        )

        assertEquals(listOf(AdSkipInterval(10_000, 16_000, hasReturnCue = false)), AdDetector.detect(segments))
    }

    @Test
    fun `matches npr style sponsor message with learn more cta`() {
        val segments = listOf(
            AdSpeechSegment(5_000, 7_500, "support for npr and the following message come from capital one"),
            AdSpeechSegment(7_600, 11_000, "learn more at capital one dot com"),
            AdSpeechSegment(11_100, 12_000, "terms apply"),
        )

        assertEquals(listOf(AdSkipInterval(5_000, 12_000, hasReturnCue = false)), AdDetector.detect(segments))
    }

    @Test
    fun `matches midroll break promos ending with wherever you get your podcasts`() {
        val segments = listOf(
            AdSpeechSegment(71_000, 74_000, "there is more coming after the break"),
            AdSpeechSegment(78_000, 95_000, "listen now to the sunday story on the npr app"),
            AdSpeechSegment(98_000, 118_000, "listen to pop culture happy hour wherever you get your podcasts"),
        )

        assertEquals(listOf(AdSkipInterval(71_000, 118_000, hasReturnCue = false)), AdDetector.detect(segments))
    }

    @Test
    fun `matches dynamically inserted commercial with multiple ctas and no sponsor intro`() {
        val segments = listOf(
            AdSpeechSegment(1_000, 4_000, "feeling stressed lately try therapy online"),
            AdSpeechSegment(4_100, 7_000, "visit better help dot com slash show"),
            AdSpeechSegment(7_100, 10_000, "and use promo code save for twenty percent off"),
        )

        assertEquals(listOf(AdSkipInterval(1_000, 10_000, hasReturnCue = false)), AdDetector.detect(segments))
    }

    @Test
    fun `matches weighted multi-signal host read without formal sponsored by phrase`() {
        val segments = listOf(
            AdSpeechSegment(20_000, 23_000, "our friends at linear make issue tracking effortless"),
            AdSpeechSegment(23_100, 26_000, "check out linear dot app for a free trial"),
        )

        assertEquals(listOf(AdSkipInterval(20_000, 26_000, hasReturnCue = false)), AdDetector.detect(segments))
    }

    @Test
    fun `tolerates small vosk mishearings for calm and cold`() {
        val segments = listOf(
            AdSpeechSegment(1_000, 3_000, "this episode is sponsored by acme"),
            AdSpeechSegment(3_100, 6_000, "visit acme dot calm slash offer and use promo cold save"),
        )

        assertEquals(listOf(AdSkipInterval(1_000, 6_000, hasReturnCue = false)), AdDetector.detect(segments))
    }

    @Test
    fun `locates segments with binary search across a long transcript`() {
        val filler = (0 until 200).map { index ->
            AdSpeechSegment((index * 1000).toLong(), (index * 1000 + 900).toLong(), "filler word number $index")
        }
        val segments = filler + listOf(
            AdSpeechSegment(200_000, 202_000, "this episode is sponsored by acme"),
            AdSpeechSegment(202_100, 204_000, "use promo code save for twenty percent off"),
            AdSpeechSegment(204_100, 206_000, "back to the show"),
        )

        assertEquals(
            listOf(AdSkipInterval(200_000, 204_100, hasReturnCue = true)),
            AdDetector.detect(segments),
        )
    }

    @Test
    fun `snaps start boundary to a silence range when provided`() {
        val segments = listOf(
            AdSpeechSegment(20_000, 21_000, "visit betterhelp dot com slash show"),
            AdSpeechSegment(21_100, 24_000, "and use promo code save for twenty percent off"),
        )
        val silence = listOf(15_000L..16_500L, 19_000L..19_800L)

        assertEquals(
            listOf(AdSkipInterval(19_800, 24_000, hasReturnCue = false)),
            AdDetector.detect(segments, silence),
        )
    }

    @Test
    fun `tightens lookback to twelve seconds when no silence range is present`() {
        val show = (0 until 30).map { second ->
            AdSpeechSegment((second * 1000).toLong(), ((second + 1) * 1000).toLong(), "show word number $second")
        }
        val segments = show + listOf(
            AdSpeechSegment(30_000, 32_000, "visit betterhelp dot com slash show"),
            AdSpeechSegment(32_100, 34_000, "use promo code save for twenty percent off"),
        )
        val silence = listOf(50_000L..51_000L)

        assertEquals(
            listOf(AdSkipInterval(18_000, 34_000, hasReturnCue = false)),
            AdDetector.detect(segments, silence),
        )
    }

    @Test
    fun `snaps end boundary forward to a real silence when no return cue`() {
        val segments = listOf(
            AdSpeechSegment(1_000, 3_000, "this episode is sponsored by acme"),
            AdSpeechSegment(3_100, 6_000, "visit acme dot com and use promo code save"),
            AdSpeechSegment(10_000, 11_000, "some trailing speech after the ad"),
        )
        val silence = listOf(7_000L..8_000L)

        assertEquals(
            listOf(AdSkipInterval(1_000, 7_000, hasReturnCue = false)),
            AdDetector.detect(segments, silence),
        )
    }

    @Test
    fun `auto skipped status keeps backwards compatible constructor and chapter variant`() {
        val interval = AdSkipInterval(1_000, 2_000, hasReturnCue = false)
        val legacy = AdSkipUiStatus.AutoSkipped(skippedFromMs = 500, interval = interval)
        assertEquals(500L, legacy.skippedFromMs)
        assertEquals(null, legacy.label)

        val chapter = AdSkipUiStatus.AutoSkippedChapter(
            skippedFromMs = 500,
            chapterTitle = "Sponsor: Acme",
            chapterIndex = 2,
        )
        assertEquals("Sponsor: Acme", chapter.chapterTitle)
        assertEquals(2, chapter.chapterIndex)
    }
}
