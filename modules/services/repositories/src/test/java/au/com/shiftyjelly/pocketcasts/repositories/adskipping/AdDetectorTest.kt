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
            AdSpeechSegment(12_000, 13_000, "Use the code ACME."),
        )

        assertEquals(emptyList<AdSkipInterval>(), AdDetector.detect(segments))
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
}
