package au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve

import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSpeechSegment
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdUtteranceBuilder
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.NumberedUtterance
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SponsorSieveSpanDecoderTest {
    @Test
    fun `phrase units split on word count sentence endings and pauses`() {
        val words = List(8) { i -> AdSpeechSegment(i * 100L, (i + 1) * 100L, "word") }
        val segments = words + listOf(
            AdSpeechSegment(800L, 950L, "Next."),
            AdSpeechSegment(950L, 1_400L, "Sentence"),
            AdSpeechSegment(1_900L, 2_000L, "after"),
            AdSpeechSegment(2_100L, 2_250L, "pause"),
            AdSpeechSegment(2_700L, 2_900L, "then"),
            AdSpeechSegment(2_900L, 4_750L, "a longer cue"),
        )
        val units = SponsorSieveSpanDecoder.buildPhraseUnits(segments.reversed(), listOf(2_200L..2_700L))

        assertEquals(
            listOf(
                NumberedUtterance(0, 0L, 800L, List(8) { "word" }.joinToString(" ")),
                NumberedUtterance(1, 800L, 950L, "Next."),
                NumberedUtterance(2, 950L, 1_400L, "Sentence"),
                NumberedUtterance(3, 1_900L, 2_250L, "after pause"),
                NumberedUtterance(4, 2_700L, 2_900L, "then"),
                NumberedUtterance(5, 2_900L, 4_750L, "a longer cue"),
            ),
            units,
        )
    }

    @Test
    fun `coarse cues retain their timing and text`() {
        val segments = listOf(
            AdSpeechSegment(2_500L, 5_500L, "second cue"),
            AdSpeechSegment(0L, 2_500L, " first cue "),
            AdSpeechSegment(1L, 2L, " "),
            AdSpeechSegment(6_000L, 5_500L, "invalid"),
        )
        assertEquals(
            listOf(
                NumberedUtterance(0, 0L, 2_500L, "first cue"),
                NumberedUtterance(1, 2_500L, 5_500L, "second cue"),
            ),
            SponsorSieveSpanDecoder.buildPhraseUnits(segments),
        )
    }

    @Test
    fun `phrase boundaries stay within one and a half seconds of word-aligned ad edges`() {
        val segments = List(224) { i -> AdSpeechSegment(i * 250L, (i + 1) * 250L, "word") }
        val adStart = 12_250L
        val adEnd = 44_250L

        fun probabilities(units: List<NumberedUtterance>) = DoubleArray(units.size) { i ->
            val unit = units[i]
            val overlap = (minOf(unit.endMs, adEnd) - maxOf(unit.startMs, adStart)).coerceAtLeast(0L)
            0.05 + 0.90 * overlap / (unit.endMs - unit.startMs)
        }

        val phrases = SponsorSieveSpanDecoder.buildPhraseUnits(segments)
        val fine = decodeTuned(phrases, probabilities(phrases)).single()
        assertTrue(abs(fine.startMs - adStart) < 1_500L)
        assertTrue(abs(fine.endMs - adEnd) < 1_500L)

        val blocks = AdUtteranceBuilder.build(segments)
        val legacy = SponsorSieveSpanDecoder
            .decodeSpans(
                blocks,
                probabilities(blocks),
                threshold = SponsorSieveSpanDecoder.D1080_THRESHOLD,
            ).single()
        assertTrue(abs(legacy.startMs - adStart) > 3_000L)
        assertTrue(abs(legacy.endMs - adEnd) > 3_000L)
    }

    @Test
    fun `short ads require high confidence across the full span`() {
        val units = timedUnits(16)
        for (length in 6..8) {
            val first = 2
            val end = first + length

            fun probabilities(ad: Double) = DoubleArray(units.size) { if (it in first until end) ad else 0.01 }
            val short = decodeTuned(units, probabilities(0.75)).single()
            assertEquals(units[first].startMs, short.startMs)
            assertEquals(units[end - 1].endMs, short.endMs)
            assertTrue(decodeTuned(units, probabilities(0.74)).isEmpty())
        }
        val bridged = DoubleArray(units.size) { if (it in 2..8 && it != 4) 0.82 else 0.01 }
        assertTrue(decodeTuned(units, bridged).isEmpty())
        val longAd = DoubleArray(units.size) { if (it in 2..11) 0.65 else 0.01 }
        assertEquals(20_000L, decodeTuned(units, longAd).single().let { it.endMs - it.startMs })
    }

    @Test
    fun `time smoothing preserves isolated coarse cues and supports overlapping timestamps`() {
        val units = listOf(
            NumberedUtterance(0, 0L, 16_000L, "editorial"),
            NumberedUtterance(1, 1_000L, 3_000L, "ad"),
            NumberedUtterance(2, 16_000L, 20_000L, "editorial"),
        )
        val probs = doubleArrayOf(0.0, 0.95, 0.0)
        assertTrue(SponsorSieveSpanDecoder.decodeSpans(units, probs, minLengthSec = 0.0).isEmpty())
        val span = SponsorSieveSpanDecoder
            .decodeSpans(
                units,
                probs,
                minLengthSec = 0.0,
                smoothWindowMs = SponsorSieveSpanDecoder.D1080_SMOOTH_WINDOW_MS,
            ).single()
        assertEquals(1_000L, span.startMs)
        assertEquals(3_000L, span.endMs)
    }

    @Test
    fun `short ads can snap to nearby boundaries without dropping below ten seconds`() {
        val units = timedUnits(12)
        val ad = DoubleArray(units.size) { if (it in 2..8) 0.90 else 0.01 }
        val snapped = decodeTuned(units, ad, silences = listOf(4_200L..5_100L, 16_700L..17_900L)).single()
        assertEquals(5_100L, snapped.startMs)
        assertEquals(16_700L, snapped.endMs)

        val tooShort = decodeTuned(units, ad, silences = listOf(4_200L..6_800L, 15_200L..16_500L)).single()
        assertEquals(4_000L, tooShort.startMs)
        assertEquals(18_000L, tooShort.endMs)
    }

    @Test
    fun `self-promo can extend an eligible ad by one phrase on each side`() {
        val units = timedUnits(13)
        val ad = DoubleArray(units.size) { if (it in 3..9) 0.90 else 0.01 }
        val promo = DoubleArray(units.size) { if (it in 3..9) 0.01 else 0.95 }
        val span = decodeTuned(units, ad, selfPromo = promo).single()
        assertEquals(4_000L, span.startMs)
        assertEquals(22_000L, span.endMs)
        assertTrue(decodeTuned(units, DoubleArray(units.size), selfPromo = promo).isEmpty())
    }

    private fun timedUnits(count: Int) = List(count) { i ->
        NumberedUtterance(i, i * 2_000L, (i + 1) * 2_000L, "phrase")
    }

    private fun decodeTuned(
        units: List<NumberedUtterance>,
        ad: DoubleArray,
        silences: List<LongRange> = emptyList(),
        selfPromo: DoubleArray? = null,
    ) = SponsorSieveSpanDecoder.decodeSpans(
        utterances = units,
        adProbs = ad,
        threshold = SponsorSieveSpanDecoder.D1080_THRESHOLD,
        silenceRangesMs = silences,
        silenceSnapWindowMs = SponsorSieveSpanDecoder.DEFAULT_SILENCE_SNAP_WINDOW_MS,
        smoothWindowMs = SponsorSieveSpanDecoder.D1080_SMOOTH_WINDOW_MS,
        shortMinLengthSec = SponsorSieveSpanDecoder.D1080_SHORT_MIN_LENGTH_SEC,
        selfPromoProbs = selfPromo,
    )
}
