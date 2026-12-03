package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DecoderBudget
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.SilenceDetector
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DownloadedAudioTranscriberTest {
    @Test
    fun `playback gets the next shared decoder and cancellation releases capacity`() = runTest {
        val budget = DecoderBudget(3)
        val release = CompletableDeferred<Unit>()
        var active = 0
        val order = mutableListOf<String>()
        val running = List(3) {
            launch(start = CoroutineStart.UNDISPATCHED) {
                budget.withDecoder(background = true) {
                    active++
                    try {
                        release.await()
                    } finally {
                        active--
                    }
                }
            }
        }
        val queued = listOf(true, false).map { background ->
            launch(start = CoroutineStart.UNDISPATCHED) {
                budget.withDecoder(background) {
                    assertEquals(2, active)
                    order += if (background) "download" else "playback"
                }
            }
        }
        assertEquals(emptyList<String>(), order)
        running.first().cancel()
        queued.forEach { it.join() }
        assertEquals(listOf("playback", "download"), order)
        release.complete(Unit)
    }

    @Test
    fun `silence detector finds a contiguous low energy run of at least five hundred ms`() {
        val detector = SilenceDetector(timelineOffsetMs = 0L)
        val silence = ShortArray(SilenceDetector.WINDOW_SAMPLES * 6)
        val loud = ShortArray(SilenceDetector.WINDOW_SAMPLES * 3) { 10_000.toShort() }
        detector.accept(silence)
        detector.accept(loud)
        detector.accept(ShortArray(SilenceDetector.WINDOW_SAMPLES))

        assertEquals(listOf(0L..600L), detector.finish())
    }

    @Test
    fun `silence detector ignores runs shorter than the minimum duration`() {
        val detector = SilenceDetector(timelineOffsetMs = 1_000L)
        detector.accept(ShortArray(SilenceDetector.WINDOW_SAMPLES * 4))

        assertEquals(emptyList<LongRange>(), detector.finish())
    }

    @Test
    fun `chunks cover the episode with overlap and non overlapping primary ranges`() {
        val durationUs = 25 * 60 * 1_000_000L
        val chunks = DownloadedAudioTranscriber.buildChunks(durationUs)

        assertEquals(4, chunks.size)
        assertEquals(0L, chunks.first().primaryStartUs)
        assertEquals(durationUs, chunks.last().primaryEndUs)
        chunks.zipWithNext { current, next -> assertEquals(current.primaryEndUs, next.primaryStartUs) }
        chunks.forEach { chunk -> assertTrue(chunk.decodeEndUs >= chunk.decodeStartUs) }
    }

    @Test
    fun `playhead first ordering starts at the hint chunk then goes forward then earlier`() {
        val durationUs = 40 * 60 * 1_000_000L
        val chunks = DownloadedAudioTranscriber.buildChunks(durationUs)

        val order = DownloadedAudioTranscriber.playheadFirstOrder(chunks, startHintMs = 17 * 60 * 1000L)

        assertEquals(listOf(2, 3, 4, 1, 0), order)
    }

    @Test
    fun `speech batcher coalesces short gaps with zero padding and splits on long gaps`() {
        val flushed = mutableListOf<Triple<Int, Long, Long>>()
        val batcher = DownloadedAudioTranscriber.SpeechBatcher(
            sampleRate = 1_000,
            maxGapMs = 1_000L,
            maxBatchMs = 10_000L,
        ) { samples, startMs, endMs ->
            flushed += Triple(samples.size, startMs, endMs)
        }

        batcher.add(FloatArray(2_000) { 0.5f }, startMs = 1_000L, endMs = 3_000L)
        batcher.add(FloatArray(1_500) { 0.5f }, startMs = 3_500L, endMs = 5_000L) // 500ms gap -> coalesced
        batcher.add(FloatArray(1_000) { 0.5f }, startMs = 7_000L, endMs = 8_000L) // 2000ms gap -> flushes previous
        batcher.flush()

        assertEquals(
            listOf(
                Triple(4_000, 1_000L, 5_000L),
                Triple(1_000, 7_000L, 8_000L),
            ),
            flushed,
        )
    }

    @Test
    fun `tokensToWordSegments reconstructs lowercase BPE words with accurate timestamps and keepRange`() {
        val tokens = arrayOf("<blk>", "\u2581THIS", "\u2581SPONSOR", "ED", "\u2581BY", "\u2581", "A", "C", "ME")
        val timestamps = floatArrayOf(0.0f, 0.1f, 0.4f, 0.7f, 0.9f, 1.1f, 1.15f, 1.25f, 1.35f)

        val words = DownloadedAudioTranscriber.tokensToWordSegments(
            tokens = tokens,
            timestampsSec = timestamps,
            segmentStartMs = 10_000L,
            segmentEndMs = 11_600L,
            keepRangeMs = 10_200L..12_000L,
        )

        assertEquals(
            listOf(
                AdSpeechSegment(10_400L, 10_900L, "sponsored"),
                AdSpeechSegment(10_900L, 11_100L, "by"),
                AdSpeechSegment(11_100L, 11_600L, "acme"),
            ),
            words,
        )
    }

    @Test
    fun `anti aliased mono float resampler downsamples 48kHz stereo to 16kHz mono`() {
        val resampler = DownloadedAudioTranscriber.MonoFloatResampler(
            channels = 2,
            sampleRate = 48_000,
            encoding = android.media.AudioFormat.ENCODING_PCM_16BIT,
        )
        val inputFrames = 4800 // 100ms at 48 kHz
        val bytes = java.nio.ByteBuffer.allocate(inputFrames * 2 * 2).order(java.nio.ByteOrder.nativeOrder())
        repeat(inputFrames) {
            bytes.putShort(8_000)
            bytes.putShort(8_000)
        }
        bytes.flip()

        val outputCount = resampler.consume(bytes)

        // Expect ~1600 output samples (100ms at 16 kHz)
        assertTrue("Expected ~1600 samples, got $outputCount", outputCount in 1595..1605)
    }

    @Test
    fun `silence detector accepts float samples and merges overlapping silence ranges`() {
        val detector = SilenceDetector(timelineOffsetMs = 0L)
        detector.acceptFloats(FloatArray(SilenceDetector.WINDOW_SAMPLES * 6))
        detector.acceptFloats(FloatArray(SilenceDetector.WINDOW_SAMPLES * 2) { 0.5f })

        assertEquals(listOf(0L..600L), detector.finish())
        assertEquals(
            listOf(100L..800L, 1_000L..1_500L),
            DownloadedAudioTranscriber.mergeSilenceRanges(listOf(100L..500L, 400L..800L, 1_000L..1_500L)),
        )
    }
}
