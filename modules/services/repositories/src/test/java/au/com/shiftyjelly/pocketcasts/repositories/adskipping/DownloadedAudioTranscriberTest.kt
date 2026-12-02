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

        assertEquals(3, chunks.size)
        assertEquals(0L, chunks.first().primaryStartUs)
        assertEquals(durationUs, chunks.last().primaryEndUs)
        chunks.zipWithNext { current, next -> assertEquals(current.primaryEndUs, next.primaryStartUs) }
        chunks.forEach { chunk -> assertTrue(chunk.decodeEndUs >= chunk.decodeStartUs) }
    }

    @Test
    fun `playhead first ordering starts at the hint chunk then goes forward then earlier`() {
        val durationUs = 40 * 60 * 1_000_000L
        val chunks = DownloadedAudioTranscriber.buildChunks(durationUs)

        val order = DownloadedAudioTranscriber.playheadFirstOrder(chunks, startHintMs = 12 * 60 * 1000L)

        assertEquals(listOf(1, 2, 3, 0), order)
    }
}
