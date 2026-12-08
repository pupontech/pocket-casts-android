package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSpeechSegment
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ChunkPartialEmissionTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun `playhead chunk emits at 30 seconds then waits for more words and the next interval`() {
        val primaryStartMs = 480_000L
        val keepRange = primaryStartMs..959_999L
        val words = mutableListOf(AdSpeechSegment(482_000L, 483_000L, "sponsor"))
        val silence = listOf(479_000L..481_000L, 483_000L..484_000L)
        val emissions = mutableListOf<DownloadedAudioTranscriber.ChunkResult>()
        var isPlayheadChunk = false
        val emitter = DownloadedAudioTranscriber.ChunkPartialEmitter(
            primaryStartUs = primaryStartMs * 1000,
            shouldEmit = { isPlayheadChunk },
            emit = { segments, silences -> emissions += DownloadedAudioTranscriber.ChunkResult(segments, silences) },
        )

        fun report(positionMs: Long) {
            emitter.onDecoded(positionMs * 1000, words, silence, null, keepRange)
        }

        report(510_000)
        isPlayheadChunk = true
        report(509_999)
        assertTrue(emissions.isEmpty())
        report(510_000)
        assertEquals(words, emissions.single().segments)
        assertEquals(listOf(480_000L..481_000L, 483_000L..484_000L), emissions.single().silenceRangesMs)

        words += AdSpeechSegment(516_000L, 517_000L, "offer")
        report(539_999)
        assertEquals(1, emissions.size)
        report(540_000)
        report(570_000)
        assertEquals(2, emissions.size)
        assertEquals(words, emissions.last().segments)
    }

    @Test
    fun `yield between chunks preserves the completed checkpoint and leaves progress unfinished`() = runTest {
        val durationUs = DownloadedAudioTranscriber.CHUNK_DURATION_US * 2
        val chunks = DownloadedAudioTranscriber.buildChunks(durationUs)
        val store = AsrChunkCheckpointStore(temporaryFolder.newFolder())
        val key = AsrChunkCheckpointStore.SessionKey("download-fingerprint", "speech-model", durationUs)
        val calls = mutableListOf<Int>()
        val progress = mutableListOf<Int>()
        val saved = DownloadedAudioTranscriber.ChunkResult(listOf(AdSpeechSegment(1L, 2L, "word")), emptyList())
        store.openSession(key).use { session ->
            try {
                DownloadedAudioTranscriber.executeChunkedTranscription(
                    chunks = chunks,
                    durationUs = durationUs,
                    playheadHint = PlayheadHint(),
                    workerCount = 1,
                    checkpointSession = session,
                    onProgress = { progress += it },
                    workerDispatcher = StandardTestDispatcher(testScheduler),
                    shouldYield = { calls.isNotEmpty() },
                ) { _, chunk, _ ->
                    calls += chunk.index
                    saved
                }
                fail("The scan should yield before decoding the second chunk")
            } catch (_: CancellationException) {
                assertEquals(listOf(0), calls)
                assertEquals(saved, session.read(chunks.first()))
                assertEquals(null, session.read(chunks.last()))
                assertTrue(100 !in progress)
            }
        }
    }
}
