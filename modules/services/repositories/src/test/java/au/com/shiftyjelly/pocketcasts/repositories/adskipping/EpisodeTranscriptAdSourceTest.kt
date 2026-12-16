package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import au.com.shiftyjelly.pocketcasts.models.to.Transcript
import au.com.shiftyjelly.pocketcasts.models.to.TranscriptEntry
import au.com.shiftyjelly.pocketcasts.models.to.TranscriptType
import au.com.shiftyjelly.pocketcasts.repositories.transcript.GeneratedChaptersResult
import au.com.shiftyjelly.pocketcasts.repositories.transcript.TranscriptManager
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class EpisodeTranscriptAdSourceTest {
    @Test
    fun `loadTranscriptQuickly returns null without calling loadTranscript when unavailable`() = runTest {
        var loadCalled = false
        val manager = FakeTranscriptManager(
            available = false,
            onLoadTranscript = {
                loadCalled = true
                delay(60_000)
                null
            },
        )

        val result = EpisodeTranscriptAdSource.loadTranscriptQuickly(
            transcriptManager = manager,
            episodeUuid = "ep-no-transcript",
            availabilityTimeoutMs = 50L,
            loadTimeoutMs = 200L,
        )

        assertNull(result)
        assertFalse(loadCalled)
    }

    @Test
    fun `loadTranscriptQuickly loads primary text transcript when available`() = runTest {
        val expected = Transcript.Text(
            entries = listOf(TranscriptEntry.Text("Hello world", startTimeMs = 0L, endTimeMs = 2_000L)),
            type = TranscriptType.Vtt,
            url = "https://example.com/t.vtt",
            isGenerated = false,
            episodeUuid = "ep-1",
            podcastUuid = "pod-1",
        )
        val manager = FakeTranscriptManager(
            available = true,
            onLoadTranscript = { expected },
        )

        val result = EpisodeTranscriptAdSource.loadTranscriptQuickly(
            transcriptManager = manager,
            episodeUuid = "ep-1",
        )

        assertEquals(expected, result)
    }

    @Test
    fun `loadTranscriptQuickly requests publisher transcripts with preferMinusPod disabled`() = runTest {
        val expected = Transcript.Text(
            entries = listOf(TranscriptEntry.Text("Publisher", startTimeMs = 0L, endTimeMs = 2_000L)),
            type = TranscriptType.Vtt,
            url = "https://example.com/publisher.vtt",
            isGenerated = false,
            episodeUuid = "ep-publisher",
            podcastUuid = "pod-1",
        )
        val manager = FakeTranscriptManager(available = true, onLoadTranscript = { expected })

        val result = EpisodeTranscriptAdSource.loadTranscriptQuickly(manager, "ep-publisher")

        assertEquals(expected, result)
        assertEquals(false, manager.lastObservePreferMinusPod)
        assertEquals(false, manager.lastLoadPreferMinusPod)
    }

    @Test
    fun `loadTranscriptQuickly falls back to generated transcript when primary is web`() = runTest {
        val generated = Transcript.Text(
            entries = listOf(TranscriptEntry.Text("Generated", startTimeMs = 0L, endTimeMs = 1_500L)),
            type = TranscriptType.Vtt,
            url = "https://example.com/gen.vtt",
            isGenerated = true,
            episodeUuid = "ep-2",
            podcastUuid = "pod-1",
        )
        val manager = FakeTranscriptManager(
            available = true,
            generatedAvailable = true,
            onLoadTranscript = {
                Transcript.Web(
                    url = "https://example.com/web.html",
                    isGenerated = false,
                    episodeUuid = "ep-2",
                    podcastUuid = "pod-1",
                )
            },
            onLoadGenerated = { generated },
        )

        val result = EpisodeTranscriptAdSource.loadTranscriptQuickly(
            transcriptManager = manager,
            episodeUuid = "ep-2",
        )

        assertNotNull(result)
        assertTrue(result!!.isGenerated)
        assertEquals(generated, result)
    }

    @Test
    fun `extractTimedSegments prefers word timings and applies fingerprint timing map`() {
        val entries = listOf(
            TranscriptEntry.Speaker("Host"),
            TranscriptEntry.Text(
                value = "use code save",
                startTimeMs = 1_000L,
                endTimeMs = 4_000L,
                words = listOf(
                    TranscriptEntry.WordTiming("use", 1_000L, 1_500L, 0, 3),
                    TranscriptEntry.WordTiming("code", 1_500L, 2_500L, 4, 8),
                ),
            ),
            TranscriptEntry.Text(
                value = "back to the show",
                startTimeMs = 10_000L,
                endTimeMs = 12_000L,
            ),
            TranscriptEntry.Text(
                value = "untimed cue",
                startTimeMs = -1L,
                endTimeMs = -1L,
            ),
        )

        val segments = EpisodeTranscriptAdSource.extractTimedSegments(entries) { seconds ->
            (seconds * 1000.0).toLong() + 5_000L
        }

        assertEquals(
            listOf(
                AdSpeechSegment(6_000L, 6_500L, "use"),
                AdSpeechSegment(6_500L, 7_500L, "code"),
                AdSpeechSegment(15_000L, 17_000L, "back to the show"),
            ),
            segments,
        )
    }

    @Test
    fun `shouldSkipLocalTranscription skips Vosk for generated full transcripts and ad-bearing publisher transcripts`() {
        val fullSegments = (0 until 30).map { idx ->
            AdSpeechSegment(startMs = idx * 10_000L, endMs = (idx + 1) * 10_000L, text = "segment $idx")
        }
        assertTrue(EpisodeTranscriptAdSource.hasFullTranscriptCoverage(fullSegments, episodeDurationMs = 300_000L))
        assertFalse(EpisodeTranscriptAdSource.hasFullTranscriptCoverage(fullSegments.take(5), episodeDurationMs = 300_000L))

        val generatedNoAds = TranscriptAdResult(
            intervals = emptyList(),
            hasFullTimedTranscript = true,
            isGenerated = true,
        )
        assertTrue(generatedNoAds.shouldSkipLocalTranscription)

        val publisherWithAds = TranscriptAdResult(
            intervals = listOf(AdSkipInterval(10_000L, 40_000L, hasReturnCue = true)),
            hasFullTimedTranscript = true,
            isGenerated = false,
        )
        assertTrue(publisherWithAds.shouldSkipLocalTranscription)

        // Publisher static transcript with 0 ads should still fall back to Vosk to catch DAI ads
        val publisherNoAds = TranscriptAdResult(
            intervals = emptyList(),
            hasFullTimedTranscript = true,
            isGenerated = false,
        )
        assertFalse(publisherNoAds.shouldSkipLocalTranscription)
    }

    @Test
    fun `coverage rejects unknown duration and gaps at either edge or in the middle`() {
        val segments = List(100) { AdSpeechSegment(it * 1000L, (it + 1L) * 1000L, "speech") }
        assertTrue(EpisodeTranscriptAdSource.hasFullTranscriptCoverage(segments.reversed(), 100_000L))
        assertFalse(EpisodeTranscriptAdSource.hasFullTranscriptCoverage(segments, 0L))
        assertFalse(EpisodeTranscriptAdSource.hasFullTranscriptCoverage(segments.drop(20), 100_000L))
        assertFalse(EpisodeTranscriptAdSource.hasFullTranscriptCoverage(segments.dropLast(20), 100_000L))
        assertFalse(EpisodeTranscriptAdSource.hasFullTranscriptCoverage(segments.take(40) + segments.takeLast(40), 100_000L))
        val sparse = segments.map { it.copy(endMs = it.startMs + 10) }
        assertFalse(EpisodeTranscriptAdSource.hasFullTranscriptCoverage(sparse + sparse, 100_000L))
        // Reject transcript that overruns a shorter DAI audio copy by more than maxGap.
        val longerTranscript = List(150) { AdSpeechSegment(it * 1000L, (it + 1L) * 1000L, "speech") }
        assertFalse(EpisodeTranscriptAdSource.hasFullTranscriptCoverage(longerTranscript, 100_000L))
    }

    @Test
    fun `loadTranscriptQuickly falls back to generated transcript when primary text has no timings`() = runTest {
        val untimedPrimary = Transcript.Text(
            entries = listOf(TranscriptEntry.Text("Plain text only", startTimeMs = -1L, endTimeMs = -1L)),
            type = TranscriptType.Html,
            url = "https://example.com/plain.html",
            isGenerated = false,
            episodeUuid = "ep-untimed",
            podcastUuid = "pod-1",
        )
        val generated = Transcript.Text(
            entries = listOf(TranscriptEntry.Text("Timed generated", startTimeMs = 0L, endTimeMs = 2_000L)),
            type = TranscriptType.Vtt,
            url = "https://example.com/gen.vtt",
            isGenerated = true,
            episodeUuid = "ep-untimed",
            podcastUuid = "pod-1",
        )
        val manager = FakeTranscriptManager(
            available = true,
            generatedAvailable = true,
            onLoadTranscript = { untimedPrimary },
            onLoadGenerated = { generated },
        )

        val result = EpisodeTranscriptAdSource.loadTranscriptQuickly(manager, "ep-untimed")

        assertEquals(generated, result)
    }

    private class FakeTranscriptManager(
        private val available: Boolean,
        private val generatedAvailable: Boolean = false,
        private val onLoadTranscript: suspend () -> Transcript? = { null },
        private val onLoadGenerated: suspend () -> Transcript.Text? = { null },
    ) : TranscriptManager {
        var lastObservePreferMinusPod: Boolean? = null
        var lastLoadPreferMinusPod: Boolean? = null

        override fun observeIsTranscriptAvailable(episodeUuid: String, preferMinusPod: Boolean): Flow<Boolean> {
            lastObservePreferMinusPod = preferMinusPod
            return flowOf(available)
        }

        override fun observeIsGeneratedTranscriptAvailable(episodeUuid: String): Flow<Boolean> = flowOf(generatedAvailable)

        override suspend fun loadTranscript(episodeUuid: String, preferMinusPod: Boolean): Transcript? {
            lastLoadPreferMinusPod = preferMinusPod
            return onLoadTranscript()
        }

        override suspend fun loadGeneratedTranscript(episodeUuid: String): Transcript.Text? = onLoadGenerated()

        override suspend fun loadGeneratedChapters(episodeUuid: String): GeneratedChaptersResult = GeneratedChaptersResult.Unavailable

        override fun resetInvalidTranscripts(episodeUuid: String) = Unit
    }
}
