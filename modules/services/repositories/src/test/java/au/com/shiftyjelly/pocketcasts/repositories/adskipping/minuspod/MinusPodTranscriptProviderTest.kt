package au.com.shiftyjelly.pocketcasts.repositories.adskipping.minuspod

import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.models.to.TranscriptEntry
import au.com.shiftyjelly.pocketcasts.models.to.TranscriptType
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipPreferences
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.MinusPodConfig
import au.com.shiftyjelly.pocketcasts.repositories.podcast.EpisodeManager
import au.com.shiftyjelly.pocketcasts.repositories.transcript.TranscriptParser
import java.io.IOException
import java.util.Date
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.mockito.kotlin.any
import org.mockito.kotlin.mock
import org.mockito.kotlin.whenever

class MinusPodTranscriptProviderTest {
    private val resolver = mock<MinusPodAudioResolver>()
    private val episodeManager = mock<EpisodeManager>()
    private val preferences = mock<AdSkipPreferences>().apply {
        whenever(getMinusPodConfig()).thenReturn(
            MinusPodConfig(enabled = true, baseUrl = "https://minuspod.example", feedKey = "test"),
        )
    }
    private val parser = object : TranscriptParser {
        override val type = TranscriptType.Vtt
        override fun parse(source: okio.BufferedSource): Result<List<TranscriptEntry>> {
            val text = source.readUtf8()
            return if (text == "bad") Result.failure(IOException("Bad transcript")) else Result.success(listOf(TranscriptEntry.Text(text, 0, 1000)))
        }
    }
    private val provider = MinusPodTranscriptProvider(resolver, episodeManager, preferences, mapOf(TranscriptType.Vtt to parser))
    private val link = MinusPodAudioResolver.TranscriptLink("https://minuspod.example/episode.vtt?key=test", "text/vtt")
    private val episode = PodcastEpisode(uuid = "episode", podcastUuid = "podcast", publishedDate = Date(0))

    @Test
    fun `loads advertised text as an external transcript without the Pocket Casts paywall`() = runTest {
        whenever(episodeManager.findByUuid("episode")).thenReturn(episode)
        whenever(resolver.resolveEpisodeTranscripts(episode)).thenReturn(listOf(link))
        whenever(resolver.fetchTranscript(link)).thenReturn("Episode text")

        val transcript = provider.loadTranscript("episode")!!

        assertEquals("Episode text", transcript.buildString())
        assertFalse(transcript.isGenerated)
        assertEquals("episode", transcript.episodeUuid)
        assertEquals("podcast", transcript.podcastUuid)
    }

    @Test
    fun `tries another advertised link when parsing fails`() = runTest {
        val second = link.copy(url = "https://minuspod.example/second.vtt?key=test")
        whenever(episodeManager.findByUuid(any())).thenReturn(episode)
        whenever(resolver.resolveEpisodeTranscripts(episode)).thenReturn(listOf(link, second))
        whenever(resolver.fetchTranscript(link)).thenReturn("bad")
        whenever(resolver.fetchTranscript(second)).thenReturn("Recovered text")

        assertEquals("Recovered text", provider.loadTranscript("episode")?.buildString())
    }

    @Test
    fun `missing empty or broken transcripts allow the normal source fallback`() = runTest {
        whenever(episodeManager.findByUuid(any())).thenReturn(episode)
        whenever(resolver.resolveEpisodeTranscripts(episode)).thenReturn(emptyList())
        assertNull(provider.loadTranscript("episode"))
        whenever(resolver.resolveEpisodeTranscripts(episode)).thenReturn(listOf(link))
        whenever(resolver.fetchTranscript(link)).thenReturn(" ")
        assertNull(provider.loadTranscript("episode"))
        whenever(resolver.fetchTranscript(link)).thenAnswer { throw IOException("Unavailable") }
        assertNull(provider.loadTranscript("episode"))
    }

    @Test
    fun `disabling the source does not return a cached transcript`() = runTest {
        whenever(episodeManager.findByUuid(any())).thenReturn(episode)
        whenever(resolver.resolveEpisodeTranscripts(episode)).thenReturn(listOf(link))
        whenever(resolver.fetchTranscript(link)).thenReturn("Cached text")
        assertEquals("Cached text", provider.loadTranscript("episode")?.buildString())
        whenever(resolver.resolveEpisodeTranscripts(episode)).thenReturn(emptyList())
        assertNull(provider.loadTranscript("episode"))
    }

    @Test
    fun `advertised transcripts make the reader available without upstream metadata`() = runTest {
        whenever(preferences.changes).thenReturn(MutableStateFlow(0L))
        whenever(episodeManager.findByUuid(any())).thenReturn(episode)
        whenever(resolver.resolveEpisodeTranscripts(episode)).thenReturn(listOf(link))
        assertTrue(provider.observeAvailable("episode").first())
        whenever(resolver.resolveEpisodeTranscripts(episode)).thenReturn(emptyList())
        assertFalse(provider.observeAvailable("episode").first())
    }

    @Test(expected = CancellationException::class)
    fun `cancellation is not swallowed as a missing transcript`() = runTest {
        whenever(episodeManager.findByUuid(any())).thenReturn(episode)
        whenever(resolver.resolveEpisodeTranscripts(episode)).thenReturn(listOf(link))
        whenever(resolver.fetchTranscript(link)).thenThrow(CancellationException("Stopped"))
        provider.loadTranscript("episode")
    }
}
