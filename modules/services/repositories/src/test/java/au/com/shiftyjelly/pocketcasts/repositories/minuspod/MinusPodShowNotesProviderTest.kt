package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.repositories.podcast.EpisodeManager
import au.com.shiftyjelly.pocketcasts.servers.shownotes.ShowNotesState
import java.io.IOException
import java.util.Date
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Test
import org.mockito.kotlin.any
import org.mockito.kotlin.mock
import org.mockito.kotlin.times
import org.mockito.kotlin.verifyBlocking
import org.mockito.kotlin.whenever

class MinusPodShowNotesProviderTest {
    private val resolver = mock<MinusPodAudioResolver>()
    private val episodeManager = mock<EpisodeManager>()
    private val preferences = mock<MinusPodPreferences>().apply {
        whenever(getMinusPodConfig()).thenReturn(
            MinusPodConfig(enabled = true, baseUrl = "https://minuspod.example", feedKey = "test"),
        )
    }
    private val provider = MinusPodShowNotesProvider(resolver, episodeManager, preferences)
    private val episode = PodcastEpisode(
        uuid = "episode",
        podcastUuid = "podcast",
        publishedDate = Date(0),
        episodeDescription = "<p>Local description</p>",
    )

    @Test
    fun `prefers MinusPod RSS show notes over Pocket Casts CDN when configured and matched`() = runTest {
        whenever(episodeManager.findByUuid("episode")).thenReturn(episode)
        whenever(resolver.resolveEpisodeShowNotes(episode)).thenReturn("<p>MinusPod cut-aligned + generated</p>")

        val state = provider.resolveWithFallback("episode", ShowNotesState.Loaded("<p>1-line publisher blurb</p>"))

        assertEquals(ShowNotesState.Loaded("<p>MinusPod cut-aligned + generated</p>"), state)
    }

    @Test
    fun `keeps upstream Pocket Casts show notes when MinusPod is unconfigured or unmatched`() = runTest {
        whenever(episodeManager.findByUuid("episode")).thenReturn(episode)
        whenever(resolver.resolveEpisodeShowNotes(episode)).thenReturn(null)

        assertEquals(
            ShowNotesState.Loaded("<p>Pocket Casts</p>"),
            provider.resolveWithFallback("episode", ShowNotesState.Loaded("<p>Pocket Casts</p>")),
        )

        whenever(preferences.getMinusPodConfig()).thenReturn(
            MinusPodConfig(enabled = false, baseUrl = "", feedKey = ""),
        )
        assertEquals(
            ShowNotesState.Loaded("<p>Pocket Casts</p>"),
            provider.resolveWithFallback("episode", ShowNotesState.Loaded("<p>Pocket Casts</p>")),
        )
        verifyBlocking(resolver, times(1)) { resolveEpisodeShowNotes(any()) }
    }

    @Test
    fun `flow upgrades upstream Pocket Casts show notes with MinusPod RSS when different`() = runTest {
        whenever(episodeManager.findByUuid("episode")).thenReturn(episode)
        whenever(resolver.resolveEpisodeShowNotes(episode)).thenReturn("<p>MinusPod notes</p>")

        val states = provider.observeWithFallback(
            episodeUuid = "episode",
            upstream = flowOf(ShowNotesState.Loading, ShowNotesState.Loaded("<p>Pocket Casts</p>")),
        ).toList()

        assertEquals(
            listOf(
                ShowNotesState.Loading,
                ShowNotesState.Loaded("<p>Pocket Casts</p>"),
                ShowNotesState.Loaded("<p>MinusPod notes</p>"),
            ),
            states,
        )
    }

    @Test
    fun `missing blank or errored upstream show notes prefer MinusPod RSS over local description`() = runTest {
        whenever(episodeManager.findByUuid("episode")).thenReturn(episode)
        whenever(resolver.resolveEpisodeShowNotes(episode)).thenReturn("<p>MinusPod notes</p>")

        assertEquals(
            ShowNotesState.Loaded("<p>MinusPod notes</p>"),
            provider.resolveWithFallback("episode", ShowNotesState.NotFound),
        )
        assertEquals(
            ShowNotesState.Loaded("<p>MinusPod notes</p>"),
            provider.resolveWithFallback("episode", ShowNotesState.Loaded("   ")),
        )
        assertEquals(
            ShowNotesState.Loaded("<p>MinusPod notes</p>"),
            provider.resolveWithFallback("episode", ShowNotesState.Error(IOException("offline"))),
        )
    }

    @Test
    fun `falls back to local episode description when MinusPod is unconfigured or unmatched`() = runTest {
        whenever(episodeManager.findByUuid("episode")).thenReturn(episode)
        whenever(resolver.resolveEpisodeShowNotes(episode)).thenReturn(null)

        assertEquals(
            ShowNotesState.Loaded("<p>Local description</p>"),
            provider.resolveWithFallback("episode", ShowNotesState.NotFound),
        )

        whenever(preferences.getMinusPodConfig()).thenReturn(
            MinusPodConfig(enabled = false, baseUrl = "", feedKey = ""),
        )
        assertEquals(
            ShowNotesState.Loaded("<p>Local description</p>"),
            provider.resolveWithFallback("episode", ShowNotesState.NotFound),
        )
    }

    @Test
    fun `preserves upstream terminal state when no fallback is available`() = runTest {
        val emptyEpisode = episode.copy(episodeDescription = "   ")
        whenever(episodeManager.findByUuid("episode")).thenReturn(emptyEpisode)
        whenever(resolver.resolveEpisodeShowNotes(emptyEpisode)).thenReturn(null)

        assertEquals(
            ShowNotesState.NotFound,
            provider.resolveWithFallback("episode", ShowNotesState.NotFound),
        )
    }

    @Test
    fun `flow suppresses terminal error or not found and emits fallback show notes`() = runTest {
        whenever(episodeManager.findByUuid("episode")).thenReturn(episode)
        whenever(resolver.resolveEpisodeShowNotes(episode)).thenReturn("<p>MinusPod notes</p>")

        val states = provider.observeWithFallback(
            episodeUuid = "episode",
            upstream = flowOf(ShowNotesState.Loading, ShowNotesState.NotFound),
        ).toList()

        assertEquals(
            listOf(ShowNotesState.Loading, ShowNotesState.Loaded("<p>MinusPod notes</p>")),
            states,
        )
    }

    @Test
    fun `flow emits upstream error when no fallback exists`() = runTest {
        val error = ShowNotesState.Error(IOException("offline"))
        whenever(episodeManager.findByUuid("episode")).thenReturn(episode.copy(episodeDescription = ""))
        whenever(resolver.resolveEpisodeShowNotes(any())).thenReturn(null)

        val states = provider.observeWithFallback(
            episodeUuid = "episode",
            upstream = flowOf(ShowNotesState.Loading, error),
        ).toList()

        assertEquals(listOf(ShowNotesState.Loading, error), states)
    }

    @Test(expected = CancellationException::class)
    fun `cancellation is not swallowed during MinusPod lookup`() = runTest {
        whenever(episodeManager.findByUuid("episode")).thenReturn(episode)
        whenever(resolver.resolveEpisodeShowNotes(episode)).thenThrow(CancellationException("Cancelled"))

        provider.resolveWithFallback("episode", ShowNotesState.NotFound)
    }
}
