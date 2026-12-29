package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import au.com.shiftyjelly.pocketcasts.repositories.podcast.EpisodeManager
import au.com.shiftyjelly.pocketcasts.servers.shownotes.ShowNotesState
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

/**
 * MinusPod-aware show-notes provider. When MinusPod is configured and matches the episode, prefers
 * MinusPod's RSS `<content:encoded>` / `<description>` / `<itunes:summary>` (which carry cut-aligned
 * timestamps, chapter lists, and any server-generated show notes), falling back to Pocket Casts'
 * CDN show notes and then the local Room `episode.episodeDescription`.
 */
@Singleton
class MinusPodShowNotesProvider @Inject constructor(
    private val resolver: MinusPodAudioResolver,
    private val episodeManager: EpisodeManager,
    private val preferences: MinusPodPreferences,
) {
    suspend fun resolveWithFallback(
        episodeUuid: String,
        upstream: ShowNotesState,
    ): ShowNotesState {
        val fromMinusPod = loadFromMinusPod(episodeUuid)
        if (fromMinusPod != null) return ShowNotesState.Loaded(fromMinusPod)
        if (upstream is ShowNotesState.Loaded && upstream.showNotes.isNotBlank()) return upstream
        val localDescription = loadLocalDescription(episodeUuid)
        return if (localDescription != null) ShowNotesState.Loaded(localDescription) else upstream
    }

    fun observeWithFallback(
        episodeUuid: String,
        upstream: Flow<ShowNotesState>,
    ): Flow<ShowNotesState> = flow {
        var lastLoaded: String? = null
        var lastTerminal: ShowNotesState? = null
        upstream.collect { state ->
            when (state) {
                is ShowNotesState.Loading -> emit(state)

                is ShowNotesState.Loaded -> {
                    if (state.showNotes.isNotBlank()) {
                        lastLoaded = state.showNotes
                        emit(state)
                    } else {
                        lastTerminal = state
                    }
                }

                is ShowNotesState.Error, ShowNotesState.NotFound -> {
                    lastTerminal = state
                }
            }
        }
        val fromMinusPod = loadFromMinusPod(episodeUuid)
        if (fromMinusPod != null) {
            if (fromMinusPod != lastLoaded) {
                emit(ShowNotesState.Loaded(fromMinusPod))
            }
            return@flow
        }
        if (lastLoaded != null) return@flow
        val localDescription = loadLocalDescription(episodeUuid)
        if (localDescription != null) {
            emit(ShowNotesState.Loaded(localDescription))
        } else {
            lastTerminal?.let { emit(it) }
        }
    }

    private suspend fun loadFromMinusPod(episodeUuid: String): String? = withContext(Dispatchers.IO) {
        if (!preferences.getMinusPodConfig().isConfigured) return@withContext null
        val episode = episodeManager.findByUuid(episodeUuid) ?: return@withContext null
        try {
            withTimeoutOrNull(LOAD_TIMEOUT_MS) { resolver.resolveEpisodeShowNotes(episode) }
                ?.takeIf { it.isNotBlank() }
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            // URLs contain feed credentials; never log network exceptions.
            null
        }
    }

    private suspend fun loadLocalDescription(episodeUuid: String): String? = withContext(Dispatchers.IO) {
        episodeManager.findByUuid(episodeUuid)?.episodeDescription?.takeIf { it.isNotBlank() }
    }

    private companion object {
        const val LOAD_TIMEOUT_MS = 15_000L
    }
}
