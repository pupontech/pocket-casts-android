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
 * Fallback show-notes provider for episodes whose Pocket Casts CDN show notes are missing, blank,
 * or unavailable. Prefers MinusPod's RSS `<content:encoded>` / `<description>` / `<itunes:summary>`
 * when configured, then falls back to the local Room `episode.episodeDescription`.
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
        if (upstream is ShowNotesState.Loaded && upstream.showNotes.isNotBlank()) return upstream
        val fallback = loadFallbackShowNotes(episodeUuid)
        return if (fallback != null) ShowNotesState.Loaded(fallback) else upstream
    }

    fun observeWithFallback(
        episodeUuid: String,
        upstream: Flow<ShowNotesState>,
    ): Flow<ShowNotesState> = flow {
        var emittedValid = false
        var lastTerminal: ShowNotesState? = null
        upstream.collect { state ->
            when (state) {
                is ShowNotesState.Loading -> emit(state)

                is ShowNotesState.Loaded -> {
                    if (state.showNotes.isNotBlank()) {
                        emittedValid = true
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
        if (emittedValid) return@flow
        val fallback = loadFallbackShowNotes(episodeUuid)
        if (fallback != null) {
            emit(ShowNotesState.Loaded(fallback))
        } else {
            lastTerminal?.let { emit(it) }
        }
    }

    internal suspend fun loadFallbackShowNotes(episodeUuid: String): String? = withContext(Dispatchers.IO) {
        val episode = episodeManager.findByUuid(episodeUuid) ?: return@withContext null
        if (preferences.getMinusPodConfig().isConfigured) {
            val fromMinusPod = try {
                withTimeoutOrNull(LOAD_TIMEOUT_MS) { resolver.resolveEpisodeShowNotes(episode) }
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                // URLs contain feed credentials; never log network exceptions.
                null
            }
            if (!fromMinusPod.isNullOrBlank()) return@withContext fromMinusPod
        }
        episode.episodeDescription.takeIf { it.isNotBlank() }
    }

    private companion object {
        const val LOAD_TIMEOUT_MS = 15_000L
    }
}
