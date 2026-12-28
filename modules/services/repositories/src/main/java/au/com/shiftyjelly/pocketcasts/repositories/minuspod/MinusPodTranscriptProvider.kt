package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import androidx.collection.LruCache
import au.com.shiftyjelly.pocketcasts.models.to.Transcript
import au.com.shiftyjelly.pocketcasts.models.to.TranscriptEntry
import au.com.shiftyjelly.pocketcasts.models.to.TranscriptType
import au.com.shiftyjelly.pocketcasts.repositories.podcast.EpisodeManager
import au.com.shiftyjelly.pocketcasts.repositories.transcript.TranscriptParser
import au.com.shiftyjelly.pocketcasts.repositories.transcript.sanitize
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.onStart
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import okio.Buffer

/** Display transcripts only: MinusPod's cut timeline must never feed publisher-audio analysis. */
@Singleton
class MinusPodTranscriptProvider @Inject constructor(
    private val resolver: MinusPodAudioResolver,
    private val episodeManager: EpisodeManager,
    private val preferences: MinusPodPreferences,
    private val parsers: Map<TranscriptType, @JvmSuppressWildcards TranscriptParser>,
) {
    private val cache = LruCache<String, CachedTranscript>(10)

    fun observeAvailable(episodeUuid: String): Flow<Boolean> = preferences.changes
        .map { preferences.getMinusPodConfig() }
        .distinctUntilChanged()
        .map { config ->
            if (!config.isConfigured) {
                false
            } else {
                links(episodeUuid).any { supports(it.mimeType) }
            }
        }

    suspend fun loadTranscript(episodeUuid: String): Transcript.Text? = withContext(Dispatchers.IO) {
        if (!preferences.getMinusPodConfig().isConfigured) return@withContext null
        withTimeoutOrNull(LOAD_TIMEOUT_MS) { loadFromMinusPod(episodeUuid) }
    }

    private suspend fun loadFromMinusPod(episodeUuid: String): Transcript.Text? = withContext(Dispatchers.IO) {
        val episode = episodeManager.findByUuid(episodeUuid) ?: return@withContext null
        val links = resolver.resolveEpisodeTranscripts(episode).sortedBy { it.mimeType != "text/vtt" }
        for (link in links.take(4)) {
            if (!supports(link.mimeType)) continue
            val key = "$episodeUuid|${link.url}"
            cache[key]?.takeIf { System.currentTimeMillis() - it.savedAtMs < CACHE_TTL_MS }?.let {
                return@withContext it.transcript
            }
            try {
                val text = resolver.fetchTranscript(link) ?: continue
                val type = TranscriptType.fromMimeType(link.mimeType) ?: continue
                val parser = parsers[type] ?: continue
                val entries = parser.parse(Buffer().writeUtf8(text)).getOrThrow().sanitize()
                if (entries.none { it is TranscriptEntry.Text && it.value.isNotBlank() }) continue
                val transcript = Transcript.Text(
                    entries = entries,
                    usesMinusPodTimeline = entries.any {
                        it is TranscriptEntry.Text && it.startTimeMs >= 0 && it.endTimeMs > it.startTimeMs
                    },
                    type = type,
                    url = link.url,
                    // This flag means Pocket Casts-generated (Plus), not any machine-generated text.
                    isGenerated = false,
                    episodeUuid = episodeUuid,
                    podcastUuid = episode.podcastUuid,
                )
                cache.put(key, CachedTranscript(System.currentTimeMillis(), transcript))
                return@withContext transcript
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                // Try the next advertised format, then let the reader use its usual sources.
            }
        }
        null
    }

    private suspend fun links(episodeUuid: String): List<MinusPodAudioResolver.TranscriptLink> {
        val episode = episodeManager.findByUuid(episodeUuid) ?: return emptyList()
        return resolver.resolveEpisodeTranscripts(episode)
    }

    private fun supports(mimeType: String): Boolean = TranscriptType.fromMimeType(mimeType)?.let { it != TranscriptType.Html && it in parsers } == true

    private data class CachedTranscript(val savedAtMs: Long, val transcript: Transcript.Text)

    companion object {
        private const val LOAD_TIMEOUT_MS = 12_000L
        private const val CACHE_TTL_MS = 3 * 60 * 1_000L
    }
}

@OptIn(ExperimentalCoroutinesApi::class)
internal fun MinusPodTranscriptProvider.observeAvailableWithFallback(
    episodeUuid: String,
    original: Flow<Boolean>,
): Flow<Boolean> = original.distinctUntilChanged().flatMapLatest { available ->
    if (available) {
        flowOf(true)
    } else {
        observeAvailable(episodeUuid).onStart { emit(false) }
    }
}
