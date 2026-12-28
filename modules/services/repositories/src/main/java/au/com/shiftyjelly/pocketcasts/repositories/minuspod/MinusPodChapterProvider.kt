package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import android.content.Context
import androidx.collection.LruCache
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.models.to.Chapter
import au.com.shiftyjelly.pocketcasts.models.to.ChapterOrigin
import au.com.shiftyjelly.pocketcasts.models.to.Chapters
import au.com.shiftyjelly.pocketcasts.repositories.podcast.EpisodeManager
import au.com.shiftyjelly.pocketcasts.servers.podcast.RawChaptersResponse
import au.com.shiftyjelly.pocketcasts.servers.podcast.ShowNotesChapter
import au.com.shiftyjelly.pocketcasts.utils.AppPlatform
import com.squareup.moshi.JsonClass
import com.squareup.moshi.Moshi
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.File
import java.io.IOException
import javax.inject.Inject
import javax.inject.Singleton
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.distinctUntilChangedBy
import kotlinx.coroutines.flow.filter
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okio.ByteString.Companion.encodeUtf8

/** Cut timestamps belong to the selected audio, never to the publisher's Room chapter table. */
@Singleton
class MinusPodChapterProvider internal constructor(
    private val resolver: MinusPodAudioResolver,
    private val episodeManager: EpisodeManager,
    private val preferences: MinusPodPreferences,
    moshi: Moshi,
    private val appPlatform: AppPlatform,
    private val cacheDirectory: File,
    private val clockMs: () -> Long = System::currentTimeMillis,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) {
    @Inject
    constructor(
        @ApplicationContext context: Context,
        resolver: MinusPodAudioResolver,
        episodeManager: EpisodeManager,
        preferences: MinusPodPreferences,
        moshi: Moshi,
        appPlatform: AppPlatform,
    ) : this(resolver, episodeManager, preferences, moshi, appPlatform, File(context.filesDir, "minuspod_chapters"))

    private val chaptersAdapter = moshi.adapter(RawChaptersResponse::class.java)
    private val diskAdapter = moshi.adapter(CachedMinusPodChapters::class.java)
    private val streamCache = LruCache<String, StreamEntry>(32)
    private val session = MutableStateFlow<Session?>(null)
    private val selectionVersion = MutableStateFlow(0L)

    // No session for this episode means the reader is previewing it before playback.
    internal fun observePlaybackSource(episodeUuid: String): Flow<Boolean?> = session
        .map { it?.takeIf { current -> current.uuid == episodeUuid }?.source?.isMinusPod }
        .distinctUntilChanged()

    fun onEpisodeChanged(episodeUuid: String) {
        session.update { it?.takeIf { current -> current.uuid == episodeUuid } }
    }

    fun onPlaybackSource(episodeUuid: String, isMinusPod: Boolean, downloadPath: String? = null) {
        val source = Source(isMinusPod, downloadPath)
        session.update {
            if (it?.uuid == episodeUuid && it.source == source) it else Session(episodeUuid, source)
        }
    }

    fun onMinusPodDurationAvailable(episodeUuid: String, durationMs: Long) {
        if (durationMs > 0) updateSession(episodeUuid) { it.copy(durationMs = durationMs) }
    }

    fun onMinusPodNativeChapters(episodeUuid: String, chapters: Chapters) {
        if (chapters.isNotEmpty()) updateSession(episodeUuid) { it.copy(native = chapters) }
    }

    private fun updateSession(episodeUuid: String, change: (Session) -> Session) {
        session.update { if (it?.uuid == episodeUuid && it.source.isMinusPod) change(it) else it }
    }

    // Negative IDs distinguish cut chapters even if playback changes between a tap and its dispatch.
    // Only the positive uiIndex is shown. Publisher indices and synced selections remain untouched.
    @Synchronized
    fun selectChapter(episodeUuid: String, index: Int, select: Boolean): Boolean {
        if (index >= 0) return false
        val skipped = preferences.skippedMinusPodChapters(episodeUuid)
        preferences.setSkippedMinusPodChapters(episodeUuid, if (select) skipped - index else skipped + index)
        selectionVersion.update { it + 1 }
        return true
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    fun observeWithFallback(episodeUuid: String, publisherChapters: Flow<Chapters>): Flow<Chapters> {
        if (appPlatform != AppPlatform.Phone) return publisherChapters
        val active = session.map { it?.takeIf { current -> current.uuid == episodeUuid } }.distinctUntilChanged()
        val source = combine(
            episodeManager.findEpisodeByUuidFlow(episodeUuid),
            active.map { it?.source }.distinctUntilChanged(),
            preferences.changes.map { preferences.getMinusPodConfig() }.distinctUntilChanged(),
        ) { episode, playing, config ->
            val path = episode.downloadedFilePath?.takeIf { episode.isDownloaded && isMinusPodDownload(episodeUuid, it) }
            // Cast and publisher fallback override even an existing cut download.
            val audio = playing ?: Source(path != null, path)
            val podcast = (episode as? PodcastEpisode)?.takeIf { it.isAudio && audio.isMinusPod }
            Inputs(podcast, audio, config)
        }.distinctUntilChangedBy { it.key }

        return source.flatMapLatest { inputs ->
            val episode = inputs.episode ?: return@flatMapLatest publisherChapters
            val skipped = selectionVersion.map { preferences.skippedMinusPodChapters(episodeUuid) }
            val matching = active.filter { it == null || it.source == inputs.source }
            combine(load(episode, inputs), matching, skipped) { payload, current, deselected ->
                val duration = current?.durationMs ?: payload?.durationMs
                val rows = payload?.chapters?.mapIndexed { index, row ->
                    Chapter(
                        title = row.title.orEmpty(),
                        startTime = row.startTime.seconds,
                        endTime = row.endTime?.seconds ?: Duration.ZERO,
                        url = row.url?.toHttpUrlOrNull(),
                        imagePath = row.image,
                        index = index,
                        uiIndex = index + 1,
                        origin = ChapterOrigin.PodcastIndex,
                    )
                } ?: current?.native.orEmpty()
                render(rows, duration, episode.durationMs.toLong(), deselected)
            }
        }.distinctUntilChanged()
    }

    private fun render(rows: List<Chapter>, durationMs: Long?, fallbackMs: Long, skipped: Set<Int>): Chapters {
        val bound = durationMs?.takeIf { it > 0 }?.milliseconds
        val items = rows.filter { it.startTime >= Duration.ZERO && (bound == null || it.startTime < bound) }
            .sortedBy { it.startTime }
            .distinctBy { it.startTime }
        return Chapters(
            items.mapIndexedNotNull { index, chapter ->
                val start = if (index == 0) Duration.ZERO else chapter.startTime
                val limit = items.getOrNull(index + 1)?.startTime ?: bound
                val end = chapter.endTime.takeIf { it > start && (limit == null || it <= limit) }
                    ?: limit ?: fallbackMs.milliseconds
                if (end <= start) return@mapIndexedNotNull null
                val id = -(index + 1)
                chapter.copy(
                    startTime = start,
                    endTime = end,
                    index = id,
                    uiIndex = index + 1,
                    selected = id !in skipped,
                    origin = if (chapter.origin == ChapterOrigin.PodcastIndex) chapter.origin else ChapterOrigin.NativeMedia,
                )
            },
        )
    }

    suspend fun prefetchForDownload(episode: PodcastEpisode, file: File) = withContext(ioDispatcher) {
        val config = preferences.getMinusPodConfig()
        if (appPlatform != AppPlatform.Phone || !config.isConfigured || !episode.isAudio) return@withContext
        val payload = withTimeoutOrNull(5_000L) { fetch(episode) } ?: return@withContext
        if (preferences.getMinusPodConfig() == config) writeDownload(episode.uuid, file, payload)
    }

    private fun load(episode: PodcastEpisode, inputs: Inputs): Flow<CachedMinusPodChapters?> = flow {
        val file = inputs.source.downloadPath?.let(::File)
        val key = "${episode.uuid}|${inputs.config.normalizedBaseUrl}|${inputs.config.feedKey}".encodeUtf8().sha256().hex()
        if (file != null) {
            val cached = withContext(ioDispatcher) { readDownload(episode.uuid, file) }
            if (cached != null) {
                emit(cached)
                return@flow
            }
        } else {
            val cached = streamCache[key]
            if (cached != null && clockMs() - cached.time in 0L until 180_000L) {
                emit(cached.payload)
                return@flow
            }
        }
        emit(null)
        if (!inputs.config.isConfigured) return@flow
        val payload = withContext(ioDispatcher) {
            withTimeoutOrNull(10_000L) { fetch(episode) }
        } ?: return@flow
        if (preferences.getMinusPodConfig() != inputs.config) return@flow
        if (file == null) {
            streamCache.put(key, StreamEntry(clockMs(), payload))
        } else {
            withContext(ioDispatcher) { writeDownload(episode.uuid, file, payload) }
        }
        emit(payload)
    }

    private suspend fun fetch(episode: PodcastEpisode): CachedMinusPodChapters? {
        val resolved = resolver.resolveEpisodeChapters(episode) ?: return null
        val links = resolved.links.filter { it.mimeType in SUPPORTED_TYPES }.sortedBy { it.mimeType != SUPPORTED_TYPES.first() }
        for (link in links.take(4)) {
            try {
                val json = resolver.fetchChapters(link) ?: continue
                val rows = chaptersAdapter.fromJson(json)?.chapters.orEmpty()
                    .filter { it.useInTableOfContents != false && it.startTime.isFinite() && it.startTime >= 0 }
                    .map { it.copy(image = safeLink(it.image), url = safeLink(it.url)) }
                if (rows.isNotEmpty()) return CachedMinusPodChapters(resolved.durationMs, rows)
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                // Try the next format. Network errors can include the private feed key.
            }
        }
        return null
    }

    // MinusPod can append the feed key to artwork URLs. Never persist or share those URLs.
    private fun safeLink(value: String?): String? = value?.toHttpUrlOrNull()?.takeIf { url ->
        url.username.isEmpty() && url.password.isEmpty() && url.queryParameterNames.none { it.equals("key", true) }
    }?.toString()

    private fun cacheFile(uuid: String) = File(cacheDirectory, uuid.encodeUtf8().sha256().hex() + ".json")

    private fun readDownload(uuid: String, audio: File): CachedMinusPodChapters? = runCatching {
        val file = cacheFile(uuid)
        if (!file.isFile || !audio.isFile) return null
        diskAdapter.fromJson(file.readText())?.takeIf {
            it.length == audio.length() && it.modified == audio.lastModified() && it.chapters.isNotEmpty()
        }?.also { file.setLastModified(clockMs()) }
    }.getOrNull()

    @Synchronized
    private fun writeDownload(uuid: String, audio: File, payload: CachedMinusPodChapters) {
        try {
            if (!audio.isFile || (!cacheDirectory.isDirectory && !cacheDirectory.mkdirs())) return
            val file = cacheFile(uuid)
            val temp = File(cacheDirectory, "${file.name}.tmp")
            try {
                temp.writeText(diskAdapter.toJson(payload.copy(length = audio.length(), modified = audio.lastModified())))
                if (!temp.renameTo(file)) return
            } finally {
                temp.delete()
            }
            val files = cacheDirectory.listFiles { f -> f.extension == "json" } ?: return
            if (files.size > 200) files.sortedBy { it.lastModified() }.take(files.size - 200).forEach { it.delete() }
        } catch (_: IOException) {
            // A cache failure must not fail audio playback or download.
        }
    }

    private data class Source(val isMinusPod: Boolean, val downloadPath: String?)
    private data class Session(
        val uuid: String,
        val source: Source,
        val durationMs: Long? = null,
        val native: Chapters = Chapters(),
    )

    private data class Inputs(val episode: PodcastEpisode?, val source: Source, val config: MinusPodConfig) {
        val key = Triple(source, episode?.durationMs, config)
    }

    private data class StreamEntry(val time: Long, val payload: CachedMinusPodChapters)

    private companion object {
        val SUPPORTED_TYPES = listOf("application/json+chapters", "application/json", "application/chapters+json")
    }
}

@JsonClass(generateAdapter = true)
internal data class CachedMinusPodChapters(
    val durationMs: Long?,
    val chapters: List<ShowNotesChapter>,
    val length: Long = 0L,
    val modified: Long = 0L,
)
