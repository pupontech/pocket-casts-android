package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import au.com.shiftyjelly.pocketcasts.models.entity.BaseEpisode
import au.com.shiftyjelly.pocketcasts.models.entity.Podcast
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.repositories.podcast.PodcastManager
import au.com.shiftyjelly.pocketcasts.servers.di.Downloads
import dagger.Lazy
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicLong
import javax.inject.Inject
import javax.inject.Singleton
import javax.xml.parsers.DocumentBuilderFactory
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.abs
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import okhttp3.Call
import okhttp3.Callback
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import org.w3c.dom.Element
import timber.log.Timber

/**
 * Transparently resolves a Pocket Casts [PodcastEpisode] to its ad-free MinusPod enclosure URL
 * using MinusPod's key-gated OPML and RSS feeds.
 *
 * Always fails open (returns `null`) on network errors, timeouts, or unmatched/unprocessed episodes
 * so Pocket Casts seamlessly falls back to the original podcast audio without affecting playback
 * history, stats, or cloud sync.
 */
@Singleton
class MinusPodAudioResolver internal constructor(
    private val minusPodPreferences: MinusPodPreferences,
    private val findPodcastByUuid: suspend (String) -> Podcast?,
    internal val mediaClient: Lazy<Call.Factory>,
    private val clockMs: () -> Long,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) {
    @Inject
    constructor(
        minusPodPreferences: MinusPodPreferences,
        podcastManager: Lazy<PodcastManager>,
        @Downloads httpClient: Lazy<OkHttpClient>,
    ) : this(
        minusPodPreferences = minusPodPreferences,
        findPodcastByUuid = { uuid -> podcastManager.get().findPodcastByUuid(uuid) },
        mediaClient = Lazy { httpClient.get().newBuilder().followRedirects(false).build() },
        clockMs = System::currentTimeMillis,
        ioDispatcher = Dispatchers.IO,
    )

    data class MinusPodFeed(
        val title: String,
        val normalizedTitle: String,
        val feedUrl: String,
    )

    data class MinusPodItem(
        val title: String,
        val normalizedTitle: String,
        val guid: String?,
        val publishedMs: Long?,
        val enclosureUrl: String,
        val enclosureMimeType: String?,
        val transcripts: List<TranscriptLink> = emptyList(),
        val chapters: List<ChaptersLink> = emptyList(),
        val durationMs: Long? = null,
        val itunesTitle: String? = null,
        val normalizedItunesTitle: String? = null,
        val showNotes: String? = null,
    )

    data class TranscriptLink(val url: String, val mimeType: String)

    data class ChaptersLink(val url: String, val mimeType: String)

    data class ResolvedChapters(
        val links: List<ChaptersLink>,
        val durationMs: Long?,
    )

    data class ResolvedAudio(
        val url: String,
        val mimeType: String?,
    )

    sealed interface TestResult {
        data class Success(val feedCount: Int) : TestResult
        data object Failure : TestResult
    }

    private data class CachedOpml(
        val generation: Long,
        val cacheKey: String,
        val fetchedAtMs: Long,
        val feeds: List<MinusPodFeed>,
    )

    private data class CachedRss(
        val generation: Long,
        val fetchedAtMs: Long,
        val items: List<MinusPodItem>,
    )

    private val cacheGeneration = AtomicLong(0L)

    @Volatile
    private var opmlCache: CachedOpml? = null

    private val rssCache = ConcurrentHashMap<String, CachedRss>()
    private val inFlightOpml = ConcurrentHashMap<String, CompletableDeferred<List<MinusPodFeed>?>>()
    private val inFlightRss = ConcurrentHashMap<String, CompletableDeferred<List<MinusPodItem>?>>()

    fun clearCache() {
        cacheGeneration.incrementAndGet()
        opmlCache = null
        rssCache.clear()
        inFlightOpml.clear()
        inFlightRss.clear()
    }

    /** Resolves a usable MinusPod enclosure for playback or download. */
    suspend fun resolveEpisodeAudio(episode: BaseEpisode): ResolvedAudio? {
        if (episode !is PodcastEpisode || !episode.isAudio) return null
        val config = minusPodPreferences.getMinusPodConfig()
        if (!config.isConfigured) return null
        val podcast = findPodcastByUuid(episode.podcastUuid)
        return resolveAudio(podcast, episode)
    }

    /** Reads advertised transcripts without probing audio or starting a processing job. */
    suspend fun resolveEpisodeTranscripts(episode: BaseEpisode): List<TranscriptLink> {
        val (feedUrl, item) = matchEpisodeItem(episode) ?: return emptyList()
        return item.transcripts.mapNotNull { link ->
            feedUrl.resolveOnSameOrigin(link.url)?.let { link.copy(url = it.toString()) }
        }
    }

    /** Reads advertised same-origin Podcasting 2.0 chapter links without probing audio. */
    suspend fun resolveEpisodeChapters(episode: BaseEpisode): ResolvedChapters? {
        val (feedUrl, item) = matchEpisodeItem(episode) ?: return null
        val links = item.chapters.mapNotNull { link ->
            feedUrl.resolveOnSameOrigin(link.url)?.let { link.copy(url = it.toString()) }
        }
        if (links.isEmpty()) return null
        return ResolvedChapters(links = links, durationMs = item.durationMs)
    }

    /** Reads show notes from the matched MinusPod RSS item without probing audio. */
    suspend fun resolveEpisodeShowNotes(episode: BaseEpisode): String? {
        val (_, item) = matchEpisodeItem(episode) ?: return null
        return item.showNotes
    }

    internal suspend fun fetchTranscript(link: TranscriptLink): String? = withContext(ioDispatcher) {
        withTimeoutOrNull(RESOLVE_TIMEOUT_MS) { fetchText(link.url) }
    }

    internal suspend fun fetchChapters(link: ChaptersLink): String? = withContext(ioDispatcher) {
        withTimeoutOrNull(RESOLVE_TIMEOUT_MS) { fetchText(link.url) }
    }

    private suspend fun matchEpisodeItem(episode: BaseEpisode): Pair<HttpUrl, MinusPodItem>? {
        if (episode !is PodcastEpisode || !episode.isAudio) return null
        val config = minusPodPreferences.getMinusPodConfig()
        if (!config.isConfigured) return null
        return withTimeoutOrNull(RESOLVE_TIMEOUT_MS) {
            withContext(ioDispatcher) {
                try {
                    val podcast = findPodcastByUuid(episode.podcastUuid) ?: return@withContext null
                    val feeds = getFeeds(config) ?: return@withContext null
                    val feed = matchFeed(podcast.title, feeds) ?: return@withContext null
                    val feedUrl = config.normalizedBaseUrl.toHttpUrl().resolveOnSameOrigin(feed.feedUrl)
                        ?: return@withContext null
                    val items = getItems(feedUrl.toString()) ?: return@withContext null
                    val item = matchEpisode(episode, items) ?: return@withContext null
                    feedUrl to item
                } catch (e: CancellationException) {
                    throw e
                } catch (_: Exception) {
                    // URLs contain feed credentials; never log them or network exceptions.
                    null
                }
            }
        }
    }

    suspend fun resolveAudio(
        podcast: Podcast?,
        episode: PodcastEpisode,
    ): ResolvedAudio? {
        val config = minusPodPreferences.getMinusPodConfig()
        if (!config.isConfigured || podcast == null) return null

        return withTimeoutOrNull(RESOLVE_TIMEOUT_MS) {
            withContext(ioDispatcher) {
                try {
                    val feeds = getFeeds(config) ?: return@withContext null
                    val matchedFeed = matchFeed(podcast.title, feeds) ?: return@withContext null
                    val base = config.normalizedBaseUrl.toHttpUrl()
                    val feedUrl = base.resolveOnSameOrigin(matchedFeed.feedUrl) ?: return@withContext null
                    val items = getItems(feedUrl.toString()) ?: return@withContext null
                    val matchedItem = matchEpisode(episode, items) ?: return@withContext null
                    val audioUrl = feedUrl.resolveOnSameOrigin(matchedItem.enclosureUrl) ?: return@withContext null
                    if (!isAudioAvailable(audioUrl)) return@withContext null
                    ResolvedAudio(
                        url = audioUrl.toString(),
                        mimeType = matchedItem.enclosureMimeType,
                    )
                } catch (e: CancellationException) {
                    throw e
                } catch (_: Exception) {
                    Timber.d("MinusPod audio resolution failed; using publisher audio")
                    null
                }
            }
        }
    }

    suspend fun testConnection(config: MinusPodConfig): TestResult = withContext(ioDispatcher) {
        if (!MinusPodConfig.isValidBaseUrl(config.normalizedBaseUrl)) {
            return@withContext TestResult.Failure
        }
        if (config.feedKey.isBlank()) {
            return@withContext TestResult.Failure
        }
        val result = withTimeoutOrNull(RESOLVE_TIMEOUT_MS) {
            try {
                val xml = fetchText(buildOpmlUrl(config))
                    ?: return@withTimeoutOrNull TestResult.Failure
                val feeds = parseOpml(xml)
                TestResult.Success(feeds.size)
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                TestResult.Failure
            }
        }
        result ?: TestResult.Failure
    }

    private suspend fun getFeeds(config: MinusPodConfig): List<MinusPodFeed>? {
        val key = "${config.normalizedBaseUrl}|${config.feedKey}"
        while (true) {
            val now = clockMs()
            val gen = cacheGeneration.get()
            val cached = opmlCache
            if (cached != null && cached.generation == gen && cached.cacheKey == key && now - cached.fetchedAtMs < OPML_TTL_MS) {
                return cached.feeds
            }
            val flightKey = "$gen|$key"
            val deferred = CompletableDeferred<List<MinusPodFeed>?>()
            val existing = inFlightOpml.putIfAbsent(flightKey, deferred)
            if (existing != null) {
                try {
                    return existing.await()
                } catch (_: CancellationException) {
                    currentCoroutineContext().ensureActive()
                    if (existing.isCancelled) {
                        inFlightOpml.remove(flightKey, existing)
                    }
                    continue
                }
            }
            return try {
                val rechecked = opmlCache
                if (rechecked != null && rechecked.generation == gen && rechecked.cacheKey == key && clockMs() - rechecked.fetchedAtMs < OPML_TTL_MS) {
                    deferred.complete(rechecked.feeds)
                    return rechecked.feeds
                }
                val xml = fetchText(buildOpmlUrl(config))
                val feeds = xml?.let(::parseOpml)
                if (feeds != null && cacheGeneration.get() == gen) {
                    opmlCache = CachedOpml(generation = gen, cacheKey = key, fetchedAtMs = clockMs(), feeds = feeds)
                }
                deferred.complete(feeds)
                feeds
            } catch (error: CancellationException) {
                deferred.cancel(error)
                throw error
            } catch (error: Throwable) {
                deferred.completeExceptionally(error)
                throw error
            } finally {
                inFlightOpml.remove(flightKey, deferred)
            }
        }
    }

    private suspend fun getItems(feedUrl: String): List<MinusPodItem>? {
        while (true) {
            val now = clockMs()
            val gen = cacheGeneration.get()
            val cached = rssCache[feedUrl]
            if (cached != null && cached.generation == gen && now - cached.fetchedAtMs < RSS_TTL_MS) {
                return cached.items
            }
            val flightKey = "$gen|$feedUrl"
            val deferred = CompletableDeferred<List<MinusPodItem>?>()
            val existing = inFlightRss.putIfAbsent(flightKey, deferred)
            if (existing != null) {
                try {
                    return existing.await()
                } catch (_: CancellationException) {
                    currentCoroutineContext().ensureActive()
                    if (existing.isCancelled) {
                        inFlightRss.remove(flightKey, existing)
                    }
                    continue
                }
            }
            return try {
                val rechecked = rssCache[feedUrl]
                if (rechecked != null && rechecked.generation == gen && clockMs() - rechecked.fetchedAtMs < RSS_TTL_MS) {
                    deferred.complete(rechecked.items)
                    return rechecked.items
                }
                val xml = fetchText(feedUrl)
                val items = xml?.let(::parseRss)
                if (items != null && cacheGeneration.get() == gen) {
                    rssCache[feedUrl] = CachedRss(generation = gen, fetchedAtMs = clockMs(), items = items)
                }
                deferred.complete(items)
                items
            } catch (error: CancellationException) {
                deferred.cancel(error)
                throw error
            } catch (error: Throwable) {
                deferred.completeExceptionally(error)
                throw error
            } finally {
                inFlightRss.remove(flightKey, deferred)
            }
        }
    }

    private suspend fun fetchText(url: String): String? = execute(Request.Builder().url(url).build()) { response ->
        if (response.isSuccessful) {
            readBoundedUtf8(response.body.byteStream(), MAX_XML_BYTES)
        } else {
            null
        }
    }

    // The modified RSS can include unprocessed episodes with a publisher-supplied byte length.
    // A ranged GET checks actual availability without buffering the enclosure or following passthrough redirects.
    private suspend fun isAudioAvailable(url: HttpUrl): Boolean = execute(Request.Builder().url(url).header("Range", "bytes=0-0").build()) { response ->
        response.isSuccessful && response.header("Content-Type")?.startsWith("audio/", ignoreCase = true) == true
    }

    private suspend fun <T> execute(request: Request, readResponse: (Response) -> T): T {
        val call = mediaClient.get().newCall(request)
        return suspendCancellableCoroutine { continuation ->
            continuation.invokeOnCancellation { call.cancel() }
            call.enqueue(
                object : Callback {
                    override fun onFailure(call: Call, e: IOException) {
                        if (continuation.isActive) {
                            continuation.resumeWithException(e)
                        }
                    }

                    override fun onResponse(call: Call, response: Response) {
                        response.use {
                            try {
                                val result = readResponse(it)
                                if (continuation.isActive) continuation.resume(result)
                            } catch (e: IOException) {
                                if (continuation.isActive) continuation.resumeWithException(e)
                            }
                        }
                    }
                },
            )
        }
    }

    private fun HttpUrl.resolveOnSameOrigin(value: String): HttpUrl? = resolve(value)?.takeIf {
        it.scheme == scheme && it.host == host && it.port == port &&
            it.username.isEmpty() && it.password.isEmpty() && it.fragment == null
    }

    companion object {
        private const val PODCAST_INDEX_NAMESPACE = "https://podcastindex.org/namespace/1.0"
        private const val CONTENT_NAMESPACE = "http://purl.org/rss/1.0/modules/content"
        private const val ITUNES_NAMESPACE_HTTP = "http://www.itunes.com/dtds/podcast-1.0.dtd"
        private const val ITUNES_NAMESPACE_HTTPS = "https://www.itunes.com/dtds/podcast-1.0.dtd"
        private const val DEFAULT_CHAPTERS_MIME_TYPE = "application/json+chapters"
        private const val RESOLVE_TIMEOUT_MS = 15_000L
        private const val OPML_TTL_MS = 10 * 60 * 1_000L
        private const val RSS_TTL_MS = 3 * 60 * 1_000L
        private const val PUB_DATE_TOLERANCE_MS = 36 * 60 * 60 * 1_000L
        internal const val MAX_XML_BYTES = 8 * 1024 * 1024

        private val TITLE_NON_ALNUM = Regex("[^\\p{L}\\p{M}\\p{N}]+")
        private val TRAILING_PODCAST_SUFFIX = Regex("\\s+(podcast|show|audio)$")
        private val DOCTYPE_OR_ENTITY_PATTERN = Regex("<!\\s*(DOCTYPE|ENTITY)\\b", RegexOption.IGNORE_CASE)
        private val RSS_DATE_PATTERNS = listOf(
            "EEE, dd MMM yyyy HH:mm:ss Z",
            "EEE, d MMM yyyy HH:mm:ss Z",
            "EEE, dd MMM yyyy HH:mm:ss zzz",
            "EEE, d MMM yyyy HH:mm:ss zzz",
            "yyyy-MM-dd'T'HH:mm:ssXXX",
            "yyyy-MM-dd'T'HH:mm:ss'Z'",
        )

        private val SUPPORTED_AUDIO_MIME_ALIASES = mapOf(
            "audio/mpeg" to "audio/mpeg",
            "audio/mp3" to "audio/mpeg",
            "audio/mp4" to "audio/mp4",
            "audio/x-m4a" to "audio/mp4",
            "audio/m4a" to "audio/mp4",
            "audio/aac" to "audio/aac",
            "audio/ogg" to "audio/ogg",
            "audio/opus" to "audio/opus",
            "audio/flac" to "audio/flac",
            "audio/wav" to "audio/wav",
            "audio/x-wav" to "audio/wav",
            "audio/webm" to "audio/webm",
        )

        internal fun normalizeMimeType(raw: String?): String? {
            val cleaned = raw?.substringBefore(';')?.trim()?.lowercase(Locale.US).orEmpty()
            if (cleaned.isEmpty()) return null
            return SUPPORTED_AUDIO_MIME_ALIASES[cleaned]
        }

        internal fun buildOpmlUrl(config: MinusPodConfig): String {
            return config.normalizedBaseUrl.toHttpUrl().newBuilder()
                .addPathSegments("opml/modified.opml")
                .addQueryParameter("key", config.feedKey.trim())
                .build()
                .toString()
        }

        internal fun normalizeTitle(raw: String): String {
            return raw
                .lowercase(Locale.US)
                .replace('\u2019', '\'')
                .replace('\u2018', '\'')
                .replace('\u201c', '"')
                .replace('\u201d', '"')
                .replace("&amp;", " and ")
                .replace("&", " and ")
                .replace(TITLE_NON_ALNUM, " ")
                .trim()
        }

        internal fun matchFeed(podcastTitle: String, feeds: List<MinusPodFeed>): MinusPodFeed? {
            val target = normalizeTitle(podcastTitle)
            if (target.isEmpty()) return null
            val targetTrimmed = target.replace(TRAILING_PODCAST_SUFFIX, "").trim()

            // 1. Exact normalized match
            feeds.firstOrNull { it.normalizedTitle == target }?.let { return it }

            // 2. Exact match after stripping common "(Audio)" / "Podcast" suffixes
            feeds.firstOrNull { feed ->
                val feedTrimmed = feed.normalizedTitle.replace(TRAILING_PODCAST_SUFFIX, "").trim()
                feedTrimmed.isNotEmpty() && (feedTrimmed == targetTrimmed || feedTrimmed == target || feed.normalizedTitle == targetTrimmed)
            }?.let { return it }

            // 3. Prefix match for extended Pocket Casts titles like "Pivot with Kara Swisher..."
            val prefixCandidates = feeds.filter { feed ->
                val feedTrimmed = feed.normalizedTitle.replace(TRAILING_PODCAST_SUFFIX, "").trim()
                feedTrimmed.length >= 4 && (
                    target.startsWith("$feedTrimmed ") ||
                        feed.normalizedTitle.startsWith("$targetTrimmed ")
                    )
            }
            if (prefixCandidates.isNotEmpty()) {
                return prefixCandidates.maxByOrNull { it.normalizedTitle.length }
            }

            return null
        }

        internal fun matchEpisode(episode: PodcastEpisode, items: List<MinusPodItem>): MinusPodItem? {
            val targetTitle = normalizeTitle(episode.title)
            if (targetTitle.isEmpty()) return null

            // 1. Exact normalized title match. Pocket Casts stores the short <itunes:title>
            // (e.g. ATP episode 723 "The Musicians Are Hungry") while MinusPod serves <title>.
            val exactMatches = items.filter {
                it.normalizedTitle == targetTitle || it.normalizedItunesTitle == targetTitle
            }
            val episodePubMs = episode.publishedDate.time
            if (exactMatches.isNotEmpty()) {
                val nearby = exactMatches.filter {
                    it.publishedMs?.let { publishedMs -> abs(publishedMs - episodePubMs) <= PUB_DATE_TOLERANCE_MS } == true
                }
                return nearby.singleOrNull() ?: exactMatches.singleOrNull()?.takeIf { it.publishedMs == null }
            }

            // 2. Fuzzy token overlap within 36 hours of publish date
            val targetTokens = targetTitle.split(' ').filter { it.length >= 2 }.toSet()
            if (targetTokens.isEmpty()) return null
            var bestItem: MinusPodItem? = null
            var bestScore = 0.0
            for (item in items) {
                val itemPubMs = item.publishedMs
                if (itemPubMs == null || abs(itemPubMs - episodePubMs) > PUB_DATE_TOLERANCE_MS) {
                    continue
                }
                val jaccard = listOfNotNull(item.normalizedTitle, item.normalizedItunesTitle).maxOfOrNull { itemTitle ->
                    val itemTokens = itemTitle.split(' ').filter { it.length >= 2 }.toSet()
                    if (itemTokens.isEmpty()) {
                        0.0
                    } else {
                        val intersection = targetTokens.intersect(itemTokens).size
                        val union = targetTokens.union(itemTokens).size
                        intersection.toDouble() / union.toDouble()
                    }
                } ?: 0.0
                if (jaccard >= 0.65 && jaccard > bestScore) {
                    bestScore = jaccard
                    bestItem = item
                }
            }
            return bestItem
        }

        internal fun parseOpml(xml: String): List<MinusPodFeed> {
            rejectUnsafeXml(xml)
            val doc = newSafeDocumentBuilder().parse(ByteArrayInputStream(xml.toByteArray(Charsets.UTF_8)))
            val outlines = doc.getElementsByTagName("outline")
            val result = ArrayList<MinusPodFeed>(outlines.length)
            for (i in 0 until outlines.length) {
                val node = outlines.item(i) as? Element ?: continue
                val url = node.getAttribute("xmlUrl").trim()
                if (url.isEmpty()) continue
                val title = node.getAttribute("title").ifBlank { node.getAttribute("text") }.trim()
                if (title.isEmpty()) continue
                result += MinusPodFeed(
                    title = title,
                    normalizedTitle = normalizeTitle(title),
                    feedUrl = url,
                )
            }
            return result
        }

        internal fun parseRss(xml: String): List<MinusPodItem> {
            rejectUnsafeXml(xml)
            val doc = newSafeDocumentBuilder().parse(ByteArrayInputStream(xml.toByteArray(Charsets.UTF_8)))
            val items = doc.getElementsByTagName("item")
            val result = ArrayList<MinusPodItem>(items.length)
            for (i in 0 until items.length) {
                val item = items.item(i) as? Element ?: continue
                val title = firstChildText(item, "title")?.trim().orEmpty()
                if (title.isEmpty()) continue
                val enclosure = firstChildElement(item, "enclosure") ?: continue
                val enclosureUrl = enclosure.getAttribute("url").trim()
                if (enclosureUrl.isEmpty()) continue
                val enclosureMimeType = normalizeMimeType(enclosure.getAttribute("type"))
                val guid = firstChildText(item, "guid")?.trim()?.takeIf { it.isNotEmpty() }
                val pubDate = firstChildText(item, "pubDate")?.trim()?.let(::parseRssDateMs)
                val transcripts = mutableListOf<TranscriptLink>()
                val chapters = mutableListOf<ChaptersLink>()
                var durationMs: Long? = null
                var itunesTitle: String? = null
                var contentEncoded: String? = null
                var itunesSummary: String? = null
                val description = firstChildText(item, "description")?.trim()?.takeIf { it.isNotEmpty() }
                val children = item.childNodes
                for (index in 0 until children.length) {
                    val child = children.item(index) as? Element ?: continue
                    val namespace = child.namespaceURI?.trimEnd('/')
                    when {
                        namespace == PODCAST_INDEX_NAMESPACE && child.localName == "transcript" -> {
                            val url = child.getAttribute("url").trim()
                            val type = child.getAttribute("type").substringBefore(';').trim().lowercase(Locale.ROOT)
                            if (url.isNotEmpty() && type.isNotEmpty()) transcripts += TranscriptLink(url, type)
                        }

                        namespace == PODCAST_INDEX_NAMESPACE && child.localName == "chapters" -> {
                            val url = child.getAttribute("url").trim()
                            val type = child.getAttribute("type")
                                .substringBefore(';')
                                .trim()
                                .lowercase(Locale.ROOT)
                                .ifEmpty { DEFAULT_CHAPTERS_MIME_TYPE }
                            if (url.isNotEmpty()) chapters += ChaptersLink(url, type)
                        }

                        durationMs == null && isItunesDuration(child, namespace) -> {
                            durationMs = parseItunesDurationMs(child.textContent.orEmpty())
                        }

                        itunesTitle == null && isItunesTitle(child, namespace) -> {
                            itunesTitle = child.textContent?.trim()?.takeIf { it.isNotEmpty() }
                        }

                        contentEncoded == null && isContentEncoded(child, namespace) -> {
                            contentEncoded = child.textContent?.trim()?.takeIf { it.isNotEmpty() }
                        }

                        itunesSummary == null && isItunesSummary(child, namespace) -> {
                            itunesSummary = child.textContent?.trim()?.takeIf { it.isNotEmpty() }
                        }
                    }
                }
                result += MinusPodItem(
                    title = title,
                    normalizedTitle = normalizeTitle(title),
                    guid = guid,
                    publishedMs = pubDate,
                    enclosureUrl = enclosureUrl,
                    enclosureMimeType = enclosureMimeType,
                    transcripts = transcripts,
                    chapters = chapters,
                    durationMs = durationMs,
                    itunesTitle = itunesTitle,
                    normalizedItunesTitle = itunesTitle?.let(::normalizeTitle),
                    showNotes = contentEncoded ?: description ?: itunesSummary,
                )
            }
            return result
        }

        private fun rejectUnsafeXml(xml: String) {
            if (DOCTYPE_OR_ENTITY_PATTERN.containsMatchIn(xml)) {
                throw SecurityException("XML DOCTYPE/ENTITY declarations are not allowed")
            }
        }

        private fun readBoundedUtf8(input: java.io.InputStream, maxBytes: Int): String {
            val out = ByteArrayOutputStream()
            val buffer = ByteArray(8192)
            var total = 0
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                total += read
                if (total > maxBytes) {
                    throw IOException("MinusPod XML response exceeded $maxBytes bytes")
                }
                out.write(buffer, 0, read)
            }
            return out.toString(Charsets.UTF_8.name())
        }

        private fun newSafeDocumentBuilder() = DocumentBuilderFactory.newInstance().apply {
            isNamespaceAware = true
            isExpandEntityReferences = false
            runCatching { setFeature("http://apache.org/xml/features/disallow-doctype-decl", true) }
            runCatching { setFeature("http://xml.org/sax/features/external-general-entities", false) }
            runCatching { setFeature("http://xml.org/sax/features/external-parameter-entities", false) }
            runCatching { setFeature("http://apache.org/xml/features/nonvalidating/load-external-dtd", false) }
        }.newDocumentBuilder()

        private fun firstChildElement(parent: Element, tagName: String): Element? {
            val children = parent.childNodes
            for (i in 0 until children.length) {
                val child = children.item(i) as? Element ?: continue
                if (child.tagName.equals(tagName, ignoreCase = true)) return child
            }
            return null
        }

        private fun firstChildText(parent: Element, tagName: String): String? {
            return firstChildElement(parent, tagName)?.textContent
        }

        private fun isItunesDuration(element: Element, namespace: String?): Boolean {
            if (element.localName.equals("duration", ignoreCase = true) &&
                (namespace == ITUNES_NAMESPACE_HTTP || namespace == ITUNES_NAMESPACE_HTTPS)
            ) {
                return true
            }
            return element.tagName.equals("itunes:duration", ignoreCase = true)
        }

        private fun isItunesTitle(element: Element, namespace: String?): Boolean {
            if (element.localName.equals("title", ignoreCase = true) &&
                (namespace == ITUNES_NAMESPACE_HTTP || namespace == ITUNES_NAMESPACE_HTTPS)
            ) {
                return true
            }
            return element.tagName.equals("itunes:title", ignoreCase = true)
        }

        private fun isContentEncoded(element: Element, namespace: String?): Boolean {
            if (element.localName.equals("encoded", ignoreCase = true) &&
                namespace == CONTENT_NAMESPACE
            ) {
                return true
            }
            return element.tagName.equals("content:encoded", ignoreCase = true)
        }

        private fun isItunesSummary(element: Element, namespace: String?): Boolean {
            if (element.localName.equals("summary", ignoreCase = true) &&
                (namespace == ITUNES_NAMESPACE_HTTP || namespace == ITUNES_NAMESPACE_HTTPS)
            ) {
                return true
            }
            return element.tagName.equals("itunes:summary", ignoreCase = true)
        }

        internal fun parseItunesDurationMs(raw: String): Long? {
            val trimmed = raw.trim()
            if (trimmed.isEmpty()) return null
            val parts = trimmed.split(':')
            val seconds = when (parts.size) {
                1 -> parts[0].toDoubleOrNull()

                2 -> {
                    val m = parts[0].toLongOrNull() ?: return null
                    val s = parts[1].toDoubleOrNull() ?: return null
                    if (m < 0 || s < 0.0) return null
                    m * 60.0 + s
                }

                3 -> {
                    val h = parts[0].toLongOrNull() ?: return null
                    val m = parts[1].toLongOrNull() ?: return null
                    val s = parts[2].toDoubleOrNull() ?: return null
                    if (h < 0 || m < 0 || s < 0.0) return null
                    h * 3600.0 + m * 60.0 + s
                }

                else -> null
            } ?: return null
            if (!seconds.isFinite() || seconds <= 0.0) return null
            return (seconds * 1000.0).toLong().takeIf { it > 0L }
        }

        private fun parseRssDateMs(raw: String): Long? {
            for (pattern in RSS_DATE_PATTERNS) {
                val parsed: Date? = runCatching {
                    SimpleDateFormat(pattern, Locale.US).parse(raw)
                }.getOrNull()
                if (parsed != null) return parsed.time
            }
            return null
        }
    }
}
