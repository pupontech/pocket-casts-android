package au.com.shiftyjelly.pocketcasts.repositories.adskipping.minuspod

import au.com.shiftyjelly.pocketcasts.models.entity.Podcast
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipPreferences
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.MinusPodConfig
import au.com.shiftyjelly.pocketcasts.servers.di.Downloads
import dagger.Lazy
import java.io.ByteArrayInputStream
import java.net.URLEncoder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import javax.inject.Inject
import javax.inject.Singleton
import javax.xml.parsers.DocumentBuilderFactory
import kotlin.math.abs
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import okhttp3.Call
import okhttp3.Request
import org.w3c.dom.Element
import timber.log.Timber

/**
 * Transparently resolves a Pocket Casts [PodcastEpisode] to its ad-free MinusPod enclosure URL
 * using MinusPod's public, key-gated OPML and RSS feeds.
 *
 * Always fails open (returns `null`) on network errors, timeouts, or unmatched/unprocessed episodes
 * so Pocket Casts seamlessly falls back to the original podcast audio without affecting playback
 * history, stats, or cloud sync.
 */
@Singleton
class MinusPodAudioResolver internal constructor(
    private val adSkipPreferences: AdSkipPreferences,
    private val httpClient: () -> Call.Factory,
    private val clockMs: () -> Long,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) {
    @Inject
    constructor(
        adSkipPreferences: AdSkipPreferences,
        @Downloads httpClient: Lazy<Call.Factory>,
    ) : this(
        adSkipPreferences = adSkipPreferences,
        httpClient = { httpClient.get() },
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
        val enclosureLength: Long?,
    ) {
        val isProcessed: Boolean
            get() = (enclosureLength ?: 0L) > 0L
    }

    sealed interface TestResult {
        data class Success(val feedCount: Int) : TestResult
        data class Failure(val message: String) : TestResult
    }

    private data class CachedOpml(
        val cacheKey: String,
        val fetchedAtMs: Long,
        val feeds: List<MinusPodFeed>,
    )

    private data class CachedRss(
        val fetchedAtMs: Long,
        val items: List<MinusPodItem>,
    )

    @Volatile
    private var opmlCache: CachedOpml? = null

    private val rssCache = ConcurrentHashMap<String, CachedRss>()

    fun clearCache() {
        opmlCache = null
        rssCache.clear()
    }

    suspend fun resolveAudioUrl(
        podcast: Podcast?,
        episode: PodcastEpisode,
    ): String? {
        val config = adSkipPreferences.getMinusPodConfig()
        if (!config.isConfigured || podcast == null) return null

        return withTimeoutOrNull(RESOLVE_TIMEOUT_MS) {
            withContext(ioDispatcher) {
                try {
                    val feeds = getFeeds(config) ?: return@withContext null
                    val matchedFeed = matchFeed(podcast.title, feeds) ?: return@withContext null
                    val items = getItems(matchedFeed.feedUrl) ?: return@withContext null
                    val matchedItem = matchEpisode(episode, items) ?: return@withContext null
                    if (config.onlyProcessed && !matchedItem.isProcessed) {
                        Timber.d("MinusPod episode not yet processed for '%s' / '%s'; using original audio", podcast.title, episode.title)
                        return@withContext null
                    }
                    Timber.i("MinusPod resolved ad-free audio for '%s' / '%s'", podcast.title, episode.title)
                    matchedItem.enclosureUrl
                } catch (e: Exception) {
                    Timber.w(e, "MinusPod audio resolution failed for '%s'; falling back to original URL", episode.title)
                    null
                }
            }
        }
    }

    suspend fun testConnection(config: MinusPodConfig): TestResult = withContext(ioDispatcher) {
        if (!MinusPodConfig.isValidBaseUrl(config.normalizedBaseUrl)) {
            return@withContext TestResult.Failure("Enter a valid http:// or https:// MinusPod URL")
        }
        if (config.feedKey.isBlank()) {
            return@withContext TestResult.Failure("Enter your MinusPod feed key")
        }
        try {
            val xml = fetchText(buildOpmlUrl(config))
                ?: return@withContext TestResult.Failure("Empty response from MinusPod")
            val feeds = parseOpml(xml)
            opmlCache = CachedOpml(
                cacheKey = "${config.normalizedBaseUrl}|${config.feedKey.trim()}",
                fetchedAtMs = clockMs(),
                feeds = feeds,
            )
            TestResult.Success(feeds.size)
        } catch (e: Exception) {
            TestResult.Failure(e.message ?: "Connection failed")
        }
    }

    private fun getFeeds(config: MinusPodConfig): List<MinusPodFeed>? {
        val cacheKey = "${config.normalizedBaseUrl}|${config.feedKey.trim()}"
        val now = clockMs()
        val cached = opmlCache
        if (cached != null && cached.cacheKey == cacheKey && (now - cached.fetchedAtMs) < OPML_TTL_MS) {
            return cached.feeds
        }
        val xml = fetchText(buildOpmlUrl(config)) ?: return cached?.takeIf { it.cacheKey == cacheKey }?.feeds
        val parsed = parseOpml(xml)
        opmlCache = CachedOpml(cacheKey = cacheKey, fetchedAtMs = now, feeds = parsed)
        return parsed
    }

    private fun getItems(feedUrl: String): List<MinusPodItem>? {
        val now = clockMs()
        val cached = rssCache[feedUrl]
        if (cached != null && (now - cached.fetchedAtMs) < RSS_TTL_MS) {
            return cached.items
        }
        val xml = fetchText(feedUrl) ?: return cached?.items
        val parsed = parseRss(xml)
        rssCache[feedUrl] = CachedRss(fetchedAtMs = now, items = parsed)
        return parsed
    }

    private fun fetchText(url: String): String? {
        val request = Request.Builder()
            .url(url)
            .header("User-Agent", USER_AGENT)
            .get()
            .build()
        httpClient().newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                throw IllegalStateException("HTTP ${response.code} from MinusPod")
            }
            return response.body.string()
        }
    }

    private fun buildOpmlUrl(config: MinusPodConfig): String {
        val encodedKey = URLEncoder.encode(config.feedKey.trim(), "UTF-8")
        return "${config.normalizedBaseUrl}/opml/modified.opml?key=$encodedKey"
    }

    internal companion object {
        private const val USER_AGENT = "Pocket Casts"
        private const val RESOLVE_TIMEOUT_MS = 8_000L
        private const val OPML_TTL_MS = 15 * 60 * 1000L
        private const val RSS_TTL_MS = 5 * 60 * 1000L
        private const val PUB_DATE_TOLERANCE_MS = 36 * 60 * 60 * 1000L

        private val TRAILING_NOISE_REGEX = Regex("\\b(podcast|show|network|audio|video|sd video|hd video)\\b")
        private val NON_ALNUM_REGEX = Regex("[^a-z0-9]+")

        private val RSS_DATE_PATTERNS = listOf(
            "EEE, dd MMM yyyy HH:mm:ss Z",
            "EEE, dd MMM yyyy HH:mm:ss z",
            "dd MMM yyyy HH:mm:ss Z",
        )

        internal fun normalizeTitle(raw: String): String {
            val asciiQuotes = raw
                .replace('\u2019', '\'')
                .replace('\u2018', '\'')
                .replace('\u201C', '"')
                .replace('\u201D', '"')
                .replace('\u2013', '-')
                .replace('\u2014', '-')
                .lowercase(Locale.US)
            return NON_ALNUM_REGEX.replace(asciiQuotes, " ").trim()
        }

        private fun stripFeedNoise(normalized: String): String {
            return TRAILING_NOISE_REGEX.replace(normalized, " ")
                .replace(Regex("\\s+"), " ")
                .trim()
        }

        internal fun matchFeed(podcastTitle: String, feeds: List<MinusPodFeed>): MinusPodFeed? {
            val target = normalizeTitle(podcastTitle)
            if (target.isEmpty()) return null

            // 1. Exact normalized title match
            feeds.firstOrNull { it.normalizedTitle == target }?.let { return it }

            // 2. Match ignoring common suffixes like "podcast", "audio", "network"
            val strippedTarget = stripFeedNoise(target)
            if (strippedTarget.isNotEmpty()) {
                val strippedMatches = feeds.filter { stripFeedNoise(it.normalizedTitle) == strippedTarget }
                if (strippedMatches.size == 1) return strippedMatches.first()
            }

            // 3. Unambiguous prefix/containment match for titles like "Pivot" vs "Pivot with Kara Swisher..."
            if (strippedTarget.length >= 5) {
                val containsMatches = feeds.filter { feed ->
                    val candidate = stripFeedNoise(feed.normalizedTitle)
                    candidate.length >= 5 && (candidate.startsWith("$strippedTarget ") || strippedTarget.startsWith("$candidate "))
                }
                if (containsMatches.size == 1) return containsMatches.first()
            }

            return null
        }

        internal fun matchEpisode(episode: PodcastEpisode, items: List<MinusPodItem>): MinusPodItem? {
            val targetTitle = normalizeTitle(episode.title)
            if (targetTitle.isEmpty()) return null

            // 1. Exact normalized title match
            items.firstOrNull { it.normalizedTitle == targetTitle }?.let { return it }

            // 2. Fuzzy token overlap within 36 hours of publish date
            val targetTokens = targetTitle.split(' ').filter { it.length >= 2 }.toSet()
            if (targetTokens.isEmpty()) return null
            val episodePubMs = episode.publishedDate.time

            var bestItem: MinusPodItem? = null
            var bestScore = 0.0
            for (item in items) {
                val itemPubMs = item.publishedMs
                if (itemPubMs != null && abs(itemPubMs - episodePubMs) > PUB_DATE_TOLERANCE_MS) {
                    continue
                }
                val itemTokens = item.normalizedTitle.split(' ').filter { it.length >= 2 }.toSet()
                if (itemTokens.isEmpty()) continue
                val intersection = targetTokens.intersect(itemTokens).size
                val union = targetTokens.union(itemTokens).size
                val jaccard = intersection.toDouble() / union.toDouble()
                if (jaccard >= 0.65 && jaccard > bestScore) {
                    bestScore = jaccard
                    bestItem = item
                }
            }
            return bestItem
        }

        internal fun parseOpml(xml: String): List<MinusPodFeed> {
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
                val enclosureLength = enclosure.getAttribute("length").trim().toLongOrNull()
                val guid = firstChildText(item, "guid")?.trim()?.takeIf { it.isNotEmpty() }
                val pubDate = firstChildText(item, "pubDate")?.trim()?.let(::parseRssDateMs)
                result += MinusPodItem(
                    title = title,
                    normalizedTitle = normalizeTitle(title),
                    guid = guid,
                    publishedMs = pubDate,
                    enclosureUrl = enclosureUrl,
                    enclosureLength = enclosureLength,
                )
            }
            return result
        }

        private fun newSafeDocumentBuilder() = DocumentBuilderFactory.newInstance().apply {
            isNamespaceAware = false
            runCatching { setFeature("http://apache.org/xml/features/disallow-doctype-decl", true) }
            runCatching { setFeature("http://xml.org/sax/features/external-general-entities", false) }
            runCatching { setFeature("http://xml.org/sax/features/external-parameter-entities", false) }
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
