package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import au.com.shiftyjelly.pocketcasts.models.entity.Podcast
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import dagger.Lazy
import java.time.Instant
import java.util.Date
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import okhttp3.Call
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.mockito.kotlin.mock
import org.mockito.kotlin.whenever

class MinusPodAudioResolverTest {

    private val sampleOpml = """
        <?xml version="1.0" encoding="UTF-8"?>
        <opml version="2.0">
          <head><title>MinusPod Feeds</title></head>
          <body>
            <outline type="rss" text="Pivot" title="Pivot" xmlUrl="https://minuspod.example.com/pivot?key=secret123" />
            <outline type="rss" text="Upgrade" title="Upgrade" xmlUrl="https://minuspod.example.com/upgrade?key=secret123" />
            <outline type="rss" text="Windows Weekly (Audio)" title="Windows Weekly (Audio)" xmlUrl="https://minuspod.example.com/windows-weekly-audio?key=secret123" />
          </body>
        </opml>
    """.trimIndent()

    private val samplePivotRss = """
        <?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0">
          <channel>
            <title>Pivot</title>
            <item>
              <title>Jensen Huang’s Congressional Grilling &amp; Big Tech</title>
              <guid>f588b0ca1a24</guid>
              <pubDate>Fri, 04 Dec 2026 11:00:00 -0000</pubDate>
              <enclosure url="https://minuspod.example.com/episodes/pivot/f588b0ca1a24.mp3?key=secret123" type="audio/mpeg" length="66639599" />
            </item>
            <item>
              <title>M4A Episode Example</title>
              <guid>m4a001</guid>
              <pubDate>Thu, 03 Dec 2026 11:00:00 -0000</pubDate>
              <enclosure url="https://minuspod.example.com/episodes/pivot/m4a001.m4a?key=secret123" type="audio/x-m4a" length="44100000" />
            </item>
            <item>
              <title>OGG Episode Example</title>
              <guid>ogg001</guid>
              <pubDate>Wed, 02 Dec 2026 11:00:00 -0000</pubDate>
              <enclosure url="https://minuspod.example.com/episodes/pivot/ogg001.ogg?key=secret123" type="audio/ogg" length="33200000" />
            </item>
            <item>
              <title>No Mime Episode Example</title>
              <guid>nomime001</guid>
              <pubDate>Wed, 02 Dec 2026 10:00:00 -0000</pubDate>
              <enclosure url="https://minuspod.example.com/episodes/pivot/nomime001.mp3?key=secret123" length="22100000" />
            </item>
            <item>
              <title>Unprocessed Episode Example</title>
              <guid>e7b4cf627586</guid>
              <pubDate>Tue, 01 Dec 2026 11:00:00 -0000</pubDate>
              <enclosure url="https://minuspod.example.com/episodes/pivot/e7b4cf627586.mp3?key=secret123" type="audio/mpeg" length="12345" />
            </item>
          </channel>
        </rss>
    """.trimIndent()

    @Test
    fun `resolves processed episode URL with MIME type and caches OPML and RSS`() = runBlocking {
        val prefs = mock<MinusPodPreferences>()
        whenever(prefs.getMinusPodConfig()).thenReturn(
            MinusPodConfig(
                enabled = true,
                baseUrl = "https://minuspod.example.com/",
                feedKey = "secret123",
            ),
        )

        var requests = 0
        val resolver = MinusPodAudioResolver(
            minusPodPreferences = prefs,
            findPodcastByUuid = { null },
            mediaClient = Lazy {
                fakeCallFactory { url ->
                    requests++
                    when {
                        url.contains("/opml/modified.opml") -> 200 to sampleOpml
                        url.contains("/pivot?") -> 200 to samplePivotRss
                        url.contains("/episodes/") && !url.contains("e7b4cf627586") -> 206 to "audio"
                        else -> 503 to "not ready"
                    }
                }
            },
            clockMs = { 1_000_000L },
            ioDispatcher = Dispatchers.Unconfined,
        )

        val podcast = Podcast(uuid = "pod-1", title = "Pivot with Kara Swisher and Scott Galloway")
        val episode = PodcastEpisode(
            uuid = "ep-1",
            podcastUuid = "pod-1",
            title = "Jensen Huang's Congressional Grilling & Big Tech",
            publishedDate = Date.from(Instant.parse("2026-12-04T11:00:00Z")),
        )

        val resolvedFirst = resolver.resolveAudio(podcast, episode)
        val resolvedSecond = resolver.resolveAudio(podcast, episode)

        assertEquals(
            MinusPodAudioResolver.ResolvedAudio(
                url = "https://minuspod.example.com/episodes/pivot/f588b0ca1a24.mp3?key=secret123",
                mimeType = "audio/mpeg",
            ),
            resolvedFirst,
        )
        assertEquals(resolvedFirst, resolvedSecond)
        assertEquals(4, requests)
    }

    @Test
    fun `preserves M4A OGG and unset MIME types instead of forcing audio mpeg`() = runBlocking {
        val prefs = mock<MinusPodPreferences>()
        whenever(prefs.getMinusPodConfig()).thenReturn(
            MinusPodConfig(
                enabled = true,
                baseUrl = "https://minuspod.example.com",
                feedKey = "secret123",
            ),
        )

        val resolver = MinusPodAudioResolver(
            minusPodPreferences = prefs,
            findPodcastByUuid = { null },
            mediaClient = Lazy {
                fakeCallFactory { url ->
                    when {
                        url.contains("/opml/modified.opml") -> 200 to sampleOpml
                        url.contains("/pivot?") -> 200 to samplePivotRss
                        url.contains("/episodes/") && !url.contains("e7b4cf627586") -> 206 to "audio"
                        else -> 503 to "not ready"
                    }
                }
            },
            clockMs = { 1_000_000L },
            ioDispatcher = Dispatchers.Unconfined,
        )

        val podcast = Podcast(uuid = "pod-1", title = "Pivot")
        val m4a = resolver.resolveAudio(
            podcast,
            PodcastEpisode(uuid = "ep-m4a", podcastUuid = "pod-1", title = "M4A Episode Example", publishedDate = Date.from(Instant.parse("2026-12-03T11:00:00Z"))),
        )
        val ogg = resolver.resolveAudio(
            podcast,
            PodcastEpisode(uuid = "ep-ogg", podcastUuid = "pod-1", title = "OGG Episode Example", publishedDate = Date.from(Instant.parse("2026-12-02T11:00:00Z"))),
        )
        val noMime = resolver.resolveAudio(
            podcast,
            PodcastEpisode(uuid = "ep-none", podcastUuid = "pod-1", title = "No Mime Episode Example", publishedDate = Date.from(Instant.parse("2026-12-02T10:00:00Z"))),
        )

        assertEquals("audio/mp4", m4a?.mimeType)
        assertEquals("audio/ogg", ogg?.mimeType)
        assertTrue(noMime?.url?.contains("nomime001") == true)
        assertNull(noMime?.mimeType)
    }

    @Test
    fun `skips unprocessed episode even when RSS declares a byte length`() = runBlocking {
        val prefs = mock<MinusPodPreferences>()
        whenever(prefs.getMinusPodConfig()).thenReturn(
            MinusPodConfig(
                enabled = true,
                baseUrl = "https://minuspod.example.com",
                feedKey = "secret123",
            ),
        )

        val resolver = MinusPodAudioResolver(
            minusPodPreferences = prefs,
            findPodcastByUuid = { null },
            mediaClient = Lazy {
                fakeCallFactory { url ->
                    when {
                        url.contains("/opml/modified.opml") -> 200 to sampleOpml
                        url.contains("/pivot?") -> 200 to samplePivotRss
                        url.contains("/episodes/") && !url.contains("e7b4cf627586") -> 206 to "audio"
                        else -> 503 to "not ready"
                    }
                }
            },
            clockMs = { 1_000_000L },
            ioDispatcher = Dispatchers.Unconfined,
        )

        val podcast = Podcast(uuid = "pod-1", title = "Pivot")
        val unprocessed = PodcastEpisode(
            uuid = "ep-2",
            podcastUuid = "pod-1",
            title = "Unprocessed Episode Example",
            publishedDate = Date.from(Instant.parse("2026-12-01T11:00:00Z")),
        )

        assertNull(resolver.resolveAudio(podcast, unprocessed))
    }

    @Test
    fun `returns null gracefully when server fails or disabled`() = runBlocking {
        val prefs = mock<MinusPodPreferences>()
        whenever(prefs.getMinusPodConfig()).thenReturn(
            MinusPodConfig(
                enabled = true,
                baseUrl = "https://minuspod.example.com",
                feedKey = "secret123",
            ),
        )

        val resolver = MinusPodAudioResolver(
            minusPodPreferences = prefs,
            findPodcastByUuid = { null },
            mediaClient = Lazy { fakeCallFactory { 503 to "unavailable" } },
            clockMs = { 1_000_000L },
            ioDispatcher = Dispatchers.Unconfined,
        )

        val podcast = Podcast(uuid = "pod-1", title = "Pivot")
        val episode = PodcastEpisode(uuid = "ep-1", podcastUuid = "pod-1", title = "Anything", publishedDate = Date())
        assertNull(resolver.resolveAudio(podcast, episode))
    }

    @Test
    fun `testConnection returns feed count on valid OPML`() = runBlocking {
        val prefs = mock<MinusPodPreferences>()
        val resolver = MinusPodAudioResolver(
            minusPodPreferences = prefs,
            findPodcastByUuid = { null },
            mediaClient = Lazy { fakeCallFactory { 200 to sampleOpml } },
            clockMs = { 1_000_000L },
            ioDispatcher = Dispatchers.Unconfined,
        )

        val result = resolver.testConnection(
            MinusPodConfig(enabled = true, baseUrl = "https://minuspod.example.com", feedKey = "secret123"),
        )
        assertTrue(result is MinusPodAudioResolver.TestResult.Success)
        assertEquals(3, (result as MinusPodAudioResolver.TestResult.Success).feedCount)
    }

    @Test
    fun `validates HTTPS globally and HTTP only for local or private hosts`() {
        assertTrue(MinusPodConfig.isValidBaseUrl("https://minuspod.example.com"))
        assertTrue(MinusPodConfig.isValidBaseUrl("http://localhost:8080"))
        assertTrue(MinusPodConfig.isValidBaseUrl("http://127.0.0.1:8080"))
        assertTrue(MinusPodConfig.isValidBaseUrl("http://192.168.1.50:8080"))
        assertTrue(MinusPodConfig.isValidBaseUrl("http://100.88.12.34:8080"))
        assertTrue(MinusPodConfig.isValidBaseUrl("http://100.64.0.1:8080"))
        assertFalse(MinusPodConfig.isValidBaseUrl("http://minuspod.tailnet.ts.net:8080"))
        assertTrue(MinusPodConfig.isValidBaseUrl("http://minuspod.local:8080"))
        assertFalse(MinusPodConfig.isValidBaseUrl("http://minuspod.example.com"))
        assertFalse(MinusPodConfig.isValidBaseUrl("http://8.8.8.8"))
        assertFalse(MinusPodConfig.isValidBaseUrl("http://10.1.2.3.example.com"))
        assertFalse(MinusPodConfig.isValidBaseUrl("https://minuspod.example.com?key=unexpected"))
    }

    @Test(expected = SecurityException::class)
    fun `rejects XML payloads with DOCTYPE declarations`() {
        val maliciousXml = """
            <?xml version="1.0" encoding="UTF-8"?>
            <!DOCTYPE foo [ <!ENTITY xxe SYSTEM "file:///etc/passwd"> ]>
            <opml version="2.0"><body/></opml>
        """.trimIndent()
        MinusPodAudioResolver.parseOpml(maliciousXml)
    }

    @Test
    fun `feed matching handles suffix differences cleanly`() {
        val feeds = MinusPodAudioResolver.parseOpml(sampleOpml)
        assertEquals("Upgrade", MinusPodAudioResolver.matchFeed("Upgrade Podcast", feeds)?.title)
        assertEquals("Windows Weekly (Audio)", MinusPodAudioResolver.matchFeed("Windows Weekly", feeds)?.title)
        assertEquals("Pivot", MinusPodAudioResolver.matchFeed("Pivot with Kara Swisher and Scott Galloway", feeds)?.title)
    }

    @Test
    fun `matches episodes whose Pocket Casts title comes from itunes title`() {
        val xml = """
            <rss xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
              <channel>
                <item>
                  <title>723: The Musicians Are Hungry</title>
                  <itunes:title>The Musicians Are Hungry</itunes:title>
                  <pubDate>Thu, 24 Dec 2026 15:54:05 +0000</pubDate>
                  <enclosure url="https://minuspod.example.com/episodes/atp/atp723.mp3?key=secret123" type="audio/mpeg" />
                </item>
                <item>
                  <title>633: Moonshoot</title>
                  <itunes:title>Moonshoot</itunes:title>
                  <pubDate>Thu, 10 Jul 2025 20:00:00 +0000</pubDate>
                  <enclosure url="https://minuspod.example.com/episodes/atp/atp633.mp3?key=secret123" type="audio/mpeg" />
                </item>
              </channel>
            </rss>
        """.trimIndent()
        val items = MinusPodAudioResolver.parseRss(xml)
        val current = PodcastEpisode(
            uuid = "ep-723",
            podcastUuid = "pod-1",
            title = "The Musicians Are Hungry",
            publishedDate = Date.from(Instant.parse("2026-12-24T15:54:05Z")),
        )
        val short = PodcastEpisode(
            uuid = "ep-633",
            podcastUuid = "pod-1",
            title = "Moonshoot",
            publishedDate = Date.from(Instant.parse("2025-07-10T20:00:00Z")),
        )

        assertEquals(
            "https://minuspod.example.com/episodes/atp/atp723.mp3?key=secret123",
            MinusPodAudioResolver.matchEpisode(current, items)?.enclosureUrl,
        )
        assertEquals(
            "https://minuspod.example.com/episodes/atp/atp633.mp3?key=secret123",
            MinusPodAudioResolver.matchEpisode(short, items)?.enclosureUrl,
        )
    }

    @Test
    fun `resolves namespaced transcript links with feed key without probing audio`() = runBlocking {
        val prefs = mock<MinusPodPreferences>()
        whenever(prefs.getMinusPodConfig()).thenReturn(
            MinusPodConfig(enabled = true, baseUrl = "https://minuspod.example.com", feedKey = "secret123"),
        )
        val podcast = Podcast(uuid = "pod-1", title = "Pivot")
        val xml = """
            <rss xmlns:p="https://podcastindex.org/namespace/1.0" xmlns:other="https://example.com/">
              <channel><item>
                <title>Transcript Episode</title>
                <guid>transcript001</guid>
                <enclosure url="/episodes/transcript001.mp3?key=secret123" type="audio/mpeg"/>
                <p:transcript url="/transcript.vtt?key=secret123" type="Text/VTT; charset=utf-8"/>
                <p:transcript url="https://evil.example/transcript.vtt" type="text/vtt"/>
                <other:transcript url="/wrong-namespace.vtt" type="text/vtt"/>
              </item></channel>
            </rss>
        """.trimIndent()
        val requests = mutableListOf<String>()
        val resolver = MinusPodAudioResolver(
            minusPodPreferences = prefs,
            findPodcastByUuid = { podcast },
            mediaClient = Lazy {
                fakeCallFactory { url ->
                    requests += url
                    when {
                        url.contains("/opml/") -> 200 to sampleOpml
                        url.contains("/pivot?") -> 200 to xml
                        else -> error("Unexpected request")
                    }
                }
            },
            clockMs = { 1_000_000L },
            ioDispatcher = Dispatchers.Unconfined,
        )
        val links = resolver.resolveEpisodeTranscripts(
            PodcastEpisode(uuid = "ep-1", podcastUuid = "pod-1", title = "Transcript Episode", publishedDate = Date()),
        )

        assertEquals(listOf(MinusPodAudioResolver.TranscriptLink("https://minuspod.example.com/transcript.vtt?key=secret123", "text/vtt")), links)
        assertEquals(2, requests.size)
    }

    @Test
    fun `resolves same-origin podcast chapters and itunes duration without probing audio`() = runBlocking {
        val prefs = mock<MinusPodPreferences>()
        whenever(prefs.getMinusPodConfig()).thenReturn(
            MinusPodConfig(enabled = true, baseUrl = "https://minuspod.example.com", feedKey = "secret123"),
        )
        val podcast = Podcast(uuid = "pod-1", title = "Pivot")
        val xml = """
            <rss xmlns:podcast="https://podcastindex.org/namespace/1.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" xmlns:other="https://example.com/">
              <channel><item>
                <title>Chaptered Episode</title>
                <guid>chapters001</guid>
                <itunes:duration>01:02:03</itunes:duration>
                <enclosure url="/episodes/chapters001.mp3?key=secret123" type="audio/mpeg"/>
                <podcast:chapters url="/chapters/chapters001.json?key=secret123" type="Application/JSON+Chapters; charset=utf-8"/>
                <podcast:chapters url="https://publisher.example/chapters.json" type="application/json+chapters"/>
                <other:chapters url="/wrong-namespace.json" type="application/json+chapters"/>
              </item></channel>
            </rss>
        """.trimIndent()
        val requests = mutableListOf<String>()
        val resolver = MinusPodAudioResolver(
            minusPodPreferences = prefs,
            findPodcastByUuid = { podcast },
            mediaClient = Lazy {
                fakeCallFactory { url ->
                    requests += url
                    when {
                        url.contains("/opml/") -> 200 to sampleOpml
                        url.contains("/pivot?") -> 200 to xml
                        else -> error("Unexpected request")
                    }
                }
            },
            clockMs = { 1_000_000L },
            ioDispatcher = Dispatchers.Unconfined,
        )
        val resolved = resolver.resolveEpisodeChapters(
            PodcastEpisode(uuid = "ep-1", podcastUuid = "pod-1", title = "Chaptered Episode", publishedDate = Date()),
        )

        assertEquals(
            MinusPodAudioResolver.ResolvedChapters(
                links = listOf(
                    MinusPodAudioResolver.ChaptersLink(
                        url = "https://minuspod.example.com/chapters/chapters001.json?key=secret123",
                        mimeType = "application/json+chapters",
                    ),
                ),
                durationMs = 3_723_000L,
            ),
            resolved,
        )
        assertEquals(2, requests.size)
        assertEquals(95_000L, MinusPodAudioResolver.parseItunesDurationMs("1:35"))
        assertEquals(42_500L, MinusPodAudioResolver.parseItunesDurationMs("42.5"))
        assertNull(MinusPodAudioResolver.parseItunesDurationMs("not-a-duration"))
    }

    @Test
    fun `parses show notes preferring content encoded over description and itunes summary`() = runBlocking {
        val prefs = mock<MinusPodPreferences>()
        whenever(prefs.getMinusPodConfig()).thenReturn(
            MinusPodConfig(enabled = true, baseUrl = "https://minuspod.example.com", feedKey = "secret123"),
        )
        val podcast = Podcast(uuid = "pod-1", title = "Pivot")
        val xml = """
            <rss xmlns:content="http://purl.org/rss/1.0/modules/content/" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
              <channel>
                <item>
                  <title>Full Notes Episode</title>
                  <description><![CDATA[<p>Short description</p>]]></description>
                  <content:encoded><![CDATA[<h2>Full Notes</h2><p>Detailed HTML</p>]]></content:encoded>
                  <itunes:summary>Plain summary</itunes:summary>
                  <enclosure url="/episodes/full.mp3?key=secret123" type="audio/mpeg"/>
                </item>
                <item>
                  <title>Description Only Episode</title>
                  <description><![CDATA[<p>Only description</p>]]></description>
                  <itunes:summary>Plain summary</itunes:summary>
                  <enclosure url="/episodes/desc.mp3?key=secret123" type="audio/mpeg"/>
                </item>
                <item>
                  <title>Summary Only Episode</title>
                  <itunes:summary>Only summary</itunes:summary>
                  <enclosure url="/episodes/sum.mp3?key=secret123" type="audio/mpeg"/>
                </item>
              </channel>
            </rss>
        """.trimIndent()
        val resolver = MinusPodAudioResolver(
            minusPodPreferences = prefs,
            findPodcastByUuid = { podcast },
            mediaClient = Lazy {
                fakeCallFactory { url ->
                    when {
                        url.contains("/opml/") -> 200 to sampleOpml
                        url.contains("/pivot?") -> 200 to xml
                        else -> error("Unexpected request")
                    }
                }
            },
            clockMs = { 1_000_000L },
            ioDispatcher = Dispatchers.Unconfined,
        )

        assertEquals(
            "<h2>Full Notes</h2><p>Detailed HTML</p>",
            resolver.resolveEpisodeShowNotes(
                PodcastEpisode(uuid = "ep-1", podcastUuid = "pod-1", title = "Full Notes Episode", publishedDate = Date()),
            ),
        )
        assertEquals(
            "<p>Only description</p>",
            resolver.resolveEpisodeShowNotes(
                PodcastEpisode(uuid = "ep-2", podcastUuid = "pod-1", title = "Description Only Episode", publishedDate = Date()),
            ),
        )
        assertEquals(
            "Only summary",
            resolver.resolveEpisodeShowNotes(
                PodcastEpisode(uuid = "ep-3", podcastUuid = "pod-1", title = "Summary Only Episode", publishedDate = Date()),
            ),
        )
    }

    private fun fakeCallFactory(handler: (String) -> Pair<Int, String>): Call.Factory = OkHttpClient.Builder()
        .addInterceptor { chain ->
            val request = chain.request()
            val (code, body) = handler(request.url.toString())
            Response.Builder()
                .request(request)
                .protocol(Protocol.HTTP_1_1)
                .code(code)
                .header("Content-Type", if (code == 206) "audio/mpeg" else "application/xml")
                .message(if (code == 200) "OK" else "Error")
                .body(body.toResponseBody((if (code == 206) "audio/mpeg" else "application/xml").toMediaType()))
                .build()
        }
        .build()
}
