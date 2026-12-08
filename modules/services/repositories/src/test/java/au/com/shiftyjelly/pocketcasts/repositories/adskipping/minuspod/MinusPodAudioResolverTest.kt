package au.com.shiftyjelly.pocketcasts.repositories.adskipping.minuspod

import au.com.shiftyjelly.pocketcasts.models.entity.Podcast
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipPreferences
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.MinusPodConfig
import java.util.Date
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.test.runTest
import okhttp3.Call
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.assertEquals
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
              <title>Unprocessed Episode Example</title>
              <guid>e7b4cf627586</guid>
              <pubDate>Tue, 01 Dec 2026 11:00:00 -0000</pubDate>
              <enclosure url="https://minuspod.example.com/episodes/pivot/e7b4cf627586.mp3?key=secret123" type="audio/mpeg" />
            </item>
          </channel>
        </rss>
    """.trimIndent()

    @Test
    fun `resolves processed episode URL and caches OPML and RSS`() = runTest {
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.getMinusPodConfig()).thenReturn(
            MinusPodConfig(
                enabled = true,
                baseUrl = "https://minuspod.example.com/",
                feedKey = "secret123",
                onlyProcessed = true,
            ),
        )

        var requests = 0
        val resolver = MinusPodAudioResolver(
            adSkipPreferences = prefs,
            httpClient = {
                fakeCallFactory { url ->
                    requests++
                    when {
                        url.contains("/opml/modified.opml") -> 200 to sampleOpml
                        url.contains("/pivot?") -> 200 to samplePivotRss
                        else -> 404 to "not found"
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
            publishedDate = Date(1796382000000L),
        )

        val resolvedFirst = resolver.resolveAudioUrl(podcast, episode)
        val resolvedSecond = resolver.resolveAudioUrl(podcast, episode)

        assertEquals(
            "https://minuspod.example.com/episodes/pivot/f588b0ca1a24.mp3?key=secret123",
            resolvedFirst,
        )
        assertEquals(resolvedFirst, resolvedSecond)
        assertEquals(2, requests)
    }

    @Test
    fun `skips unprocessed episode when onlyProcessed is enabled`() = runTest {
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.getMinusPodConfig()).thenReturn(
            MinusPodConfig(
                enabled = true,
                baseUrl = "https://minuspod.example.com",
                feedKey = "secret123",
                onlyProcessed = true,
            ),
        )

        val resolver = MinusPodAudioResolver(
            adSkipPreferences = prefs,
            httpClient = {
                fakeCallFactory { url ->
                    when {
                        url.contains("/opml/modified.opml") -> 200 to sampleOpml
                        url.contains("/pivot?") -> 200 to samplePivotRss
                        else -> 404 to "not found"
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
            publishedDate = Date(1796122800000L),
        )

        assertNull(resolver.resolveAudioUrl(podcast, unprocessed))
    }

    @Test
    fun `returns null gracefully when server fails or disabled`() = runTest {
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.getMinusPodConfig()).thenReturn(
            MinusPodConfig(
                enabled = true,
                baseUrl = "https://minuspod.example.com",
                feedKey = "secret123",
            ),
        )

        val resolver = MinusPodAudioResolver(
            adSkipPreferences = prefs,
            httpClient = { fakeCallFactory { 503 to "unavailable" } },
            clockMs = { 1_000_000L },
            ioDispatcher = Dispatchers.Unconfined,
        )

        val podcast = Podcast(uuid = "pod-1", title = "Pivot")
        val episode = PodcastEpisode(uuid = "ep-1", podcastUuid = "pod-1", title = "Anything", publishedDate = Date())
        assertNull(resolver.resolveAudioUrl(podcast, episode))
    }

    @Test
    fun `testConnection returns feed count on valid OPML`() = runTest {
        val prefs = mock<AdSkipPreferences>()
        val resolver = MinusPodAudioResolver(
            adSkipPreferences = prefs,
            httpClient = { fakeCallFactory { 200 to sampleOpml } },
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
    fun `feed matching handles suffix differences cleanly`() {
        val feeds = MinusPodAudioResolver.parseOpml(sampleOpml)
        assertEquals("Upgrade", MinusPodAudioResolver.matchFeed("Upgrade Podcast", feeds)?.title)
        assertEquals("Windows Weekly (Audio)", MinusPodAudioResolver.matchFeed("Windows Weekly", feeds)?.title)
        assertEquals("Pivot", MinusPodAudioResolver.matchFeed("Pivot with Kara Swisher and Scott Galloway", feeds)?.title)
    }

    private fun fakeCallFactory(handler: (String) -> Pair<Int, String>): Call.Factory =
        OkHttpClient.Builder()
            .addInterceptor { chain ->
                val request = chain.request()
                val (code, body) = handler(request.url.toString())
                Response.Builder()
                    .request(request)
                    .protocol(Protocol.HTTP_1_1)
                    .code(code)
                    .message(if (code == 200) "OK" else "Error")
                    .body(body.toResponseBody("application/xml".toMediaType()))
                    .build()
            }
            .build()
}
