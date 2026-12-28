package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import app.cash.turbine.test
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.models.to.Chapter
import au.com.shiftyjelly.pocketcasts.models.to.ChapterOrigin
import au.com.shiftyjelly.pocketcasts.models.to.Chapters
import au.com.shiftyjelly.pocketcasts.models.type.EpisodeDownloadStatus
import au.com.shiftyjelly.pocketcasts.repositories.podcast.EpisodeManager
import au.com.shiftyjelly.pocketcasts.utils.AppPlatform
import com.squareup.moshi.Moshi
import java.io.File
import java.util.Date
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.mockito.kotlin.any
import org.mockito.kotlin.mock
import org.mockito.kotlin.never
import org.mockito.kotlin.verify
import org.mockito.kotlin.whenever

class MinusPodChapterProviderTest {
    @get:Rule
    val tempDir = TemporaryFolder()

    private val moshi = Moshi.Builder().build()
    private val resolver = mock<MinusPodAudioResolver>()
    private val episodeManager = mock<EpisodeManager>()
    private val preferences = mock<MinusPodPreferences>()
    private val prefChanges = MutableStateFlow(0L)
    private val configured = MinusPodConfig(enabled = true, baseUrl = "https://minuspod.example", feedKey = "secret")
    private val disabled = MinusPodConfig(enabled = false, baseUrl = "", feedKey = "")

    private val chaptersLink = MinusPodAudioResolver.ChaptersLink(
        url = "https://minuspod.example/chapters/ep1.json?key=secret",
        mimeType = "application/json+chapters",
    )

    private val sampleChaptersJson = """
        {
          "version": "1.2.0",
          "chapters": [
            { "startTime": 120, "title": "Deep Dive", "url": "https://example.com/deep" },
            { "startTime": 0, "title": "Intro", "img": "https://minuspod.example/art.jpg?key=secret" },
            { "startTime": 60, "title": "Hidden Ad Marker", "toc": false }
          ]
        }
    """.trimIndent()

    private val publisherChapters = Chapters(
        listOf(
            Chapter(
                title = "Publisher Intro",
                startTime = 0.seconds,
                endTime = 300.seconds,
                index = 0,
                uiIndex = 1,
                origin = ChapterOrigin.ShowNotes,
            ),
        ),
    )

    private fun provider(platform: AppPlatform = AppPlatform.Phone, clockMs: () -> Long = { 1_000_000L }): MinusPodChapterProvider {
        whenever(preferences.changes).thenReturn(prefChanges)
        whenever(preferences.skippedMinusPodChapters(any())).thenReturn(emptySet())
        whenever(preferences.getMinusPodConfig()).thenReturn(configured)
        return MinusPodChapterProvider(
            resolver = resolver,
            episodeManager = episodeManager,
            preferences = preferences,
            moshi = moshi,
            appPlatform = platform,
            cacheDirectory = File(tempDir.root, "minuspod_chapters"),
            clockMs = clockMs,
            ioDispatcher = Dispatchers.Unconfined,
        )
    }

    @Test
    fun `source follows the selected episode through stream fallback and download playback`() = runBlocking<Unit> {
        val provider = provider()
        provider.observePlaybackSource("ep-1").test {
            assertEquals(null, awaitItem())
            provider.onPlaybackSource("ep-1", true)
            assertEquals(true, awaitItem())
            provider.onPlaybackSource("ep-1", false)
            assertEquals(false, awaitItem())
            provider.onPlaybackSource("ep-1", true, "ep-1.minuspod.mp3")
            assertEquals(true, awaitItem())
            provider.onEpisodeChanged("ep-2")
            assertEquals(null, awaitItem())
        }
    }

    @Test
    fun `active MinusPod stream serves cut-timeline JSON chapters and snaps last endTime to player duration`() = runBlocking<Unit> {
        val episode = PodcastEpisode(uuid = "ep-1", podcastUuid = "pod-1", duration = 600.0, publishedDate = Date())
        val episodeFlow = MutableStateFlow(episode)
        whenever(episodeManager.findEpisodeByUuidFlow("ep-1")).thenReturn(episodeFlow)
        whenever(resolver.resolveEpisodeChapters(episode)).thenReturn(
            MinusPodAudioResolver.ResolvedChapters(links = listOf(chaptersLink), durationMs = 420_000L),
        )
        whenever(resolver.fetchChapters(chaptersLink)).thenReturn(sampleChaptersJson)

        val provider = provider()
        provider.onPlaybackSource("ep-1", true)

        provider.observeWithFallback("ep-1", flowOf(publisherChapters)).test {
            val first = awaitItem()
            val loaded = if (first.isEmpty()) awaitItem() else first
            assertEquals(2, loaded.size)
            assertEquals("Intro", loaded[0].title)
            assertEquals(0.seconds, loaded[0].startTime)
            assertEquals(120.seconds, loaded[0].endTime)
            assertEquals(ChapterOrigin.PodcastIndex, loaded[0].origin)
            assertEquals("Deep Dive", loaded[1].title)
            assertEquals(120.seconds, loaded[1].startTime)
            assertEquals(420.seconds, loaded[1].endTime)
            assertEquals("https://example.com/deep", loaded[1].url?.toString())
            assertEquals(-2, loaded[1].index)

            // Player reports exact cut duration -> last chapter snaps immediately without re-fetching.
            provider.onMinusPodDurationAvailable("ep-1", 405_000L)
            val snapped = awaitItem()
            assertEquals(405.seconds, snapped[1].endTime)

            // Manual chapter deselection updates reactively.
            whenever(preferences.skippedMinusPodChapters("ep-1")).thenReturn(setOf(-2))
            assertTrue(provider.selectChapter("ep-1", loaded[1].index, select = false))
            val deselected = awaitItem()
            assertTrue(deselected[0].selected)
            assertFalse(deselected[1].selected)
            verify(preferences).setSkippedMinusPodChapters("ep-1", setOf(-2))
            assertFalse(provider.selectChapter("ep-1", 1, select = false))

            provider.onPlaybackSource("ep-1", false)
            assertEquals(publisherChapters, awaitItem())
            verify(resolver).fetchChapters(chaptersLink)

            cancelAndIgnoreRemainingEvents()
        }
    }

    @Test
    fun `active MinusPod stream without RSS chapters suppresses publisher chapters, uses ID3 fallback, and restores publisher on fallback`() = runBlocking<Unit> {
        val episode = PodcastEpisode(uuid = "ep-2", podcastUuid = "pod-1", duration = 600.0, publishedDate = Date())
        whenever(episodeManager.findEpisodeByUuidFlow("ep-2")).thenReturn(flowOf(episode))
        whenever(resolver.resolveEpisodeChapters(episode)).thenReturn(null)

        val provider = provider()
        provider.onPlaybackSource("ep-2", true)

        provider.observeWithFallback("ep-2", flowOf(publisherChapters)).test {
            // Never leaks publisher chapters while on MinusPod stream.
            assertEquals(Chapters(), awaitItem())

            // ID3 CHAP metadata from the MinusPod stream populates chapters in memory only.
            provider.onMinusPodNativeChapters(
                "ep-2",
                Chapters(
                    listOf(
                        Chapter(
                            title = "Embedded Segment",
                            startTime = 0.seconds,
                            endTime = 240.seconds,
                            index = 0,
                            uiIndex = 1,
                            origin = ChapterOrigin.NativeMedia,
                        ),
                    ),
                ),
            )
            val native = awaitItem()
            assertEquals(1, native.size)
            assertEquals("Embedded Segment", native[0].title)
            assertEquals(ChapterOrigin.NativeMedia, native[0].origin)

            // Fallback to publisher stream immediately restores untouched publisher chapters.
            provider.onPlaybackSource("ep-2", false)
            assertEquals(publisherChapters, awaitItem())

            cancelAndIgnoreRemainingEvents()
        }
    }

    @Test
    fun `downloaded minuspod episode serves disk-cached chapters offline even when MinusPod is disabled`() = runBlocking<Unit> {
        val file = tempDir.newFile("ep-3.minuspod.mp3")
        val episode = PodcastEpisode(
            uuid = "ep-3",
            podcastUuid = "pod-1",
            duration = 600.0,
            publishedDate = Date(),
            downloadedFilePath = file.absolutePath,
            downloadStatus = EpisodeDownloadStatus.Downloaded,
        )
        whenever(episodeManager.findEpisodeByUuidFlow("ep-3")).thenReturn(flowOf(episode))
        whenever(resolver.resolveEpisodeChapters(episode)).thenReturn(
            MinusPodAudioResolver.ResolvedChapters(links = listOf(chaptersLink), durationMs = 360_000L),
        )
        whenever(resolver.fetchChapters(chaptersLink)).thenReturn(sampleChaptersJson)

        val onlineProvider = provider()
        onlineProvider.prefetchForDownload(episode, file)
        val sidecar = File(tempDir.root, "minuspod_chapters").listFiles()!!.single()
        assertFalse(sidecar.readText().contains("secret"))

        // New provider instance simulating cold process offline with MinusPod disabled in settings.
        val offlineResolver = mock<MinusPodAudioResolver>()
        whenever(preferences.getMinusPodConfig()).thenReturn(disabled)
        val offlineProvider = MinusPodChapterProvider(
            resolver = offlineResolver,
            episodeManager = episodeManager,
            preferences = preferences,
            moshi = moshi,
            appPlatform = AppPlatform.Phone,
            cacheDirectory = File(tempDir.root, "minuspod_chapters"),
            ioDispatcher = Dispatchers.Unconfined,
        )

        offlineProvider.observeWithFallback("ep-3", flowOf(publisherChapters)).test {
            val loaded = awaitItem()
            assertEquals(2, loaded.size)
            assertEquals("Intro", loaded[0].title)
            assertEquals(360.seconds, loaded[1].endTime)
            offlineProvider.onPlaybackSource("ep-3", false)
            assertEquals(publisherChapters, awaitItem())
            offlineProvider.onPlaybackSource("ep-3", true, file.absolutePath)
            assertEquals(loaded, awaitItem())
            cancelAndIgnoreRemainingEvents()
        }
        file.appendText("a different cut")
        offlineProvider.observeWithFallback("ep-3", flowOf(publisherChapters)).test {
            assertEquals(Chapters(), awaitItem())
            cancelAndIgnoreRemainingEvents()
        }
        verify(offlineResolver, never()).resolveEpisodeChapters(any())
    }

    @Test
    fun `downloaded publisher episode keeps publisher chapters and never queries MinusPod`() = runBlocking<Unit> {
        val file = tempDir.newFile("ep-4.mp3")
        val episode = PodcastEpisode(
            uuid = "ep-4",
            podcastUuid = "pod-1",
            duration = 600.0,
            publishedDate = Date(),
            downloadedFilePath = file.absolutePath,
            downloadStatus = EpisodeDownloadStatus.Downloaded,
        )
        whenever(episodeManager.findEpisodeByUuidFlow("ep-4")).thenReturn(flowOf(episode))

        val provider = provider()
        provider.observeWithFallback("ep-4", flowOf(publisherChapters)).test {
            assertEquals(publisherChapters, awaitItem())
            cancelAndIgnoreRemainingEvents()
        }
        verify(resolver, never()).resolveEpisodeChapters(any())
    }

    @Test
    fun `unplayed episode waits for the actual source and malformed JSON never exposes publisher chapters on cut audio`() = runBlocking<Unit> {
        val episode = PodcastEpisode(uuid = "ep-6", podcastUuid = "pod-1", publishedDate = Date())
        whenever(episodeManager.findEpisodeByUuidFlow("ep-6")).thenReturn(flowOf(episode))
        whenever(resolver.resolveEpisodeChapters(episode)).thenReturn(
            MinusPodAudioResolver.ResolvedChapters(listOf(chaptersLink), durationMs = 420_000L),
        )
        whenever(resolver.fetchChapters(chaptersLink)).thenReturn("not json")
        val provider = provider()
        provider.observeWithFallback("ep-6", flowOf(publisherChapters)).test {
            assertEquals(publisherChapters, awaitItem())
            verify(resolver, never()).resolveEpisodeChapters(any())
            provider.onPlaybackSource("ep-6", true)
            assertEquals(Chapters(), awaitItem())
            provider.onPlaybackSource("ep-6", false)
            assertEquals(publisherChapters, awaitItem())
            cancelAndIgnoreRemainingEvents()
        }
    }

    @Test
    fun `non-phone platform passes publisher chapters through untouched`() = runBlocking<Unit> {
        val provider = provider(platform = AppPlatform.Automotive)
        provider.observeWithFallback("ep-5", flowOf(publisherChapters)).test {
            assertEquals(publisherChapters, awaitItem())
            cancelAndIgnoreRemainingEvents()
        }
        verify(resolver, never()).resolveEpisodeChapters(any())
    }
}
