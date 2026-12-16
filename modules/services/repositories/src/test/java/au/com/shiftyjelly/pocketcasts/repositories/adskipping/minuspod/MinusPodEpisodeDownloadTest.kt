package au.com.shiftyjelly.pocketcasts.repositories.adskipping.minuspod

import android.content.Context
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.repositories.download.DownloadProgressCache
import au.com.shiftyjelly.pocketcasts.repositories.download.EpisodeDownloader
import au.com.shiftyjelly.pocketcasts.repositories.file.FileStorage
import dagger.Lazy
import java.io.File
import java.util.Date
import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import okhttp3.Call
import okhttp3.OkHttpClient
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.mockito.kotlin.any
import org.mockito.kotlin.mock
import org.mockito.kotlin.never
import org.mockito.kotlin.verify
import org.mockito.kotlin.whenever

class MinusPodEpisodeDownloadTest {
    @get:Rule
    val tempDir = TemporaryFolder()

    private val publisherEpisode = PodcastEpisode(
        uuid = "episode",
        downloadUrl = "https://publisher.example.com/episode.mp3",
        publishedDate = Date(),
    )

    @Test
    fun `records the MinusPod source in the completed audio filename`() = MockWebServer().use { server ->
        val fixture = fixture(server)
        server.enqueue(MockResponse.Builder().addHeader("Content-Type", "audio/mp4").body("processed audio").build())

        val result = fixture.download() as EpisodeDownloader.Result.Success

        assertEquals("episode.minuspod.mp4", result.file.name)
        assertEquals("processed audio", result.file.readText())
        assertTrue(isMinusPodDownload(publisherEpisode.uuid, result.file.absolutePath))
        assertFalse(isMinusPodDownload("another-episode", result.file.absolutePath))
        assertFalse(isMinusPodDownload(publisherEpisode.uuid, fixture.publisherFile.absolutePath))
        assertFalse(fixture.tempFile.asMinusPodFile().exists())
        assertEquals("https://publisher.example.com/episode.mp3", publisherEpisode.downloadUrl)
        runBlocking<Unit> { verify(fixture.chapters).prefetchForDownload(publisherEpisode, result.file) }
    }

    @Test
    fun `selects the publisher path when the enclosure is missing or redirects`() = MockWebServer().use { server ->
        val fixture = fixture(server)
        server.enqueue(MockResponse(code = 404))
        assertNull(fixture.download())

        server.enqueue(MockResponse.Builder().code(302).addHeader("Location", "/publisher.mp3").build())
        assertNull(fixture.download())

        assertEquals(2, server.requestCount)
        assertFalse(fixture.publisherFile.resolveSibling("episode.minuspod.mp4").exists())
        assertFalse(fixture.tempFile.asMinusPodFile().exists())
    }

    @Test
    fun `does not create a download when either source selection is cancelled or there is no match`() = MockWebServer().use { server ->
        val fixture = fixture(server, matches = false)
        assertNull(fixture.download(isStopped = { true }))
        verify(fixture.resolver, never()).mediaClient
        assertNull(fixture.download())
        assertEquals(0, server.requestCount)
    }

    private fun fixture(server: MockWebServer, matches: Boolean = true): Fixture {
        server.start()
        val context = mock<Context>()
        val packageManager = mock<PackageManager>()
        whenever(context.packageManager).thenReturn(packageManager)
        whenever(context.packageName).thenReturn("test")
        whenever(packageManager.getApplicationInfo("test", PackageManager.GET_META_DATA)).thenReturn(mock<ApplicationInfo>())

        val mediaClient = OkHttpClient.Builder().followRedirects(false).build()
        val resolver = mock<MinusPodAudioResolver>()
        whenever(resolver.mediaClient).thenReturn(Lazy<Call.Factory> { mediaClient })
        if (matches) {
            runBlocking {
                whenever(resolver.resolveEpisodeAudio(publisherEpisode)).thenReturn(
                    MinusPodAudioResolver.ResolvedAudio(server.url("/processed.m4a").toString(), "audio/mp4"),
                )
            }
        }
        val fileStorage = mock<FileStorage>()
        val publisherFile = File(tempDir.root, "episode.mp4")
        val tempFile = File(tempDir.root, "staging.mp4")
        whenever(fileStorage.getOrCreatePodcastEpisodeFile(any())).thenReturn(publisherFile)
        whenever(fileStorage.getOrCreatePodcastEpisodeTempFile(any())).thenReturn(tempFile)
        val chapters = mock<MinusPodChapterProvider>()
        val coordinator = MinusPodEpisodeDownload(context, resolver, fileStorage, chapters)
        val downloader = EpisodeDownloader(
            httpClient = { error("Publisher downloads are handled by the worker") },
            progressCache = DownloadProgressCache(),
            minContentLength = 1,
        )
        return Fixture(resolver, chapters, publisherFile, tempFile) { isStopped ->
            coordinator.downloadIfAvailable(publisherEpisode, downloader, isStopped, isOutOfStorage = { false })
        }
    }

    private class Fixture(
        val resolver: MinusPodAudioResolver,
        val chapters: MinusPodChapterProvider,
        val publisherFile: File,
        val tempFile: File,
        private val attempt: (() -> Boolean) -> EpisodeDownloader.Result?,
    ) {
        fun download(isStopped: () -> Boolean = { false }) = attempt(isStopped)
    }
}
