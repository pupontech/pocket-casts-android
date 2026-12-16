package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import android.content.Context
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import androidx.media3.common.PlaybackException
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.models.to.Chapter
import au.com.shiftyjelly.pocketcasts.models.to.Chapters
import au.com.shiftyjelly.pocketcasts.models.type.EpisodeDownloadStatus
import au.com.shiftyjelly.pocketcasts.repositories.playback.EpisodeFileMetadata
import au.com.shiftyjelly.pocketcasts.repositories.playback.Player
import java.io.File
import java.util.Date
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.mockito.kotlin.mock
import org.mockito.kotlin.verify
import org.mockito.kotlin.whenever

class MinusPodPlaybackControllerTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun `stream override resolves MinusPod audio and marks the chapter source`() = runTest {
        val episode = PodcastEpisode(uuid = "episode", podcastUuid = "podcast", title = "Test", publishedDate = Date())
        val resolver = mock<MinusPodAudioResolver>()
        whenever(resolver.resolveEpisodeAudio(episode)).thenReturn(
            MinusPodAudioResolver.ResolvedAudio("https://minuspod.example.com/episode.mp3", "audio/mpeg"),
        )
        val chapterProvider = mock<MinusPodChapterProvider>()
        val controller = controller(resolver, chapterProvider)

        assertTrue(controller.applyStreamOverride(episode, isCastConnected = false))
        assertEquals("https://minuspod.example.com/episode.mp3", episode.overrideStreamUrl)
        assertEquals("audio/mpeg", episode.overrideStreamContentType)
        verify(chapterProvider).onPlaybackSource("episode", true)
        assertTrue(controller.isCutAudioActive(episode))
    }

    @Test
    fun `downloaded MinusPod file is detected as cut audio without an active stream`() = runTest {
        val file = temporaryFolder.newFile("episode.minuspod.mp3")
        val episode = PodcastEpisode(
            uuid = "episode",
            podcastUuid = "podcast",
            title = "Test",
            publishedDate = Date(),
            downloadedFilePath = file.absolutePath,
            downloadStatus = EpisodeDownloadStatus.Downloaded,
        )
        val controller = controller(player = player(file = file, isStreaming = false))

        assertTrue(controller.isCutAudioActive(episode))
    }

    @Test
    fun `stream falls back once for media IO errors`() = runTest {
        val episode = PodcastEpisode(uuid = "episode", podcastUuid = "podcast", title = "Test", publishedDate = Date())
        val resolver = mock<MinusPodAudioResolver>()
        whenever(resolver.resolveEpisodeAudio(episode)).thenReturn(
            MinusPodAudioResolver.ResolvedAudio("https://minuspod.example.com/episode.mp3", "audio/mpeg"),
        )
        val chapterProvider = mock<MinusPodChapterProvider>()
        val controller = controller(resolver, chapterProvider)
        assertTrue(controller.applyStreamOverride(episode, isCastConnected = false))

        assertFalse(controller.takeStreamFallback(episode, PlaybackException.ERROR_CODE_DECODING_FAILED))
        assertTrue(controller.takeStreamFallback(episode, PlaybackException.ERROR_CODE_IO_BAD_HTTP_STATUS))
        assertFalse(controller.takeStreamFallback(episode, PlaybackException.ERROR_CODE_IO_BAD_HTTP_STATUS))
        assertFalse(controller.isCutAudioActive(episode))
        verify(chapterProvider).onPlaybackSource("episode", false)
    }

    @Test
    fun `cut audio forwards duration and metadata chapters to the chapter provider`() = runTest {
        val episode = PodcastEpisode(uuid = "episode", podcastUuid = "podcast", title = "Test", publishedDate = Date())
        val resolver = mock<MinusPodAudioResolver>()
        whenever(resolver.resolveEpisodeAudio(episode)).thenReturn(
            MinusPodAudioResolver.ResolvedAudio("https://minuspod.example.com/episode.mp3", "audio/mpeg"),
        )
        val chapterProvider = mock<MinusPodChapterProvider>()
        val controller = controller(resolver, chapterProvider)
        assertTrue(controller.applyStreamOverride(episode, isCastConnected = false))

        assertTrue(controller.onDurationAvailable(episode, 180_000L))
        verify(chapterProvider).onMinusPodDurationAvailable("episode", 180_000L)

        val cutChapters = Chapters(
            listOf(
                Chapter("Intro", 0.seconds, 60.seconds, index = -1, uiIndex = 1, selected = true),
                Chapter("Topic", 60.seconds, 120.seconds, index = -2, uiIndex = 2, selected = false),
            ),
        )
        val metadata = EpisodeFileMetadata().apply { chapters = cutChapters }
        assertTrue(controller.onMetadataAvailable(episode, metadata))
        verify(chapterProvider).onMinusPodNativeChapters("episode", cutChapters)
    }

    private fun controller(
        resolver: MinusPodAudioResolver = mock(),
        chapterProvider: MinusPodChapterProvider = mock(),
        player: Player? = null,
    ): MinusPodPlaybackController {
        val context = mock<Context>()
        val packages = mock<PackageManager>()
        whenever(context.packageManager).thenReturn(packages)
        whenever(context.packageName).thenReturn("test")
        whenever(packages.getApplicationInfo("test", PackageManager.GET_META_DATA)).thenReturn(mock<ApplicationInfo>())
        val controller = MinusPodPlaybackController(context, resolver, chapterProvider)
        val host = mock<MinusPodPlaybackController.Host>()
        val currentPlayer = player ?: player()
        whenever(host.currentPlayer()).thenReturn(currentPlayer)
        controller.bind(host)
        return controller
    }

    private fun player(file: File? = null, isStreaming: Boolean = true): Player {
        val player = mock<Player>()
        whenever(player.filePath).thenReturn(file?.absolutePath)
        whenever(player.isStreaming).thenReturn(isStreaming)
        return player
    }
}
