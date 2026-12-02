package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.models.to.Chapter
import au.com.shiftyjelly.pocketcasts.models.to.Chapters
import au.com.shiftyjelly.pocketcasts.repositories.playback.PlaybackState
import au.com.shiftyjelly.pocketcasts.repositories.playback.Player
import au.com.shiftyjelly.pocketcasts.utils.featureflag.Feature
import au.com.shiftyjelly.pocketcasts.utils.featureflag.FeatureFlag
import au.com.shiftyjelly.pocketcasts.utils.featureflag.FeatureProvider
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.mockito.kotlin.any
import org.mockito.kotlin.mock
import org.mockito.kotlin.never
import org.mockito.kotlin.verify
import org.mockito.kotlin.whenever

@OptIn(ExperimentalCoroutinesApi::class)
class AdSkipPlaybackControllerTest {
    @After
    fun resetFlags() = FeatureFlag.clearProviders()

    @Test
    fun `suggest chapters stay selected and auto seeks require a confirmed end`() = runTest {
        val flags = mock<FeatureProvider>()
        whenever(flags.hasFeature(Feature.LOCAL_DOWNLOAD_AD_SKIP)).thenReturn(true)
        whenever(flags.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)).thenReturn(true)
        FeatureFlag.initialize(listOf(flags))

        val context = mock<Context>()
        val packages = mock<PackageManager>()
        whenever(context.packageManager).thenReturn(packages)
        whenever(context.packageName).thenReturn("test")
        val appInfo = mock<ApplicationInfo>()
        whenever(packages.getApplicationInfo("test", PackageManager.GET_META_DATA)).thenReturn(appInfo)
        val episode = mock<PodcastEpisode>()
        whenever(episode.uuid).thenReturn("episode")
        whenever(episode.podcastUuid).thenReturn("podcast")
        whenever(episode.isAudio).thenReturn(true)
        val player = mock<Player>()
        val host = mock<AdSkipPlaybackController.Host>()
        whenever(host.getCurrentEpisode()).thenReturn(episode)
        whenever(host.currentPlayer()).thenReturn(player)
        whenever(host.playbackScope).thenReturn(backgroundScope)
        whenever(host.isPlaying()).thenReturn(true)
        whenever(host.currentPlaybackState()).thenReturn(PlaybackState(durationMs = 60_000, positionMs = 5_000))
        val analysis = mock<AdSkipAnalysis>()
        whenever(analysis.modelState).thenReturn(MutableStateFlow(EnglishAdSpeechModel.State.Installed))
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.changes).thenReturn(MutableStateFlow(0L))
        whenever(prefs.getLlmConfig()).thenReturn(LlmConfig(false, LlmProvider.OPENAI, "", "", ""))
        whenever(prefs.getPodcastMode("podcast")).thenReturn(PodcastAdSkipMode.SUGGEST)
        val controller = AdSkipPlaybackController(context, backgroundScope, analysis, prefs)
        controller.bind(host)
        controller.onEpisodeChanged("episode")
        val sponsor = Chapter("Ad break", 0.seconds, 10.seconds, index = 0, uiIndex = 1)
        val chapters = Chapters(listOf(sponsor, Chapter("Interview", 10.seconds, 60.seconds, index = 1, uiIndex = 2)))
        assertTrue(controller.applySponsorChapters(chapters).first().selected)
        assertFalse(controller.shouldSkipDeselectedChapter(sponsor, 5_000))
        controller.prepare(episode, false)
        controller.onPositionUpdated(episode, 5_000)
        runCurrent()
        assertEquals(10_000L, controller.suggestedAd.value?.endMs)
        verify(host, never()).seekPastAd(any())

        whenever(prefs.getPodcastMode("podcast")).thenReturn(PodcastAdSkipMode.AUTO)
        assertFalse(controller.applySponsorChapters(chapters).first().selected)
        controller.applySponsorChapters(Chapters())
        val intervals = listOf(AdSkipInterval(0, 10_000, false), AdSkipInterval(20_000, 30_000, true))
        whenever(analysis.fastAnalysis("podcast", "episode", 60_000)).thenReturn(
            FastAdAnalysisResult(intervals, true, false, true),
        )
        controller.prepare(episode, false)
        runCurrent()
        controller.onPositionUpdated(episode, 5_000)
        verify(host, never()).seekPastAd(any())
        controller.onPositionUpdated(episode, 25_000)
        verify(host).seekPastAd(30_000)
    }
}
