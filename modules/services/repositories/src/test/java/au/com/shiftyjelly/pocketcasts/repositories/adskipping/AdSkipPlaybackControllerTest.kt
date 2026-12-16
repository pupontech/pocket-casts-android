package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import androidx.media3.common.PlaybackException
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.models.to.Chapter
import au.com.shiftyjelly.pocketcasts.models.to.Chapters
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.SponsorSkipperAudio
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.minuspod.MinusPodAudioResolver
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.minuspod.MinusPodChapterProvider
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve.SponsorSieveClassifier
import au.com.shiftyjelly.pocketcasts.repositories.playback.EpisodeFileMetadata
import au.com.shiftyjelly.pocketcasts.repositories.playback.PlaybackState
import au.com.shiftyjelly.pocketcasts.repositories.playback.Player
import au.com.shiftyjelly.pocketcasts.utils.featureflag.Feature
import au.com.shiftyjelly.pocketcasts.utils.featureflag.FeatureFlag
import au.com.shiftyjelly.pocketcasts.utils.featureflag.FeatureProvider
import java.io.File
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.mockito.kotlin.any
import org.mockito.kotlin.anyOrNull
import org.mockito.kotlin.doSuspendableAnswer
import org.mockito.kotlin.mock
import org.mockito.kotlin.never
import org.mockito.kotlin.times
import org.mockito.kotlin.verify
import org.mockito.kotlin.whenever

@OptIn(ExperimentalCoroutinesApi::class)
class AdSkipPlaybackControllerTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @After
    fun resetFlags() = FeatureFlag.clearProviders()

    @Test
    fun `all enabled modes auto skip detected ads including missing return cues and episode tails`() = runTest {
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
        whenever(host.isCastConnected()).thenReturn(false)
        whenever(host.currentPlaybackState()).thenReturn(PlaybackState(durationMs = 60_000, positionMs = 5_000))
        val analysis = mock<AdSkipAnalysis>()
        whenever(analysis.modelState).thenReturn(MutableStateFlow(EnglishAdSpeechModel.State.Installed))
        whenever(analysis.fingerprintMappingVersion).thenReturn(MutableStateFlow(0L))
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.changes).thenReturn(MutableStateFlow(0L))
        whenever(prefs.getLlmConfig()).thenReturn(LlmConfig(false, LlmProvider.OPENAI, "", "", ""))
        whenever(prefs.getAsrModelPreset()).thenReturn(AsrModelPreset.ZIPFORMER_SMALL)
        whenever(prefs.getPodcastMode("podcast")).thenReturn(PodcastAdSkipMode.SUGGEST)
        val controller = AdSkipPlaybackController(context, backgroundScope, analysis, prefs, mock(), mock())
        controller.bind(host)
        controller.onEpisodeChanged("episode")
        val sponsor = Chapter("Ad break", 0.seconds, 10.seconds, index = 0, uiIndex = 1)
        val chapters = Chapters(listOf(sponsor, Chapter("Interview", 10.seconds, 60.seconds, index = 1, uiIndex = 2)))
        for (mode in PodcastAdSkipMode.entries) {
            whenever(prefs.getPodcastMode("podcast")).thenReturn(mode)
            assertEquals(mode != PodcastAdSkipMode.OFF, controller.isAutoSkipEnabledFor(episode))
        }
        whenever(prefs.getPodcastMode("podcast")).thenReturn(PodcastAdSkipMode.SUGGEST)
        assertFalse(controller.applySponsorChapters(chapters).first().selected)
        controller.applySponsorChapters(Chapters())
        val intervals = listOf(
            AdSkipInterval(0, 10_000, false),
            AdSkipInterval(20_000, 30_000, true),
            AdSkipInterval(50_000, 65_000, false),
        )
        analysis.stubFastResult(
            FastAdAnalysisResult(intervals, true, false, true),
        )
        controller.prepare(episode, false)
        runCurrent()

        whenever(host.isPlaying()).thenReturn(false)
        controller.onPositionUpdated(episode, 5_000)
        verify(host, never()).seekPastAd(any())
        whenever(host.isPlaying()).thenReturn(true)
        whenever(host.crossesSleepBoundary(5_000, 10_000)).thenReturn(true)
        controller.onPositionUpdated(episode, 5_000)
        verify(host, never()).seekPastAd(any())
        whenever(host.crossesSleepBoundary(5_000, 10_000)).thenReturn(false)

        controller.onPositionUpdated(episode, 5_000)
        verify(host).seekPastAd(10_000)
        controller.onPositionUpdated(episode, 25_000)
        verify(host).seekPastAd(30_000)
        controller.onPositionUpdated(episode, 55_000)
        verify(host).seekPastAd(60_000)
        controller.undoAutoSkippedAd()
        runCurrent()
        verify(host).seekPastAd(55_000)
        controller.onPositionUpdated(episode, 56_000)
        verify(host).seekPastAd(60_000)
    }

    @Test
    fun `manual seek into ad suppresses subsequent auto skips and undo suppresses refined bounds`() = runTest {
        val flags = mock<FeatureProvider>()
        whenever(flags.hasFeature(Feature.LOCAL_DOWNLOAD_AD_SKIP)).thenReturn(true)
        whenever(flags.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)).thenReturn(true)
        FeatureFlag.initialize(listOf(flags))

        val context = mock<Context>()
        val packages = mock<PackageManager>()
        whenever(context.packageManager).thenReturn(packages)
        whenever(context.packageName).thenReturn("test")
        whenever(packages.getApplicationInfo("test", PackageManager.GET_META_DATA)).thenReturn(mock<ApplicationInfo>())
        val episode = mock<PodcastEpisode>()
        whenever(episode.uuid).thenReturn("ep-seek")
        whenever(episode.podcastUuid).thenReturn("pod-seek")
        whenever(episode.isAudio).thenReturn(true)
        val player = mock<Player>()
        val host = mock<AdSkipPlaybackController.Host>()
        whenever(host.getCurrentEpisode()).thenReturn(episode)
        whenever(host.currentPlayer()).thenReturn(player)
        whenever(host.playbackScope).thenReturn(backgroundScope)
        whenever(host.isPlaying()).thenReturn(true)
        whenever(host.isCastConnected()).thenReturn(false)
        whenever(host.currentPlaybackState()).thenReturn(PlaybackState(durationMs = 120_000, positionMs = 0))
        val analysis = mock<AdSkipAnalysis>()
        whenever(analysis.modelState).thenReturn(MutableStateFlow(EnglishAdSpeechModel.State.Installed))
        whenever(analysis.fingerprintMappingVersion).thenReturn(MutableStateFlow(0L))
        val intervals = listOf(AdSkipInterval(20_000, 40_000, hasReturnCue = true))
        analysis.stubFastResult(
            FastAdAnalysisResult(intervals, true, true, true),
        )
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.changes).thenReturn(MutableStateFlow(0L))
        whenever(prefs.getLlmConfig()).thenReturn(LlmConfig(false, LlmProvider.OPENAI, "", "", ""))
        whenever(prefs.getAsrModelPreset()).thenReturn(AsrModelPreset.ZIPFORMER_SMALL)
        whenever(prefs.getPodcastMode("pod-seek")).thenReturn(PodcastAdSkipMode.AUTO)

        val controller = AdSkipPlaybackController(context, backgroundScope, analysis, prefs, mock(), mock())
        controller.bind(host)
        controller.onEpisodeChanged("ep-seek")
        controller.prepare(episode, false)
        runCurrent()

        // User manually seeks into 25_000ms -> suppresses this interval so next 1s tick doesn't re-skip.
        controller.onPositionUpdated(episode, 25_000, allowAutoSkip = false)
        controller.onPositionUpdated(episode, 26_000, allowAutoSkip = true)
        verify(host, never()).seekPastAd(any())
    }

    @Test
    fun `fingerprint mapping version update live remaps reference transcript intervals`() = runTest {
        val flags = mock<FeatureProvider>()
        whenever(flags.hasFeature(Feature.LOCAL_DOWNLOAD_AD_SKIP)).thenReturn(true)
        whenever(flags.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)).thenReturn(true)
        FeatureFlag.initialize(listOf(flags))

        val context = mock<Context>()
        val packages = mock<PackageManager>()
        whenever(context.packageManager).thenReturn(packages)
        whenever(context.packageName).thenReturn("test")
        whenever(packages.getApplicationInfo("test", PackageManager.GET_META_DATA)).thenReturn(mock<ApplicationInfo>())
        val episode = mock<PodcastEpisode>()
        whenever(episode.uuid).thenReturn("ep-fp")
        whenever(episode.podcastUuid).thenReturn("pod-fp")
        whenever(episode.isAudio).thenReturn(true)
        val player = mock<Player>()
        val host = mock<AdSkipPlaybackController.Host>()
        whenever(host.getCurrentEpisode()).thenReturn(episode)
        whenever(host.currentPlayer()).thenReturn(player)
        whenever(host.playbackScope).thenReturn(backgroundScope)
        whenever(host.isPlaying()).thenReturn(true)
        whenever(host.currentPlaybackState()).thenReturn(PlaybackState(durationMs = 300_000, positionMs = 0))
        val mappingVersion = MutableStateFlow(0L)
        val analysis = mock<AdSkipAnalysis>()
        whenever(analysis.modelState).thenReturn(MutableStateFlow(EnglishAdSpeechModel.State.Installed))
        whenever(analysis.fingerprintMappingVersion).thenReturn(mappingVersion)
        val refInterval = listOf(AdSkipInterval(60_000, 90_000, hasReturnCue = true))
        val shiftedInterval = listOf(AdSkipInterval(90_000, 120_000, hasReturnCue = true))
        analysis.stubFastResult(
            FastAdAnalysisResult(
                intervals = refInterval,
                hasFullTimedTranscript = true,
                transcriptIsGenerated = true,
                shouldSkipLocalTranscription = true,
                referenceTranscriptIntervals = refInterval,
            ),
        )
        whenever(analysis.remapReferenceIntervals("ep-fp", refInterval)).thenAnswer {
            if (mappingVersion.value == 0L) refInterval else shiftedInterval
        }
        whenever(analysis.currentDaiInsertionGaps("ep-fp")).thenReturn(emptyList())
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.changes).thenReturn(MutableStateFlow(0L))
        whenever(prefs.getLlmConfig()).thenReturn(LlmConfig(false, LlmProvider.OPENAI, "", "", ""))
        whenever(prefs.getAsrModelPreset()).thenReturn(AsrModelPreset.ZIPFORMER_SMALL)
        whenever(prefs.getPodcastMode("pod-fp")).thenReturn(PodcastAdSkipMode.AUTO)

        val controller = AdSkipPlaybackController(context, backgroundScope, analysis, prefs, mock(), mock())
        controller.bind(host)
        controller.onEpisodeChanged("ep-fp")
        controller.prepare(episode, false)
        runCurrent()
        assertEquals(refInterval, controller.adIntervals.value)

        mappingVersion.value = 1L
        runCurrent()
        assertEquals(shiftedInterval, controller.adIntervals.value)
    }

    @Test
    fun `disabled playback ticks are idle and release model only on disable transition`() = runTest {
        var featureEnabled = false
        val flags = mock<FeatureProvider>()
        whenever(flags.hasFeature(Feature.LOCAL_DOWNLOAD_AD_SKIP)).thenReturn(true)
        whenever(flags.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)).thenAnswer { featureEnabled }
        FeatureFlag.initialize(listOf(flags))

        val context = mock<Context>()
        val packages = mock<PackageManager>()
        whenever(context.packageManager).thenReturn(packages)
        whenever(context.packageName).thenReturn("test")
        whenever(packages.getApplicationInfo("test", PackageManager.GET_META_DATA)).thenReturn(mock<ApplicationInfo>())
        val episode = mock<PodcastEpisode>()
        whenever(episode.uuid).thenReturn("ep-idle")
        whenever(episode.podcastUuid).thenReturn("pod-idle")
        whenever(episode.isAudio).thenReturn(true)
        val player = mock<Player>()
        val host = mock<AdSkipPlaybackController.Host>()
        whenever(host.getCurrentEpisode()).thenReturn(episode)
        whenever(host.currentPlayer()).thenReturn(player)
        whenever(host.playbackScope).thenReturn(backgroundScope)
        whenever(host.isPlaying()).thenReturn(true)
        whenever(host.isCastConnected()).thenReturn(false)
        whenever(host.currentPlaybackState()).thenReturn(PlaybackState(durationMs = 120_000, positionMs = 0))
        val analysis = mock<AdSkipAnalysis>()
        whenever(analysis.modelState).thenReturn(MutableStateFlow(EnglishAdSpeechModel.State.Installed))
        whenever(analysis.fingerprintMappingVersion).thenReturn(MutableStateFlow(0L))
        analysis.stubFastResult(
            FastAdAnalysisResult(emptyList(), true, false, true),
        )
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.changes).thenReturn(MutableStateFlow(0L))
        whenever(prefs.getLlmConfig()).thenReturn(LlmConfig(false, LlmProvider.OPENAI, "", "", ""))
        whenever(prefs.getAsrModelPreset()).thenReturn(AsrModelPreset.ZIPFORMER_SMALL)
        whenever(prefs.getPodcastMode("pod-idle")).thenReturn(PodcastAdSkipMode.AUTO)

        var releaseCalls = 0
        val controller = AdSkipPlaybackController(context, backgroundScope, analysis, prefs, mock(), mock()).apply {
            releaseCachedModel = { releaseCalls++ }
        }
        controller.bind(host)

        // 60 disabled ticks while already disabled -> zero release jobs scheduled.
        repeat(60) { tick ->
            controller.onPositionUpdated(episode, tick * 1_000)
        }
        assertEquals(0, releaseCalls)

        // Enable, prepare, then disable -> releases once on transition, then zero on repeated disabled ticks.
        featureEnabled = true
        controller.prepare(episode, false)
        runCurrent()
        assertEquals(0, releaseCalls)

        featureEnabled = false
        controller.refresh()
        runCurrent()
        assertEquals(1, releaseCalls)

        repeat(60) { tick ->
            controller.onPositionUpdated(episode, tick * 1_000)
        }
        assertEquals(1, releaseCalls)
    }

    @Test
    fun `provisional transcript suggestions do not seek and final results replace them`() = runTest {
        assumeTrue(SponsorSieveClassifier.enabled)
        val fixture = fixture(backgroundScope)
        val provisional = AdSkipInterval(10_000L, 20_000L, true, AdPlaybackAction.SUGGEST_ONLY)
        val confirmed = AdSkipInterval(30_000L, 40_000L, true)
        val finish = CompletableDeferred<Unit>()
        val emitPartial = CompletableDeferred<(List<AdSkipInterval>) -> Unit>()
        val chapters = sponsorChapters(50, 60)
        fixture.controller.applySponsorChapters(chapters)
        whenever {
            fixture.analysis.fastAnalysis(any(), any(), any(), anyOrNull(), any(), any(), any(), anyOrNull(), any())
        } doSuspendableAnswer { invocation ->
            assertEquals(listOf(50_000L, 60_000L), invocation.getArgument<List<Long>>(5))
            assertEquals(listOf(50_000L..60_000L), invocation.getArgument<List<LongRange>>(8))
            val emit = invocation.getArgument<(List<AdSkipInterval>) -> Unit>(7)
            emitPartial.complete(emit)
            emit(listOf(provisional))
            finish.await()
            FastAdAnalysisResult(listOf(confirmed), true, false, true)
        }
        fixture.controller.prepare(fixture.episode, false)
        runCurrent()

        assertEquals(listOf(provisional), fixture.controller.adIntervals.value)
        fixture.controller.onPositionUpdated(fixture.episode, 15_000)
        runCurrent()
        assertEquals(provisional, fixture.controller.suggestedAd.value)
        verify(fixture.host, never()).seekPastAd(any())

        finish.complete(Unit)
        runCurrent()
        emitPartial.await()(listOf(provisional))
        runCurrent()
        assertEquals(listOf(confirmed), fixture.controller.adIntervals.value)
        fixture.controller.onPositionUpdated(fixture.episode, 15_000)
        verify(fixture.host, never()).seekPastAd(any())
        fixture.controller.onPositionUpdated(fixture.episode, 35_000)
        verify(fixture.host).seekPastAd(40_000)
    }

    @Test
    fun `chapters arriving during the pre-pass are used by the local scan`() = runTest {
        val file = temporaryFolder.newFile()
        val fixture = fixture(backgroundScope, file)
        val finishPrePass = CompletableDeferred<Unit>()
        whenever {
            fixture.analysis.fastAnalysis(any(), any(), any(), anyOrNull(), any(), any(), any(), anyOrNull(), any())
        } doSuspendableAnswer {
            finishPrePass.await()
            FastAdAnalysisResult(emptyList(), false, false, false)
        }
        whenever {
            fixture.analysis.intervals(any(), any(), any(), any(), anyOrNull(), any(), any())
        } doSuspendableAnswer { invocation ->
            assertEquals(listOf(10_000L, 20_000L), invocation.getArgument<List<Long>>(5))
            assertEquals(listOf(10_000L..20_000L), invocation.getArgument<List<LongRange>>(6))
            listOf(AdSkipInterval(22_000L, 28_000L, true))
        }
        fixture.controller.prepare(fixture.episode, false)
        runCurrent()

        fixture.controller.applySponsorChapters(sponsorChapters(10, 20))
        finishPrePass.complete(Unit)
        runCurrent()

        assertEquals(listOf(AdSkipInterval(22_000L, 28_000L, true)), fixture.controller.adIntervals.value)
    }

    @Test
    fun `late chapters remove a published duplicate and leave an adjacent ad eligible`() = runTest {
        val fixture = fixture(backgroundScope)
        val duplicate = AdSkipInterval(10_000L, 20_000L, true)
        val adjacent = AdSkipInterval(20_000L, 30_000L, true)
        fixture.stubFastResult(FastAdAnalysisResult(listOf(duplicate, adjacent), true, false, true))
        fixture.controller.prepare(fixture.episode, false)
        runCurrent()
        assertEquals(listOf(duplicate, adjacent), fixture.controller.adIntervals.value)
        fixture.controller.onPositionUpdated(fixture.episode, 15_000, allowAutoSkip = false)
        runCurrent()
        assertEquals(duplicate, fixture.controller.suggestedAd.value)

        fixture.controller.applySponsorChapters(sponsorChapters(10, 20))
        runCurrent()
        assertEquals(listOf(adjacent), fixture.controller.adIntervals.value)
        assertNull(fixture.controller.suggestedAd.value)
        fixture.controller.onPositionUpdated(fixture.episode, 15_000)
        verify(fixture.host, never()).seekPastAd(any())
        fixture.controller.onPositionUpdated(fixture.episode, 20_000)
        verify(fixture.host).seekPastAd(30_000)
    }

    @Test
    fun `an auto skipped interval does not suppress the next interval at its endpoint`() = runTest {
        val fixture = fixture(backgroundScope)
        val first = AdSkipInterval(10_000L, 20_000L, true)
        val second = AdSkipInterval(20_000L, 30_000L, true)
        fixture.stubFastResult(FastAdAnalysisResult(listOf(first, second), true, false, true))
        fixture.controller.prepare(fixture.episode, false)
        runCurrent()

        fixture.controller.onPositionUpdated(fixture.episode, 15_000)
        verify(fixture.host).seekPastAd(20_000)
        fixture.controller.onPositionUpdated(fixture.episode, 20_000)
        verify(fixture.host).seekPastAd(30_000)
    }

    @Test
    fun `DAI observer remaps transcripts and retries gaps only without direct audio detection`() = runTest {
        val file = temporaryFolder.newFile()
        val fixture = fixture(backgroundScope, file)
        val reference = listOf(AdSkipInterval(60_000L, 90_000L, true))
        val remapped = listOf(AdSkipInterval(90_000L, 120_000L, true))
        val dai = listOf(AdSkipInterval(10_000L, 30_000L, true))
        val gaps = listOf(8_000L..30_000L)
        fixture.stubFastResult(FastAdAnalysisResult(reference, true, true, true, reference))
        fixture.mappingVersion.value = 12L
        fixture.modelState.value = EnglishAdSpeechModel.State.NotDownloaded
        whenever(fixture.analysis.remapReferenceIntervals("episode", reference)).thenReturn(remapped)
        whenever(fixture.analysis.currentDaiInsertionGaps("episode")).thenReturn(gaps)
        whenever(fixture.analysis.scanDaiWindowsIfReady(file, gaps, null))
            .thenReturn(null)
            .thenThrow(IllegalStateException("decode failed"))
            .thenReturn(dai)

        fixture.controller.prepare(fixture.episode, false)
        runCurrent()
        assertEquals(remapped, fixture.controller.adIntervals.value)
        if (SponsorSkipperAudio.enabled) {
            fixture.modelState.value = EnglishAdSpeechModel.State.Installed
            fixture.mappingVersion.value++
            runCurrent()
            assertEquals(remapped, fixture.controller.adIntervals.value)
            verify(fixture.analysis, never()).currentDaiInsertionGaps(any())
            verify(fixture.analysis, never()).scanDaiWindowsIfReady(any(), any(), anyOrNull())
            return@runTest
        }
        verify(fixture.analysis).scanDaiWindowsIfReady(file, gaps, null)

        fixture.modelState.value = EnglishAdSpeechModel.State.Installed
        runCurrent()
        assertEquals(remapped, fixture.controller.adIntervals.value)
        verify(fixture.analysis, times(2)).scanDaiWindowsIfReady(file, gaps, null)

        fixture.mappingVersion.value++
        runCurrent()
        assertEquals(dai + remapped, fixture.controller.adIntervals.value)
        fixture.mappingVersion.value++
        runCurrent()
        verify(fixture.analysis, times(3)).scanDaiWindowsIfReady(file, gaps, null)
    }

    @Test
    fun `cast ticks clear a local scan once and stay idle until cast disconnects`() = runTest {
        val fixture = fixture(backgroundScope)
        val interval = AdSkipInterval(10_000L, 20_000L, true)
        fixture.stubFastResult(FastAdAnalysisResult(listOf(interval), true, false, true))
        fixture.controller.prepare(fixture.episode, false)
        runCurrent()
        assertEquals(listOf(interval), fixture.controller.adIntervals.value)
        whenever(fixture.host.isCastConnected()).thenReturn(true)
        // An unobserved UUID would cause prepare() to register chapters every time it is called.
        fixture.controller.onEpisodeChanged("another-episode")
        repeat(60) { fixture.controller.onPositionUpdated(fixture.episode, 15_000) }
        runCurrent()
        assertEquals(emptyList<AdSkipInterval>(), fixture.controller.adIntervals.value)
        verify(fixture.host, never()).ensureChaptersObserved(any())
        verify(fixture.host, never()).seekPastAd(any())

        whenever(fixture.host.isCastConnected()).thenReturn(false)
        fixture.controller.onPositionUpdated(fixture.episode, 15_000)
        runCurrent()
        assertEquals(listOf(interval), fixture.controller.adIntervals.value)
        verify(fixture.host).ensureChaptersObserved("episode")
    }

    @Test
    fun minusPodStreamSuppressesLocalTimelineAnalysisAndSponsorChapters() = runTest {
        val resolver = mock<MinusPodAudioResolver>()
        val realEpisode = PodcastEpisode(
            uuid = "episode",
            podcastUuid = "podcast",
            title = "Test",
            publishedDate = java.util.Date(),
        )
        whenever(resolver.resolveEpisodeAudio(realEpisode)).thenReturn(
            MinusPodAudioResolver.ResolvedAudio(
                url = "https://minuspod.example.com/ep.m4a?key=k",
                mimeType = "audio/mp4",
            ),
        )
        val fixture = fixture(backgroundScope, episodeOverride = realEpisode, minusPodResolver = resolver)
        val applied = fixture.controller.applyMinusPodStreamOverride(realEpisode, isCastConnected = false)
        assertTrue(applied)
        assertEquals("https://minuspod.example.com/ep.m4a?key=k", realEpisode.overrideStreamUrl)
        assertEquals("audio/mp4", realEpisode.overrideStreamContentType)

        val chapters = fixture.controller.applySponsorChapters(sponsorChapters(10, 60))
        assertTrue(chapters.isEmpty())

        fixture.controller.prepare(realEpisode, isCastConnected = false)
        runCurrent()

        verify(fixture.analysis, never()).fastAnalysis(any(), any(), any(), anyOrNull(), any(), any(), any(), anyOrNull(), any())
        assertEquals(emptyList<AdSkipInterval>(), fixture.controller.adIntervals.value)
        assertEquals(
            AdSkipUiStatus.Ready(adCount = 0, nextAdStartMs = null, scanSource = AdSkipScanSource.MINUS_POD),
            fixture.controller.adSkipStatus.value,
        )
    }

    @Test
    fun minusPodDownloadSuppressesPublisherTimelineWithoutAnActiveStream() = runTest {
        val file = temporaryFolder.newFile("episode.minuspod.mp3")
        val fixture = fixture(backgroundScope, file = file)

        assertTrue(fixture.controller.isMinusPodAudio(fixture.episode))
        assertTrue(fixture.controller.applySponsorChapters(sponsorChapters(10, 60)).isEmpty())
        assertFalse(fixture.controller.takeMinusPodStreamFallback(fixture.episode, PlaybackException.ERROR_CODE_IO_BAD_HTTP_STATUS))
        fixture.controller.prepare(fixture.episode, isCastConnected = false)
        runCurrent()
        verify(fixture.analysis, never()).fastAnalysis(any(), any(), any(), anyOrNull(), any(), any(), any(), anyOrNull(), any())
        val status = fixture.controller.adSkipStatus.value as AdSkipUiStatus.Ready
        assertEquals(AdSkipScanSource.MINUS_POD, status.scanSource)
    }

    @Test
    fun minusPodStreamFallsBackOnceForMediaIoErrors() = runTest {
        val episode = PodcastEpisode(uuid = "episode", publishedDate = java.util.Date())
        val resolver = mock<MinusPodAudioResolver>()
        whenever(resolver.resolveEpisodeAudio(episode)).thenReturn(
            MinusPodAudioResolver.ResolvedAudio("https://minuspod.example.com/episode.mp3", "audio/mpeg"),
        )
        val fixture = fixture(backgroundScope, episodeOverride = episode, minusPodResolver = resolver)
        assertTrue(fixture.controller.applyMinusPodStreamOverride(episode, isCastConnected = false))

        assertFalse(fixture.controller.takeMinusPodStreamFallback(episode, PlaybackException.ERROR_CODE_DECODING_FAILED))
        assertTrue(fixture.controller.takeMinusPodStreamFallback(episode, PlaybackException.ERROR_CODE_IO_BAD_HTTP_STATUS))
        assertFalse(fixture.controller.takeMinusPodStreamFallback(episode, PlaybackException.ERROR_CODE_IO_BAD_HTTP_STATUS))
        assertFalse(fixture.controller.isMinusPodAudio(episode))
    }

    @Test
    fun minusPodStreamForwardsCutChaptersDurationAndMetadataWithoutTouchingPublisherTimeline() = runTest {
        val episode = PodcastEpisode(uuid = "episode", podcastUuid = "podcast", title = "Test", publishedDate = java.util.Date())
        val resolver = mock<MinusPodAudioResolver>()
        val chapterProvider = mock<MinusPodChapterProvider>()
        val cutChapters = Chapters(
            listOf(
                Chapter("Intro", 0.seconds, 60.seconds, index = -1, uiIndex = 1, selected = true),
                Chapter("Skipped Topic", 60.seconds, 120.seconds, index = -2, uiIndex = 2, selected = false),
            ),
        )
        whenever(resolver.resolveEpisodeAudio(episode)).thenReturn(
            MinusPodAudioResolver.ResolvedAudio("https://minuspod.example.com/episode.mp3", "audio/mpeg"),
        )

        val fixture = fixture(
            backgroundScope,
            episodeOverride = episode,
            minusPodResolver = resolver,
            minusPodChapterProvider = chapterProvider,
        )
        assertTrue(fixture.controller.applyMinusPodStreamOverride(episode, isCastConnected = false))
        verify(chapterProvider).onPlaybackSource("episode", true)

        assertEquals(cutChapters, fixture.controller.applySponsorChapters(cutChapters))
        assertFalse(fixture.controller.shouldSkipDeselectedChapter(cutChapters[0], 5_000L))
        assertTrue(fixture.controller.shouldSkipDeselectedChapter(cutChapters[1], 65_000L))

        assertTrue(fixture.controller.onMinusPodDurationAvailable(episode, 180_000L))
        verify(chapterProvider).onMinusPodDurationAvailable("episode", 180_000L)

        val metadata = EpisodeFileMetadata().apply {
            chapters = cutChapters
        }
        assertTrue(fixture.controller.onMinusPodMetadataAvailable(episode, metadata))
        verify(chapterProvider).onMinusPodNativeChapters("episode", cutChapters)

        assertTrue(fixture.controller.takeMinusPodStreamFallback(episode, PlaybackException.ERROR_CODE_IO_BAD_HTTP_STATUS))
        verify(chapterProvider).onPlaybackSource("episode", false)
    }

    private suspend fun fixture(
        scope: CoroutineScope,
        file: File? = null,
        episodeOverride: PodcastEpisode? = null,
        minusPodResolver: MinusPodAudioResolver = mock(),
        minusPodChapterProvider: MinusPodChapterProvider = mock(),
    ): Fixture {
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
        val episode = episodeOverride ?: mock<PodcastEpisode>().also { ep ->
            whenever(ep.uuid).thenReturn("episode")
            whenever(ep.podcastUuid).thenReturn("podcast")
            whenever(ep.isAudio).thenReturn(true)
            whenever(ep.isDownloaded).thenReturn(file != null)
            whenever(ep.downloadedFilePath).thenReturn(file?.absolutePath)
        }
        val player = mock<Player>()
        whenever(player.filePath).thenReturn(file?.absolutePath)
        whenever(player.isStreaming).thenReturn(file == null)
        val host = mock<AdSkipPlaybackController.Host>()
        whenever(host.getCurrentEpisode()).thenReturn(episode)
        whenever(host.currentPlayer()).thenReturn(player)
        whenever(host.playbackScope).thenReturn(scope)
        whenever(host.isPlaying()).thenReturn(true)
        whenever(host.isCastConnected()).thenReturn(false)
        whenever(host.currentPlaybackState()).thenReturn(PlaybackState(durationMs = 300_000, positionMs = 15_000))
        val analysis = mock<AdSkipAnalysis>()
        val modelState = MutableStateFlow<EnglishAdSpeechModel.State>(EnglishAdSpeechModel.State.Installed)
        val mappingVersion = MutableStateFlow(0L)
        whenever(analysis.modelState).thenReturn(modelState)
        whenever(analysis.fingerprintMappingVersion).thenReturn(mappingVersion)
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.changes).thenReturn(MutableStateFlow(0L))
        whenever(prefs.getLlmConfig()).thenReturn(LlmConfig(false, LlmProvider.OPENAI, "", "", ""))
        whenever(prefs.getAsrModelPreset()).thenReturn(AsrModelPreset.ZIPFORMER_SMALL)
        whenever(prefs.getPodcastMode("podcast")).thenReturn(PodcastAdSkipMode.AUTO)
        val controller = AdSkipPlaybackController(context, scope, analysis, prefs, minusPodResolver, minusPodChapterProvider)
        controller.bind(host)
        controller.onEpisodeChanged("episode")
        return Fixture(controller, episode, host, analysis, modelState, mappingVersion)
    }

    private fun sponsorChapters(startSeconds: Int, endSeconds: Int) = Chapters(
        listOf(
            Chapter("Ad break", startSeconds.seconds, endSeconds.seconds, index = 0, uiIndex = 1),
            Chapter("Interview", endSeconds.seconds, 300.seconds, index = 1, uiIndex = 2),
        ),
    )

    private suspend fun AdSkipAnalysis.stubFastResult(result: FastAdAnalysisResult) {
        whenever(fastAnalysis(any(), any(), any(), anyOrNull(), any(), any(), any(), anyOrNull(), any())).thenReturn(result)
    }

    private inner class Fixture(
        val controller: AdSkipPlaybackController,
        val episode: PodcastEpisode,
        val host: AdSkipPlaybackController.Host,
        val analysis: AdSkipAnalysis,
        val modelState: MutableStateFlow<EnglishAdSpeechModel.State>,
        val mappingVersion: MutableStateFlow<Long>,
    ) {
        suspend fun stubFastResult(result: FastAdAnalysisResult) = analysis.stubFastResult(result)
    }
}
