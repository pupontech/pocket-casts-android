package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import android.os.PowerManager
import androidx.work.Data
import androidx.work.ListenableWorker.Result
import androidx.work.WorkerFactory
import androidx.work.WorkerParameters
import androidx.work.testing.TestListenableWorkerBuilder
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.SponsorSkipperAudio
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve.SponsorSieveClassifier
import au.com.shiftyjelly.pocketcasts.utils.featureflag.Feature
import au.com.shiftyjelly.pocketcasts.utils.featureflag.FeatureFlag
import au.com.shiftyjelly.pocketcasts.utils.featureflag.FeatureProvider
import java.io.File
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.runTest
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeFalse
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.mockito.kotlin.mock
import org.mockito.kotlin.never
import org.mockito.kotlin.verify
import org.mockito.kotlin.verifyNoInteractions
import org.mockito.kotlin.whenever

class AdSkipScanWorkerTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    private val context = mock<Context>()
    private val powerManager = mock<PowerManager>()
    private val analysis = mock<AdSkipAnalysis>()
    private val model = mock<EnglishAdSpeechModel>()
    private val episodeContext = EpisodeAdContext(null, null)

    @Before
    fun setUp() {
        val flags = mock<FeatureProvider>()
        whenever(flags.hasFeature(Feature.LOCAL_DOWNLOAD_AD_SKIP)).thenReturn(true)
        whenever(flags.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)).thenReturn(true)
        FeatureFlag.initialize(listOf(flags))
        whenever(context.applicationContext).thenReturn(context)
        whenever(context.getSystemService(Context.POWER_SERVICE)).thenReturn(powerManager)
    }

    @After
    fun resetFlags() = FeatureFlag.clearProviders()

    @Test
    fun `SponsorSieve defers before running the transcript pre-pass in power saver`() = runTest {
        assumeTrue(SponsorSieveClassifier.enabled)
        whenever(powerManager.isPowerSaveMode).thenReturn(true)
        val file = temporaryFolder.newFile()

        assertEquals(Result.retry(), worker(file).doWork())
        assertEquals(Result.success(), worker(file, attempt = 3).doWork())
        verifyNoInteractions(analysis, model)
    }

    @Test
    fun `direct audio scan works while the speech model is unavailable`() = runTest {
        assumeTrue(SponsorSkipperAudio.enabled)
        val file = temporaryFolder.newFile()
        whenever(analysis.fastAnalysis(null, "episode", 0L, episodeContext)).thenReturn(
            FastAdAnalysisResult(emptyList(), false, false, false),
        )

        assertEquals(Result.success(), worker(file).doWork())
        verify(analysis).backgroundScan(file, episodeContext)
        verifyNoInteractions(model)
    }

    @Test
    fun `classic transcript pre-pass can run in power saver before deferring local ASR`() = runTest {
        assumeFalse(SponsorSieveClassifier.enabled || SponsorSkipperAudio.enabled)
        val file = temporaryFolder.newFile()
        whenever(powerManager.isPowerSaveMode).thenReturn(true)
        whenever(model.state).thenReturn(MutableStateFlow(EnglishAdSpeechModel.State.Installed))
        whenever(model.isInstalled()).thenReturn(true)
        whenever(analysis.fastAnalysis(null, "episode", 0L, episodeContext)).thenReturn(
            FastAdAnalysisResult(emptyList(), false, false, false),
        )

        assertEquals(Result.retry(), worker(file).doWork())
        verify(analysis).fastAnalysis(null, "episode", 0L, episodeContext)
        verify(analysis, never()).backgroundScan(file, episodeContext)
    }

    @Test
    fun `MinusPod cut downloads are skipped without running any analysis`() = runTest {
        val file = temporaryFolder.newFile("episode.minuspod.mp3")

        assertEquals(Result.success(), worker(file).doWork())
        verifyNoInteractions(analysis, model)
    }

    private fun worker(file: File, attempt: Int = 0): AdSkipScanWorker {
        val factory = object : WorkerFactory() {
            override fun createWorker(
                appContext: Context,
                workerClassName: String,
                workerParameters: WorkerParameters,
            ) = AdSkipScanWorker(appContext, workerParameters, analysis, model, mock(), mock(), mock())
        }
        val data = Data.Builder()
            .putString("episode_uuid", "episode")
            .putString("file_path", file.path)
            .build()
        return TestListenableWorkerBuilder.from(context, AdSkipScanWorker::class.java)
            .setWorkerFactory(factory)
            .setInputData(data)
            .setRunAttemptCount(attempt)
            .build()
    }
}
