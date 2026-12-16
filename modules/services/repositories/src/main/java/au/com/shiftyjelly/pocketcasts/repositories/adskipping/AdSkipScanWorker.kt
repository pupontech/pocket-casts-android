package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import android.os.Build
import android.os.PowerManager
import androidx.hilt.work.HiltWorker
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.Data
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.Operation
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.SponsorSkipperAudio
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve.SponsorSieveClassifier
import au.com.shiftyjelly.pocketcasts.repositories.minuspod.isMinusPodDownload
import au.com.shiftyjelly.pocketcasts.repositories.podcast.EpisodeManager
import au.com.shiftyjelly.pocketcasts.repositories.podcast.PodcastManager
import au.com.shiftyjelly.pocketcasts.utils.featureflag.Feature
import au.com.shiftyjelly.pocketcasts.utils.featureflag.FeatureFlag
import dagger.assisted.Assisted
import dagger.assisted.AssistedInject
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import timber.log.Timber

/**
 * Post-download ad scan worker. Runs transcript/show-notes pre-pass first (even before the speech
 * model is installed), then performs single-worker low-priority on-device ASR when needed,
 * yielding cleanly under power-saver or thermal pressure.
 */
@HiltWorker
class AdSkipScanWorker @AssistedInject constructor(
    @Assisted context: Context,
    @Assisted params: WorkerParameters,
    private val adSkipAnalysis: AdSkipAnalysis,
    private val model: EnglishAdSpeechModel,
    private val episodeManager: EpisodeManager,
    private val podcastManager: PodcastManager,
    private val adSkipPreferences: AdSkipPreferences,
) : CoroutineWorker(context, params) {

    override suspend fun doWork(): Result {
        val episodeUuid = inputData.getString(EPISODE_UUID_KEY) ?: return Result.success()
        val podcastUuid = inputData.getString(PODCAST_UUID_KEY)
        val filePath = inputData.getString(FILE_PATH_KEY) ?: return Result.success()
        if (!FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)) return Result.success()
        if (isMinusPodDownload(episodeUuid, filePath)) {
            Timber.i("AdSkipScanWorker: skipping scan for %s (MinusPod cut download)", episodeUuid)
            return Result.success()
        }
        if (!podcastUuid.isNullOrBlank() && adSkipPreferences.getPodcastMode(podcastUuid) == PodcastAdSkipMode.OFF) {
            Timber.i("AdSkipScanWorker: skipping scan for %s (podcast override OFF)", episodeUuid)
            return Result.success()
        }

        val file = File(filePath)
        if (!file.isFile || !file.canRead()) return Result.success()

        return try {
            if (SponsorSieveClassifier.enabled && isUnderPowerOrThermalPressure()) {
                return deferForPressure(episodeUuid)
            }
            val episode = episodeManager.findEpisodeByUuid(episodeUuid)
            val podcastTitle = podcastUuid?.takeIf { it.isNotBlank() }?.let {
                runCatching { podcastManager.findPodcastByUuid(it)?.title }.getOrNull()
            }
            val episodeContext = EpisodeAdContext(
                podcastTitle = podcastTitle,
                episodeTitle = episode?.title,
            )

            // Always run fast transcript/show-notes analysis first, even if speech model isn't ready.
            val fastResult = adSkipAnalysis.fastAnalysis(
                podcastUuid = podcastUuid,
                episodeUuid = episodeUuid,
                episodeDurationMs = episode?.durationMs?.toLong() ?: 0L,
                episodeContext = episodeContext,
            )
            if (fastResult.shouldSkipLocalTranscription) {
                Timber.i(
                    "AdSkipScanWorker: skipping local ASR for %s (full transcript available, intervals=%d)",
                    episodeUuid,
                    fastResult.intervals.size,
                )
                return Result.success()
            }

            if (!SponsorSkipperAudio.enabled) {
                // Retry later if the speech model is still being prepared.
                val currentModelState = model.state.value
                if (currentModelState is EnglishAdSpeechModel.State.Downloading ||
                    currentModelState is EnglishAdSpeechModel.State.Extracting
                ) {
                    return retryOrFinish()
                }
                if (!model.isInstalled()) return Result.success()
            }

            if (isUnderPowerOrThermalPressure()) {
                return deferForPressure(episodeUuid)
            }

            adSkipAnalysis.backgroundScan(file, episodeContext = episodeContext)
            Result.success()
        } catch (error: CancellationException) {
            if (!currentCoroutineContext().isActive) throw error
            Timber.i("AdSkipScanWorker: background scan yielded for %s; rescheduling", episodeUuid)
            retryOrFinish()
        } catch (error: Exception) {
            Timber.w(error, "AdSkipScanWorker: scan failed for %s", episodeUuid)
            Result.success()
        }
    }

    private fun deferForPressure(episodeUuid: String): Result {
        Timber.i("AdSkipScanWorker: deferring scan for %s due to power-saver/thermal pressure", episodeUuid)
        return retryOrFinish()
    }

    private fun retryOrFinish(): Result = if (runAttemptCount < MAX_RETRY_ATTEMPTS) Result.retry() else Result.success()

    private fun isUnderPowerOrThermalPressure(): Boolean {
        val powerManager = applicationContext.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return false
        if (powerManager.isPowerSaveMode) return true
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            if (powerManager.currentThermalStatus >= PowerManager.THERMAL_STATUS_MODERATE) return true
        }
        return false
    }

    companion object {
        const val WORKER_TAG = "ad-skip-scan"
        private const val MAX_RETRY_ATTEMPTS = 3
        private const val EPISODE_UUID_KEY = "episode_uuid"
        private const val PODCAST_UUID_KEY = "podcast_uuid"
        private const val FILE_PATH_KEY = "file_path"

        fun enqueue(
            context: Context,
            episodeUuid: String,
            filePath: String,
            podcastUuid: String? = null,
        ): Operation? {
            if (!FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)) return null
            val request = OneTimeWorkRequestBuilder<AdSkipScanWorker>()
                .setConstraints(Constraints.Builder().setRequiresBatteryNotLow(true).build())
                .setInputData(
                    Data.Builder()
                        .putString(EPISODE_UUID_KEY, episodeUuid)
                        .putString(PODCAST_UUID_KEY, podcastUuid)
                        .putString(FILE_PATH_KEY, filePath)
                        .build(),
                )
                .addTag(WORKER_TAG)
                .build()
            return WorkManager.getInstance(context).enqueueUniqueWork(
                "ad-skip-scan-$episodeUuid",
                ExistingWorkPolicy.REPLACE,
                request,
            )
        }
    }
}
