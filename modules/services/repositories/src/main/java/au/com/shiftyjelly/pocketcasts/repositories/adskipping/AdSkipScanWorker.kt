package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import androidx.hilt.work.HiltWorker
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.Data
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.Operation
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import au.com.shiftyjelly.pocketcasts.repositories.podcast.ChapterManager
import au.com.shiftyjelly.pocketcasts.repositories.podcast.EpisodeManager
import au.com.shiftyjelly.pocketcasts.utils.featureflag.Feature
import au.com.shiftyjelly.pocketcasts.utils.featureflag.FeatureFlag
import dagger.assisted.Assisted
import dagger.assisted.AssistedInject
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.first
import timber.log.Timber

/** Post-download Vosk ad scan. Best-effort: any non-fatal condition returns [Result.success] without retry. */
@HiltWorker
class AdSkipScanWorker @AssistedInject constructor(
    @Assisted context: Context,
    @Assisted params: WorkerParameters,
    private val adSkipAnalysis: AdSkipAnalysis,
    private val model: EnglishAdSpeechModel,
    private val episodeManager: EpisodeManager,
    private val chapterManager: ChapterManager,
    private val adSkipPreferences: AdSkipPreferences,
) : CoroutineWorker(context, params) {

    override suspend fun doWork(): Result {
        val episodeUuid = inputData.getString(EPISODE_UUID_KEY) ?: return Result.success()
        val podcastUuid = inputData.getString(PODCAST_UUID_KEY)
        val filePath = inputData.getString(FILE_PATH_KEY) ?: return Result.success()
        if (!FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)) return Result.success()
        if (!podcastUuid.isNullOrBlank() && adSkipPreferences.getPodcastMode(podcastUuid) == PodcastAdSkipMode.OFF) {
            Timber.i("AdSkipScanWorker: skipping Vosk scan for %s (podcast override OFF)", episodeUuid)
            return Result.success()
        }
        if (model.state.value !is EnglishAdSpeechModel.State.Installed) return Result.success()

        val file = File(filePath)
        if (!file.isFile || !file.canRead()) return Result.success()

        return try {
            val chapters = chapterManager.observerChaptersForEpisode(episodeUuid).first()
            if (SponsorChapterDetector.deselectSponsorChapters(chapters).second > 0) {
                Timber.i("AdSkipScanWorker: skipping Vosk scan for %s (sponsor chapters present)", episodeUuid)
                Result.success()
            } else {
                val fastResult = adSkipAnalysis.fastAnalysis(
                    podcastUuid = podcastUuid,
                    episodeUuid = episodeUuid,
                    episodeDurationMs = episodeManager.findEpisodeByUuid(episodeUuid)?.durationMs?.toLong() ?: 0L,
                )
                if (fastResult.shouldSkipLocalTranscription) {
                    Timber.i(
                        "AdSkipScanWorker: skipping Vosk scan for %s (full transcript available, intervals=%d)",
                        episodeUuid,
                        fastResult.intervals.size,
                    )
                } else {
                    adSkipAnalysis.backgroundScan(file)
                }
                Result.success()
            }
        } catch (error: CancellationException) {
            throw error
        } catch (error: Exception) {
            Timber.w(error, "AdSkipScanWorker: scan failed for %s", episodeUuid)
            Result.success()
        }
    }

    companion object {
        const val WORKER_TAG = "ad-skip-scan"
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
                ExistingWorkPolicy.KEEP,
                request,
            )
        }
    }
}
