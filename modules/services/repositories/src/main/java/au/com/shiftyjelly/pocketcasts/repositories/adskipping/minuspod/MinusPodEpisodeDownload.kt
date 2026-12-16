package au.com.shiftyjelly.pocketcasts.repositories.adskipping.minuspod

import android.content.Context
import au.com.shiftyjelly.pocketcasts.models.entity.BaseEpisode
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.repositories.download.EpisodeDownloader
import au.com.shiftyjelly.pocketcasts.repositories.file.FileStorage
import au.com.shiftyjelly.pocketcasts.utils.AppPlatform
import au.com.shiftyjelly.pocketcasts.utils.Util
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.File
import java.io.IOException
import java.io.InterruptedIOException
import javax.inject.Inject
import kotlinx.coroutines.runBlocking

class MinusPodEpisodeDownload @Inject constructor(
    @ApplicationContext private val context: Context,
    private val resolver: MinusPodAudioResolver,
    private val fileStorage: FileStorage,
    private val minusPodChapters: MinusPodChapterProvider,
) {
    /** A null result selects the normal publisher download path in the worker. */
    internal fun downloadIfAvailable(
        episode: BaseEpisode,
        downloader: EpisodeDownloader,
        isStopped: () -> Boolean,
        isOutOfStorage: (Throwable) -> Boolean,
    ): EpisodeDownloader.Result? {
        if (episode !is PodcastEpisode || Util.getAppPlatform(context) != AppPlatform.Phone || isStopped()) return null
        val audio = runBlocking { resolver.resolveEpisodeAudio(episode) } ?: return null
        if (isStopped()) return null

        val source = episode.copy(downloadUrl = audio.url, fileType = audio.mimeType, sizeInBytes = 0L)
        val file = fileStorage.getOrCreatePodcastEpisodeFile(source)?.asMinusPodFile() ?: return null
        // Publish the source-marked filename only after a complete transfer.
        val stagingFile = file.resolveSibling(".${file.name}.part")
        val result = downloader.download(
            episode = source,
            downloadFile = stagingFile,
            tempFile = fileStorage.getOrCreatePodcastEpisodeTempFile(source).asMinusPodFile(),
            httpClient = resolver.mediaClient,
            requireAudio = true,
        )
        return when (result) {
            is EpisodeDownloader.Result.Success -> {
                if (!isStopped() && stagingFile.renameTo(file)) {
                    runCatching { runBlocking { minusPodChapters.prefetchForDownload(episode, file) } }
                    EpisodeDownloader.Result.Success(file)
                } else {
                    stagingFile.delete()
                    val error = if (isStopped()) InterruptedIOException("Download stopped") else IOException("Could not save MinusPod audio")
                    EpisodeDownloader.Result.ExceptionFailure(error)
                }
            }

            is EpisodeDownloader.Result.ExceptionFailure -> when {
                isStopped() -> EpisodeDownloader.Result.ExceptionFailure(InterruptedIOException("Download stopped"))
                isOutOfStorage(result.throwable) -> result
                result.throwable is IOException -> null
                else -> EpisodeDownloader.Result.ExceptionFailure(IOException("MinusPod download failed"))
            }

            is EpisodeDownloader.Result.Failure -> if (isStopped()) result else null
        }
    }
}

private const val MINUSPOD_FILE_SUFFIX = ".minuspod"

internal fun File.asMinusPodFile(): File = resolveSibling("$nameWithoutExtension$MINUSPOD_FILE_SUFFIX.$extension")

internal fun File.minusPodEpisodeUuid(): String? = nameWithoutExtension.takeIf { it.endsWith(MINUSPOD_FILE_SUFFIX) }?.removeSuffix(MINUSPOD_FILE_SUFFIX)

internal fun isMinusPodDownload(episodeUuid: String, filePath: String?): Boolean = filePath != null && File(filePath).minusPodEpisodeUuid() == episodeUuid
