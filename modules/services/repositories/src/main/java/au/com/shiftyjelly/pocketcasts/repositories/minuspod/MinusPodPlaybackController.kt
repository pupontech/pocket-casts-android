package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import android.content.Context
import androidx.media3.common.PlaybackException
import au.com.shiftyjelly.pocketcasts.models.entity.BaseEpisode
import au.com.shiftyjelly.pocketcasts.repositories.playback.EpisodeFileMetadata
import au.com.shiftyjelly.pocketcasts.repositories.playback.Player
import au.com.shiftyjelly.pocketcasts.utils.AppPlatform
import au.com.shiftyjelly.pocketcasts.utils.Util
import au.com.shiftyjelly.pocketcasts.utils.log.LogBuffer
import dagger.hilt.android.qualifiers.ApplicationContext
import javax.inject.Inject
import javax.inject.Singleton

/**
 * Owns the active MinusPod stream identity and forwards chapter lifecycle callbacks to
 * [MinusPodChapterProvider] so cut streams and downloads show their own chapters without
 * touching the publisher's Room chapter table.
 */
@Singleton
class MinusPodPlaybackController @Inject constructor(
    @ApplicationContext private val application: Context,
    private val minusPodAudioResolver: MinusPodAudioResolver,
    private val minusPodChapterProvider: MinusPodChapterProvider,
) {
    interface Host {
        fun currentPlayer(): Player?
    }

    @Volatile
    private var host: Host? = null

    @Volatile
    private var activeMinusPodStreamUuid: String? = null

    fun bind(host: Host) {
        this.host = host
    }

    fun observePlaybackSource(episodeUuid: String) = minusPodChapterProvider.observePlaybackSource(episodeUuid)

    fun onEpisodeChanged(episodeUuid: String) {
        if (activeMinusPodStreamUuid != episodeUuid) {
            activeMinusPodStreamUuid = null
        }
        minusPodChapterProvider.onEpisodeChanged(episodeUuid)
    }

    /**
     * Resolves an optional MinusPod ad-free stream URL for [episode] and records that this stream
     * is already ad-free so publisher-timeline intervals are never applied to it.
     */
    suspend fun applyStreamOverride(episode: BaseEpisode, isCastConnected: Boolean): Boolean {
        if (activeMinusPodStreamUuid == episode.uuid) {
            activeMinusPodStreamUuid = null
            minusPodChapterProvider.onPlaybackSource(episode.uuid, isMinusPod = false)
        }
        if (isCastConnected || episode.isDownloaded || Util.getAppPlatform(application) != AppPlatform.Phone) return false
        val resolved = minusPodAudioResolver.resolveEpisodeAudio(episode) ?: return false
        LogBuffer.i(LogBuffer.TAG_PLAYBACK, "Streaming MinusPod ad-free audio for episode ${episode.uuid}")
        episode.overrideStreamUrl = resolved.url
        episode.overrideStreamContentType = resolved.mimeType
        activeMinusPodStreamUuid = episode.uuid
        minusPodChapterProvider.onPlaybackSource(episode.uuid, isMinusPod = true)
        return true
    }

    fun takeStreamFallback(episode: BaseEpisode?, errorCode: Int?): Boolean {
        if (episode == null || episode.isDownloaded || episode.uuid != activeMinusPodStreamUuid || errorCode == null) return false
        if (errorCode !in PlaybackException.ERROR_CODE_IO_UNSPECIFIED..PlaybackException.ERROR_CODE_IO_READ_POSITION_OUT_OF_RANGE) return false
        activeMinusPodStreamUuid = null
        minusPodChapterProvider.onPlaybackSource(episode.uuid, isMinusPod = false)
        return true
    }

    fun onDurationAvailable(episode: BaseEpisode, durationMs: Long): Boolean {
        if (!isCutAudioActive(episode)) return false
        minusPodChapterProvider.onMinusPodDurationAvailable(episode.uuid, durationMs)
        return true
    }

    fun onMetadataAvailable(
        episode: BaseEpisode,
        episodeMetadata: EpisodeFileMetadata,
    ): Boolean {
        if (!isCutAudioActive(episode)) return false
        minusPodChapterProvider.onMinusPodNativeChapters(episode.uuid, episodeMetadata.chapters)
        return true
    }

    fun isCutAudioActive(episode: BaseEpisode?): Boolean {
        if (episode == null) return false
        val player = host?.currentPlayer()
        if (player?.isRemote == true) return false
        return if (player?.isStreaming ?: !episode.isDownloaded) {
            episode.uuid == activeMinusPodStreamUuid
        } else {
            isMinusPodDownload(episode.uuid, player?.filePath ?: episode.downloadedFilePath)
        }
    }

    /** Resolves the current audio source so chapters track the stream/download that is actually playing. */
    fun prepare(episode: BaseEpisode, isCastConnected: Boolean) {
        val cut = !isCastConnected && isCutAudioActive(episode)
        val cutFilePath = if (cut && activeMinusPodStreamUuid != episode.uuid) {
            host?.currentPlayer()?.filePath ?: episode.downloadedFilePath
        } else {
            null
        }
        minusPodChapterProvider.onPlaybackSource(episode.uuid, cut, cutFilePath)
    }
}
