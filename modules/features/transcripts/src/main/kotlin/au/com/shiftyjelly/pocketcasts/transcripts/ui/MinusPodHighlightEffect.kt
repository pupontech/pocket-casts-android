package au.com.shiftyjelly.pocketcasts.transcripts.ui

import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberUpdatedState
import au.com.shiftyjelly.pocketcasts.models.to.Transcript
import au.com.shiftyjelly.pocketcasts.models.to.TranscriptEntry
import au.com.shiftyjelly.pocketcasts.repositories.playback.PlaybackManager
import au.com.shiftyjelly.pocketcasts.repositories.playback.PlaybackState
import kotlinx.coroutines.delay

@Composable
internal fun MinusPodHighlightEffect(
    transcript: Transcript.Text,
    playbackManager: PlaybackManager,
    playback: PlaybackState?,
    onHighlightChange: (HighlightState) -> Unit,
) {
    val update by rememberUpdatedState(onHighlightChange)
    val playing = playback?.isPlaying == true
    val pausedPosition = playback?.positionMs.takeUnless { playing }
    LaunchedEffect(transcript, playbackManager, playback?.episodeUuid, playing, pausedPosition) {
        val uuid = transcript.episodeUuid
        if (playback?.episodeUuid != uuid) {
            update(HighlightState())
            return@LaunchedEffect
        }
        val timed = transcript.entries.any {
            it is TranscriptEntry.Text && it.startTimeMs >= 0 && it.endTimeMs > it.startTimeMs
        }
        if (!timed) return@LaunchedEffect
        var index = 0
        do {
            val episode = playbackManager.getCurrentEpisode()?.takeIf { it.uuid == uuid }
            val position = pausedPosition ?: episode?.let { playbackManager.getCurrentTimeMs(it) }
            val highlight = minusPodHighlight(transcript, position, playbackManager.isMinusPodPlayback(uuid), index)
            highlight.entryIndex?.let { index = it }
            update(highlight)
            if (playing) delay(200)
        } while (playing)
    }
}

internal fun minusPodHighlight(
    transcript: Transcript.Text,
    positionMs: Int?,
    matchingAudio: Boolean,
    cachedIndex: Int,
): HighlightState {
    if (!matchingAudio || positionMs == null || !transcript.usesMinusPodTimeline) return HighlightState()
    val cue = TranscriptCueHelper.resolveHighlight(transcript.entries, positionMs.toLong(), cachedIndex)
    return if (cue is HighlightOutcome.Show) HighlightState(cue.entryIndex, cue.wordIndex) else HighlightState()
}
