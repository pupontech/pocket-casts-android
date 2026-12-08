package au.com.shiftyjelly.pocketcasts.player.view.nowplaying

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.ButtonDefaults
import androidx.compose.material.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.livedata.observeAsState
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.lifecycle.LiveData
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.distinctUntilChanged
import androidx.lifecycle.map
import au.com.shiftyjelly.pocketcasts.compose.PlayerColors
import au.com.shiftyjelly.pocketcasts.compose.components.TextH40
import au.com.shiftyjelly.pocketcasts.compose.components.TextP50
import au.com.shiftyjelly.pocketcasts.models.to.Chapters
import au.com.shiftyjelly.pocketcasts.player.viewmodel.PlayerViewModel
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipScanSource
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipUiStatus
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve.SponsorSieveClassifier
import au.com.shiftyjelly.pocketcasts.utils.toHhMmSs
import kotlin.math.roundToLong
import kotlin.time.Duration.Companion.milliseconds
import kotlinx.coroutines.flow.StateFlow
import au.com.shiftyjelly.pocketcasts.localization.R as LR

internal data class AdSkipTimeContext(
    val positionMs: Long = 0L,
    val playbackSpeed: Double = 1.0,
    val adjustRemainingTimeDuration: Boolean = false,
    val chapters: Chapters = Chapters(),
)

/**
 * Isolates per-second playback-position observations from [PlayerControls] so the play/pause and
 * skip buttons never recompose on playback ticks, and avoids observing position entirely when the
 * active banner does not display a live countdown.
 */
@Composable
internal fun AdSkipBannerHost(
    adSkipStatusFlow: StateFlow<AdSkipUiStatus>,
    listDataLive: LiveData<PlayerViewModel.ListData>,
    playerColors: PlayerColors,
    onSkipClick: (AdSkipInterval) -> Unit,
    onUndoClick: () -> Unit,
) {
    val adSkipStatus by adSkipStatusFlow.collectAsStateWithLifecycle()
    if (adSkipStatus is AdSkipUiStatus.Hidden) return

    val readyStatus = adSkipStatus as? AdSkipUiStatus.Ready
    val needsLivePosition = readyStatus?.nextAdStartMs != null
    val needsTimeContext = needsLivePosition ||
        adSkipStatus is AdSkipUiStatus.AutoSkipped ||
        adSkipStatus is AdSkipUiStatus.AdDetected

    val timeContext = if (needsTimeContext) {
        val observed by remember(listDataLive, needsLivePosition) {
            listDataLive.map {
                val header = it.podcastHeader
                val adjustTime = header.adjustRemainingTimeDuration
                val showCountdown = needsLivePosition && adjustTime
                AdSkipTimeContext(
                    positionMs = if (showCountdown) header.positionMs.toLong() else 0L,
                    playbackSpeed = if (adjustTime) header.playbackEffects.playbackSpeed else 1.0,
                    adjustRemainingTimeDuration = adjustTime,
                    chapters = if (showCountdown) header.chapters else Chapters(),
                )
            }.distinctUntilChanged()
        }.observeAsState(AdSkipTimeContext())
        observed
    } else {
        AdSkipTimeContext()
    }

    AdSkipStatusBanner(
        status = adSkipStatus,
        playerColors = playerColors,
        timeContext = timeContext,
        onSkipClick = onSkipClick,
        onUndoClick = onUndoClick,
    )
}

@Composable
internal fun AdSkipStatusBanner(
    status: AdSkipUiStatus,
    playerColors: PlayerColors,
    onSkipClick: (AdSkipInterval) -> Unit,
    onUndoClick: () -> Unit,
    timeContext: AdSkipTimeContext = AdSkipTimeContext(),
) {
    when (status) {
        AdSkipUiStatus.Hidden -> Unit

        is AdSkipUiStatus.AutoSkippedChapter -> {
            val label = if (status.chapterTitle.isNotBlank()) {
                stringResource(LR.string.ad_skip_auto_skipped_chapter_undo, status.chapterTitle)
            } else {
                stringResource(LR.string.ad_skip_auto_skipped_chapter_undo_generic)
            }
            TextButton(
                onClick = onUndoClick,
                shape = RoundedCornerShape(20.dp),
                colors = ButtonDefaults.textButtonColors(
                    backgroundColor = playerColors.contrast06.copy(alpha = 0.35f),
                    contentColor = playerColors.contrast01,
                ),
                modifier = Modifier.padding(top = 8.dp),
            ) {
                TextH40(
                    text = label,
                    color = playerColors.contrast01,
                    modifier = Modifier.padding(horizontal = 8.dp),
                )
            }
        }

        is AdSkipUiStatus.AutoSkipped -> {
            val adjustedMs = adjustAdDurationMs(
                rawDurationMs = status.interval.endMs - status.interval.startMs,
                playbackSpeed = timeContext.playbackSpeed,
                adjustRemainingTimeDuration = timeContext.adjustRemainingTimeDuration,
            )
            val durationLabel = formatAdDuration(adjustedMs)
            TextButton(
                onClick = onUndoClick,
                shape = RoundedCornerShape(20.dp),
                colors = ButtonDefaults.textButtonColors(
                    backgroundColor = playerColors.contrast06.copy(alpha = 0.35f),
                    contentColor = playerColors.contrast01,
                ),
                modifier = Modifier.padding(top = 8.dp),
            ) {
                TextH40(
                    text = stringResource(LR.string.ad_skip_auto_skipped_undo, durationLabel),
                    color = playerColors.contrast01,
                    modifier = Modifier.padding(horizontal = 8.dp),
                )
            }
        }

        is AdSkipUiStatus.AdDetected -> {
            val adjustedMs = adjustAdDurationMs(
                rawDurationMs = status.interval.endMs - status.interval.startMs,
                playbackSpeed = timeContext.playbackSpeed,
                adjustRemainingTimeDuration = timeContext.adjustRemainingTimeDuration,
            )
            val durationLabel = formatAdDuration(adjustedMs)
            TextButton(
                onClick = { onSkipClick(status.interval) },
                shape = RoundedCornerShape(20.dp),
                colors = ButtonDefaults.textButtonColors(
                    backgroundColor = playerColors.contrast01,
                    contentColor = playerColors.background01,
                ),
                modifier = Modifier.padding(top = 8.dp),
            ) {
                TextH40(
                    text = stringResource(LR.string.skip_detected_ad_with_duration, durationLabel),
                    color = playerColors.background01,
                    modifier = Modifier.padding(horizontal = 8.dp),
                )
            }
        }

        is AdSkipUiStatus.DownloadingModel -> {
            AdSkipStatusLabel(
                text = stringResource(LR.string.ad_skip_downloading_model, status.progressPercent),
                playerColors = playerColors,
            )
        }

        AdSkipUiStatus.ExtractingModel -> {
            AdSkipStatusLabel(
                text = stringResource(LR.string.ad_skip_extracting_model),
                playerColors = playerColors,
            )
        }

        is AdSkipUiStatus.Scanning -> {
            val text = if (status.detectedSoFar > 0) {
                stringResource(LR.string.ad_skip_scanning_progress_found, status.progressPercent, status.detectedSoFar)
            } else {
                stringResource(LR.string.ad_skip_scanning_progress, status.progressPercent)
            }
            AdSkipStatusLabel(
                text = text,
                playerColors = playerColors,
            )
        }

        is AdSkipUiStatus.SkippingSponsorChapters -> {
            val text = if (status.count == 1) {
                stringResource(LR.string.ad_skip_sponsor_chapters_one)
            } else {
                stringResource(LR.string.ad_skip_sponsor_chapters_many, status.count)
            }
            AdSkipStatusLabel(text = text, playerColors = playerColors)
        }

        is AdSkipUiStatus.Ready -> {
            val nextAdStartMs = status.nextAdStartMs
            val nextAdCountdownLabel = if (
                nextAdStartMs != null &&
                timeContext.adjustRemainingTimeDuration &&
                nextAdStartMs > timeContext.positionMs
            ) {
                val realUntilMs = realTimeUntilAdMs(
                    positionMs = timeContext.positionMs,
                    nextAdStartMs = nextAdStartMs,
                    playbackSpeed = timeContext.playbackSpeed,
                    adjustRemainingTimeDuration = true,
                    chapters = timeContext.chapters,
                )
                formatAdDuration(realUntilMs)
            } else {
                null
            }
            val baseText = when {
                status.adCount == 0 && status.scanSource == AdSkipScanSource.MINUS_POD -> {
                    stringResource(LR.string.ad_skip_minuspod_active)
                }

                status.adCount == 0 -> stringResource(LR.string.ad_skip_ready_none)

                status.adCount == 1 && nextAdStartMs != null && nextAdCountdownLabel != null -> stringResource(
                    LR.string.ad_skip_ready_next_one_in,
                    formatAdTimestamp(nextAdStartMs),
                    nextAdCountdownLabel,
                )

                status.adCount == 1 && nextAdStartMs != null -> stringResource(
                    LR.string.ad_skip_ready_next_one,
                    formatAdTimestamp(nextAdStartMs),
                )

                status.adCount == 1 -> stringResource(LR.string.ad_skip_ready_count_one)

                nextAdStartMs != null && nextAdCountdownLabel != null -> stringResource(
                    LR.string.ad_skip_ready_next_in,
                    status.adCount,
                    formatAdTimestamp(nextAdStartMs),
                    nextAdCountdownLabel,
                )

                nextAdStartMs != null -> stringResource(
                    LR.string.ad_skip_ready_next,
                    status.adCount,
                    formatAdTimestamp(nextAdStartMs),
                )

                else -> stringResource(LR.string.ad_skip_ready_count, status.adCount)
            }
            val sourceLabel = when (status.scanSource) {
                AdSkipScanSource.NONE -> null

                AdSkipScanSource.TRANSCRIPT -> stringResource(LR.string.ad_skip_source_transcript)

                AdSkipScanSource.PARAKEET -> stringResource(LR.string.ad_skip_source_parakeet)

                AdSkipScanSource.ZIPFORMER -> stringResource(LR.string.ad_skip_source_zipformer)

                AdSkipScanSource.SPONSOR_SKIPPER -> stringResource(LR.string.ad_skip_source_sponsorskipper)

                AdSkipScanSource.SPONSOR_SIEVE -> stringResource(
                    when {
                        SponsorSieveClassifier.isHybridFast -> LR.string.ad_skip_source_hybrid_fast
                        SponsorSieveClassifier.isDimensity1080Tuned -> LR.string.ad_skip_source_sponsorsieve_d1080
                        else -> LR.string.ad_skip_source_sponsorsieve
                    },
                )

                AdSkipScanSource.STREAM -> stringResource(LR.string.ad_skip_source_stream)

                AdSkipScanSource.MINUS_POD -> if (status.adCount == 0) {
                    null
                } else {
                    stringResource(LR.string.ad_skip_source_minuspod)
                }
            }
            AdSkipStatusLabel(
                text = formatReadyBannerText(baseText, sourceLabel),
                playerColors = playerColors,
            )
        }

        is AdSkipUiStatus.Failed -> {
            AdSkipStatusLabel(
                text = stringResource(LR.string.ad_skip_failed, status.message),
                playerColors = playerColors,
            )
        }
    }
}

@Composable
private fun AdSkipStatusLabel(
    text: String,
    playerColors: PlayerColors,
) {
    TextP50(
        text = text,
        color = playerColors.contrast02,
        modifier = Modifier
            .padding(top = 6.dp)
            .background(
                color = playerColors.contrast06.copy(alpha = 0.2f),
                shape = RoundedCornerShape(12.dp),
            )
            .padding(horizontal = 12.dp, vertical = 4.dp),
    )
}

internal fun adjustAdDurationMs(
    rawDurationMs: Long,
    playbackSpeed: Double,
    adjustRemainingTimeDuration: Boolean,
): Long {
    val clamped = rawDurationMs.coerceAtLeast(0L)
    if (!adjustRemainingTimeDuration) return clamped
    val safeSpeed = playbackSpeed.takeIf { it > 0.0 } ?: 1.0
    return (clamped / safeSpeed).roundToLong()
}

internal fun realTimeUntilAdMs(
    positionMs: Long,
    nextAdStartMs: Long,
    playbackSpeed: Double,
    adjustRemainingTimeDuration: Boolean,
    chapters: Chapters = Chapters(),
): Long {
    val startMs = positionMs.coerceAtLeast(0L)
    if (nextAdStartMs <= startMs) return 0L
    val rawDeltaMs = nextAdStartMs - startMs
    if (!adjustRemainingTimeDuration) return rawDeltaMs
    val skippedMs = chapters
        .asSequence()
        .filter { !it.selected }
        .sumOf { chapter ->
            val overlapStart = maxOf(chapter.startTime.inWholeMilliseconds, startMs)
            val overlapEnd = minOf(chapter.endTime.inWholeMilliseconds, nextAdStartMs)
            (overlapEnd - overlapStart).coerceAtLeast(0L)
        }
    val playableMs = (rawDeltaMs - skippedMs).coerceAtLeast(0L)
    val safeSpeed = playbackSpeed.takeIf { it > 0.0 } ?: 1.0
    return (playableMs / safeSpeed).roundToLong()
}

internal fun formatReadyBannerText(baseText: String, sourceLabel: String?): String = if (sourceLabel.isNullOrBlank()) baseText else "$baseText ($sourceLabel)"

internal fun formatAdTimestamp(timestampMs: Long): String {
    return timestampMs.coerceAtLeast(0L).milliseconds.toHhMmSs()
}

internal fun formatAdDuration(durationMs: Long): String {
    val totalSeconds = (durationMs.coerceAtLeast(0L) + 500L) / 1000L
    val hours = totalSeconds / 3600L
    val minutes = (totalSeconds % 3600L) / 60L
    val seconds = totalSeconds % 60L
    return if (hours > 0L) {
        "%d:%02d:%02d".format(hours, minutes, seconds)
    } else {
        "%d:%02d".format(minutes, seconds)
    }
}
