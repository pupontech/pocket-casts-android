package au.com.shiftyjelly.pocketcasts.player.view.nowplaying

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.ButtonDefaults
import androidx.compose.material.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import au.com.shiftyjelly.pocketcasts.compose.PlayerColors
import au.com.shiftyjelly.pocketcasts.compose.components.TextH40
import au.com.shiftyjelly.pocketcasts.compose.components.TextP50
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipUiStatus
import au.com.shiftyjelly.pocketcasts.localization.R as LR

@Composable
internal fun AdSkipStatusBanner(
    status: AdSkipUiStatus,
    playerColors: PlayerColors,
    onSkipClick: (AdSkipInterval) -> Unit,
    onUndoClick: () -> Unit,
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
            val durationLabel = formatAdTime(status.interval.endMs - status.interval.startMs)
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
            val durationLabel = formatAdTime(status.interval.endMs - status.interval.startMs)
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
            val text = when {
                status.adCount == 0 -> stringResource(LR.string.ad_skip_ready_none)

                status.adCount == 1 && nextAdStartMs != null -> stringResource(
                    LR.string.ad_skip_ready_next_one,
                    formatAdTime(nextAdStartMs),
                )

                status.adCount == 1 -> stringResource(LR.string.ad_skip_ready_count_one)

                nextAdStartMs != null -> stringResource(
                    LR.string.ad_skip_ready_next,
                    status.adCount,
                    formatAdTime(nextAdStartMs),
                )

                else -> stringResource(LR.string.ad_skip_ready_count, status.adCount)
            }
            AdSkipStatusLabel(text = text, playerColors = playerColors)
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

private fun formatAdTime(durationMs: Long): String {
    val totalSeconds = (durationMs.coerceAtLeast(0L) + 500L) / 1000L
    val minutes = totalSeconds / 60L
    val seconds = totalSeconds % 60L
    return "%d:%02d".format(minutes, seconds)
}
