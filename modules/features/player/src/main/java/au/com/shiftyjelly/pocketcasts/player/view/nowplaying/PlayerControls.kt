package au.com.shiftyjelly.pocketcasts.player.view.nowplaying

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.ButtonDefaults
import androidx.compose.material.ExperimentalMaterialApi
import androidx.compose.material.LocalRippleConfiguration
import androidx.compose.material.MaterialTheme
import androidx.compose.material.RippleConfiguration
import androidx.compose.material.RippleDefaults
import androidx.compose.material.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.livedata.observeAsState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.tooling.preview.PreviewParameter
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.map
import au.com.shiftyjelly.pocketcasts.compose.AppTheme
import au.com.shiftyjelly.pocketcasts.compose.PlayerColors
import au.com.shiftyjelly.pocketcasts.compose.components.AnimatedPlayPauseButton
import au.com.shiftyjelly.pocketcasts.compose.components.TextH40
import au.com.shiftyjelly.pocketcasts.compose.components.TextP50
import au.com.shiftyjelly.pocketcasts.compose.preview.ThemePreviewParameterProvider
import au.com.shiftyjelly.pocketcasts.compose.theme
import au.com.shiftyjelly.pocketcasts.player.R
import au.com.shiftyjelly.pocketcasts.player.viewmodel.PlayerViewModel
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipUiStatus
import au.com.shiftyjelly.pocketcasts.ui.theme.Theme
import com.airbnb.lottie.LottieProperty
import com.airbnb.lottie.SimpleColorFilter
import com.airbnb.lottie.compose.LottieAnimation
import com.airbnb.lottie.compose.LottieCompositionSpec
import com.airbnb.lottie.compose.rememberLottieAnimatable
import com.airbnb.lottie.compose.rememberLottieComposition
import com.airbnb.lottie.compose.rememberLottieDynamicProperties
import com.airbnb.lottie.compose.rememberLottieDynamicProperty
import kotlin.time.Duration
import kotlin.time.DurationUnit
import kotlin.time.toDuration
import kotlinx.coroutines.launch
import au.com.shiftyjelly.pocketcasts.localization.R as LR

@Composable
fun PlayerControls(
    playerColors: PlayerColors,
    playerViewModel: PlayerViewModel,
    modifier: Modifier = Modifier,
) {
    val playerControlsData by remember {
        playerViewModel.listDataLive
            .map {
                PlayerControlsData(
                    it.podcastHeader.isPlaying,
                    it.podcastHeader.skipBackwardInSecs.toDuration(DurationUnit.SECONDS),
                    it.podcastHeader.skipForwardInSecs.toDuration(DurationUnit.SECONDS),
                )
            }
    }.observeAsState(PlayerControlsData())

    val adSkipStatus by playerViewModel.adSkipStatus.collectAsStateWithLifecycle()
    Column(
        modifier = modifier,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Content(
            playerColors = playerColors,
            playerControlsData = playerControlsData,
            onPlayPauseClick = { playerViewModel.onPlayPauseClicked() },
            onSkipForwardClick = { playerViewModel.onSkipForwardClick() },
            onSkipBackClick = { playerViewModel.onSkipBackwardClick() },
            onSkipForwardLongPress = { playerViewModel.onSkipForwardLongClick() },
        )
        AdSkipStatusBanner(
            status = adSkipStatus,
            playerColors = playerColors,
            onSkipClick = { interval -> playerViewModel.skipSuggestedAd(interval) },
            onUndoClick = { playerViewModel.undoAutoSkippedAd() },
        )
    }
}

@Composable
private fun AdSkipStatusBanner(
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

@OptIn(ExperimentalMaterialApi::class)
@Composable
private fun Content(
    playerControlsData: PlayerControlsData,
    onPlayPauseClick: () -> Unit,
    onSkipForwardClick: () -> Unit,
    onSkipBackClick: () -> Unit,
    onSkipForwardLongPress: () -> Unit,
    modifier: Modifier = Modifier,
    playerColors: PlayerColors = MaterialTheme.theme.rememberPlayerColorsOrDefault(),
) {
    Row(
        modifier = modifier,
        horizontalArrangement = Arrangement.SpaceAround,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        SkipButton(
            skipDuration = playerControlsData.skipBackInSecs,
            contentDescription = stringResource(LR.string.skip_back),
            tintColor = playerColors.contrast01,
            onClick = onSkipBackClick,
        )

        AnimatedPlayPauseButton(
            isPlaying = playerControlsData.playing,
            onClick = onPlayPauseClick,
            iconTint = playerColors.background01,
            circleColor = playerColors.contrast01,
            modifier = Modifier.padding(horizontal = 24.dp),
        )

        SkipButton(
            skipDuration = playerControlsData.skipForwardInSecs,
            scaleX = -1f,
            contentDescription = stringResource(LR.string.skip_forward),
            tintColor = playerColors.contrast01,
            onClick = onSkipForwardClick,
            onLongClick = onSkipForwardLongPress,
        )
    }
}

@OptIn(ExperimentalMaterialApi::class, ExperimentalFoundationApi::class)
@Composable
private fun SkipButton(
    skipDuration: Duration,
    contentDescription: String,
    tintColor: Color,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    scaleX: Float = 1f,
    onLongClick: (() -> Unit)? = null,
) {
    val composition by rememberLottieComposition(LottieCompositionSpec.RawRes(R.raw.skip_button))
    val lottieAnimatable = rememberLottieAnimatable()
    val coroutineScope = rememberCoroutineScope()

    val dynamicProperties = rememberLottieDynamicProperties(
        rememberLottieDynamicProperty(
            property = LottieProperty.COLOR_FILTER,
            value = SimpleColorFilter(tintColor.toArgb()),
            keyPath = arrayOf("**"),
        ),
    )

    CompositionLocalProvider(
        LocalRippleConfiguration provides
            RippleConfiguration(
                color = Color.White,
                rippleAlpha = RippleDefaults.rippleAlpha(Color.White, true),
            ),
    ) {
        Box(
            modifier = modifier
                .size(80.dp)
                .clip(CircleShape)
                .combinedClickable(
                    role = Role.Button,
                    onClick = {
                        onClick()
                        coroutineScope.launch {
                            lottieAnimatable.animate(composition)
                        }
                    },
                    onLongClick = {
                        onLongClick?.let {
                            it.invoke()
                            coroutineScope.launch {
                                lottieAnimatable.animate(composition)
                            }
                        }
                    },
                )
                .clearAndSetSemantics {
                    this.contentDescription = contentDescription
                },
            contentAlignment = Alignment.Center,
        ) {
            LottieAnimation(
                composition = composition,
                progress = { lottieAnimatable.progress },
                dynamicProperties = dynamicProperties,
                modifier = Modifier
                    .scale(scaleX = scaleX, scaleY = 1f),
            )

            TextH40(
                text = "${skipDuration.inWholeSeconds}",
                color = tintColor,
                modifier = Modifier
                    .padding(top = 8.dp),
            )
        }
    }
}

private data class PlayerControlsData(
    val playing: Boolean = false,
    val skipBackInSecs: Duration = 30.toDuration(DurationUnit.SECONDS),
    val skipForwardInSecs: Duration = 15.toDuration(DurationUnit.SECONDS),
)

@Preview
@Composable
private fun PlayerControlsPreview(
    @PreviewParameter(ThemePreviewParameterProvider::class) theme: Theme.ThemeType,
) {
    AppTheme(theme) {
        Content(
            playerControlsData = PlayerControlsData(),
            onPlayPauseClick = {},
            onSkipForwardClick = {},
            onSkipBackClick = {},
            onSkipForwardLongPress = {},
        )
    }
}
