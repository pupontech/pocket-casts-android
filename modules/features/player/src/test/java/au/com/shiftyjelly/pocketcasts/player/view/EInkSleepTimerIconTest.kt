package au.com.shiftyjelly.pocketcasts.player.view

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.v2.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import au.com.shiftyjelly.pocketcasts.compose.AppTheme
import au.com.shiftyjelly.pocketcasts.compose.PlayerColors
import au.com.shiftyjelly.pocketcasts.compose.PodcastColors
import au.com.shiftyjelly.pocketcasts.player.view.shelf.SleepButton
import au.com.shiftyjelly.pocketcasts.ui.theme.Theme
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class EInkSleepTimerIconTest {
    @get:Rule
    val composeTestRule = createComposeRule()

    private val noopListener = object : SleepListener {
        override fun onMinutesClick(mins: Int) = Unit
        override fun onCustomClick() = Unit
        override fun onCustomMinusClick() = Unit
        override fun onCustomPlusClick() = Unit
        override fun onEndOfEpisodeClick() = Unit
        override fun onEndOfEpisodeMinusClick() = Unit
        override fun onEndOfEpisodePlusClick() = Unit
        override fun onEndOfChapterClick() = Unit
        override fun onEndOfChapterMinusClick() = Unit
        override fun onEndOfChapterPlusClick() = Unit
        override fun onAddMinutesClick(mins: Int) = Unit
        override fun onExtendEndOfChapterClick() = Unit
        override fun onExtendEndOfEpisodeClick() = Unit
        override fun onCancelClick() = Unit
        override fun onSettingsClick() = Unit
    }

    @Test
    fun `eink shelf sleep button triggers zero animation callbacks over 30 seconds while preserving accessibility`() {
        var animationCallbacks = 0
        composeTestRule.mainClock.autoAdvance = false
        composeTestRule.setContent {
            AppTheme(Theme.ThemeType.E_INK) {
                SleepButton(
                    playerColors = PlayerColors(Theme.ThemeType.E_INK, PodcastColors.ForUserEpisode),
                    onClick = {},
                    isSleepRunning = true,
                    onAnimationFrame = { animationCallbacks++ },
                )
            }
        }

        composeTestRule.mainClock.advanceTimeBy(30_000L)
        composeTestRule.waitForIdle()

        assertEquals(0, animationCallbacks)
        composeTestRule.onNodeWithContentDescription("Sleep timer").assertIsDisplayed()
    }

    @Test
    fun `color theme shelf sleep button animates normally when sleep timer is running`() {
        var animationCallbacks = 0
        composeTestRule.mainClock.autoAdvance = false
        composeTestRule.setContent {
            AppTheme(Theme.ThemeType.DARK) {
                SleepButton(
                    playerColors = PlayerColors(Theme.ThemeType.DARK, PodcastColors.ForUserEpisode),
                    onClick = {},
                    isSleepRunning = true,
                    onAnimationFrame = { animationCallbacks++ },
                )
            }
        }

        composeTestRule.mainClock.advanceTimeBy(1_000L)
        composeTestRule.waitForIdle()

        assertTrue("Expected color theme sleep button to run animation", animationCallbacks > 0)
        composeTestRule.onNodeWithContentDescription("Sleep timer").assertIsDisplayed()
    }

    @Test
    fun `eink sleep sheet triggers zero animation callbacks over 30 seconds while preserving countdown and accessibility`() {
        var animationCallbacks = 0
        val colors = SleepColors(
            contrast01 = Color.Black,
            contrast05 = Color.Gray,
            highlight = Color.Black,
        )
        composeTestRule.mainClock.autoAdvance = false
        composeTestRule.setContent {
            AppTheme(Theme.ThemeType.E_INK) {
                SleepAnimation(
                    colors = colors,
                    onAnimationFrame = { animationCallbacks++ },
                )
                SleepPage(
                    state = SleepState.RunningTime(timeLeftText = "14:59", hasChapters = true),
                    colors = colors,
                    listener = noopListener,
                )
            }
        }

        composeTestRule.mainClock.advanceTimeBy(30_000L)
        composeTestRule.waitForIdle()

        assertEquals(0, animationCallbacks)
        composeTestRule.onNodeWithText("14:59").assertIsDisplayed()
    }

    @Test
    fun `color theme sleep sheet animates normally`() {
        var animationCallbacks = 0
        val colors = SleepColors(
            contrast01 = Color.White,
            contrast05 = Color.Gray,
            highlight = Color.Cyan,
        )
        composeTestRule.mainClock.autoAdvance = false
        composeTestRule.setContent {
            AppTheme(Theme.ThemeType.DARK) {
                SleepAnimation(
                    colors = colors,
                    onAnimationFrame = { animationCallbacks++ },
                )
            }
        }

        composeTestRule.mainClock.advanceTimeBy(1_000L)
        composeTestRule.waitForIdle()

        assertTrue("Expected color theme sleep sheet to run animation", animationCallbacks > 0)
    }
}
