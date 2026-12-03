package au.com.shiftyjelly.pocketcasts.player.view

import android.graphics.Color
import android.widget.SeekBar
import android.widget.TextView
import androidx.appcompat.view.ContextThemeWrapper
import androidx.test.core.app.ApplicationProvider
import au.com.shiftyjelly.pocketcasts.models.to.Chapter
import au.com.shiftyjelly.pocketcasts.models.to.Chapters
import au.com.shiftyjelly.pocketcasts.player.R
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import au.com.shiftyjelly.pocketcasts.ui.theme.Theme
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class PlayerSeekBarTest {

    private fun createSeekBar(): PlayerSeekBar {
        val context = ContextThemeWrapper(
            ApplicationProvider.getApplicationContext(),
            androidx.appcompat.R.style.Theme_AppCompat_NoActionBar,
        )
        return PlayerSeekBar(context)
    }

    @Test
    fun `steady position ticks avoid chapter rebuilds and tint reapplication while updating labels once per tick`() {
        val seekBar = createSeekBar()
        val chapters = Chapters(
            listOf(
                Chapter("Intro", 0.seconds, 30.seconds, index = 0, uiIndex = 1, selected = true),
                Chapter("Sponsor", 30.seconds, 90.seconds, index = 1, uiIndex = 2, selected = false),
                Chapter("Main", 90.seconds, 600.seconds, index = 2, uiIndex = 3, selected = true),
            ),
        )
        val intervals = listOf(AdSkipInterval(startMs = 200_000L, endMs = 260_000L, hasReturnCue = true))

        seekBar.bind(
            playbackPosition = 100.seconds,
            playbackDuration = 600.seconds,
            adjustPlaybackDuration = true,
            playbackSpeed = 2.0,
            chapters = chapters,
            adIntervals = intervals,
            isBuffering = false,
            bufferedUpToInSecs = 300,
            tintColor = Color.WHITE,
            theme = Theme.ThemeType.DARK,
        )

        assertEquals(1, seekBar.chapterRebuildCount)
        assertEquals(1, seekBar.tintApplyCount)
        assertEquals(1, seekBar.textUpdateCount)

        for (tick in 1..60) {
            seekBar.bind(
                playbackPosition = (100 + tick).seconds,
                playbackDuration = 600.seconds,
                adjustPlaybackDuration = true,
                playbackSpeed = 2.0,
                chapters = chapters,
                adIntervals = intervals,
                isBuffering = false,
                bufferedUpToInSecs = 300,
                tintColor = Color.WHITE,
                theme = Theme.ThemeType.DARK,
            )
        }

        assertEquals(1, seekBar.chapterRebuildCount)
        assertEquals(1, seekBar.tintApplyCount)
        assertEquals(61, seekBar.textUpdateCount)

        val elapsed = seekBar.findViewById<TextView>(R.id.elapsedTime)
        val remaining = seekBar.findViewById<TextView>(R.id.remainingTime)
        assertEquals("02:40", elapsed.text.toString())
        assertEquals("-03:40", remaining.text.toString())
        assertTrue(elapsed.contentDescription.toString().contains("02:40"))
        assertTrue(remaining.contentDescription.toString().contains("03:40"))
    }

    @Test
    fun `chapter selection change at the same playhead updates remaining time and markers`() {
        val seekBar = createSeekBar()
        val initialChapters = Chapters(
            listOf(
                Chapter("Intro", 0.seconds, 60.seconds, index = 0, uiIndex = 1, selected = true),
                Chapter("Sponsor", 60.seconds, 180.seconds, index = 1, uiIndex = 2, selected = true),
                Chapter("Main", 180.seconds, 600.seconds, index = 2, uiIndex = 3, selected = true),
            ),
        )
        seekBar.bind(
            playbackPosition = 30.seconds,
            playbackDuration = 600.seconds,
            adjustPlaybackDuration = true,
            playbackSpeed = 1.0,
            chapters = initialChapters,
            adIntervals = emptyList(),
            isBuffering = false,
            bufferedUpToInSecs = 600,
            tintColor = Color.WHITE,
            theme = Theme.ThemeType.LIGHT,
        )

        val remaining = seekBar.findViewById<TextView>(R.id.remainingTime)
        assertEquals("-09:30", remaining.text.toString())
        assertEquals(1, seekBar.chapterRebuildCount)

        val deselectedSponsor = Chapters(
            listOf(
                Chapter("Intro", 0.seconds, 60.seconds, index = 0, uiIndex = 1, selected = true),
                Chapter("Sponsor", 60.seconds, 180.seconds, index = 1, uiIndex = 2, selected = false),
                Chapter("Main", 180.seconds, 600.seconds, index = 2, uiIndex = 3, selected = true),
            ),
        )
        seekBar.bind(
            playbackPosition = 30.seconds,
            playbackDuration = 600.seconds,
            adjustPlaybackDuration = true,
            playbackSpeed = 1.0,
            chapters = deselectedSponsor,
            adIntervals = emptyList(),
            isBuffering = false,
            bufferedUpToInSecs = 600,
            tintColor = Color.WHITE,
            theme = Theme.ThemeType.LIGHT,
        )

        assertEquals(2, seekBar.chapterRebuildCount)
        assertEquals("-07:30", remaining.text.toString())
        assertTrue(remaining.contentDescription.toString().contains("07:30"))
    }

    @Test
    fun `seeking across an ad marker in either direction updates passed marker state`() {
        val seekBar = createSeekBar()
        val intervals = listOf(AdSkipInterval(startMs = 60_000L, endMs = 90_000L, hasReturnCue = true))

        seekBar.bind(
            playbackPosition = 10.seconds,
            playbackDuration = 300.seconds,
            adjustPlaybackDuration = false,
            playbackSpeed = 1.0,
            chapters = Chapters(),
            adIntervals = intervals,
            isBuffering = false,
            bufferedUpToInSecs = 300,
            tintColor = Color.WHITE,
            theme = Theme.ThemeType.DARK,
        )
        val initialMarkerInvalidates = seekBar.markerInvalidateCount

        // Steady ticks before marker should not trigger marker invalidates.
        seekBar.setCurrentTime(20.seconds)
        seekBar.setCurrentTime(50.seconds)
        assertEquals(initialMarkerInvalidates, seekBar.markerInvalidateCount)

        // Seek forward past marker end -> passed count changes 0 -> 1.
        seekBar.setCurrentTime(95.seconds)
        assertEquals(initialMarkerInvalidates + 1, seekBar.markerInvalidateCount)

        // Seek backward before marker end -> passed count changes 1 -> 0.
        seekBar.setCurrentTime(50.seconds)
        assertEquals(initialMarkerInvalidates + 2, seekBar.markerInvalidateCount)
    }

    @Test
    fun `user scrubbing suppresses external updates until seek completes`() {
        val seekBar = createSeekBar()
        val internalSeekBar = seekBar.findViewById<SeekBar>(R.id.seekBarInternal)
        var pendingSeekComplete: (() -> Unit)? = null
        var lastChanging: Duration? = null
        var stoppedAt: Duration? = null
        seekBar.changeListener = object : PlayerSeekBar.OnUserSeekListener {
            override fun onSeekPositionChangeStop(progress: Duration, seekComplete: () -> Unit) {
                stoppedAt = progress
                pendingSeekComplete = seekComplete
            }

            override fun onSeekPositionChanging(progress: Duration) {
                lastChanging = progress
            }

            override fun onSeekPositionChangeStart() = Unit
        }

        seekBar.bind(
            playbackPosition = 10.seconds,
            playbackDuration = 300.seconds,
            adjustPlaybackDuration = false,
            playbackSpeed = 1.0,
            chapters = Chapters(),
            adIntervals = emptyList(),
            isBuffering = false,
            bufferedUpToInSecs = 300,
            tintColor = Color.WHITE,
            theme = Theme.ThemeType.DARK,
        )

        // Simulate user touch scrub via reflection on listener or SeekBar callbacks.
        val field = SeekBar::class.java.getDeclaredField("mOnSeekBarChangeListener")
        field.isAccessible = true
        val listener = field.get(internalSeekBar) as SeekBar.OnSeekBarChangeListener

        listener.onStartTrackingTouch(internalSeekBar)
        listener.onProgressChanged(internalSeekBar, 120, true)
        assertEquals(120.seconds, lastChanging)

        // External tick during scrub is ignored.
        seekBar.setCurrentTime(15.seconds)
        assertEquals("02:00", seekBar.findViewById<TextView>(R.id.elapsedTime).text.toString())

        listener.onStopTrackingTouch(internalSeekBar)
        assertEquals(120.seconds, stoppedAt)
        pendingSeekComplete?.invoke()

        // External tick after seekComplete applies again.
        seekBar.setCurrentTime(125.seconds)
        assertEquals("02:05", seekBar.findViewById<TextView>(R.id.elapsedTime).text.toString())
    }
}
