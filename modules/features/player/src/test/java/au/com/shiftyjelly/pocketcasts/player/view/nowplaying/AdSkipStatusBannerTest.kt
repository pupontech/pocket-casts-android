package au.com.shiftyjelly.pocketcasts.player.view.nowplaying

import au.com.shiftyjelly.pocketcasts.models.to.Chapter
import au.com.shiftyjelly.pocketcasts.models.to.Chapters
import kotlin.time.Duration.Companion.minutes
import org.junit.Assert.assertEquals
import org.junit.Test

class AdSkipStatusBannerTest {
    @Test
    fun `adjustAdDurationMs scales by playback speed only when real-time setting is enabled`() {
        assertEquals(60_000L, adjustAdDurationMs(60_000L, playbackSpeed = 2.0, adjustRemainingTimeDuration = false))
        assertEquals(30_000L, adjustAdDurationMs(60_000L, playbackSpeed = 2.0, adjustRemainingTimeDuration = true))
        assertEquals(40_000L, adjustAdDurationMs(60_000L, playbackSpeed = 1.5, adjustRemainingTimeDuration = true))
        assertEquals(60_000L, adjustAdDurationMs(60_000L, playbackSpeed = 0.0, adjustRemainingTimeDuration = true))
    }

    @Test
    fun `realTimeUntilAdMs accounts for playback speed and deselected chapters between playhead and ad`() {
        val chapters = Chapters(
            listOf(
                Chapter(title = "Intro", startTime = 0.minutes, endTime = 5.minutes, index = 0, uiIndex = 1, selected = true),
                Chapter(title = "Skipped Sponsor", startTime = 5.minutes, endTime = 7.minutes, index = 1, uiIndex = 2, selected = false),
                Chapter(title = "Main", startTime = 7.minutes, endTime = 20.minutes, index = 2, uiIndex = 3, selected = true),
            ),
        )

        // At 04:00, next ad at 10:00 -> 6m raw minus 2m skipped chapter = 4m playable -> 2m real time at 2x speed
        val realMs = realTimeUntilAdMs(
            positionMs = 4.minutes.inWholeMilliseconds,
            nextAdStartMs = 10.minutes.inWholeMilliseconds,
            playbackSpeed = 2.0,
            adjustRemainingTimeDuration = true,
            chapters = chapters,
        )
        assertEquals(2.minutes.inWholeMilliseconds, realMs)

        // When setting is disabled, returns raw audio delta
        val rawMs = realTimeUntilAdMs(
            positionMs = 4.minutes.inWholeMilliseconds,
            nextAdStartMs = 10.minutes.inWholeMilliseconds,
            playbackSpeed = 2.0,
            adjustRemainingTimeDuration = false,
            chapters = chapters,
        )
        assertEquals(6.minutes.inWholeMilliseconds, rawMs)
    }

    @Test
    fun `formatAdTimestamp matches Pocket Casts seekbar hh mm ss format`() {
        assertEquals("05:00", formatAdTimestamp(5.minutes.inWholeMilliseconds))
        assertEquals("1:05:20", formatAdTimestamp((65 * 60 + 20) * 1000L))
    }

    @Test
    fun `formatAdDuration formats seconds minutes and hours cleanly`() {
        assertEquals("0:30", formatAdDuration(30_000L))
        assertEquals("1:05:20", formatAdDuration((65 * 60 + 20) * 1000L))
    }

    @Test
    fun `formatReadyBannerText appends scan source label only when present`() {
        assertEquals("Ad scan complete · No ads detected", formatReadyBannerText("Ad scan complete · No ads detected", null))
        assertEquals("Ad scan complete · No ads detected (Transcript)", formatReadyBannerText("Ad scan complete · No ads detected", "Transcript"))
        assertEquals("2 ads detected · Next at 05:00 (Parakeet)", formatReadyBannerText("2 ads detected · Next at 05:00", "Parakeet"))
    }
}
