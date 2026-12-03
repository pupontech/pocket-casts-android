package au.com.shiftyjelly.pocketcasts.player.view

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.LayoutInflater
import android.widget.FrameLayout
import android.widget.SeekBar
import android.widget.TextView
import androidx.annotation.VisibleForTesting
import androidx.appcompat.widget.AppCompatSeekBar
import androidx.core.graphics.ColorUtils
import androidx.core.view.isVisible
import au.com.shiftyjelly.pocketcasts.models.to.Chapters
import au.com.shiftyjelly.pocketcasts.player.R
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.SponsorChapterDetector
import au.com.shiftyjelly.pocketcasts.ui.theme.Theme
import au.com.shiftyjelly.pocketcasts.ui.theme.ThemeColor
import au.com.shiftyjelly.pocketcasts.utils.toHhMmSs
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import me.zhanghai.android.materialprogressbar.MaterialProgressBar
import au.com.shiftyjelly.pocketcasts.localization.R as LR

class PlayerSeekBar @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : FrameLayout(context, attrs) {
    private val inflater = context.getSystemService(Context.LAYOUT_INFLATER_SERVICE) as LayoutInflater
    private val view = inflater.inflate(R.layout.view_playback_seek_bar, this)
    private var seeking = false
    private var currentTime = Duration.ZERO
    private var duration = Duration.ZERO
    private var chapters = Chapters()
    private var playbackSpeed = 1.0
    private var adjustDuration = false
    private var adIntervals: List<AdSkipInterval> = emptyList()
    private var sponsorChapterRanges: List<LongRange> = emptyList()
    private var lastPassedMarkerCount: Int = -1
    private var hasBoundTint = false
    private var appliedTintColor: Int? = null
    private var appliedTintTheme: Theme.ThemeType? = null
    private var hasBoundDuration = false
    private var hasBoundAdjustDuration = false
    private var hasBoundPlaybackSpeed = false
    private var hasBoundChapters = false
    private var hasBoundCurrentTime = false
    private var isBatchUpdating = false
    private var pendingTextUpdate = false
    private var pendingInvalidate = false

    @VisibleForTesting
    internal var chapterRebuildCount: Int = 0
        private set

    @VisibleForTesting
    internal var tintApplyCount: Int = 0
        private set

    @VisibleForTesting
    internal var textUpdateCount: Int = 0
        private set

    @VisibleForTesting
    internal var markerInvalidateCount: Int = 0
        private set
    private val adMarkerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0xF2FFB300.toInt()
    }
    private val adMarkerPassedPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0x73FFB300.toInt()
    }
    private val markerRect = RectF()
    private val seekBar = view.findViewById(R.id.seekBarInternal) as AppCompatSeekBar
    private val elapsedTimeText = view.findViewById(R.id.elapsedTime) as TextView
    private val remainingTimeText = view.findViewById(R.id.remainingTime) as TextView
    private val bufferingSeekbar = view.findViewById(R.id.indeterminateProgressBar) as MaterialProgressBar

    var bufferedUpToInSecs: Int = 0
        set(value) {
            if (field != value) {
                field = value
                seekBar.secondaryProgress = value
            }
        }

    var isBuffering: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                bufferingSeekbar.isVisible = value
            }
        }

    var changeListener: OnUserSeekListener? = null

    init {
        setupSeekBar()
    }

    fun bind(
        playbackPosition: Duration,
        playbackDuration: Duration,
        adjustPlaybackDuration: Boolean,
        playbackSpeed: Double,
        chapters: Chapters,
        adIntervals: List<AdSkipInterval>,
        isBuffering: Boolean,
        bufferedUpToInSecs: Int,
        tintColor: Int?,
        theme: Theme.ThemeType,
    ) {
        isBatchUpdating = true
        pendingTextUpdate = false
        pendingInvalidate = false
        try {
            setTintColor(tintColor, theme)
            setDuration(playbackDuration)
            setAdjustDuration(adjustPlaybackDuration)
            setPlaybackSpeed(playbackSpeed)
            setChapters(chapters)
            setAdIntervals(adIntervals)
            this.isBuffering = isBuffering
            this.bufferedUpToInSecs = bufferedUpToInSecs
            setCurrentTime(playbackPosition)
        } finally {
            isBatchUpdating = false
        }
        if (pendingTextUpdate) {
            pendingTextUpdate = false
            updateTextViews()
        }
        if (pendingInvalidate) {
            pendingInvalidate = false
            invalidate()
        }
    }

    fun setAdjustDuration(adjust: Boolean) {
        if (hasBoundAdjustDuration && this.adjustDuration == adjust) {
            return
        }
        hasBoundAdjustDuration = true
        this.adjustDuration = adjust
        requestTextUpdate()
    }

    fun setCurrentTime(currentTime: Duration) {
        if (seeking) {
            return
        }
        val timeChanged = !hasBoundCurrentTime || this.currentTime != currentTime
        if (!timeChanged && lastPassedMarkerCount >= 0) {
            return
        }
        hasBoundCurrentTime = true
        this.currentTime = currentTime
        if (timeChanged) {
            val progressSecs = currentTime.inWholeSeconds.toInt()
            if (seekBar.progress != progressSecs) {
                seekBar.progress = progressSecs
            }
            requestTextUpdate()
        }
        updatePassedMarkers(currentTime)
    }

    fun setChapters(chapters: Chapters) {
        if (seeking) {
            return
        }
        if (hasBoundChapters && this.chapters == chapters) {
            return
        }
        hasBoundChapters = true
        this.chapters = chapters
        this.sponsorChapterRanges = chapters
            .filter { !it.selected && SponsorChapterDetector.isSponsorChapter(it.title) }
            .map { it.startTime.inWholeMilliseconds..it.endTime.inWholeMilliseconds }
        chapterRebuildCount++
        this.lastPassedMarkerCount = -1
        requestTextUpdate()
        requestInvalidate()
    }

    fun setDuration(duration: Duration) {
        if (hasBoundDuration && this.duration == duration) {
            return
        }
        hasBoundDuration = true
        this.duration = duration
        seekBar.max = duration.inWholeSeconds.toInt()
        requestTextUpdate()
        requestInvalidate()
    }

    fun setAdIntervals(intervals: List<AdSkipInterval>) {
        if (this.adIntervals != intervals) {
            this.adIntervals = intervals
            this.lastPassedMarkerCount = -1
            requestInvalidate()
        }
    }

    private fun updatePassedMarkers(time: Duration) {
        if (adIntervals.isEmpty() && sponsorChapterRanges.isEmpty()) {
            lastPassedMarkerCount = 0
            return
        }
        val passedCount = countPassedMarkers(time.inWholeMilliseconds)
        if (passedCount != lastPassedMarkerCount) {
            lastPassedMarkerCount = passedCount
            markerInvalidateCount++
            requestInvalidate()
        }
    }

    private fun countPassedMarkers(currentMs: Long): Int {
        var passed = 0
        for (interval in adIntervals) {
            if (interval.endMs <= currentMs) passed++
        }
        for (range in sponsorChapterRanges) {
            if (range.last <= currentMs) passed++
        }
        return passed
    }

    fun setPlaybackSpeed(playbackSpeed: Double) {
        if (hasBoundPlaybackSpeed && this.playbackSpeed == playbackSpeed) {
            return
        }
        hasBoundPlaybackSpeed = true
        this.playbackSpeed = playbackSpeed
        requestTextUpdate()
    }

    fun setTintColor(color: Int?, theme: Theme.ThemeType) {
        if (hasBoundTint && appliedTintColor == color && appliedTintTheme == theme) {
            return
        }
        hasBoundTint = true
        appliedTintColor = color
        appliedTintTheme = theme
        tintApplyCount++
        val themeColor = ThemeColor.playerHighlight01(theme, color ?: Color.WHITE)
        seekBar.thumbTintList = ColorStateList.valueOf(ThemeColor.playerContrast01(theme))
        seekBar.progressTintList = ColorStateList.valueOf(ThemeColor.playerContrast01(theme))
        seekBar.secondaryProgressTintList = ColorStateList.valueOf(ThemeColor.playerContrast05(theme))
        seekBar.backgroundTintList = ColorStateList.valueOf(ThemeColor.playerContrast05(theme))

        with(bufferingSeekbar) {
            supportIndeterminateTintList = ColorStateList.valueOf(ColorUtils.setAlphaComponent(themeColor, 0x1A))
        }

        elapsedTimeText.setTextColor(ThemeColor.playerContrast02(theme))
        remainingTimeText.setTextColor(ThemeColor.playerContrast02(theme))
        adMarkerPaint.color = if (theme.isEInk) 0xFF000000.toInt() else 0xF2FFB300.toInt()
        adMarkerPassedPaint.color = if (theme.isEInk) 0xFF777777.toInt() else 0x73FFB300.toInt()
        invalidate()
    }

    private fun requestTextUpdate() {
        if (isBatchUpdating) {
            pendingTextUpdate = true
        } else {
            updateTextViews()
        }
    }

    private fun requestInvalidate() {
        if (isBatchUpdating) {
            pendingInvalidate = true
        } else {
            invalidate()
        }
    }

    private fun setupSeekBar() {
        bufferingSeekbar.isVisible = false
        seekBar.secondaryProgress = 0
        seekBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onStopTrackingTouch(seekBar: SeekBar) {
                changeListener?.onSeekPositionChangeStop(currentTime) {
                    seeking = false
                }
            }

            override fun onStartTrackingTouch(seekBar: SeekBar) {
                changeListener?.onSeekPositionChangeStart()
                seeking = true
            }

            override fun onProgressChanged(seekBar: SeekBar, progressSecs: Int, fromUser: Boolean) {
                if (!fromUser) return

                currentTime = progressSecs.seconds
                updateTextViews()
                updatePassedMarkers(currentTime)

                changeListener?.onSeekPositionChanging(currentTime)
            }
        })
    }

    private fun updateTextViews() {
        textUpdateCount++
        if (duration <= Duration.ZERO) {
            elapsedTimeText.text = ""
            elapsedTimeText.contentDescription = ""
            remainingTimeText.text = ""
            remainingTimeText.contentDescription = ""
        } else {
            val elapsedTime = currentTime.toHhMmSs()
            elapsedTimeText.text = elapsedTime
            elapsedTimeText.contentDescription = resources.getString(LR.string.player_played_up_to, elapsedTime)
            val timeLeft = remainingDuration()
            val remainingTime = buildString {
                if (timeLeft > Duration.ZERO) {
                    append('-')
                }
                append(timeLeft.toHhMmSs())
            }
            remainingTimeText.text = remainingTime
            remainingTimeText.contentDescription = resources.getString(LR.string.player_time_remaining, remainingTime.removePrefix("-"))
        }
    }

    private fun remainingDuration(): Duration {
        return if (adjustDuration) {
            (duration - currentTime - chapters.skippedChaptersDuration(currentTime)) / playbackSpeed
        } else {
            duration - currentTime
        }.coerceAtLeast(Duration.ZERO)
    }

    override fun dispatchDraw(canvas: Canvas) {
        super.dispatchDraw(canvas)
        if (duration <= Duration.ZERO) return
        val density = resources.displayMetrics.density
        val trackLeft = (seekBar.left + seekBar.paddingLeft).toFloat()
        val trackRight = (seekBar.right - seekBar.paddingRight).toFloat()
        if (trackRight <= trackLeft) return
        val trackCenterY = seekBar.top + seekBar.paddingTop +
            (seekBar.height - seekBar.paddingTop - seekBar.paddingBottom) / 2f
        val trackBottomY = trackCenterY + 2f * density
        val textTopY = (elapsedTimeText.top + elapsedTimeText.paddingTop).toFloat()
        val thickness = 3.5f * density
        val minWidth = 4f * density
        val markerCenterY = if (textTopY > trackBottomY + thickness) {
            (trackBottomY + textTopY) / 2f
        } else {
            trackBottomY + 4f * density
        }
        val durationMs = duration.inWholeMilliseconds.toFloat()
        if (durationMs <= 0f) return
        val currentMs = currentTime.inWholeMilliseconds

        fun drawMarker(startMs: Long, endMs: Long) {
            if (endMs <= startMs) return
            val left = trackLeft + (trackRight - trackLeft) * (startMs / durationMs).coerceIn(0f, 1f)
            val right = trackLeft + (trackRight - trackLeft) * (endMs / durationMs).coerceIn(0f, 1f)
            val width = (right - left).coerceAtLeast(minWidth)
            val clampedRight = (left + width).coerceAtMost(trackRight)
            val clampedLeft = (clampedRight - width).coerceAtLeast(trackLeft)
            val paint = if (endMs <= currentMs) adMarkerPassedPaint else adMarkerPaint
            markerRect.set(clampedLeft, markerCenterY - thickness / 2f, clampedRight, markerCenterY + thickness / 2f)
            canvas.drawRoundRect(markerRect, thickness / 2f, thickness / 2f, paint)
        }

        for (interval in adIntervals) {
            drawMarker(interval.startMs, interval.endMs)
        }
        for (range in sponsorChapterRanges) {
            drawMarker(range.first, range.last)
        }
    }

    interface OnUserSeekListener {
        fun onSeekPositionChangeStop(progress: Duration, seekComplete: () -> Unit)
        fun onSeekPositionChanging(progress: Duration)
        fun onSeekPositionChangeStart()
    }
}
