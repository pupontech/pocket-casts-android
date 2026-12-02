package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import au.com.shiftyjelly.pocketcasts.coroutines.di.ApplicationScope
import au.com.shiftyjelly.pocketcasts.models.entity.BaseEpisode
import au.com.shiftyjelly.pocketcasts.models.entity.PodcastEpisode
import au.com.shiftyjelly.pocketcasts.models.to.Chapter
import au.com.shiftyjelly.pocketcasts.models.to.Chapters
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import au.com.shiftyjelly.pocketcasts.repositories.playback.PlaybackState
import au.com.shiftyjelly.pocketcasts.repositories.playback.Player
import au.com.shiftyjelly.pocketcasts.utils.AppPlatform
import au.com.shiftyjelly.pocketcasts.utils.Util
import au.com.shiftyjelly.pocketcasts.utils.featureflag.Feature
import au.com.shiftyjelly.pocketcasts.utils.featureflag.FeatureFlag
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.File
import java.util.concurrent.atomic.AtomicLong
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import timber.log.Timber

/**
 * Coordinates episode ad-skip analysis, sponsor-chapter deselection, hands-free auto-skipping,
 * and 10-second Undo state outside [au.com.shiftyjelly.pocketcasts.repositories.playback.PlaybackManager]
 * to keep upstream playback diffs minimal.
 */
@Singleton
class AdSkipPlaybackController @Inject constructor(
    @ApplicationContext private val application: Context,
    @ApplicationScope private val applicationScope: CoroutineScope,
    private val adSkipAnalysis: AdSkipAnalysis,
    private val adSkipPreferences: AdSkipPreferences,
) {
    interface Host {
        val playbackScope: CoroutineScope
        fun getCurrentEpisode(): BaseEpisode?
        fun currentPlayer(): Player?
        fun currentPlaybackState(): PlaybackState
        fun isPlaying(): Boolean
        suspend fun isCastConnected(): Boolean
        fun isSleepBoundaryActive(): Boolean
        fun ensureChaptersObserved(episodeUuid: String)
        fun reapplyChapters(chapters: Chapters)
        suspend fun seekPastAd(positionMs: Int)
    }

    @Volatile
    private var host: Host? = null

    private var adSkipAnalysisJob: Job? = null
    private var undoExpiryJob: Job? = null
    private val adSkipGeneration = AtomicLong(0)
    private val adSkipState = MutableStateFlow<AdSkipState?>(null)
    private val sponsorChapterCount = MutableStateFlow(0)
    private val recentChapterUndo = MutableStateFlow<ChapterAutoSkipUndo?>(null)
    private val suppressedSponsorChapterIndices = MutableStateFlow<Set<Int>>(emptySet())

    @Volatile
    private var observedChaptersEpisodeUuid: String? = null

    @Volatile
    private var latestRawChapters: Chapters = Chapters()

    @Volatile
    private var chapterSuggestions = emptyList<AdSkipInterval>()

    val suggestedAd: StateFlow<AdSkipInterval?> = adSkipState
        .map { it?.suggestion }
        .stateIn(applicationScope, SharingStarted.Eagerly, null)

    val adIntervals: StateFlow<List<AdSkipInterval>> = adSkipState
        .map { it?.intervals.orEmpty() }
        .stateIn(applicationScope, SharingStarted.Eagerly, emptyList())

    val adSkipStatus: StateFlow<AdSkipUiStatus> = combine(
        adSkipState,
        adSkipAnalysis.modelState,
        sponsorChapterCount,
        recentChapterUndo,
    ) { state, modelState, sponsorChapters, chapterUndo ->
        val now = System.currentTimeMillis()
        when {
            chapterUndo != null && now < chapterUndo.expiresAtMs -> {
                AdSkipUiStatus.AutoSkippedChapter(
                    skippedFromMs = chapterUndo.skippedFromMs,
                    chapterTitle = chapterUndo.chapterTitle,
                    chapterIndex = chapterUndo.chapterIndex,
                )
            }

            sponsorChapters > 0 && FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP) -> {
                AdSkipUiStatus.SkippingSponsorChapters(sponsorChapters)
            }

            state == null -> AdSkipUiStatus.Hidden

            state.recentAutoSkip != null && now < state.recentAutoSkip.expiresAtMs -> {
                AdSkipUiStatus.AutoSkipped(state.recentAutoSkip.skippedFromMs, state.recentAutoSkip.interval)
            }

            state.suggestion != null -> AdSkipUiStatus.AdDetected(state.suggestion)

            state.phase is AdSkipPhase.Scanning -> when (modelState) {
                is EnglishAdSpeechModel.State.Downloading -> AdSkipUiStatus.DownloadingModel(modelState.progressPercent)
                EnglishAdSpeechModel.State.Extracting -> AdSkipUiStatus.ExtractingModel
                else -> AdSkipUiStatus.Scanning(state.phase.progressPercent, state.intervals.size)
            }

            state.phase is AdSkipPhase.Failed -> AdSkipUiStatus.Failed(state.phase.message)

            else -> AdSkipUiStatus.Ready(adCount = state.intervals.size, nextAdStartMs = state.nextAdStartMs)
        }
    }.stateIn(applicationScope, SharingStarted.Eagerly, AdSkipUiStatus.Hidden)

    init {
        applicationScope.launch {
            adSkipPreferences.changes
                .drop(1)
                .collect {
                    refresh()
                }
        }
    }

    fun bind(host: Host) {
        this.host = host
    }

    fun onEpisodeChanged(episodeUuid: String) {
        observedChaptersEpisodeUuid = episodeUuid
        latestRawChapters = Chapters()
        chapterSuggestions = emptyList()
        sponsorChapterCount.value = 0
        suppressedSponsorChapterIndices.value = emptySet()
        recentChapterUndo.value = null
    }

    fun applySponsorChapters(chapters: Chapters): Chapters {
        latestRawChapters = chapters
        val currentEpisode = host?.getCurrentEpisode()
        val auto = isAutoSkipEnabledFor(currentEpisode)
        val suggestions = if (!auto && isAdSkipEnabledFor(currentEpisode)) {
            SponsorChapterDetector.sponsorChapters(chapters).map {
                AdSkipInterval(it.startTime.inWholeMilliseconds, it.endTime.inWholeMilliseconds, hasReturnCue = true)
            }
        } else {
            emptyList()
        }
        if (suggestions != chapterSuggestions) {
            chapterSuggestions = suggestions
            clear()
        }
        val (effectiveChapters, sponsorCount) = if (auto) {
            SponsorChapterDetector.deselectSponsorChapters(chapters, suppressedSponsorChapterIndices.value)
        } else {
            chapters to 0
        }
        sponsorChapterCount.value = sponsorCount
        if (sponsorCount > 0) {
            Timber.i("SponsorChapterDetector: skipping %d sponsor chapter(s) via chapters", sponsorCount)
            clear()
        }
        return effectiveChapters
    }

    fun shouldAcceptChapterUpdate(playbackStateEpisodeUuid: String): Boolean {
        return playbackStateEpisodeUuid.isEmpty() || playbackStateEpisodeUuid == observedChaptersEpisodeUuid
    }

    /** A manual deselection follows the normal player behavior. A generated one must still be authorized at seek time. */
    fun shouldSkipDeselectedChapter(chapter: Chapter, skippedFromMs: Long): Boolean {
        val raw = latestRawChapters.firstOrNull { it.index == chapter.index && it.startTime == chapter.startTime } ?: return false
        if (!raw.selected) return true
        val currentHost = host ?: return false
        if (!isAutoSkipEnabledFor(currentHost.getCurrentEpisode()) ||
            !SponsorChapterDetector.isSkippableSponsorChapter(raw) ||
            raw.index in suppressedSponsorChapterIndices.value ||
            currentHost.isSleepBoundaryActive() || !currentHost.isPlaying()
        ) {
            return false
        }
        val now = System.currentTimeMillis()
        recentChapterUndo.value = ChapterAutoSkipUndo(
            episodeUuid = host?.getCurrentEpisode()?.uuid.orEmpty(),
            skippedFromMs = skippedFromMs,
            chapterTitle = chapter.title,
            chapterIndex = chapter.index,
            expiresAtMs = now + AUTO_SKIP_UNDO_WINDOW_MS,
        )
        scheduleUndoExpiry(now + AUTO_SKIP_UNDO_WINDOW_MS)
        return true
    }

    fun effectiveAdSkipMode(episode: BaseEpisode?): PodcastAdSkipMode {
        if (!FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)) return PodcastAdSkipMode.OFF
        return (episode as? PodcastEpisode)?.podcastUuid?.let { adSkipPreferences.getPodcastMode(it) }
            ?: PodcastAdSkipMode.INHERIT
    }

    fun isAdSkipEnabledFor(episode: BaseEpisode?): Boolean = effectiveAdSkipMode(episode) != PodcastAdSkipMode.OFF

    fun isAutoSkipEnabledFor(episode: BaseEpisode?): Boolean = when (effectiveAdSkipMode(episode)) {
        PodcastAdSkipMode.AUTO -> true
        PodcastAdSkipMode.SUGGEST, PodcastAdSkipMode.OFF -> false
        PodcastAdSkipMode.INHERIT -> FeatureFlag.isEnabled(Feature.LOCAL_AD_AUTO_SKIP)
    }

    fun refresh() {
        val currentHost = host ?: return
        currentHost.playbackScope.launch {
            if (!FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)) {
                DownloadedAudioTranscriber.releaseCachedModel()
            }
            currentHost.reapplyChapters(latestRawChapters)
            val episode = currentHost.getCurrentEpisode()
            if (episode == null || sponsorChapterCount.value > 0) {
                clear()
            } else {
                prepare(episode, currentHost.isCastConnected())
            }
        }
    }

    @Synchronized
    fun prepare(episode: BaseEpisode, isCastConnected: Boolean) {
        val currentHost = host ?: return
        if (observedChaptersEpisodeUuid != episode.uuid) {
            currentHost.ensureChaptersObserved(episode.uuid)
        }
        val currentPlayer = currentHost.currentPlayer()
        if (!isAdSkipEnabledFor(episode) ||
            sponsorChapterCount.value > 0 ||
            Util.getAppPlatform(application) != AppPlatform.Phone ||
            isCastConnected || !episode.isAudio || currentPlayer?.isRemote != false
        ) {
            clear()
            return
        }

        val path = episode.downloadedFilePath
        val localFile = if (episode.isDownloaded && !path.isNullOrBlank()) {
            File(path).takeIf { it.isFile && it.canRead() && currentPlayer.filePath == it.absolutePath }
        } else {
            null
        }
        val resolvedFilePath = localFile?.absolutePath
        val fileLength = localFile?.length() ?: 0L
        val fileLastModified = localFile?.lastModified() ?: 0L
        val llmSignature = currentLlmSignature()

        val currentState = adSkipState.value
        if (currentState?.matches(episode.uuid, resolvedFilePath, currentPlayer, fileLength, fileLastModified) == true &&
            currentState.llmSignature == llmSignature &&
            currentState.phase !is AdSkipPhase.Failed
        ) {
            return
        }

        adSkipAnalysisJob?.cancel()
        val generation = adSkipGeneration.incrementAndGet()
        adSkipState.value = AdSkipState(
            episodeUuid = episode.uuid,
            filePath = resolvedFilePath,
            player = currentPlayer,
            fileLength = fileLength,
            fileLastModified = fileLastModified,
            generation = generation,
            llmSignature = llmSignature,
            phase = AdSkipPhase.Scanning(0),
        )
        val suggestions = chapterSuggestions
        if (suggestions.isNotEmpty()) {
            publishAdIntervals(generation, suggestions, finished = true)
            return
        }
        val podcastUuid = (episode as? PodcastEpisode)?.podcastUuid
        val playbackState = currentHost.currentPlaybackState()
        val durationMs = maxOf(episode.durationMs.toLong(), playbackState.durationMs.toLong())
        val startHintMs = playbackState.positionMs.toLong().coerceAtLeast(0L)
        adSkipAnalysisJob = currentHost.playbackScope.launch {
            try {
                val fastResult = adSkipAnalysis.fastAnalysis(
                    podcastUuid = podcastUuid,
                    episodeUuid = episode.uuid,
                    episodeDurationMs = durationMs,
                )
                val fastIntervals = fastResult.intervals.filter { it.endMs > it.startMs }

                if (!FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP) || sponsorChapterCount.value > 0) {
                    return@launch
                }
                if (localFile == null || fastResult.shouldSkipLocalTranscription) {
                    if (localFile != null && fastResult.shouldSkipLocalTranscription) {
                        Timber.i(
                            "AdSkipPlaybackController: using transcript-first results for %s (generated=%s, intervals=%d); skipping local Vosk",
                            episode.uuid,
                            fastResult.transcriptIsGenerated,
                            fastIntervals.size,
                        )
                    }
                    publishAdIntervals(generation, fastIntervals, finished = true)
                    return@launch
                }
                if (fastIntervals.isNotEmpty()) {
                    publishAdIntervals(generation, fastIntervals, finished = false)
                }

                val voskIntervals = adSkipAnalysis.intervals(
                    file = localFile,
                    onProgress = { percent ->
                        adSkipState.update { current ->
                            if (current != null && current.generation == generation && current.phase is AdSkipPhase.Scanning) {
                                current.copy(phase = AdSkipPhase.Scanning(percent))
                            } else {
                                current
                            }
                        }
                    },
                    onPartialIntervals = { partial ->
                        if (sponsorChapterCount.value == 0) {
                            val combined = mergeAdIntervalSources(fastIntervals, partial)
                            publishAdIntervals(generation, combined, finished = false)
                        }
                    },
                    startHintMs = startHintMs,
                ).filter { it.endMs > it.startMs }

                if (FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP) && sponsorChapterCount.value == 0) {
                    val combined = mergeAdIntervalSources(fastIntervals, voskIntervals)
                    publishAdIntervals(generation, combined, finished = true)
                }
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                Timber.w(error, "Ad analysis failed; continuing playback without skips")
                markFailedOrReady(generation, error.message ?: error.javaClass.simpleName)
            } catch (error: LinkageError) {
                Timber.w(error, "Ad analysis native code unavailable; continuing playback without skips")
                markFailedOrReady(generation, error.message ?: error.javaClass.simpleName)
            }
        }
    }

    suspend fun onPositionUpdated(
        episode: BaseEpisode?,
        positionMs: Int,
        allowAutoSkip: Boolean = true,
    ) {
        val currentHost = host ?: return
        if (!isAdSkipEnabledFor(episode)) {
            clear()
            return
        }
        if (episode == null || positionMs < 0) return
        if (sponsorChapterCount.value > 0) return
        val state = adSkipState.value
        if (state == null) {
            prepare(episode, currentHost.isCastConnected())
            return
        }
        if (state.intervals.isEmpty() && state.recentAutoSkip == null) return

        val now = System.currentTimeMillis()
        val activeUndo = state.recentAutoSkip?.takeIf { now < it.expiresAtMs }
        val currentPlayer = currentHost.currentPlayer()
        val localFile = state.filePath?.let { File(it) }
        val matches = state.matches(
            episodeUuid = episode.uuid,
            filePath = localFile?.let { currentPlayer?.filePath },
            player = currentPlayer,
            fileLength = localFile?.length() ?: 0L,
            fileLastModified = localFile?.lastModified() ?: 0L,
        )
        val pos = positionMs.toLong()
        val canAct = matches && !currentHost.isSleepBoundaryActive()
        val activeInterval = if (canAct) {
            state.intervals.firstOrNull { pos in it.startMs until it.endMs }
        } else {
            null
        }
        val nextAdStartMs = if (matches) {
            state.intervals.firstOrNull { it.startMs > pos }?.startMs
        } else {
            null
        }

        if (activeInterval != null &&
            activeInterval.hasReturnCue &&
            allowAutoSkip &&
            currentHost.isPlaying() &&
            isAutoSkipEnabledFor(episode) &&
            activeInterval.startMs !in state.skippedStartTimes
        ) {
            val undo = AutoSkipUndo(
                skippedFromMs = pos,
                interval = activeInterval,
                expiresAtMs = now + AUTO_SKIP_UNDO_WINDOW_MS,
            )
            var seekTarget: Int? = null
            adSkipState.update { current ->
                seekTarget = null
                if (current != null &&
                    current.generation == state.generation &&
                    activeInterval.startMs !in current.skippedStartTimes
                ) {
                    seekTarget = activeInterval.endMs.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
                    current.copy(
                        suggestion = null,
                        nextAdStartMs = current.intervals.firstOrNull { it.startMs > activeInterval.endMs }?.startMs,
                        skippedStartTimes = current.skippedStartTimes + activeInterval.startMs,
                        recentAutoSkip = undo,
                    )
                } else {
                    current
                }
            }
            if (seekTarget != null) {
                Timber.i("AdSkip: auto-skipping %d..%dms from %dms", activeInterval.startMs, activeInterval.endMs, pos)
                scheduleUndoExpiry(undo.expiresAtMs)
                currentHost.seekPastAd(requireNotNull(seekTarget))
                return
            }
        }

        adSkipState.update { current ->
            if (current != null && current.generation == state.generation &&
                (
                    activeInterval !== current.suggestion ||
                        nextAdStartMs != current.nextAdStartMs ||
                        activeUndo !== current.recentAutoSkip
                    )
            ) {
                current.copy(
                    suggestion = activeInterval,
                    nextAdStartMs = nextAdStartMs,
                    recentAutoSkip = activeUndo,
                )
            } else {
                current
            }
        }
    }

    @Synchronized
    fun clear() {
        if (!FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)) {
            DownloadedAudioTranscriber.releaseCachedModel()
        }
        if (adSkipAnalysisJob == null && adSkipState.value == null) return
        adSkipGeneration.incrementAndGet()
        adSkipAnalysisJob?.cancel()
        adSkipAnalysisJob = null
        adSkipState.value = null
    }

    fun skipSuggestedAd(interval: AdSkipInterval) {
        val currentHost = host ?: return
        currentHost.playbackScope.launch {
            val displayedState = adSkipState.value ?: return@launch
            val episode = currentHost.getCurrentEpisode() ?: return@launch
            val player = currentHost.currentPlayer() ?: return@launch
            val positionMs = player.getCurrentPositionMs()
            val localFile = displayedState.filePath?.let { File(it) }
            val isCurrentSource = isAdSkipEnabledFor(episode) &&
                Util.getAppPlatform(application) == AppPlatform.Phone && !player.isRemote &&
                displayedState.matches(
                    episodeUuid = episode.uuid,
                    filePath = localFile?.let { player.filePath },
                    player = player,
                    fileLength = localFile?.length() ?: 0L,
                    fileLastModified = localFile?.lastModified() ?: 0L,
                ) &&
                displayedState.intervals.any { it === interval } &&
                displayedState.suggestion === interval &&
                positionMs.toLong() in interval.startMs until interval.endMs
            if (isCurrentSource) {
                var seekTarget: Int? = null
                adSkipState.update { current ->
                    seekTarget = null
                    if (current != null && current.generation == displayedState.generation) {
                        seekTarget = interval.endMs.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
                        current.copy(
                            suggestion = null,
                            skippedStartTimes = current.skippedStartTimes + interval.startMs,
                        )
                    } else {
                        current
                    }
                }
                if (seekTarget != null) {
                    currentHost.seekPastAd(requireNotNull(seekTarget))
                }
            }
        }
    }

    fun undoAutoSkippedAd() {
        val currentHost = host ?: return
        currentHost.playbackScope.launch {
            val chapterUndo = recentChapterUndo.value?.takeIf { System.currentTimeMillis() < it.expiresAtMs }
            if (chapterUndo != null && recentChapterUndo.compareAndSet(chapterUndo, null)) {
                suppressedSponsorChapterIndices.update { it + chapterUndo.chapterIndex }
                currentHost.reapplyChapters(latestRawChapters)
                currentHost.seekPastAd(chapterUndo.skippedFromMs.coerceAtMost(Int.MAX_VALUE.toLong()).toInt())
                return@launch
            }
            val state = adSkipState.value ?: return@launch
            if (state.recentAutoSkip == null) return@launch
            var seekTarget: Int? = null
            adSkipState.update { current ->
                seekTarget = null
                if (current != null && current.generation == state.generation && current.recentAutoSkip != null) {
                    seekTarget = current.recentAutoSkip.skippedFromMs.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
                    current.copy(
                        recentAutoSkip = null,
                        skippedStartTimes = current.skippedStartTimes + current.recentAutoSkip.interval.startMs,
                    )
                } else {
                    current
                }
            }
            if (seekTarget != null) {
                currentHost.seekPastAd(requireNotNull(seekTarget))
            }
        }
    }

    private fun currentLlmSignature(): String {
        val llm = adSkipPreferences.getLlmConfig()
        if (!llm.isConfigured) return "local"
        return "${llm.provider.name}:${llm.resolvedBaseUrl}:${llm.resolvedModel}"
    }

    private fun scheduleUndoExpiry(expiresAtMs: Long) {
        undoExpiryJob?.cancel()
        undoExpiryJob = applicationScope.launch {
            delay((expiresAtMs - System.currentTimeMillis()).coerceAtLeast(0L) + 50L)
            adSkipState.update { state ->
                if (state != null) {
                    val recent = state.recentAutoSkip
                    if (recent != null && System.currentTimeMillis() >= recent.expiresAtMs) {
                        state.copy(recentAutoSkip = null)
                    } else {
                        state
                    }
                } else {
                    state
                }
            }
            recentChapterUndo.update { chapter ->
                chapter?.takeIf { System.currentTimeMillis() < it.expiresAtMs }
            }
        }
    }

    private fun mergeAdIntervalSources(
        fastIntervals: List<AdSkipInterval>,
        voskIntervals: List<AdSkipInterval>,
    ): List<AdSkipInterval> {
        if (fastIntervals.isEmpty()) return voskIntervals.sortedBy(AdSkipInterval::startMs)
        if (voskIntervals.isEmpty()) return fastIntervals.sortedBy(AdSkipInterval::startMs)
        val merged = voskIntervals.toMutableList()
        for (fast in fastIntervals) {
            val overlaps = merged.any { it.startMs <= fast.endMs + 5_000L && fast.startMs <= it.endMs + 5_000L }
            if (!overlaps) merged += fast
        }
        return merged.sortedBy(AdSkipInterval::startMs)
    }

    private fun publishAdIntervals(generation: Long, intervals: List<AdSkipInterval>, finished: Boolean) {
        val currentHost = host ?: return
        val latest = adSkipState.value ?: return
        if (latest.generation != generation) return
        val positionMs = currentHost.currentPlaybackState().positionMs.toLong()
        val canSuggest = !currentHost.isSleepBoundaryActive()
        val suggestion = if (canSuggest && positionMs >= 0L) {
            intervals.firstOrNull { positionMs in it.startMs until it.endMs }
        } else {
            null
        }
        val nextAdStartMs = if (positionMs >= 0L) {
            intervals.firstOrNull { it.startMs > positionMs }?.startMs
        } else {
            intervals.firstOrNull()?.startMs
        }
        adSkipState.update { current ->
            if (current != null && current.generation == generation) {
                current.copy(
                    phase = if (finished) AdSkipPhase.Ready else current.phase,
                    intervals = intervals,
                    suggestion = suggestion,
                    nextAdStartMs = nextAdStartMs,
                )
            } else {
                current
            }
        }
    }

    private fun markFailedOrReady(generation: Long, message: String) {
        adSkipState.update { current ->
            if (current != null && current.generation == generation) {
                if (current.intervals.isNotEmpty()) {
                    current.copy(phase = AdSkipPhase.Ready)
                } else {
                    current.copy(phase = AdSkipPhase.Failed(message))
                }
            } else {
                current
            }
        }
    }

    private companion object {
        const val AUTO_SKIP_UNDO_WINDOW_MS = 10_000L
    }
}

private data class AutoSkipUndo(
    val skippedFromMs: Long,
    val interval: AdSkipInterval,
    val expiresAtMs: Long,
)

private data class ChapterAutoSkipUndo(
    val episodeUuid: String,
    val skippedFromMs: Long,
    val chapterTitle: String,
    val chapterIndex: Int,
    val expiresAtMs: Long,
)

private sealed interface AdSkipPhase {
    data class Scanning(val progressPercent: Int) : AdSkipPhase
    data object Ready : AdSkipPhase
    data class Failed(val message: String) : AdSkipPhase
}

private data class AdSkipState(
    val episodeUuid: String,
    val filePath: String?,
    val player: Player,
    val fileLength: Long,
    val fileLastModified: Long,
    val generation: Long,
    val llmSignature: String = "local",
    val phase: AdSkipPhase = AdSkipPhase.Scanning(0),
    val intervals: List<AdSkipInterval> = emptyList(),
    val suggestion: AdSkipInterval? = null,
    val nextAdStartMs: Long? = null,
    val skippedStartTimes: Set<Long> = emptySet(),
    val recentAutoSkip: AutoSkipUndo? = null,
) {
    fun matches(
        episodeUuid: String?,
        filePath: String?,
        player: Player?,
        fileLength: Long,
        fileLastModified: Long,
    ): Boolean = this.episodeUuid == episodeUuid &&
        this.filePath == filePath &&
        this.player === player &&
        this.fileLength == fileLength &&
        this.fileLastModified == fileLastModified
}
