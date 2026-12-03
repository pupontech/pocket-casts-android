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
 * Coordinates episode ad-skip analysis, sponsor-chapter deselection, live fingerprint timeline
 * re-alignment, hands-free auto-skipping, and 10-second Undo state outside
 * [au.com.shiftyjelly.pocketcasts.repositories.playback.PlaybackManager] to keep upstream diffs minimal.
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
        fun crossesSleepBoundary(fromMs: Long, targetMs: Long): Boolean = isSleepBoundaryActive()
        fun ensureChaptersObserved(episodeUuid: String)
        fun reapplyChapters(chapters: Chapters)
        suspend fun seekPastAd(positionMs: Int)
    }

    @Volatile
    private var host: Host? = null

    private var adSkipAnalysisJob: Job? = null
    private var fingerprintObserverJob: Job? = null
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

    @Volatile
    private var activeSponsorChapterRanges = emptyList<LongRange>()

    @Volatile
    private var wasFeatureEnabled: Boolean = FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)

    internal var releaseCachedModel: () -> Unit = {
        DownloadedAudioTranscriber.releaseCachedModelAsync()
    }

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

            state?.recentAutoSkip != null && now < state.recentAutoSkip.expiresAtMs -> {
                AdSkipUiStatus.AutoSkipped(state.recentAutoSkip.skippedFromMs, state.recentAutoSkip.interval)
            }

            state?.suggestion != null -> AdSkipUiStatus.AdDetected(state.suggestion)

            sponsorChapters > 0 && FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP) && (state == null || state.intervals.isEmpty()) -> {
                AdSkipUiStatus.SkippingSponsorChapters(sponsorChapters)
            }

            state == null -> AdSkipUiStatus.Hidden

            state.phase is AdSkipPhase.Scanning -> when (modelState) {
                is EnglishAdSpeechModel.State.Downloading -> AdSkipUiStatus.DownloadingModel(modelState.progressPercent)
                EnglishAdSpeechModel.State.Extracting -> AdSkipUiStatus.ExtractingModel
                else -> AdSkipUiStatus.Scanning(state.phase.progressPercent, state.intervals.size)
            }

            state.phase is AdSkipPhase.Failed -> AdSkipUiStatus.Failed(state.phase.message)

            else -> AdSkipUiStatus.Ready(
                adCount = state.intervals.size,
                nextAdStartMs = state.nextAdStartMs,
                scanSource = state.scanSource,
            )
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
        activeSponsorChapterRanges = emptyList()
        sponsorChapterCount.value = 0
        suppressedSponsorChapterIndices.value = emptySet()
        recentChapterUndo.value = null
    }

    fun applySponsorChapters(chapters: Chapters): Chapters {
        latestRawChapters = chapters
        val currentEpisode = host?.getCurrentEpisode()
        val auto = isAutoSkipEnabledFor(currentEpisode)
        val sponsorList = if (isAdSkipEnabledFor(currentEpisode)) {
            SponsorChapterDetector.sponsorChapters(chapters)
        } else {
            emptyList()
        }
        val suggestions = if (!auto) {
            sponsorList.map {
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
        activeSponsorChapterRanges = if (auto) {
            effectiveChapters
                .filter { !it.selected && SponsorChapterDetector.isSkippableSponsorChapter(it) }
                .map { it.startTime.inWholeMilliseconds..it.endTime.inWholeMilliseconds }
        } else {
            emptyList()
        }
        sponsorChapterCount.value = sponsorCount
        if (sponsorCount > 0) {
            Timber.i("SponsorChapterDetector: skipping %d sponsor chapter(s) via chapters", sponsorCount)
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
        val chapterEndMs = raw.endTime.inWholeMilliseconds
        if (!isAutoSkipEnabledFor(currentHost.getCurrentEpisode()) ||
            !SponsorChapterDetector.isSkippableSponsorChapter(raw) ||
            raw.index in suppressedSponsorChapterIndices.value ||
            currentHost.crossesSleepBoundary(skippedFromMs, chapterEndMs) || !currentHost.isPlaying()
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
            currentHost.reapplyChapters(latestRawChapters)
            val episode = currentHost.getCurrentEpisode()
            if (episode == null) {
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
        if (FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)) {
            wasFeatureEnabled = true
        }
        if (!isAdSkipEnabledFor(episode) ||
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
        fingerprintObserverJob?.cancel()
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
        val initialChapterSuggestions = chapterSuggestions
        if (initialChapterSuggestions.isNotEmpty()) {
            publishAdIntervals(generation, initialChapterSuggestions, finished = false)
        }
        val podcastUuid = (episode as? PodcastEpisode)?.podcastUuid
        val playbackState = currentHost.currentPlaybackState()
        val durationMs = maxOf(episode.durationMs.toLong(), playbackState.durationMs.toLong())
        val startHintMs = playbackState.positionMs.toLong().coerceAtLeast(0L)
        val episodeContext = EpisodeAdContext(
            podcastTitle = playbackState.podcast?.title,
            episodeTitle = episode.title,
        ).takeIf { !it.podcastTitle.isNullOrBlank() || !it.episodeTitle.isNullOrBlank() }

        adSkipAnalysisJob = currentHost.playbackScope.launch {
            try {
                val fastResult = adSkipAnalysis.fastAnalysis(
                    podcastUuid = podcastUuid,
                    episodeUuid = episode.uuid,
                    episodeDurationMs = durationMs,
                    episodeContext = episodeContext,
                )
                val fastIntervals = filterOutSponsorChapters(
                    mergeAdIntervalSources(initialChapterSuggestions, fastResult.intervals.filter { it.endMs > it.startMs }),
                )

                if (!FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)) {
                    return@launch
                }

                // Persist reference-time transcript intervals so live fingerprint updates can re-align them.
                adSkipState.update { current ->
                    if (current != null && current.generation == generation) {
                        current.copy(
                            referenceTranscriptIntervals = fastResult.referenceTranscriptIntervals,
                            showNotesIntervals = fastResult.showNotesIntervals,
                            ranFullLocalAsr = false,
                        )
                    } else {
                        current
                    }
                }

                if (localFile == null || fastResult.shouldSkipLocalTranscription) {
                    val fastSource = when {
                        fastResult.hasFullTimedTranscript -> AdSkipScanSource.TRANSCRIPT
                        localFile == null -> AdSkipScanSource.STREAM
                        else -> AdSkipScanSource.TRANSCRIPT
                    }
                    if (localFile != null && fastResult.shouldSkipLocalTranscription) {
                        Timber.i(
                            "AdSkipPlaybackController: using transcript-first results for %s (generated=%s, intervals=%d); skipping full local ASR",
                            episode.uuid,
                            fastResult.transcriptIsGenerated,
                            fastIntervals.size,
                        )
                    }
                    adSkipState.update { current ->
                        if (current != null && current.generation == generation) {
                            current.copy(scanSource = fastSource)
                        } else {
                            current
                        }
                    }
                    publishAdIntervals(generation, fastIntervals, finished = true)
                    startFingerprintObserver(
                        generation = generation,
                        episodeUuid = episode.uuid,
                        localFile = localFile,
                        initialChapterSuggestions = initialChapterSuggestions,
                        episodeContext = episodeContext,
                    )
                    return@launch
                }
                if (fastIntervals.isNotEmpty()) {
                    publishAdIntervals(generation, fastIntervals, finished = false)
                }

                val activeAsrSource = when (adSkipPreferences.getAsrModelPreset()) {
                    AsrModelPreset.PARAKEET_CTC_110M -> AdSkipScanSource.PARAKEET
                    AsrModelPreset.ZIPFORMER_SMALL -> AdSkipScanSource.ZIPFORMER
                }
                val asrIntervals = adSkipAnalysis.intervals(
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
                        val combined = filterOutSponsorChapters(mergeAdIntervalSources(fastIntervals, partial))
                        publishAdIntervals(generation, combined, finished = false)
                    },
                    startHintMs = startHintMs,
                    episodeContext = episodeContext,
                ).filter { it.endMs > it.startMs }

                if (FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)) {
                    adSkipState.update { current ->
                        if (current != null && current.generation == generation) {
                            current.copy(ranFullLocalAsr = true, scanSource = activeAsrSource)
                        } else {
                            current
                        }
                    }
                    val combined = filterOutSponsorChapters(mergeAdIntervalSources(fastIntervals, asrIntervals))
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

    private fun startFingerprintObserver(
        generation: Long,
        episodeUuid: String,
        localFile: File?,
        initialChapterSuggestions: List<AdSkipInterval>,
        episodeContext: EpisodeAdContext?,
    ) {
        val currentHost = host ?: return
        val versionFlow = runCatching { adSkipAnalysis.fingerprintMappingVersion }.getOrNull() ?: return
        fingerprintObserverJob?.cancel()
        fingerprintObserverJob = currentHost.playbackScope.launch {
            val scannedGapKeys = mutableSetOf<LongRange>()
            var daiScannedIntervals = emptyList<AdSkipInterval>()
            versionFlow.drop(1).collect {
                val state = adSkipState.value ?: return@collect
                if (state.generation != generation || state.episodeUuid != episodeUuid || state.ranFullLocalAsr) {
                    return@collect
                }
                val remappedTranscript = if (state.referenceTranscriptIntervals.isNotEmpty()) {
                    adSkipAnalysis.remapReferenceIntervals(episodeUuid, state.referenceTranscriptIntervals)
                } else {
                    emptyList()
                }
                val newGaps = if (localFile != null) {
                    adSkipAnalysis.currentDaiInsertionGaps(episodeUuid).filter { gap ->
                        scannedGapKeys.none { prev -> gap.first <= prev.last && gap.last >= prev.first }
                    }
                } else {
                    emptyList()
                }
                if (newGaps.isNotEmpty() && localFile != null) {
                    scannedGapKeys += newGaps
                    val found = runCatching {
                        adSkipAnalysis.scanDaiWindows(localFile, newGaps, episodeContext)
                    }.getOrDefault(emptyList())
                    if (found.isNotEmpty()) {
                        Timber.i(
                            "AdSkipPlaybackController: targeted DAI scan for %s found %d interval(s) across %d gap(s)",
                            episodeUuid,
                            found.size,
                            newGaps.size,
                        )
                        daiScannedIntervals = mergeAdSkipIntervals(daiScannedIntervals + found)
                    }
                }
                val base = mergeAdSkipIntervals(initialChapterSuggestions + state.showNotesIntervals + remappedTranscript)
                val combined = filterOutSponsorChapters(mergeAdIntervalSources(base, daiScannedIntervals))
                if (combined != state.intervals) {
                    publishAdIntervals(generation, combined, finished = true)
                }
            }
        }
    }

    suspend fun onPositionUpdated(
        episode: BaseEpisode?,
        positionMs: Int,
        allowAutoSkip: Boolean = true,
    ) {
        val currentHost = host ?: return
        if (FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)) {
            wasFeatureEnabled = true
        }
        if (!isAdSkipEnabledFor(episode)) {
            clear()
            return
        }
        if (episode == null || positionMs < 0) return
        val state = adSkipState.value
        if (state == null || state.episodeUuid != episode.uuid) {
            prepare(episode, currentHost.isCastConnected())
            return
        }
        if (state.intervals.isEmpty() && state.recentAutoSkip == null) return

        val now = System.currentTimeMillis()
        val activeUndo = state.recentAutoSkip?.takeIf { now < it.expiresAtMs }
        val currentPlayer = currentHost.currentPlayer()
        // Avoid synchronous File.length()/lastModified() disk syscalls every second on playback ticks.
        val matches = state.matchesRuntime(
            episodeUuid = episode.uuid,
            filePath = state.filePath?.let { currentPlayer?.filePath },
            player = currentPlayer,
        )
        val pos = positionMs.toLong()
        val rawInterval = if (matches) {
            state.intervals.firstOrNull { pos in it.startMs until it.endMs }
        } else {
            null
        }

        // Intentional manual seek into a marked interval suppresses auto-skip for that range
        // so the listener can hear it through instead of being re-skipped on the next 1 s tick.
        if (!allowAutoSkip && rawInterval != null && !state.isSuppressed(rawInterval)) {
            val range = rawInterval.startMs..rawInterval.endMs
            adSkipState.update { current ->
                if (current != null && current.generation == state.generation) {
                    current.copy(
                        suppressedRanges = current.suppressedRanges + listOf(range),
                        suggestion = rawInterval,
                    )
                } else {
                    current
                }
            }
            return
        }

        val durationMs = maxOf(episode.durationMs.toLong(), currentHost.currentPlaybackState().durationMs.toLong())
        val endsAtEpisodeTail = durationMs > 0L && rawInterval != null && rawInterval.endMs >= durationMs - TAIL_COMPLETION_GUARD_MS
        val crossesSleep = rawInterval != null && currentHost.crossesSleepBoundary(pos, rawInterval.endMs)
        val activeInterval = if (rawInterval != null && !crossesSleep) rawInterval else null
        val nextAdStartMs = if (matches) {
            state.intervals.firstOrNull { it.startMs > pos }?.startMs
        } else {
            null
        }

        if (activeInterval != null &&
            activeInterval.hasReturnCue &&
            !endsAtEpisodeTail &&
            allowAutoSkip &&
            currentHost.isPlaying() &&
            isAutoSkipEnabledFor(episode) &&
            !state.isSuppressed(activeInterval)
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
                    !current.isSuppressed(activeInterval)
                ) {
                    val clampedEnd = if (durationMs > 0L) minOf(activeInterval.endMs, durationMs) else activeInterval.endMs
                    seekTarget = clampedEnd.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
                    current.copy(
                        suggestion = null,
                        nextAdStartMs = current.intervals.firstOrNull { it.startMs > activeInterval.endMs }?.startMs,
                        suppressedRanges = current.suppressedRanges + listOf(activeInterval.startMs..activeInterval.endMs),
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
                    activeInterval != current.suggestion ||
                        nextAdStartMs != current.nextAdStartMs ||
                        activeUndo != current.recentAutoSkip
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
        val featureDisabled = !FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP)
        val transitionedToDisabled = featureDisabled && wasFeatureEnabled
        if (featureDisabled) {
            wasFeatureEnabled = false
        }
        val hadActiveWork = adSkipAnalysisJob != null || fingerprintObserverJob != null || adSkipState.value != null
        if (!hadActiveWork) {
            if (transitionedToDisabled) {
                releaseCachedModel()
            }
            return
        }
        adSkipGeneration.incrementAndGet()
        adSkipAnalysisJob?.cancel()
        adSkipAnalysisJob = null
        fingerprintObserverJob?.cancel()
        fingerprintObserverJob = null
        adSkipState.value = null
        if (featureDisabled) {
            releaseCachedModel()
        }
    }

    fun skipSuggestedAd(interval: AdSkipInterval) {
        val currentHost = host ?: return
        currentHost.playbackScope.launch {
            val displayedState = adSkipState.value ?: return@launch
            val episode = currentHost.getCurrentEpisode() ?: return@launch
            val player = currentHost.currentPlayer() ?: return@launch
            val positionMs = player.getCurrentPositionMs()
            val isCurrentSource = isAdSkipEnabledFor(episode) &&
                Util.getAppPlatform(application) == AppPlatform.Phone && !player.isRemote &&
                displayedState.matchesRuntime(
                    episodeUuid = episode.uuid,
                    filePath = displayedState.filePath?.let { player.filePath },
                    player = player,
                ) &&
                displayedState.intervals.any { it == interval } &&
                displayedState.suggestion == interval &&
                positionMs.toLong() in interval.startMs until interval.endMs
            if (isCurrentSource) {
                var seekTarget: Int? = null
                adSkipState.update { current ->
                    seekTarget = null
                    if (current != null && current.generation == displayedState.generation) {
                        seekTarget = interval.endMs.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
                        current.copy(
                            suggestion = null,
                            suppressedRanges = current.suppressedRanges + listOf(interval.startMs..interval.endMs),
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
                    val skipped = current.recentAutoSkip.interval
                    seekTarget = current.recentAutoSkip.skippedFromMs.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
                    current.copy(
                        recentAutoSkip = null,
                        suppressedRanges = current.suppressedRanges + listOf(skipped.startMs..skipped.endMs),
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

    private fun filterOutSponsorChapters(intervals: List<AdSkipInterval>): List<AdSkipInterval> {
        val chapterRanges = activeSponsorChapterRanges
        if (chapterRanges.isEmpty()) return intervals
        return intervals.filterNot { interval ->
            chapterRanges.any { chapter -> interval.startMs <= chapter.last && interval.endMs >= chapter.first }
        }
    }

    private fun currentLlmSignature(): String {
        val asrVersion = adSkipPreferences.getAsrModelPreset().versionId
        val llm = adSkipPreferences.getLlmConfig()
        if (!llm.isConfigured) return "$asrVersion|local"
        return "$asrVersion|${llm.provider.name}:${llm.resolvedBaseUrl}:${llm.resolvedModel}"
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
        asrIntervals: List<AdSkipInterval>,
    ): List<AdSkipInterval> {
        if (fastIntervals.isEmpty()) return asrIntervals.sortedBy(AdSkipInterval::startMs)
        if (asrIntervals.isEmpty()) return fastIntervals.sortedBy(AdSkipInterval::startMs)
        val merged = asrIntervals.toMutableList()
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
        val rawSuggestion = if (positionMs >= 0L) {
            intervals.firstOrNull { positionMs in it.startMs until it.endMs }
        } else {
            null
        }
        val suggestion = if (rawSuggestion != null && !currentHost.crossesSleepBoundary(positionMs, rawSuggestion.endMs)) {
            rawSuggestion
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
        const val TAIL_COMPLETION_GUARD_MS = 500L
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
    val referenceTranscriptIntervals: List<AdSkipInterval> = emptyList(),
    val showNotesIntervals: List<AdSkipInterval> = emptyList(),
    val ranFullLocalAsr: Boolean = false,
    val scanSource: AdSkipScanSource = AdSkipScanSource.NONE,
    val suggestion: AdSkipInterval? = null,
    val nextAdStartMs: Long? = null,
    val suppressedRanges: List<LongRange> = emptyList(),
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

    fun matchesRuntime(
        episodeUuid: String?,
        filePath: String?,
        player: Player?,
    ): Boolean = this.episodeUuid == episodeUuid &&
        this.filePath == filePath &&
        this.player === player

    fun isSuppressed(interval: AdSkipInterval): Boolean = suppressedRanges.any { suppressed ->
        interval.startMs <= suppressed.last && interval.endMs >= suppressed.first
    }
}
