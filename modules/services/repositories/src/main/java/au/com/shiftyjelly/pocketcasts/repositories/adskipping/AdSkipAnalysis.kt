package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import android.os.Build
import android.os.PowerManager
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.AsrChunkCheckpointStore
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.PlayheadHint
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.SponsorSkipperAudio
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve.SponsorSieveClassifier
import au.com.shiftyjelly.pocketcasts.repositories.fingerprint.FingerprintTimingManager
import au.com.shiftyjelly.pocketcasts.repositories.shownotes.ShowNotesManager
import au.com.shiftyjelly.pocketcasts.repositories.transcript.TranscriptManager
import au.com.shiftyjelly.pocketcasts.servers.shownotes.ShowNotesState
import dagger.Lazy
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.RandomAccessFile
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import okhttp3.OkHttpClient
import okio.ByteString.Companion.encodeUtf8
import timber.log.Timber

@Singleton
class AdSkipAnalysis @Inject constructor(
    @ApplicationContext private val context: Context,
    private val model: EnglishAdSpeechModel,
    private val showNotesManager: Lazy<ShowNotesManager>,
    private val transcriptManager: Lazy<TranscriptManager>,
    private val fingerprintTimingManager: Lazy<FingerprintTimingManager>,
    private val llmAdClassifier: LlmAdClassifier,
    private val adSkipPreferences: AdSkipPreferences,
) {
    private val registry = ConcurrentHashMap<String, ActiveScan>()
    private val transcriptCache by lazy { TranscriptClassificationCache(cacheDirectory(), MAX_CACHE_ENTRIES) }
    private val checkpointStore by lazy { AsrChunkCheckpointStore(asrCheckpointDirectory()) }
    private val backgroundMutex = Mutex()
    private val foregroundActive = MutableStateFlow(0)
    private val cacheWriteCount = AtomicInteger(0)
    private val powerManager by lazy { context.getSystemService(Context.POWER_SERVICE) as? PowerManager }

    @Volatile
    private var lastPressureCheckNs: Long = Long.MIN_VALUE

    @Volatile
    private var cachedUnderPressure: Boolean = false
    private val daiWindowCache by lazy { DaiWindowClassificationCache(File(cacheDirectory(), "dai-windows")) }
    private val classifierPackageManager by lazy {
        LocalAdClassifierPackageManager(shadowPackageRoot(), OkHttpClient())
    }
    private val shadowRecorder by lazy { AdClassifierShadowRecorder(File(cacheDirectory(), "shadow")) }

    internal var shadowClassifierProvider: (() -> Pair<String, AdTranscriptClassifier>?)? = null
    internal var daiWindowClassifierOverride: (
        suspend (File, LongRange, LlmConfig, EpisodeAdContext?) -> List<AdSkipInterval>
    )? = null
    internal var transcribeDaiWindow: suspend (
        File,
        File,
        Long,
        Long,
        Boolean,
    ) -> DownloadedAudioTranscriber.TranscriptionResult = DownloadedAudioTranscriber::transcribeWindow

    internal var classifyWithSponsorSieve: (
        suspend (
            Context,
            List<AdSpeechSegment>,
            List<LongRange>,
            Long,
            List<LongRange>,
            List<Long>,
            (Int) -> Unit,
            ((List<AdSkipInterval>) -> Unit)?,
        ) -> List<AdSkipInterval>
    )? = null

    private suspend fun runSponsorSieve(
        segments: List<AdSpeechSegment>,
        silenceRangesMs: List<LongRange>,
        startHintMs: Long,
        excludedRangesMs: List<LongRange>,
        chapterBoundariesMs: List<Long>,
        onProgress: (Int) -> Unit,
        onPartialIntervals: ((List<AdSkipInterval>) -> Unit)?,
        shouldYield: () -> Boolean = { false },
    ): List<AdSkipInterval> {
        val override = classifyWithSponsorSieve
        if (override != null) {
            if (shouldYield()) throw CancellationException("SponsorSieve scan yielded")
            return override(
                context,
                segments,
                silenceRangesMs,
                startHintMs,
                excludedRangesMs,
                chapterBoundariesMs,
                onProgress,
                onPartialIntervals,
            )
        }
        return SponsorSieveClassifier.classify(
            context = context,
            segments = segments,
            silenceRangesMs = silenceRangesMs,
            startHintMs = startHintMs,
            excludedRangesMs = excludedRangesMs,
            chapterBoundariesMs = chapterBoundariesMs,
            onProgress = onProgress,
            onPartialIntervals = onPartialIntervals,
            shouldYield = shouldYield,
        )
    }

    internal var transcribeOverride: (
        suspend (
            file: File,
            modelDir: File,
            background: Boolean,
            playheadHint: PlayheadHint,
            checkpointStore: AsrChunkCheckpointStore,
            fingerprint: String,
            onTranscriptReady: (DownloadedAudioTranscriber.TranscriptionResult) -> Unit,
            onProgress: (Int) -> Unit,
            onPartialSegments: (List<AdSpeechSegment>, List<LongRange>) -> Unit,
        ) -> DownloadedAudioTranscriber.TranscriptionResult
    )? = null

    @Volatile
    private var legacyCleanupDone = false

    val modelState: StateFlow<EnglishAdSpeechModel.State> = model.state

    val fingerprintMappingVersion: StateFlow<Long>
        get() = fingerprintTimingManager.get().mappingVersion

    suspend fun fastIntervals(
        podcastUuid: String?,
        episodeUuid: String,
        episodeDurationMs: Long,
        episodeContext: EpisodeAdContext? = null,
    ): List<AdSkipInterval> = fastAnalysis(
        podcastUuid = podcastUuid,
        episodeUuid = episodeUuid,
        episodeDurationMs = episodeDurationMs,
        episodeContext = episodeContext,
    ).intervals

    /**
     * Fast pre-pass that works on BOTH streamed and downloaded episodes:
     * 1. Loads show notes (populating server/JSON chapters & transcript URLs) bounded by timeout.
     * 2. Parses show-notes timestamped sponsor entries.
     * 3. Analyzes Pocket Casts' timestamped transcript if available, failing fast when no transcript
     *    exists after show notes settle, and skipping heavy local ASR when coverage matches the audio.
     */
    suspend fun fastAnalysis(
        podcastUuid: String?,
        episodeUuid: String,
        episodeDurationMs: Long,
        episodeContext: EpisodeAdContext? = null,
        startHintMs: Long = 0L,
        chapterBoundariesMs: List<Long> = emptyList(),
        onProgress: (Int) -> Unit = {},
        onPartialIntervals: ((List<AdSkipInterval>) -> Unit)? = null,
        excludedRangesMs: List<LongRange> = emptyList(),
    ): FastAdAnalysisResult = withContext(Dispatchers.IO) {
        // Audio-only SponsorSkipperNet builds evaluate the downloaded audio directly without transcripts.
        // Hybrid Fast builds keep fast show-notes + transcript analysis and use SponsorSkipperNet only
        // when a downloaded episode lacks a full transcript.
        if (SponsorSkipperAudio.audioOnlyMode) {
            return@withContext FastAdAnalysisResult(emptyList(), false, false, false)
        }
        val showNotesSponsorIntervals = if (!podcastUuid.isNullOrBlank()) {
            runCatching {
                withTimeoutOrNull(SHOW_NOTES_TIMEOUT_MS) {
                    when (val state = showNotesManager.get().loadShowNotes(podcastUuid, episodeUuid)) {
                        is ShowNotesState.Loaded -> SponsorChapterDetector.extractSponsorIntervalsFromShowNotes(
                            showNotesHtml = state.showNotes,
                            episodeDurationMs = episodeDurationMs,
                        )

                        else -> emptyList()
                    }
                }.orEmpty()
            }.getOrElse {
                if (it is CancellationException) throw it
                emptyList()
            }
        } else {
            emptyList()
        }

        // Show notes have already settled into Room; use a short availability timeout so episodes
        // without transcripts never stall 1.5s before starting local ASR.
        val availabilityTimeout = if (!podcastUuid.isNullOrBlank()) {
            EpisodeTranscriptAdSource.FAST_AVAILABILITY_TIMEOUT_MS
        } else {
            500L
        }
        val shouldYieldFast: () -> Boolean = {
            onPartialIntervals == null && (foregroundActive.value > 0 || isUnderPowerOrThermalPressure())
        }
        val transcriptResult = runCatching {
            detectTranscriptAds(
                episodeUuid = episodeUuid,
                episodeDurationMs = episodeDurationMs,
                availabilityTimeoutMs = availabilityTimeout,
                episodeContext = episodeContext,
                startHintMs = startHintMs,
                chapterBoundariesMs = chapterBoundariesMs,
                excludedRangesMs = excludedRangesMs,
                onProgress = onProgress,
                onPartialIntervals = onPartialIntervals?.let { emit ->
                    { partial -> emit(mergeAdSkipIntervals(showNotesSponsorIntervals + partial)) }
                },
                shouldYield = shouldYieldFast,
            )
        }.getOrElse { error ->
            if (error is CancellationException) throw error
            Timber.w(error, "AdSkipAnalysis: transcript pre-pass failed for %s", episodeUuid)
            TranscriptAdResult.Empty
        }

        if (showNotesSponsorIntervals.isNotEmpty()) {
            Timber.i(
                "AdSkipAnalysis: show-notes timestamps for %s -> %d sponsor interval(s)",
                episodeUuid,
                showNotesSponsorIntervals.size,
            )
        }
        if (transcriptResult.intervals.isNotEmpty()) {
            Timber.i(
                "AdSkipAnalysis: transcript pre-pass for %s -> %d interval(s): %s",
                episodeUuid,
                transcriptResult.intervals.size,
                transcriptResult.intervals.joinToString { "${it.startMs}..${it.endMs}ms" },
            )
        }
        FastAdAnalysisResult(
            intervals = mergeAdSkipIntervals(showNotesSponsorIntervals + transcriptResult.intervals),
            hasFullTimedTranscript = transcriptResult.hasFullTimedTranscript,
            transcriptIsGenerated = transcriptResult.isGenerated,
            shouldSkipLocalTranscription = transcriptResult.shouldSkipLocalTranscription,
            referenceTranscriptIntervals = transcriptResult.referenceIntervals,
            showNotesIntervals = showNotesSponsorIntervals,
        )
    }

    /**
     * Re-maps reference-time transcript ad intervals onto the listener's actual playback timeline
     * using Pocket Casts' local [FingerprintTimingManager] mapping whenever anchors are active.
     */
    fun remapReferenceIntervals(
        episodeUuid: String,
        referenceIntervals: List<AdSkipInterval>,
    ): List<AdSkipInterval> {
        if (referenceIntervals.isEmpty()) return emptyList()
        val timing = fingerprintTimingManager.get()
        if (timing.activeEpisodeUuid != episodeUuid || timing.mappingSnapshot.isEmpty()) {
            return referenceIntervals
        }
        return referenceIntervals.mapNotNull { interval ->
            val start = timing.playbackTimeMs(interval.startMs / 1000.0)?.toLong() ?: interval.startMs
            val end = timing.playbackTimeMs(interval.endMs / 1000.0)?.toLong() ?: interval.endMs
            if (end > start) interval.copy(startMs = start, endMs = end) else null
        }
    }

    /**
     * Detects playback windows where Pocket Casts' local audio fingerprint mapping shows a
     * dynamically inserted audio gap (playback advanced >= 15 s more than reference audio).
     */
    fun currentDaiInsertionGaps(episodeUuid: String): List<LongRange> {
        val timing = fingerprintTimingManager.get()
        if (timing.activeEpisodeUuid != episodeUuid) return emptyList()
        return detectDaiInsertionGaps(timing.mappingSnapshot)
    }

    /**
     * Targeted ASR + classification of ONLY the specified DAI gap windows (e.g. 30-180 s each)
     * instead of transcribing the full episode.
     */
    suspend fun scanDaiWindows(
        file: File,
        windowsMs: List<LongRange>,
        episodeContext: EpisodeAdContext? = null,
    ): List<AdSkipInterval> = scanDaiWindowsIfReady(file, windowsMs, episodeContext).orEmpty()

    /** Returns null for an unavailable scan, and an empty list for a completed scan with no detections. */
    internal suspend fun scanDaiWindowsIfReady(
        file: File,
        windowsMs: List<LongRange>,
        episodeContext: EpisodeAdContext?,
    ): List<AdSkipInterval>? = withContext(Dispatchers.IO) {
        val validWindows = windowsMs.filter { it.first >= 0L && it.last > it.first }
        if (validWindows.isEmpty() || !file.isFile || !file.canRead()) return@withContext null
        // Full-file direct audio analysis already covers dynamically inserted ads in this copy.
        if (SponsorSkipperAudio.enabled || !model.isInstalled()) return@withContext null
        val modelDir = model.directory()
        val config = adSkipPreferences.getLlmConfig()
        val fingerprint = fastAdSkipFingerprint(file)
        val classifierKey = classifierIdentity(config)
        val modelVersion = activeModelVersionId()
        // Entries from before context padding or fallback isolation must be reclassified.
        val cacheKey = "dai-v2-$classifierKey"
        val results = mutableListOf<AdSkipInterval>()
        for (window in validWindows) {
            currentCoroutineContext().ensureActive()
            val cached = daiWindowCache.get(fingerprint, window.first, window.last, modelVersion, cacheKey)
            val start = System.nanoTime()
            val detected = cached ?: run {
                val override = daiWindowClassifierOverride
                val classified = if (override != null) {
                    DaiWindowResult(override(file, window, config, episodeContext), classifierKey)
                } else {
                    classifyDaiWindow(file, modelDir, window, config, episodeContext)
                }
                daiWindowCache.put(
                    fingerprint,
                    window.first,
                    window.last,
                    modelVersion,
                    "dai-v2-${classified.classifierKey}",
                    classified.intervals,
                )
                classified.intervals
            }
            AdSkipBenchmarkLogger.log(
                phase = if (cached == null) "cold_asr" else "cached_asr",
                source = "dai_window",
                durationMs = (System.nanoTime() - start) / 1_000_000L,
                audioDurationMs = window.last - window.first,
                intervals = detected.size,
                classifier = classifierKey,
            )
            results += detected
        }
        mergeAdSkipIntervals(results)
    }

    private suspend fun classifyDaiWindow(
        file: File,
        modelDir: File,
        window: LongRange,
        config: LlmConfig,
        episodeContext: EpisodeAdContext?,
    ): DaiWindowResult {
        val useSponsorSieve = SponsorSieveClassifier.enabled
        val paddingMs = if (useSponsorSieve) DAI_CONTEXT_MS else 0L
        val transcript = transcribeDaiWindow(
            file,
            modelDir,
            (window.first - paddingMs).coerceAtLeast(0L),
            window.last + paddingMs,
            false,
        )
        val segments = transcript.segments
        val silences = transcript.silenceRangesMs
        if (useSponsorSieve) {
            val neural = runCatching {
                runSponsorSieve(segments, silences, 0L, emptyList(), emptyList(), {}, null)
                    .clipToDaiWindow(window, DAI_BOUNDARY_TOLERANCE_MS)
            }.onFailure {
                if (it is CancellationException) throw it
                Timber.w(it, "SponsorSieve DAI classification failed; falling back to local rules")
            }.getOrNull()
            val detected = neural?.ifEmpty {
                val gapSegments = segments.filter { it.startMs < window.last && it.endMs > window.first }
                AdDetector.detect(gapSegments, silences).clipToDaiWindow(window, DAI_BOUNDARY_TOLERANCE_MS)
            } ?: run {
                val gapSegments = segments.filter { it.startMs < window.last && it.endMs > window.first }
                AdDetector.detect(gapSegments, silences).clipToDaiWindow(window, DAI_BOUNDARY_TOLERANCE_MS)
            }
            val actualKey = if (neural != null) classifierIdentity(config) else "local"
            return DaiWindowResult(detected, actualKey)
        }

        val llm = if (config.isConfigured) {
            llmAdClassifier.classify(segments, config, silences, episodeContext)
        } else {
            null
        }
        val detected = llm ?: AdDetector.detect(segments, silences)
        val actualConfig = if (llm == null) config.copy(enabled = false) else config
        return DaiWindowResult(detected.clipToDaiWindow(window, 0L), classifierIdentity(actualConfig))
    }

    private suspend fun detectTranscriptAds(
        episodeUuid: String,
        episodeDurationMs: Long,
        availabilityTimeoutMs: Long,
        episodeContext: EpisodeAdContext?,
        startHintMs: Long = 0L,
        chapterBoundariesMs: List<Long> = emptyList(),
        excludedRangesMs: List<LongRange> = emptyList(),
        onProgress: (Int) -> Unit = {},
        onPartialIntervals: ((List<AdSkipInterval>) -> Unit)? = null,
        shouldYield: () -> Boolean = { false },
    ): TranscriptAdResult {
        val transcript = EpisodeTranscriptAdSource.loadTranscriptQuickly(
            transcriptManager = transcriptManager.get(),
            episodeUuid = episodeUuid,
            availabilityTimeoutMs = availabilityTimeoutMs,
        ) ?: return TranscriptAdResult.Empty

        val segments = EpisodeTranscriptAdSource.extractTimedSegments(transcript.entries)
        if (segments.isEmpty()) return TranscriptAdResult.Empty

        val config = adSkipPreferences.getLlmConfig()
        val key = transcriptCacheKey(episodeUuid, segments, config, chapterBoundariesMs, excludedRangesMs)
        val classifyStart = System.nanoTime()
        val referenceIntervals = transcriptCache.getOrClassify(key) {
            when {
                SponsorSieveClassifier.enabled -> {
                    // Fast-first cascade: emit sub-50ms rule detections immediately before neural refinement
                    // when a foreground UI observer is listening for partial intervals.
                    if (onPartialIntervals != null) {
                        val fastRules = AdDetector.detect(segments).asSuggestions()
                        if (fastRules.isNotEmpty()) {
                            onPartialIntervals(remapReferenceIntervals(episodeUuid, fastRules))
                        }
                    }
                    runSponsorSieve(
                        segments = segments,
                        silenceRangesMs = emptyList(),
                        startHintMs = startHintMs,
                        excludedRangesMs = excludedRangesMs,
                        chapterBoundariesMs = chapterBoundariesMs,
                        onProgress = onProgress,
                        onPartialIntervals = onPartialIntervals?.let { emit ->
                            { partial -> emit(remapReferenceIntervals(episodeUuid, partial)) }
                        },
                        shouldYield = shouldYield,
                    )
                }

                config.isConfigured -> llmAdClassifier.classify(segments, config, episodeContext = episodeContext)

                else -> AdDetector.detect(segments)
            }
        } ?: if (SponsorSieveClassifier.enabled) emptyList() else AdDetector.detect(segments)
        AdSkipBenchmarkLogger.log(
            "transcript",
            "transcript",
            (System.nanoTime() - classifyStart) / 1_000_000L,
            episodeDurationMs,
            referenceIntervals.size,
            classifierIdentity(config),
        )

        val mappedIntervals = remapReferenceIntervals(episodeUuid, referenceIntervals)
        val hasFullCoverage = EpisodeTranscriptAdSource.hasFullTranscriptCoverage(segments, episodeDurationMs)
        val hasDurationMismatch = episodeDurationMs > 0L && hasTranscriptDurationDrift(segments, episodeDurationMs)
        return TranscriptAdResult(
            intervals = mappedIntervals,
            referenceIntervals = referenceIntervals,
            hasFullTimedTranscript = hasFullCoverage,
            isGenerated = transcript.isGenerated,
            hasDurationMismatch = hasDurationMismatch,
        )
    }

    /** Enqueues the post-download scan through WorkManager so it runs under battery/background constraints. */
    fun enqueueBackgroundScan(episodeUuid: String, file: File, podcastUuid: String? = null) {
        AdSkipScanWorker.enqueue(context, episodeUuid, file.path, podcastUuid)
    }

    /**
     * Foreground scan for the currently-playing download. Attaches to any in-flight scan for the same file
     * instead of re-transcribing, and is prioritized over queued background scans.
     */
    suspend fun intervals(
        file: File,
        onProgress: (Int) -> Unit = {},
        onPartialIntervals: (List<AdSkipInterval>) -> Unit = {},
        startHintMs: Long = 0L,
        episodeContext: EpisodeAdContext? = null,
        chapterBoundariesMs: List<Long> = emptyList(),
        excludedRangesMs: List<LongRange> = emptyList(),
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        cleanupLegacyCachesOnce()
        val config = adSkipPreferences.getLlmConfig()
        val fingerprint = fastAdSkipFingerprint(file)
        // SponsorSkipperAudio operates purely on decoded audio and ignores chapters, so keep its
        // cache key identical between background WorkManager scans and foreground Play scans.
        val chapterContext = if (SponsorSkipperAudio.enabled) {
            ""
        } else {
            sponsorSieveCacheContext(chapterBoundariesMs, excludedRangesMs)
        }
        val cacheKey = audioCacheKey(fingerprint, config) + chapterContext
        val cacheEntry = cacheFileFor(cacheKey)
        val cached = AdSkipCache.read(cacheEntry)
        if (cached != null) {
            touchCacheEntry(cacheEntry)
            onProgress(100)
            return@withContext cached
        }

        // Promote any already-running background scan for this exact cache key BEFORE incrementing
        // foregroundActive so it finishes cleanly instead of cancelling, and release in finally if
        // this foreground caller cancels (e.g. user switches episodes).
        val prePromoted = registry[cacheKey]?.also { it.foregroundWaiters.incrementAndGet() }
        foregroundActive.update { it + 1 }
        try {
            scanInternal(
                file = file,
                fingerprint = fingerprint,
                cacheKey = cacheKey,
                config = config,
                background = false,
                startHintMs = startHintMs,
                episodeContext = episodeContext,
                chapterBoundariesMs = chapterBoundariesMs,
                excludedRangesMs = excludedRangesMs,
                onProgress = onProgress,
                onPartialIntervals = onPartialIntervals,
            )
        } finally {
            foregroundActive.update { it - 1 }
            prePromoted?.foregroundWaiters?.decrementAndGet()
        }
    }

    /** Serialized, low-priority scan that yields to foreground scans before starting. */
    suspend fun backgroundScan(
        file: File,
        episodeContext: EpisodeAdContext? = null,
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        cleanupLegacyCachesOnce()
        if (!file.isFile || !file.canRead()) return@withContext emptyList()
        val config = adSkipPreferences.getLlmConfig()
        val fingerprint = fastAdSkipFingerprint(file)
        val cacheKey = audioCacheKey(fingerprint, config)
        if (AdSkipCache.read(cacheFileFor(cacheKey)) != null) return@withContext emptyList()
        if (registry[cacheKey]?.result?.isActive == true) return@withContext emptyList()

        backgroundMutex.withLock {
            foregroundActive.first { it == 0 }
            scanInternal(
                file = file,
                fingerprint = fingerprint,
                cacheKey = cacheKey,
                config = config,
                background = true,
                startHintMs = 0L,
                episodeContext = episodeContext,
                onProgress = {},
                onPartialIntervals = {},
            )
        }
    }

    private suspend fun scanInternal(
        file: File,
        fingerprint: String,
        cacheKey: String,
        config: LlmConfig,
        background: Boolean,
        startHintMs: Long,
        episodeContext: EpisodeAdContext?,
        chapterBoundariesMs: List<Long> = emptyList(),
        excludedRangesMs: List<LongRange> = emptyList(),
        onProgress: (Int) -> Unit,
        onPartialIntervals: (List<AdSkipInterval>) -> Unit,
    ): List<AdSkipInterval> {
        while (true) {
            currentCoroutineContext().ensureActive()
            // Re-check disk cache in case a just-finished owner already populated it.
            AdSkipCache.read(cacheFileFor(cacheKey))?.let { cached ->
                touchCacheEntry(cacheFileFor(cacheKey))
                onProgress(100)
                return cached
            }

            val progress = MutableStateFlow(0)
            val partials = MutableSharedFlow<List<AdSkipInterval>>(replay = 1, extraBufferCapacity = 64)
            val result = CompletableDeferred<List<AdSkipInterval>>()
            val playheadHint = PlayheadHint(startHintMs)
            val scan = ActiveScan(progress, partials, result, playheadHint)
            val previous = registry.putIfAbsent(cacheKey, scan)
            if (previous != null) {
                if (!background) {
                    previous.foregroundWaiters.incrementAndGet()
                    previous.playheadHint.promote(startHintMs)
                }
                try {
                    return attachTo(previous, onProgress, onPartialIntervals)
                } catch (_: CancellationException) {
                    currentCoroutineContext().ensureActive()
                    // The previous owner was cancelled (e.g. episode switched); take over cleanly.
                    registry.remove(cacheKey, previous)
                    continue
                } finally {
                    if (!background) {
                        previous.foregroundWaiters.decrementAndGet()
                    }
                }
            }

            try {
                onProgress(0)
                val intervals = performScan(
                    file = file,
                    fingerprint = fingerprint,
                    cacheKey = cacheKey,
                    config = config,
                    background = background,
                    isPromoted = { scan.foregroundWaiters.get() > 0 },
                    playheadHint = playheadHint,
                    episodeContext = episodeContext,
                    chapterBoundariesMs = chapterBoundariesMs,
                    excludedRangesMs = excludedRangesMs,
                    progress = progress,
                    partials = partials,
                    onProgress = onProgress,
                    onPartialIntervals = onPartialIntervals,
                )
                result.complete(intervals)
                return intervals
            } catch (error: CancellationException) {
                result.cancel(error)
                throw error
            } catch (error: Throwable) {
                result.completeExceptionally(error)
                throw error
            } finally {
                registry.remove(cacheKey, scan)
            }
        }
    }

    private suspend fun performScan(
        file: File,
        fingerprint: String,
        cacheKey: String,
        config: LlmConfig,
        background: Boolean,
        isPromoted: () -> Boolean,
        playheadHint: PlayheadHint,
        episodeContext: EpisodeAdContext?,
        chapterBoundariesMs: List<Long>,
        excludedRangesMs: List<LongRange>,
        progress: MutableStateFlow<Int>,
        partials: MutableSharedFlow<List<AdSkipInterval>>,
        onProgress: (Int) -> Unit,
        onPartialIntervals: (List<AdSkipInterval>) -> Unit,
    ): List<AdSkipInterval> {
        val partialLock = Any()
        var accumulatedPartials = emptyList<AdSkipInterval>()
        val rulesAreProvisional = SponsorSieveClassifier.enabled || config.isConfigured

        fun reportProgress(value: Int) {
            if (progress.value == value) return
            progress.value = value
            onProgress(value)
        }

        fun reportPartials(newlyDetected: List<AdSkipInterval>, replace: Boolean = false) {
            synchronized(partialLock) {
                val next = if (replace) newlyDetected else mergeAdSkipIntervals(accumulatedPartials + newlyDetected)
                if (next == accumulatedPartials) return
                accumulatedPartials = next
                partials.tryEmit(next)
                onPartialIntervals(next)
            }
        }

        val shouldYieldScan: () -> Boolean = {
            background && !isPromoted() && (foregroundActive.value > 0 || isUnderPowerOrThermalPressure())
        }
        var sponsorSkipperFallback = false
        if (SponsorSkipperAudio.enabled) {
            val detected = runCatching {
                SponsorSkipperAudio.classify(context, file, ::reportProgress, shouldYield = shouldYieldScan)
            }.onFailure {
                if (it is CancellationException) throw it
                // EnglishAdSpeechModel delegates to SponsorSkipper when SponsorSkipperAudio is enabled,
                // so ASR is unavailable; rethrow cleanly rather than reporting a false "No ads detected".
                throw it
            }.getOrNull()
            if (detected != null) {
                currentCoroutineContext().ensureActive()
                AdSkipCache.write(cacheFileFor(cacheKey), detected)
                if (cacheWriteCount.incrementAndGet() % PRUNE_EVERY_N_WRITES == 0) {
                    AdSkipCache.prune(cacheDirectory(), MAX_CACHE_ENTRIES)
                }
                reportProgress(100)
                return detected
            }
            sponsorSkipperFallback = true
        }

        val asrCacheEntry = asrCacheFileFor(fingerprint)
        val cachedTranscript = AsrTranscriptCache.read(asrCacheEntry)
        val asrStart = System.nanoTime()
        val transcript = if (cachedTranscript != null) {
            touchCacheEntry(asrCacheEntry)
            reportProgress(95)
            cachedTranscript
        } else {
            val modelDir = model.directory()
            val persistTranscript: (DownloadedAudioTranscriber.TranscriptionResult) -> Unit = { fresh ->
                runCatching {
                    AsrTranscriptCache.write(asrCacheEntry, fresh)
                    AdSkipCache.prune(asrCacheDirectory(), MAX_ASR_CACHE_ENTRIES)
                }
            }
            val partialHandler: (List<AdSpeechSegment>, List<LongRange>) -> Unit = { segments, silenceRangesMs ->
                // Fast-first cascade: surface playhead-first rule detections immediately while ASR finishes;
                // SponsorSieve or LLM refines the full transcript once transcription completes.
                val detected = AdDetector.detect(segments, silenceRangesMs)
                if (detected.isNotEmpty()) {
                    reportPartials(if (rulesAreProvisional) detected.asSuggestions() else detected)
                }
            }
            val override = transcribeOverride
            if (override != null) {
                override(
                    file,
                    modelDir,
                    background,
                    playheadHint,
                    checkpointStore,
                    fingerprint,
                    persistTranscript,
                    ::reportProgress,
                    partialHandler,
                )
            } else {
                DownloadedAudioTranscriber.transcribe(
                    file = file,
                    modelDir = modelDir,
                    startHintMs = playheadHint.currentHintMs(),
                    background = background,
                    playheadHint = playheadHint,
                    checkpointStore = checkpointStore,
                    checkpointFingerprint = fingerprint,
                    checkpointModelVersion = activeModelVersionId(),
                    onTranscriptReady = persistTranscript,
                    onProgress = { reportProgress(it) },
                    shouldYield = shouldYieldScan,
                    onPartialSegments = partialHandler,
                )
            }
        }
        AdSkipBenchmarkLogger.log(
            if (cachedTranscript == null) "cold_asr" else "cached_asr",
            "downloaded_audio",
            (System.nanoTime() - asrStart) / 1_000_000L,
            transcript.segments.maxOfOrNull { it.endMs } ?: 0L,
            transcript.segments.size,
            activeModelVersionId(),
        )

        val classifyStart = System.nanoTime()
        val sponsorSieveDetected = if (SponsorSieveClassifier.enabled) {
            runCatching {
                runSponsorSieve(
                    segments = transcript.segments,
                    silenceRangesMs = transcript.silenceRangesMs,
                    startHintMs = playheadHint.currentHintMs(),
                    excludedRangesMs = excludedRangesMs,
                    chapterBoundariesMs = chapterBoundariesMs,
                    onProgress = { pct ->
                        reportProgress(if (cachedTranscript != null) pct else 95 + (pct * 5 / 100))
                    },
                    onPartialIntervals = { snapshot -> reportPartials(snapshot, replace = true) },
                    shouldYield = shouldYieldScan,
                )
            }.onFailure {
                if (it is CancellationException) throw it
                Timber.w(it, "SponsorSieve downloaded-audio classification failed; falling back to local rules")
            }.getOrNull()
        } else {
            null
        }
        val llmDetected = if (!SponsorSieveClassifier.enabled && config.isConfigured) {
            llmAdClassifier.classify(
                segments = transcript.segments,
                config = config,
                silenceRangesMs = transcript.silenceRangesMs,
                episodeContext = episodeContext,
            )
        } else {
            null
        }
        val detected = when {
            sponsorSieveDetected != null -> sponsorSieveDetected
            llmDetected != null -> llmDetected
            else -> AdDetector.detect(transcript.segments, transcript.silenceRangesMs)
        }
        val sourceLabel = when {
            sponsorSieveDetected != null -> SponsorSieveClassifier.VERSION
            llmDetected != null -> classifierIdentity(config)
            else -> "local"
        }
        AdSkipBenchmarkLogger.log(
            "classify",
            "downloaded_audio",
            (System.nanoTime() - classifyStart) / 1_000_000L,
            transcript.segments.maxOfOrNull { it.endMs } ?: 0L,
            detected.size,
            sourceLabel,
        )
        runCatching {
            val shadow = shadowClassifierProvider?.invoke() ?: activeShadowPackage()
            if (shadow != null) {
                val started = System.nanoTime()
                val intervals = shadow.second.classify(transcript.segments, transcript.silenceRangesMs, episodeContext)
                    .toAdSkipIntervals()
                val elapsed = (System.nanoTime() - started) / 1_000_000L
                shadowRecorder.record(fingerprint, sourceLabel, shadow.first, detected, intervals, elapsed)
            }
        }.onFailure {
            if (it is CancellationException) throw it
            Timber.w(it, "AdSkip shadow classifier failed")
        }
        Timber.i(
            "AdSkipAnalysis: analyzed %s (%d words, %d silences, asrCache=%s, source=%s) -> %d interval(s): %s",
            file.name,
            transcript.segments.size,
            transcript.silenceRangesMs.size,
            cachedTranscript != null,
            sourceLabel,
            detected.size,
            detected.joinToString { "${it.startMs}..${it.endMs}ms(return=${it.hasReturnCue})" },
        )

        // Never poison the neural/LLM cache key with a local fallback when classification failed transiently.
        val neuralFallback = (SponsorSieveClassifier.enabled && sponsorSieveDetected == null) || sponsorSkipperFallback
        val writeKey = when {
            neuralFallback -> "audio-v3-${adSkipPreferences.getAsrModelPreset().versionId}-$fingerprint-local"

            !SponsorSieveClassifier.enabled && config.isConfigured && llmDetected == null ->
                audioCacheKey(fingerprint, config.copy(enabled = false))

            else -> cacheKey
        }
        AdSkipCache.write(cacheFileFor(writeKey), detected)
        if (cacheWriteCount.incrementAndGet() % PRUNE_EVERY_N_WRITES == 0) {
            AdSkipCache.prune(cacheDirectory(), MAX_CACHE_ENTRIES)
        }
        reportProgress(100)
        return detected
    }

    private fun activeShadowPackage(): Pair<String, AdTranscriptClassifier>? {
        if (!File(shadowPackageRoot(), "active").isDirectory) return null
        val directory = classifierPackageManager.activeDirectory() ?: return null
        val modelFile = File(directory, "linear_model.json")
        if (!modelFile.isFile) return null
        val version = classifierPackageManager.activeVersionId() ?: return null
        return version to LocalLinearAdClassifier(LocalLinearModel.fromJson(modelFile.readText()))
    }

    private fun shadowPackageRoot(): File = File(context.noBackupFilesDir, "ad-classifier-packages")

    private fun activeModelVersionId(): String = if (SponsorSkipperAudio.enabled) {
        SponsorSkipperAudio.VERSION
    } else {
        adSkipPreferences.getAsrModelPreset().versionId
    }

    private fun audioCacheKey(fingerprint: String, config: LlmConfig): String = if (SponsorSkipperAudio.enabled) {
        "audio-${SponsorSkipperAudio.VERSION}-$fingerprint"
    } else {
        "audio-v3-${activeModelVersionId()}-$fingerprint-${classifierIdentity(config).encodeUtf8().sha256().hex()}"
    }

    private suspend fun attachTo(
        scan: ActiveScan,
        onProgress: (Int) -> Unit,
        onPartialIntervals: (List<AdSkipInterval>) -> Unit,
    ): List<AdSkipInterval> = coroutineScope {
        val progressJob = launch { scan.progress.collect { onProgress(it) } }
        val partialsJob = launch { scan.partials.collect { onPartialIntervals(it) } }
        try {
            scan.result.await()
        } finally {
            progressJob.cancel()
            partialsJob.cancel()
        }
    }

    private fun cacheDirectory(): File = File(context.noBackupFilesDir, CACHE_DIR_NAME)

    private fun asrCacheDirectory(): File = File(cacheDirectory(), ASR_CACHE_SUBDIR)

    private fun asrCheckpointDirectory(): File = File(cacheDirectory(), ASR_CHECKPOINT_SUBDIR)

    private fun cacheFileFor(fingerprint: String): File = File(cacheDirectory(), fingerprint)

    private fun asrCacheFileFor(fingerprint: String): File {
        return File(asrCacheDirectory(), "asr-${activeModelVersionId()}-$fingerprint.gz")
    }

    private fun touchCacheEntry(entry: File) {
        runCatching { entry.setLastModified(System.currentTimeMillis()) }
    }

    private fun isUnderPowerOrThermalPressure(): Boolean {
        val nowNs = System.nanoTime()
        val lastNs = lastPressureCheckNs
        if (lastNs != Long.MIN_VALUE && nowNs - lastNs < PRESSURE_CHECK_INTERVAL_NS) {
            return cachedUnderPressure
        }
        val pm = powerManager ?: return false
        val underPressure = pm.isPowerSaveMode || (
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q &&
                pm.currentThermalStatus >= PowerManager.THERMAL_STATUS_MODERATE
            )
        cachedUnderPressure = underPressure
        lastPressureCheckNs = nowNs
        return underPressure
    }

    private fun cleanupLegacyCachesOnce() {
        if (legacyCleanupDone) return
        synchronized(this) {
            if (legacyCleanupDone) return
            for (version in 1..5) {
                File(context.cacheDir, "ad-skip-v$version").deleteRecursively()
                File(context.noBackupFilesDir, "ad-skip-v$version").deleteRecursively()
            }
            legacyCleanupDone = true
        }
    }

    private class ActiveScan(
        val progress: MutableStateFlow<Int>,
        val partials: MutableSharedFlow<List<AdSkipInterval>>,
        val result: CompletableDeferred<List<AdSkipInterval>>,
        val playheadHint: PlayheadHint,
        val foregroundWaiters: AtomicInteger = AtomicInteger(0),
    )

    private data class DaiWindowResult(val intervals: List<AdSkipInterval>, val classifierKey: String)

    private companion object {
        const val CACHE_DIR_NAME = "ad-skip-v6"
        const val ASR_CACHE_SUBDIR = "asr"
        const val ASR_CHECKPOINT_SUBDIR = "asr-checkpoints"
        const val MAX_CACHE_ENTRIES = 500
        const val MAX_ASR_CACHE_ENTRIES = 12
        const val PRUNE_EVERY_N_WRITES = 16
        const val SHOW_NOTES_TIMEOUT_MS = 4_000L
        const val DAI_CONTEXT_MS = 15_000L
        const val DAI_BOUNDARY_TOLERANCE_MS = 3_000L
        const val PRESSURE_CHECK_INTERVAL_NS = 1_500_000_000L
    }
}

private fun List<AdSkipInterval>.asSuggestions(): List<AdSkipInterval> = map {
    it.copy(playbackAction = AdPlaybackAction.SUGGEST_ONLY)
}

private fun List<AdSkipInterval>.clipToDaiWindow(
    window: LongRange,
    toleranceMs: Long,
): List<AdSkipInterval> = mapNotNull {
    if (it.startMs >= window.last || it.endMs <= window.first) return@mapNotNull null
    val start = maxOf(it.startMs, window.first - toleranceMs, 0L)
    val end = minOf(it.endMs, window.last + toleranceMs)
    it.copy(startMs = start, endMs = end).takeIf { end > start }
}

private const val DAI_GAP_MIN_INJECTED_SEC = 15.0
private const val DAI_GAP_MAX_PLAYBACK_SEC = 360.0
private const val DURATION_DRIFT_THRESHOLD_MS = 20_000L

internal fun hasTranscriptDurationDrift(
    segments: List<AdSpeechSegment>,
    episodeDurationMs: Long,
): Boolean {
    if (segments.isEmpty() || episodeDurationMs <= 0L) return false
    val maxEndMs = segments.maxOf { it.endMs }
    return kotlin.math.abs(episodeDurationMs - maxEndMs) > DURATION_DRIFT_THRESHOLD_MS
}

/**
 * Extracts playback intervals where [FingerprintTimingManager] anchors show dynamically inserted
 * audio not present in Pocket Casts' reference copy (playback advanced >= 15 s more than reference).
 */
internal fun detectDaiInsertionGaps(
    entries: List<FingerprintTimingManager.TimeMappingEntry>,
): List<LongRange> {
    if (entries.size < 2) return emptyList()
    val sorted = entries.sortedBy { it.playbackTime }
    val gaps = mutableListOf<LongRange>()
    for (i in 0 until sorted.lastIndex) {
        val prev = sorted[i]
        val next = sorted[i + 1]
        val playbackDeltaSec = next.playbackTime - prev.playbackTime
        val referenceDeltaSec = next.referenceTime - prev.referenceTime
        val injectedSec = playbackDeltaSec - referenceDeltaSec
        if (injectedSec >= DAI_GAP_MIN_INJECTED_SEC &&
            playbackDeltaSec in DAI_GAP_MIN_INJECTED_SEC..DAI_GAP_MAX_PLAYBACK_SEC
        ) {
            val startMs = (prev.playbackTime * 1000.0).toLong().coerceAtLeast(0L)
            val endMs = (next.playbackTime * 1000.0).toLong()
            if (endMs > startMs) {
                gaps += startMs..endMs
            }
        }
    }
    return gaps
}

/** Merges overlapping ad intervals (used to combine show-notes and transcript detections). */
internal fun mergeAdSkipIntervals(intervals: List<AdSkipInterval>): List<AdSkipInterval> {
    val sorted = intervals.filter { it.endMs > it.startMs }.sortedBy { it.startMs }
    val merged = mutableListOf<AdSkipInterval>()
    for (interval in sorted) {
        val previous = merged.lastOrNull()
        if (previous != null && interval.startMs <= previous.endMs) {
            merged[merged.lastIndex] = previous.union(interval)
        } else {
            merged += interval
        }
    }
    return merged
}

private const val FINGERPRINT_CHUNK_SIZE = 64 * 1024

/** Fast, cheap file fingerprint: file size plus SHA-256 of the first/middle/last 64 KB. */
internal fun fastAdSkipFingerprint(file: File): String {
    val size = file.length()
    val digest = MessageDigest.getInstance("SHA-256")
    val buffer = ByteArray(FINGERPRINT_CHUNK_SIZE)
    RandomAccessFile(file, "r").use { raf ->
        digest.update(readFingerprintChunk(raf, 0L, buffer))
        if (size > FINGERPRINT_CHUNK_SIZE * 2L) {
            digest.update(readFingerprintChunk(raf, (size - FINGERPRINT_CHUNK_SIZE) / 2L, buffer))
        }
        digest.update(readFingerprintChunk(raf, (size - FINGERPRINT_CHUNK_SIZE).coerceAtLeast(0L), buffer))
    }
    val hash = digest.digest().joinToString("") { byte -> "%02x".format(byte.toInt() and 0xff) }
    return "${size.toString(16)}-$hash"
}

private fun readFingerprintChunk(raf: RandomAccessFile, offset: Long, buffer: ByteArray): ByteArray {
    raf.seek(offset)
    val read = raf.read(buffer)
    if (read <= 0) return ByteArray(0)
    return buffer.copyOf(read)
}

/** Persistent on-device skip-map cache backed by the app's no-backup directory. */
internal object AdSkipCache {
    private const val MAGIC = 0x50434137 // "PCA7"
    private const val FORMAT_VERSION = 7

    fun read(entry: File): List<AdSkipInterval>? = readClassified(entry)?.toAdSkipIntervals()

    fun readClassified(entry: File): List<ClassifiedAdInterval>? {
        if (!entry.isFile) return null
        if (entry.length() < 4) return null
        return try {
            readVersioned(entry) ?: readLegacyIntervals(entry)?.map { it.toClassifiedAdInterval() }
        } catch (_: Exception) {
            null
        }
    }

    private fun readVersioned(entry: File): List<ClassifiedAdInterval>? = DataInputStream(entry.inputStream().buffered()).use { input ->
        if (entry.length() < 12 || input.readInt() != MAGIC || input.readInt() != FORMAT_VERSION) return@use null
        val count = input.readInt()
        if (count < 0 || count > 100_000) return@use null
        val intervals = List(count) {
            val start = input.readLong()
            val end = input.readLong()
            val returnCue = input.readBoolean()
            val provenance = AdDetectionProvenance.values().getOrNull(input.readUnsignedByte()) ?: return@use null
            val action = AdPlaybackAction.values().getOrNull(input.readUnsignedByte()) ?: return@use null
            ClassifiedAdInterval(start, end, returnCue, provenance, action, input.readDouble(), input.readDouble())
        }
        if (input.read() != -1) return@use null
        intervals
    }

    private fun readLegacyIntervals(entry: File): List<AdSkipInterval>? = DataInputStream(entry.inputStream().buffered()).use { input ->
        val count = input.readInt()
        if (count < 0 || count > 100_000 || entry.length() != 4L + count * 17L) return@use null
        List(count) { AdSkipInterval(input.readLong(), input.readLong(), input.readBoolean()) }
    }

    fun write(entry: File, intervals: List<AdSkipInterval>) {
        writeClassified(entry, intervals.map { it.toClassifiedAdInterval() })
    }

    fun writeClassified(entry: File, intervals: List<ClassifiedAdInterval>) {
        val directory = requireNotNull(entry.parentFile)
        directory.mkdirs()
        val staging = File.createTempFile("intervals", ".tmp", directory)
        try {
            DataOutputStream(staging.outputStream().buffered()).use { output ->
                output.writeInt(MAGIC)
                output.writeInt(FORMAT_VERSION)
                output.writeInt(intervals.size)
                for (interval in intervals) {
                    output.writeLong(interval.startMs)
                    output.writeLong(interval.endMs)
                    output.writeBoolean(interval.hasReturnCue)
                    output.writeByte(interval.provenance.ordinal)
                    output.writeByte(interval.playbackAction.ordinal)
                    output.writeDouble(interval.confidence)
                    output.writeDouble(interval.timingConfidence)
                }
            }
            if (!staging.renameTo(entry)) {
                entry.delete()
                staging.renameTo(entry)
            }
        } finally {
            staging.delete()
        }
    }

    fun prune(directory: File, maxEntries: Int) {
        val files = directory.listFiles { file -> file.isFile && !file.name.endsWith(".tmp") } ?: return
        if (files.size <= maxEntries) return
        files.sortedByDescending { it.lastModified() }
            .drop(maxEntries)
            .forEach { it.delete() }
    }
}
