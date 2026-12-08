package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.os.Process
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSpeechSegment
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.EnglishAdSpeechModel
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineNemoEncDecCtcModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.io.File
import java.io.FileDescriptor
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLongArray
import kotlin.coroutines.coroutineContext
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.roundToLong
import kotlin.math.sin
import kotlin.math.sqrt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Runs on-device Sherpa-ONNX Small Zipformer INT8 ASR + Silero VAD v5 on downloaded media
 * files without sending audio off-device. Tuned for ARM big.LITTLE SoCs (e.g. Dimensity 1080
 * 2x Cortex-A78 + 6x Cortex-A55): 2 single-threaded ONNX workers keep compute on the big cores
 * without thread-pool barrier stalls on efficiency cores, reusing VAD sessions per worker and
 * coalescing short VAD speech fragments into ~20 s batches.
 */
@OptIn(ExperimentalCoroutinesApi::class)
object DownloadedAudioTranscriber {
    private const val TARGET_SAMPLE_RATE = 16_000
    private const val VAD_WINDOW_SAMPLES = 512
    private const val VAD_THRESHOLD = 0.4f
    private const val VAD_MIN_SILENCE_SEC = 0.5f
    private const val VAD_MIN_SPEECH_SEC = 0.2f
    private const val VAD_MAX_SPEECH_SEC = 20.0f
    private const val MAX_COALESCE_GAP_MS = 1_000L
    private const val MAX_COALESCED_SPEECH_MS = 22_000L
    private const val MIN_VAD_SILENCE_MS = 500L
    private const val OUTPUT_TIMEOUT_US = 5_000L
    private const val MAX_OUTPUT_BUFFER_BYTES = 1_048_576
    private const val PARTIAL_EMIT_INTERVAL_US = 30_000_000L
    private const val PARTIAL_LOOKBACK_MS = 3 * 60 * 1000L
    internal const val MIN_CHUNKED_DURATION_US = 8 * 60 * 1_000_000L
    internal const val CHUNK_DURATION_US = 8 * 60 * 1_000_000L
    internal const val CHUNK_OVERLAP_US = 15 * 1_000_000L
    private const val WINDOW_PADDING_US = 5 * 1_000_000L
    private const val CHUNK_PROGRESS_STEP_US = 10 * 1_000_000L
    private const val IDLE_UNLOAD_TIMEOUT_MS = 60_000L
    private const val MAX_LAST_WORD_TAIL_MS = 800L
    private const val LOW_PASS_CUTOFF_HZ = 7_200.0

    // Cap at 2 workers x 1 ONNX intra-op thread so big.LITTLE SoCs (e.g. 2x A78 + 6x A55)
    // stay on the performance cores with zero cross-core barrier stalls or cache thrashing.
    private val foregroundWorkerLimit: Int
        get() = if (Runtime.getRuntime().availableProcessors() >= 4) 2 else 1

    private const val ONNX_INTRA_OP_THREADS = 1

    private val cpuDispatcher by lazy {
        Dispatchers.Default.limitedParallelism(foregroundWorkerLimit.coerceAtLeast(1))
    }

    /** [segments] are ordered by start time; [silenceRangesMs] are non-speech/low-energy pauses. */
    data class TranscriptionResult(
        val segments: List<AdSpeechSegment>,
        val silenceRangesMs: List<LongRange>,
    )

    internal data class ChunkResult(
        val segments: List<AdSpeechSegment>,
        val silenceRangesMs: List<LongRange>,
    )

    /** A contiguous decoding window. [primaryStartUs]..[primaryEndUs] is the non-overlap, deduped range. */
    internal data class ChunkSpec(
        val index: Int,
        val primaryStartUs: Long,
        val primaryEndUs: Long,
        val decodeStartUs: Long,
        val decodeEndUs: Long,
    ) {
        val primaryEndMs: Long get() = primaryEndUs / 1000L
    }

    private class CachedEngine(
        val modelPath: String,
        val recognizer: OfflineRecognizer,
        val vadModelPath: String,
    )

    internal class ModelReleaseCoordinator(
        private val idleUnloadDelayMs: Long,
        private val scheduleJob: (delayMs: Long, action: () -> Unit) -> Job,
    ) {
        private val lock = Any()
        private var activeRefs = 0
        private var hasCachedModel = false
        private var releaseRequested = false
        private var unloadJob: Job? = null

        fun onModelLoaded() {
            synchronized(lock) {
                hasCachedModel = true
            }
        }

        fun onTranscribeStarted() {
            synchronized(lock) {
                activeRefs++
                releaseRequested = false
                unloadJob?.cancel()
                unloadJob = null
            }
        }

        fun onTranscribeFinished(releaseAction: () -> Unit) {
            synchronized(lock) {
                activeRefs = (activeRefs - 1).coerceAtLeast(0)
                if (activeRefs == 0) {
                    unloadJob?.cancel()
                    unloadJob = when {
                        releaseRequested && hasCachedModel -> {
                            releaseRequested = false
                            scheduleJob(0L, releaseAction)
                        }

                        hasCachedModel -> {
                            releaseRequested = false
                            scheduleJob(idleUnloadDelayMs, releaseAction)
                        }

                        else -> {
                            releaseRequested = false
                            null
                        }
                    }
                }
            }
        }

        fun requestReleaseAsync(releaseAction: () -> Unit): Boolean = synchronized(lock) {
            if (activeRefs > 0) {
                releaseRequested = true
                return false
            }
            if (!hasCachedModel) {
                releaseRequested = false
                unloadJob?.cancel()
                unloadJob = null
                return false
            }
            releaseRequested = false
            unloadJob?.cancel()
            unloadJob = scheduleJob(0L, releaseAction)
            true
        }

        fun releaseNowIfIdle(doRelease: () -> Unit): Boolean = synchronized(lock) {
            if (activeRefs > 0) {
                releaseRequested = true
                return false
            }
            releaseRequested = false
            unloadJob?.cancel()
            unloadJob = null
            if (!hasCachedModel) return false
            hasCachedModel = false
            doRelease()
            true
        }

        fun hasActiveRefs(): Boolean = synchronized(lock) { activeRefs > 0 }
        fun activeRefCount(): Int = synchronized(lock) { activeRefs }
    }

    private val decoderBudget = DecoderBudget(foregroundWorkerLimit.coerceAtLeast(1))
    private val modelLock = Any()
    private var cachedEngine: CachedEngine? = null
    private val unloadScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val releaseCoordinator = ModelReleaseCoordinator(
        idleUnloadDelayMs = IDLE_UNLOAD_TIMEOUT_MS,
        scheduleJob = { delayMs, action ->
            unloadScope.launch {
                if (delayMs > 0L) delay(delayMs)
                action()
            }
        },
    )

    private fun obtainEngine(modelDir: File): CachedEngine = synchronized(modelLock) {
        val path = modelDir.absolutePath
        val existing = cachedEngine
        if (existing != null && existing.modelPath == path) {
            return existing
        }
        if (existing != null && releaseCoordinator.activeRefCount() <= 1) {
            val _ = runCatching { existing.recognizer.release() }
        }
        val tokens = File(modelDir, EnglishAdSpeechModel.TOKENS_FILE).absolutePath
        val vadPath = File(modelDir, EnglishAdSpeechModel.SILERO_VAD_FILE).absolutePath
        val nemoCtcModel = File(modelDir, EnglishAdSpeechModel.NEMO_CTC_MODEL_FILE)

        val modelConfig = if (nemoCtcModel.isFile) {
            OfflineModelConfig(
                nemo = OfflineNemoEncDecCtcModelConfig(model = nemoCtcModel.absolutePath),
                tokens = tokens,
                numThreads = ONNX_INTRA_OP_THREADS,
                provider = "cpu",
                debug = false,
            )
        } else {
            val encoder = File(modelDir, EnglishAdSpeechModel.ENCODER_FILE).absolutePath
            val decoder = File(modelDir, EnglishAdSpeechModel.DECODER_FILE).absolutePath
            val joiner = File(modelDir, EnglishAdSpeechModel.JOINER_FILE).absolutePath
            OfflineModelConfig(
                transducer = OfflineTransducerModelConfig(
                    encoder = encoder,
                    decoder = decoder,
                    joiner = joiner,
                ),
                tokens = tokens,
                numThreads = ONNX_INTRA_OP_THREADS,
                provider = "cpu",
                debug = false,
            )
        }

        val config = OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = TARGET_SAMPLE_RATE, featureDim = 80),
            modelConfig = modelConfig,
            decodingMethod = "greedy_search",
        )
        val recognizer = OfflineRecognizer(assetManager = null, config = config)
        val loaded = CachedEngine(path, recognizer, vadPath)
        cachedEngine = loaded
        releaseCoordinator.onModelLoaded()
        loaded
    }

    private fun createVad(vadModelPath: String): Vad {
        val vadConfig = VadModelConfig(
            sileroVadModelConfig = SileroVadModelConfig(
                model = vadModelPath,
                threshold = VAD_THRESHOLD,
                minSilenceDuration = VAD_MIN_SILENCE_SEC,
                minSpeechDuration = VAD_MIN_SPEECH_SEC,
                windowSize = VAD_WINDOW_SAMPLES,
                maxSpeechDuration = VAD_MAX_SPEECH_SEC,
            ),
            sampleRate = TARGET_SAMPLE_RATE,
            numThreads = 1,
            provider = "cpu",
            debug = false,
        )
        return Vad(assetManager = null, config = vadConfig)
    }

    /** Reclaims the cached native Sherpa-ONNX recognizer. Safe to call any time off the UI thread. */
    fun releaseCachedModel() {
        releaseCoordinator.releaseNowIfIdle {
            synchronized(modelLock) {
                val _ = runCatching { cachedEngine?.recognizer?.release() }
                cachedEngine = null
            }
        }
    }

    /** Non-blocking version safe to invoke from the Main thread (e.g. settings toggles). */
    fun releaseCachedModelAsync() {
        releaseCoordinator.requestReleaseAsync { releaseCachedModel() }
    }

    private fun onTranscribeStarted() {
        releaseCoordinator.onTranscribeStarted()
    }

    private fun onTranscribeFinished() {
        releaseCoordinator.onTranscribeFinished { releaseCachedModel() }
    }

    /** Single-stream entry point for callers that already hold a [FileDescriptor]. */
    suspend fun transcribe(
        source: FileDescriptor,
        modelDir: File,
        onProgress: (Int) -> Unit = {},
        onPartialSegments: (List<AdSpeechSegment>) -> Unit = {},
    ): List<AdSpeechSegment> = withContext(cpuDispatcher) {
        require(EnglishAdSpeechModel.isInstalledDir(modelDir)) { "Speech model directory is unavailable" }
        onTranscribeStarted()
        try {
            val engine = obtainEngine(modelDir)
            decoderBudget.withDecoder(background = false) {
                transcribeSingleStream(source, engine, onProgress) { segments, _ ->
                    onPartialSegments(segments)
                }.segments
            }
        } finally {
            onTranscribeFinished()
        }
    }

    /**
     * Transcribes only a bounded [windowStartMs]..[windowEndMs] window of [file] (with 5 s padding)
     * — used for targeted DAI gap verification without decoding the entire episode.
     */
    suspend fun transcribeWindow(
        file: File,
        modelDir: File,
        windowStartMs: Long,
        windowEndMs: Long,
        background: Boolean = false,
    ): TranscriptionResult = withContext(cpuDispatcher) {
        require(EnglishAdSpeechModel.isInstalledDir(modelDir)) { "Speech model directory is unavailable" }
        require(file.isFile && file.canRead()) { "Episode file is unavailable" }
        if (windowEndMs <= windowStartMs) return@withContext TranscriptionResult(emptyList(), emptyList())

        val durationUs = probeDurationUs(file)
        val primaryStartUs = (windowStartMs * 1000L).coerceAtLeast(0L)
        val primaryEndUs = if (durationUs > 0L) minOf(windowEndMs * 1000L, durationUs) else windowEndMs * 1000L
        if (primaryEndUs <= primaryStartUs) return@withContext TranscriptionResult(emptyList(), emptyList())

        val decodeStartUs = (primaryStartUs - WINDOW_PADDING_US).coerceAtLeast(0L)
        val decodeEndUs = if (durationUs > 0L) minOf(durationUs, primaryEndUs + WINDOW_PADDING_US) else primaryEndUs + WINDOW_PADDING_US

        onTranscribeStarted()
        try {
            val engine = obtainEngine(modelDir)
            val result = decoderBudget.withDecoder(background) {
                withThreadPriority(background) {
                    decodeChunk(
                        file = file,
                        engine = engine,
                        decodeStartUs = decodeStartUs,
                        decodeEndUs = decodeEndUs,
                        primaryStartUs = primaryStartUs,
                        primaryEndUs = primaryEndUs,
                        isLastChunk = durationUs > 0L && primaryEndUs >= durationUs,
                        onDecodedPrimaryUs = {},
                    )
                }
            }
            TranscriptionResult(
                segments = result.segments.sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs }),
                silenceRangesMs = mergeSilenceRanges(result.silenceRangesMs),
            )
        } finally {
            onTranscribeFinished()
        }
    }

    /**
     * Transcribes a downloaded episode file. Long files are split into 8-minute overlapping chunks
     * decoded in playhead-first order with CPU-aware concurrency (1 low-priority worker in background).
     * When [playheadHint] is supplied, unclaimed chunks dynamically reorder if playback joins mid-scan.
     * When [checkpointStore] and [checkpointFingerprint] are supplied, completed chunks are persisted
     * atomically and reused on resume.
     * When [shouldYield] returns true at a chunk boundary, the scan throws [CancellationException].
     */
    internal suspend fun transcribe(
        file: File,
        modelDir: File,
        startHintMs: Long = 0L,
        background: Boolean = false,
        playheadHint: PlayheadHint? = null,
        checkpointStore: AsrChunkCheckpointStore? = null,
        checkpointFingerprint: String? = null,
        checkpointModelVersion: String = EnglishAdSpeechModel.MODEL_VERSION_ID,
        onTranscriptReady: ((TranscriptionResult) -> Unit)? = null,
        onProgress: (Int) -> Unit = {},
        shouldYield: () -> Boolean = { false },
        onPartialSegments: (segments: List<AdSpeechSegment>, silenceRangesMs: List<LongRange>) -> Unit = { _, _ -> },
    ): TranscriptionResult = withContext(cpuDispatcher) {
        require(EnglishAdSpeechModel.isInstalledDir(modelDir)) { "Speech model directory is unavailable" }
        require(file.isFile && file.canRead()) { "Episode file is unavailable" }
        if (shouldYield()) throw CancellationException("Audio transcription yielded")

        val durationUs = probeDurationUs(file)
        onTranscribeStarted()
        try {
            val engine = obtainEngine(modelDir)
            if (durationUs < MIN_CHUNKED_DURATION_US) {
                return@withContext decoderBudget.withDecoder(background) {
                    withThreadPriority(background) {
                        file.inputStream().use { input ->
                            transcribeSingleStream(input.fd, engine, onProgress, onPartialSegments)
                        }
                    }
                }.also { onTranscriptReady?.invoke(it) }
            }
            val effectiveHint = playheadHint ?: PlayheadHint(startHintMs)
            return@withContext transcribeChunked(
                file = file,
                engine = engine,
                playheadHint = effectiveHint,
                durationUs = durationUs,
                background = background,
                checkpointStore = checkpointStore,
                checkpointFingerprint = checkpointFingerprint,
                checkpointModelVersion = checkpointModelVersion,
                onTranscriptReady = onTranscriptReady,
                onProgress = onProgress,
                onPartialSegments = onPartialSegments,
                shouldYield = shouldYield,
            )
        } finally {
            onTranscribeFinished()
        }
    }

    private suspend fun transcribeSingleStream(
        source: FileDescriptor,
        engine: CachedEngine,
        onProgress: (Int) -> Unit,
        onPartialSegments: (List<AdSpeechSegment>, List<LongRange>) -> Unit,
    ): TranscriptionResult {
        val output = mutableListOf<AdSpeechSegment>()
        val silenceRanges = mutableListOf<LongRange>()
        decodeSingleStream(source, engine, output, silenceRanges, onProgress, onPartialSegments)
        onProgress(100)
        return TranscriptionResult(
            segments = output
                .filter { it.endMs > it.startMs && it.text.isNotBlank() }
                .sortedBy { it.startMs },
            silenceRangesMs = mergeSilenceRanges(silenceRanges),
        )
    }

    private suspend fun transcribeChunked(
        file: File,
        engine: CachedEngine,
        playheadHint: PlayheadHint,
        durationUs: Long,
        background: Boolean,
        checkpointStore: AsrChunkCheckpointStore?,
        checkpointFingerprint: String?,
        checkpointModelVersion: String,
        onTranscriptReady: ((TranscriptionResult) -> Unit)?,
        onProgress: (Int) -> Unit,
        onPartialSegments: (List<AdSpeechSegment>, List<LongRange>) -> Unit,
        shouldYield: () -> Boolean,
    ): TranscriptionResult {
        val chunks = buildChunks(durationUs)
        val partialLock = Any()

        fun dispatchPartial(
            segments: List<AdSpeechSegment>,
            silences: List<LongRange>,
        ) {
            synchronized(partialLock) { onPartialSegments(segments, silences) }
        }

        // Background WorkManager scans use a single low-priority worker to spare battery & keep
        // decoder slots immediately available if playback starts on another episode.
        val workerCount = if (background) 1 else minOf(foregroundWorkerLimit, chunks.size)
        val checkpointSession = if (checkpointStore != null && !checkpointFingerprint.isNullOrBlank()) {
            checkpointStore.openSession(
                AsrChunkCheckpointStore.SessionKey(
                    fingerprint = checkpointFingerprint,
                    modelVersion = checkpointModelVersion,
                    durationUs = durationUs,
                ),
            )
        } else {
            null
        }
        try {
            val reusableVads = Array<Vad?>(workerCount) { null }
            return try {
                executeChunkedTranscription(
                    chunks = chunks,
                    durationUs = durationUs,
                    playheadHint = playheadHint,
                    workerCount = workerCount,
                    checkpointSession = checkpointSession,
                    onProgress = onProgress,
                    onPartialSegments = ::dispatchPartial,
                    workerDispatcher = cpuDispatcher,
                    shouldYield = shouldYield,
                ) { workerIndex, chunk, onDecodedPrimaryUs ->
                    val vad = reusableVads[workerIndex] ?: createVad(engine.vadModelPath).also {
                        reusableVads[workerIndex] = it
                    }
                    decoderBudget.withDecoder(background) {
                        withThreadPriority(background) {
                            vad.clear()
                            vad.reset()
                            decodeChunk(
                                file = file,
                                engine = engine,
                                decodeStartUs = chunk.decodeStartUs,
                                decodeEndUs = chunk.decodeEndUs,
                                primaryStartUs = chunk.primaryStartUs,
                                primaryEndUs = chunk.primaryEndUs,
                                isLastChunk = chunk.index == chunks.lastIndex,
                                sharedVad = vad,
                                onDecodedPrimaryUs = onDecodedPrimaryUs,
                                partialEmitter = ChunkPartialEmitter(
                                    primaryStartUs = chunk.primaryStartUs,
                                    shouldEmit = {
                                        val hintMs = playheadHint.currentHintMs().coerceAtMost((durationUs - 1) / 1000L)
                                        hintMs * 1000L in chunk.primaryStartUs until chunk.primaryEndUs
                                    },
                                    emit = ::dispatchPartial,
                                ),
                            )
                        }
                    }
                }.also { result ->
                    onTranscriptReady?.invoke(result)
                    val _ = runCatching { checkpointSession?.deleteAll() }
                }
            } finally {
                for (vad in reusableVads) {
                    val _ = runCatching { vad?.release() }
                }
            }
        } finally {
            checkpointSession?.close()
            if (checkpointStore != null) {
                val _ = runCatching { checkpointStore.pruneInactive() }
            }
        }
    }

    internal suspend fun executeChunkedTranscription(
        chunks: List<ChunkSpec>,
        durationUs: Long,
        playheadHint: PlayheadHint,
        workerCount: Int,
        checkpointSession: AsrChunkCheckpointStore.Session? = null,
        onProgress: (Int) -> Unit = {},
        onPartialSegments: (List<AdSpeechSegment>, List<LongRange>) -> Unit = { _, _ -> },
        workerDispatcher: CoroutineDispatcher = cpuDispatcher,
        shouldYield: () -> Boolean = { false },
        decodeChunk: suspend (workerIndex: Int, chunk: ChunkSpec, onDecodedPrimaryUs: (Long) -> Unit) -> ChunkResult,
    ): TranscriptionResult = coroutineScope {
        val emitLock = Mutex()
        val segmentsByChunk = ConcurrentHashMap<Int, List<AdSpeechSegment>>()
        val silenceByChunk = ConcurrentHashMap<Int, List<LongRange>>()
        val completed = ConcurrentHashMap.newKeySet<Int>()
        val chunkProgressUs = AtomicLongArray(chunks.size)
        val lastReportedPercent = AtomicInteger(-1)

        fun reportChunkProgress(chunkIndex: Int, decodedPrimaryUs: Long) {
            chunkProgressUs.set(chunkIndex, decodedPrimaryUs)
            var totalUs = 0L
            for (i in 0 until chunks.size) totalUs += chunkProgressUs.get(i)
            val percent = if (durationUs > 0L) ((totalUs * 100L) / durationUs).toInt().coerceIn(0, 99) else 0
            val prev = lastReportedPercent.get()
            if (percent > prev && lastReportedPercent.compareAndSet(prev, percent)) {
                onProgress(percent)
            }
        }

        suspend fun emitPartial(chunk: ChunkSpec) {
            emitLock.withLock {
                val windowStartMs = (chunk.primaryStartUs / 1000L - PARTIAL_LOOKBACK_MS).coerceAtLeast(0L)
                val windowEndMs = chunk.primaryEndMs + PARTIAL_LOOKBACK_MS
                val partialSegments = chunks
                    .asSequence()
                    .filter { it.index in completed && it.primaryEndMs > windowStartMs && it.primaryStartUs / 1000L < windowEndMs }
                    .flatMap { segmentsByChunk[it.index].orEmpty().asSequence() }
                    .filter { it.startMs in windowStartMs..windowEndMs }
                    .sortedBy { it.startMs }
                    .toList()
                val partialSilence = mergeSilenceRanges(
                    chunks
                        .asSequence()
                        .filter { it.index in completed && it.primaryEndMs > windowStartMs && it.primaryStartUs / 1000L < windowEndMs }
                        .flatMap { silenceByChunk[it.index].orEmpty().asSequence() }
                        .filter { it.last >= windowStartMs && it.first <= windowEndMs }
                        .toList(),
                )
                if (partialSegments.isNotEmpty()) {
                    onPartialSegments(partialSegments, partialSilence)
                }
            }
        }

        val restoredChunks = mutableListOf<ChunkSpec>()
        if (checkpointSession != null) {
            for (chunk in chunks) {
                val saved = checkpointSession.read(chunk)
                if (saved != null) {
                    segmentsByChunk[chunk.index] = saved.segments
                    silenceByChunk[chunk.index] = saved.silenceRangesMs
                    completed += chunk.index
                    chunkProgressUs.set(chunk.index, chunk.primaryEndUs - chunk.primaryStartUs)
                    restoredChunks += chunk
                }
            }
        }

        val scheduler = ChunkScheduler(
            chunks = chunks,
            initialStartHintMs = playheadHint.currentHintMs(),
            preCompletedIndices = completed,
        )
        val latestHint = playheadHint.attach { newHintMs -> scheduler.promote(newHintMs) }
        scheduler.promote(latestHint)

        if (restoredChunks.isNotEmpty()) {
            val firstRestored = restoredChunks.first()
            reportChunkProgress(firstRestored.index, firstRestored.primaryEndUs - firstRestored.primaryStartUs)
            for (chunk in restoredChunks) {
                emitPartial(chunk)
            }
        }

        val effectiveWorkers = workerCount.coerceIn(1, chunks.size.coerceAtLeast(1))
        List(effectiveWorkers) { workerIndex ->
            async(workerDispatcher) {
                while (true) {
                    coroutineContext.ensureActive()
                    val chunk = scheduler.claimNext() ?: break
                    if (shouldYield()) throw CancellationException("Audio transcription yielded")
                    val result = decodeChunk(workerIndex, chunk) { decodedUs ->
                        reportChunkProgress(chunk.index, decodedUs)
                    }
                    if (checkpointSession != null) {
                        val _ = runCatching { checkpointSession.write(chunk, result) }
                    }
                    segmentsByChunk[chunk.index] = result.segments
                    silenceByChunk[chunk.index] = result.silenceRangesMs
                    completed += chunk.index
                    reportChunkProgress(chunk.index, chunk.primaryEndUs - chunk.primaryStartUs)
                    emitPartial(chunk)
                }
            }
        }.awaitAll()

        val segments = chunks.flatMap { segmentsByChunk[it.index].orEmpty() }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        val silenceRangesMs = mergeSilenceRanges(chunks.flatMap { silenceByChunk[it.index].orEmpty() })
        onProgress(100)
        TranscriptionResult(segments, silenceRangesMs)
    }

    internal fun buildChunks(
        durationUs: Long,
        chunkDurationUs: Long = CHUNK_DURATION_US,
    ): List<ChunkSpec> {
        val count = ((durationUs + chunkDurationUs - 1) / chunkDurationUs).toInt().coerceAtLeast(1)
        return List(count) { index ->
            val primaryStartUs = index * chunkDurationUs
            val primaryEndUs = minOf((index + 1) * chunkDurationUs, durationUs)
            val decodeStartUs = (primaryStartUs - if (index > 0) CHUNK_OVERLAP_US else 0L).coerceAtLeast(0L)
            val decodeEndUs = minOf(
                durationUs,
                primaryEndUs + if (index < count - 1) CHUNK_OVERLAP_US else 0L,
            )
            ChunkSpec(index, primaryStartUs, primaryEndUs, decodeStartUs, decodeEndUs)
        }
    }

    /** Orders chunk indices playhead-first: the chunk containing [startHintMs], then forward, then earlier. */
    internal fun playheadFirstOrder(chunks: List<ChunkSpec>, startHintMs: Long): List<Int> {
        if (chunks.isEmpty()) return emptyList()
        val startHintUs = (startHintMs * 1000L).coerceAtLeast(0L)
        val first = chunks.indexOfFirst { startHintUs < it.primaryEndUs }.coerceAtLeast(0)
        val order = mutableListOf(first)
        for (index in first + 1 until chunks.size) order += index
        for (index in first - 1 downTo 0) order += index
        return order
    }

    internal class ChunkPartialEmitter(
        primaryStartUs: Long,
        private val shouldEmit: () -> Boolean,
        private val emit: (List<AdSpeechSegment>, List<LongRange>) -> Unit,
    ) {
        private var nextEmitUs = primaryStartUs + PARTIAL_EMIT_INTERVAL_US
        private var lastWordCount = 0

        fun onDecoded(
            positionUs: Long,
            segments: List<AdSpeechSegment>,
            vadSilences: List<LongRange>,
            silenceDetector: SilenceDetector?,
            keepRangeMs: LongRange,
        ) {
            if (positionUs < nextEmitUs || segments.size == lastWordCount || !shouldEmit()) return
            val windowStartMs = maxOf(keepRangeMs.first, positionUs / 1000L - PARTIAL_LOOKBACK_MS)
            val windowEndMs = minOf(keepRangeMs.last, positionUs / 1000L)
            val recentSegments = segments.filter { it.startMs in windowStartMs..windowEndMs }
            if (recentSegments.isEmpty()) return
            val silences = mutableListOf<LongRange>()
            val partialRange = windowStartMs..windowEndMs
            for (range in vadSilences) addClippedSilence(range, partialRange, silences)
            for (range in silenceDetector?.snapshot(windowStartMs).orEmpty()) {
                addClippedSilence(range, partialRange, silences)
            }
            nextEmitUs = positionUs + PARTIAL_EMIT_INTERVAL_US
            lastWordCount = segments.size
            emit(recentSegments, mergeSilenceRanges(silences))
        }
    }

    private suspend fun decodeChunk(
        file: File,
        engine: CachedEngine,
        decodeStartUs: Long,
        decodeEndUs: Long,
        primaryStartUs: Long,
        primaryEndUs: Long,
        isLastChunk: Boolean,
        sharedVad: Vad? = null,
        onDecodedPrimaryUs: (Long) -> Unit,
        partialEmitter: ChunkPartialEmitter? = null,
    ): ChunkResult {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        var ownedVad: Vad? = null
        val segments = mutableListOf<AdSpeechSegment>()
        val vadSilenceRanges = mutableListOf<LongRange>()
        val rmsSilenceRanges = mutableListOf<LongRange>()
        try {
            extractor.setDataSource(file.absolutePath)
            val trackIndex = (0 until extractor.trackCount).firstOrNull { index ->
                extractor.getTrackFormat(index).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
            } ?: error("No decodable audio track")
            extractor.selectTrack(trackIndex)
            val inputFormat = extractor.getTrackFormat(trackIndex)
            val mime = inputFormat.getString(MediaFormat.KEY_MIME) ?: error("No audio MIME type")
            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(inputFormat, null, null, 0)
            codec.start()
            extractor.seekTo(decodeStartUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)

            val vad = sharedVad ?: createVad(engine.vadModelPath).also { ownedVad = it }
            val primaryLengthUs = (primaryEndUs - primaryStartUs).coerceAtLeast(0L)
            val keepRangeMs = (primaryStartUs / 1000L)..(if (isLastChunk) Long.MAX_VALUE else (primaryEndUs / 1000L - 1))

            val info = MediaCodec.BufferInfo()
            var inputEnded = false
            var outputEnded = false
            var decodedSampleRate = inputFormat.intOr(MediaFormat.KEY_SAMPLE_RATE, TARGET_SAMPLE_RATE)
            var decodedChannels = inputFormat.intOr(MediaFormat.KEY_CHANNEL_COUNT, 1)
            var pcmEncoding = AudioFormat.ENCODING_PCM_16BIT
            var firstOutputTimeUs: Long? = null
            var lastProgressReportedUs = 0L
            val resampler = MonoFloatResampler(decodedChannels, decodedSampleRate, pcmEncoding)
            var silenceDetector: SilenceDetector? = null
            val vadFeeder = VadWindowFeeder(vad, VAD_WINDOW_SAMPLES)
            var prevSpeechEndMs: Long? = null
            val speechBatcher = SpeechBatcher { batchedSamples, startMs, endMs ->
                transcribeSpeechSegment(
                    recognizer = engine.recognizer,
                    samples = batchedSamples,
                    segmentStartMs = startMs,
                    segmentEndMs = endMs,
                    output = segments,
                    keepRangeMs = keepRangeMs,
                )
            }

            fun drainVad(timelineOffsetMs: Long) {
                while (!vad.empty()) {
                    val speech = vad.front()
                    vad.pop()
                    val segStartMs = timelineOffsetMs + (speech.start * 1000L) / TARGET_SAMPLE_RATE
                    val segEndMs = timelineOffsetMs + ((speech.start + speech.samples.size.toLong()) * 1000L) / TARGET_SAMPLE_RATE
                    val prevEnd = prevSpeechEndMs
                    if (prevEnd != null && segStartMs - prevEnd >= MIN_VAD_SILENCE_MS) {
                        addClippedSilence(prevEnd..segStartMs, keepRangeMs, vadSilenceRanges)
                    }
                    prevSpeechEndMs = maxOf(prevEnd ?: segEndMs, segEndMs)

                    // Skip decoding speech segments completely outside our keep range.
                    if (segEndMs < keepRangeMs.first || segStartMs > keepRangeMs.last) continue

                    speechBatcher.add(speech.samples, segStartMs, segEndMs)
                }
            }

            while (!outputEnded) {
                coroutineContext.ensureActive()
                var madeProgress = false
                if (!inputEnded) {
                    val inputIndex = codec.dequeueInputBuffer(0L)
                    if (inputIndex >= 0) {
                        madeProgress = true
                        val inputBuffer = requireNotNull(codec.getInputBuffer(inputIndex))
                        inputBuffer.clear()
                        val sampleSize = extractor.readSampleData(inputBuffer, 0)
                        val sampleTimeUs = extractor.sampleTime
                        if (sampleSize < 0 || sampleTimeUs >= decodeEndUs) {
                            codec.queueInputBuffer(inputIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputEnded = true
                        } else {
                            codec.queueInputBuffer(inputIndex, 0, sampleSize, sampleTimeUs, 0)
                            val decodedUs = (sampleTimeUs - primaryStartUs).coerceIn(0L, primaryLengthUs)
                            if (decodedUs - lastProgressReportedUs >= CHUNK_PROGRESS_STEP_US) {
                                lastProgressReportedUs = decodedUs
                                onDecodedPrimaryUs(decodedUs)
                            }
                            extractor.advance()
                        }
                    }
                }

                while (!outputEnded) {
                    val timeout = if (madeProgress) 0L else OUTPUT_TIMEOUT_US
                    val outputIndex = codec.dequeueOutputBuffer(info, timeout)
                    when {
                        outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            madeProgress = true
                            val format = codec.outputFormat
                            decodedSampleRate = format.intOr(MediaFormat.KEY_SAMPLE_RATE, decodedSampleRate)
                            decodedChannels = format.intOr(MediaFormat.KEY_CHANNEL_COUNT, decodedChannels)
                            pcmEncoding = format.intOr(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
                            resampler.configure(decodedChannels, decodedSampleRate, pcmEncoding)
                        }

                        outputIndex >= 0 -> {
                            madeProgress = true
                            if (info.size > MAX_OUTPUT_BUFFER_BYTES) {
                                codec.releaseOutputBuffer(outputIndex, false)
                                throw IllegalStateException("Decoder returned an unexpectedly large audio buffer")
                            }
                            val isCodecConfig = (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                            val buffer = codec.getOutputBuffer(outputIndex)
                            if (!isCodecConfig && buffer != null && info.size > 0) {
                                if (firstOutputTimeUs == null && info.presentationTimeUs >= 0L) {
                                    firstOutputTimeUs = info.presentationTimeUs
                                    silenceDetector = SilenceDetector(firstOutputTimeUs / 1000L)
                                }
                                val offsetMs = (firstOutputTimeUs ?: decodeStartUs) / 1000L
                                buffer.position(info.offset)
                                buffer.limit(info.offset + info.size)
                                val count = resampler.consume(buffer.slice())
                                if (count > 0) {
                                    val pcmFloat = resampler.buffer
                                    silenceDetector?.acceptFloats(pcmFloat, count)
                                    vadFeeder.accept(pcmFloat, count)
                                    drainVad(offsetMs)
                                    partialEmitter?.onDecoded(
                                        info.presentationTimeUs,
                                        segments,
                                        vadSilenceRanges,
                                        silenceDetector,
                                        keepRangeMs,
                                    )
                                }
                            }
                            outputEnded = (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                            codec.releaseOutputBuffer(outputIndex, false)
                        }

                        else -> break
                    }
                }
            }

            val finalOffsetMs = (firstOutputTimeUs ?: decodeStartUs) / 1000L
            vadFeeder.finish()
            drainVad(finalOffsetMs)
            speechBatcher.flush()
            for (range in silenceDetector?.finish().orEmpty()) {
                addClippedSilence(range, keepRangeMs, rmsSilenceRanges)
            }
        } finally {
            val _ = runCatching { ownedVad?.release() }
            val _ = runCatching { codec?.stop() }
            codec?.release()
            extractor.release()
        }
        return ChunkResult(segments, mergeSilenceRanges(vadSilenceRanges + rmsSilenceRanges))
    }

    private suspend fun decodeSingleStream(
        source: FileDescriptor,
        engine: CachedEngine,
        output: MutableList<AdSpeechSegment>,
        silenceOutput: MutableList<LongRange>,
        onProgress: (Int) -> Unit,
        onPartialSegments: (List<AdSpeechSegment>, List<LongRange>) -> Unit,
    ) {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        var vad: Vad? = null
        try {
            extractor.setDataSource(source)
            val trackIndex = (0 until extractor.trackCount).firstOrNull { index ->
                extractor.getTrackFormat(index).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
            } ?: error("No decodable audio track")
            extractor.selectTrack(trackIndex)
            val inputFormat = extractor.getTrackFormat(trackIndex)
            val durationUs = if (inputFormat.containsKey(MediaFormat.KEY_DURATION)) {
                inputFormat.getLong(MediaFormat.KEY_DURATION)
            } else {
                0L
            }
            val mime = inputFormat.getString(MediaFormat.KEY_MIME) ?: return
            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(inputFormat, null, null, 0)
            codec.start()

            vad = createVad(engine.vadModelPath)
            val info = MediaCodec.BufferInfo()
            var inputEnded = false
            var outputEnded = false
            var lastProgress = -1
            var nextPartialEmitUs = PARTIAL_EMIT_INTERVAL_US
            var lastEmittedWordCount = 0
            var decodedSampleRate = inputFormat.intOr(MediaFormat.KEY_SAMPLE_RATE, TARGET_SAMPLE_RATE)
            var decodedChannels = inputFormat.intOr(MediaFormat.KEY_CHANNEL_COUNT, 1)
            var pcmEncoding = AudioFormat.ENCODING_PCM_16BIT
            var firstOutputTimeUs: Long? = null
            var silenceDetector: SilenceDetector? = null
            val resampler = MonoFloatResampler(decodedChannels, decodedSampleRate, pcmEncoding)
            val vadFeeder = VadWindowFeeder(vad, VAD_WINDOW_SAMPLES)
            var prevSpeechEndMs: Long? = null
            val speechBatcher = SpeechBatcher { batchedSamples, startMs, endMs ->
                transcribeSpeechSegment(
                    recognizer = engine.recognizer,
                    samples = batchedSamples,
                    segmentStartMs = startMs,
                    segmentEndMs = endMs,
                    output = output,
                    keepRangeMs = null,
                )
            }

            fun drainVad(timelineOffsetMs: Long) {
                while (!vad.empty()) {
                    val speech = vad.front()
                    vad.pop()
                    val segStartMs = timelineOffsetMs + (speech.start * 1000L) / TARGET_SAMPLE_RATE
                    val segEndMs = timelineOffsetMs + ((speech.start + speech.samples.size.toLong()) * 1000L) / TARGET_SAMPLE_RATE
                    val prevEnd = prevSpeechEndMs
                    if (prevEnd != null && segStartMs - prevEnd >= MIN_VAD_SILENCE_MS) {
                        silenceOutput += prevEnd..segStartMs
                    }
                    prevSpeechEndMs = maxOf(prevEnd ?: segEndMs, segEndMs)

                    speechBatcher.add(speech.samples, segStartMs, segEndMs)
                }
            }

            while (!outputEnded) {
                coroutineContext.ensureActive()
                var madeProgress = false
                if (!inputEnded) {
                    val inputIndex = codec.dequeueInputBuffer(0L)
                    if (inputIndex >= 0) {
                        madeProgress = true
                        val inputBuffer = requireNotNull(codec.getInputBuffer(inputIndex))
                        inputBuffer.clear()
                        val sampleSize = extractor.readSampleData(inputBuffer, 0)
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(inputIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputEnded = true
                        } else {
                            val sampleTimeUs = extractor.sampleTime
                            codec.queueInputBuffer(inputIndex, 0, sampleSize, sampleTimeUs, 0)
                            if (durationUs > 0L && sampleTimeUs >= 0L) {
                                val percent = ((sampleTimeUs * 100L) / durationUs).toInt().coerceIn(0, 99)
                                if (percent != lastProgress) {
                                    lastProgress = percent
                                    onProgress(percent)
                                }
                            }
                            extractor.advance()
                        }
                    }
                }

                while (!outputEnded) {
                    val timeout = if (madeProgress) 0L else OUTPUT_TIMEOUT_US
                    val outputIndex = codec.dequeueOutputBuffer(info, timeout)
                    when {
                        outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            madeProgress = true
                            val format = codec.outputFormat
                            decodedSampleRate = format.intOr(MediaFormat.KEY_SAMPLE_RATE, decodedSampleRate)
                            decodedChannels = format.intOr(MediaFormat.KEY_CHANNEL_COUNT, decodedChannels)
                            pcmEncoding = format.intOr(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
                            resampler.configure(decodedChannels, decodedSampleRate, pcmEncoding)
                        }

                        outputIndex >= 0 -> {
                            madeProgress = true
                            if (info.size > MAX_OUTPUT_BUFFER_BYTES) {
                                codec.releaseOutputBuffer(outputIndex, false)
                                throw IllegalStateException("Decoder returned an unexpectedly large audio buffer")
                            }
                            val isCodecConfig = (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                            val buffer = codec.getOutputBuffer(outputIndex)
                            if (!isCodecConfig && buffer != null && info.size > 0) {
                                if (firstOutputTimeUs == null && info.presentationTimeUs >= 0L) {
                                    firstOutputTimeUs = info.presentationTimeUs
                                    silenceDetector = SilenceDetector(firstOutputTimeUs / 1000L)
                                }
                                val offsetMs = (firstOutputTimeUs ?: 0L) / 1000L
                                buffer.position(info.offset)
                                buffer.limit(info.offset + info.size)
                                val count = resampler.consume(buffer.slice())
                                if (count > 0) {
                                    val pcmFloat = resampler.buffer
                                    silenceDetector?.acceptFloats(pcmFloat, count)
                                    vadFeeder.accept(pcmFloat, count)
                                    drainVad(offsetMs)
                                }
                                if (info.presentationTimeUs >= nextPartialEmitUs && output.size > lastEmittedWordCount) {
                                    nextPartialEmitUs = info.presentationTimeUs + PARTIAL_EMIT_INTERVAL_US
                                    lastEmittedWordCount = output.size
                                    val windowStartMs = info.presentationTimeUs / 1000L - PARTIAL_LOOKBACK_MS
                                    onPartialSegments(
                                        output.filter { it.startMs >= windowStartMs },
                                        mergeSilenceRanges(
                                            silenceOutput.filter { it.last >= windowStartMs } +
                                                silenceDetector?.snapshot(windowStartMs).orEmpty(),
                                        ),
                                    )
                                }
                            }
                            outputEnded = (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                            codec.releaseOutputBuffer(outputIndex, false)
                        }

                        else -> break
                    }
                }
            }

            val finalOffsetMs = (firstOutputTimeUs ?: 0L) / 1000L
            vadFeeder.finish()
            drainVad(finalOffsetMs)
            speechBatcher.flush()
            silenceOutput += silenceDetector?.finish().orEmpty()
        } finally {
            val _ = runCatching { vad?.release() }
            val _ = runCatching { codec?.stop() }
            codec?.release()
            extractor.release()
        }
    }

    private fun transcribeSpeechSegment(
        recognizer: OfflineRecognizer,
        samples: FloatArray,
        segmentStartMs: Long,
        segmentEndMs: Long,
        output: MutableList<AdSpeechSegment>,
        keepRangeMs: LongRange?,
    ) {
        if (samples.isEmpty()) return
        val stream = recognizer.createStream()
        try {
            stream.acceptWaveform(samples, TARGET_SAMPLE_RATE)
            recognizer.decode(stream)
            val result = recognizer.getResult(stream)
            output += tokensToWordSegments(
                tokens = result.tokens,
                timestampsSec = result.timestamps,
                segmentStartMs = segmentStartMs,
                segmentEndMs = segmentEndMs,
                keepRangeMs = keepRangeMs,
            )
        } finally {
            stream.release()
        }
    }

    /**
     * Reconstructs lowercase word-level [AdSpeechSegment]s from SentencePiece BPE tokens (where
     * `▁` U+2581 or space starts a new word) and per-token timestamps in seconds.
     */
    internal fun tokensToWordSegments(
        tokens: Array<String>,
        timestampsSec: FloatArray,
        segmentStartMs: Long,
        segmentEndMs: Long,
        keepRangeMs: LongRange? = null,
    ): List<AdSpeechSegment> {
        if (tokens.isEmpty()) return emptyList()
        val words = mutableListOf<AdSpeechSegment>()
        val currentText = StringBuilder()
        var currentStartMs = -1L
        var lastTokenMs = -1L

        fun tokenTimeMs(index: Int): Long {
            val relMs = if (index < timestampsSec.size) {
                (timestampsSec[index].toDouble() * 1000.0).roundToLong().coerceAtLeast(0L)
            } else {
                val span = (segmentEndMs - segmentStartMs).coerceAtLeast(1L)
                (span * index) / tokens.size.coerceAtLeast(1)
            }
            return segmentStartMs + relMs
        }

        fun flushWord(nextWordStartMs: Long?) {
            val text = currentText.toString().trim().lowercase(Locale.US)
            currentText.setLength(0)
            if (text.isEmpty() || currentStartMs < 0L) {
                currentStartMs = -1L
                return
            }
            val rawEnd = when {
                nextWordStartMs != null && nextWordStartMs > currentStartMs -> nextWordStartMs

                lastTokenMs > currentStartMs -> minOf(
                    maxOf(segmentEndMs, lastTokenMs + 120L),
                    lastTokenMs + MAX_LAST_WORD_TAIL_MS,
                )

                else -> minOf(
                    maxOf(segmentEndMs, currentStartMs + 120L),
                    currentStartMs + MAX_LAST_WORD_TAIL_MS,
                )
            }
            val endMs = rawEnd.coerceAtLeast(currentStartMs + 1L)
            if (keepRangeMs == null || currentStartMs in keepRangeMs) {
                words += AdSpeechSegment(currentStartMs, endMs, text)
            }
            currentStartMs = -1L
        }

        for (index in tokens.indices) {
            val raw = tokens[index]
            if (raw.isEmpty() || (raw.startsWith('<') && raw.endsWith('>'))) continue
            val timeMs = tokenTimeMs(index)
            val startsNewWord = raw[0] == '\u2581' || raw[0] == ' '
            val clean = if (startsNewWord) raw.substring(1) else raw
            if (startsNewWord) {
                flushWord(nextWordStartMs = timeMs)
                if (clean.isNotEmpty()) {
                    currentStartMs = timeMs
                    lastTokenMs = timeMs
                    currentText.append(clean)
                } else {
                    // Standalone word-boundary marker (e.g. `▁`); anchor start time for next piece.
                    currentStartMs = timeMs
                    lastTokenMs = timeMs
                }
            } else {
                if (currentStartMs < 0L) currentStartMs = timeMs
                lastTokenMs = timeMs
                currentText.append(clean)
            }
        }
        flushWord(nextWordStartMs = null)
        return words
    }

    private fun addClippedSilence(
        range: LongRange,
        keepRangeMs: LongRange,
        target: MutableList<LongRange>,
    ) {
        val clippedStart = maxOf(range.first, keepRangeMs.first)
        val clippedEnd = minOf(range.last, keepRangeMs.last)
        if (clippedEnd - clippedStart >= MIN_VAD_SILENCE_MS) {
            target += clippedStart..clippedEnd
        }
    }

    internal fun mergeSilenceRanges(ranges: List<LongRange>): List<LongRange> {
        if (ranges.size <= 1) return ranges.filter { it.last > it.first }
        val sorted = ranges.filter { it.last > it.first }.sortedBy { it.first }
        if (sorted.isEmpty()) return emptyList()
        val merged = mutableListOf(sorted.first())
        for (i in 1 until sorted.size) {
            val next = sorted[i]
            val prev = merged.last()
            if (next.first <= prev.last) {
                merged[merged.lastIndex] = prev.first..maxOf(prev.last, next.last)
            } else {
                merged += next
            }
        }
        return merged
    }

    private inline fun <T> withThreadPriority(background: Boolean, block: () -> T): T {
        if (!background) return block()
        val previous = runCatching { Process.getThreadPriority(Process.myTid()) }.getOrNull()
        val _ = runCatching { Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND) }
        return try {
            block()
        } finally {
            if (previous != null) {
                val _ = runCatching { Process.setThreadPriority(previous) }
            }
        }
    }

    private fun probeDurationUs(file: File): Long {
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(file.absolutePath)
            val trackIndex = (0 until extractor.trackCount).firstOrNull { index ->
                extractor.getTrackFormat(index).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
            } ?: return 0L
            val format = extractor.getTrackFormat(trackIndex)
            return if (format.containsKey(MediaFormat.KEY_DURATION)) format.getLong(MediaFormat.KEY_DURATION) else 0L
        } finally {
            extractor.release()
        }
    }

    /**
     * Coalesces consecutive VAD speech segments separated by short pauses (`<= maxGapMs`) into
     * contiguous audio windows up to [maxBatchMs], zero-padding the exact silence gap so Zipformer
     * token timestamps stay sample-accurate while cutting ONNX `decode()` calls by 3-4x.
     */
    internal class SpeechBatcher(
        private val sampleRate: Int = TARGET_SAMPLE_RATE,
        private val maxGapMs: Long = MAX_COALESCE_GAP_MS,
        private val maxBatchMs: Long = MAX_COALESCED_SPEECH_MS,
        private val onFlush: (samples: FloatArray, startMs: Long, endMs: Long) -> Unit,
    ) {
        private var batchStartMs = -1L
        private var batchEndMs = -1L
        private var buffer = FloatArray(0)
        private var length = 0

        fun add(samples: FloatArray, startMs: Long, endMs: Long) {
            if (samples.isEmpty() || endMs <= startMs) return
            if (batchStartMs >= 0L) {
                val gapMs = startMs - batchEndMs
                val mergedSpanMs = endMs - batchStartMs
                if (gapMs < 0L || gapMs > maxGapMs || mergedSpanMs > maxBatchMs) {
                    flush()
                }
            }
            if (batchStartMs < 0L) {
                batchStartMs = startMs
                batchEndMs = endMs
                appendSamples(samples, 0)
            } else {
                val gapSamples = (((startMs - batchEndMs) * sampleRate) / 1000L).toInt().coerceAtLeast(0)
                appendSamples(samples, gapSamples)
                batchEndMs = endMs
            }
        }

        fun flush() {
            if (batchStartMs < 0L || length <= 0) {
                batchStartMs = -1L
                batchEndMs = -1L
                length = 0
                return
            }
            val out = if (buffer.size == length) buffer else buffer.copyOf(length)
            val start = batchStartMs
            val end = batchEndMs
            batchStartMs = -1L
            batchEndMs = -1L
            length = 0
            onFlush(out, start, end)
        }

        private fun appendSamples(samples: FloatArray, leadingZeros: Int) {
            val needed = length + leadingZeros + samples.size
            if (buffer.size < needed) {
                var nextSize = maxOf(buffer.size, 32_768)
                while (nextSize < needed) nextSize *= 2
                buffer = buffer.copyOf(nextSize)
            }
            if (leadingZeros > 0) {
                buffer.fill(0f, length, length + leadingZeros)
                length += leadingZeros
            }
            System.arraycopy(samples, 0, buffer, length, samples.size)
            length += samples.size
        }
    }

    /** Feeds arbitrary sample blocks into Sherpa-ONNX [Vad] in exact [windowSize]-sample frames. */
    private class VadWindowFeeder(
        private val vad: Vad,
        private val windowSize: Int,
    ) {
        private val window = FloatArray(windowSize)
        private var buffered = 0

        fun accept(samples: FloatArray, length: Int) {
            var offset = 0
            while (offset < length) {
                val needed = windowSize - buffered
                val take = minOf(needed, length - offset)
                System.arraycopy(samples, offset, window, buffered, take)
                buffered += take
                offset += take
                if (buffered == windowSize) {
                    vad.acceptWaveform(window)
                    buffered = 0
                }
            }
        }

        fun finish() {
            if (buffered > 0) {
                window.fill(0f, buffered, windowSize)
                vad.acceptWaveform(window)
                buffered = 0
            }
            vad.flush()
        }
    }

    /**
     * Stateful anti-aliased mono resampler emitting normalized 16 kHz floats (`[-1f, 1f]`) into a
     * reusable [buffer] to eliminate per-frame allocations and high-frequency aliasing.
     */
    internal class MonoFloatResampler(
        private var channels: Int,
        private var sampleRate: Int,
        private var encoding: Int,
    ) {
        var buffer = FloatArray(4096)
            private set

        private var phase = 0L
        private var previousSample = 0f
        private var hasPrevious = false

        // 2nd-order Butterworth low-pass filter coefficients & state (active when downsampling).
        private var filterActive = false
        private var b0 = 1f
        private var b1 = 0f
        private var b2 = 0f
        private var a1 = 0f
        private var a2 = 0f
        private var z1 = 0f
        private var z2 = 0f

        init {
            updateLowPassFilter()
        }

        fun configure(channels: Int, sampleRate: Int, encoding: Int) {
            require(channels > 0 && sampleRate > 0)
            val rateChanged = this.sampleRate != sampleRate
            this.channels = channels
            this.sampleRate = sampleRate
            this.encoding = encoding
            if (rateChanged) {
                updateLowPassFilter()
            }
        }

        private fun updateLowPassFilter() {
            if (sampleRate > TARGET_SAMPLE_RATE) {
                val omega = 2.0 * PI * (LOW_PASS_CUTOFF_HZ / sampleRate)
                val sinW = sin(omega)
                val cosW = cos(omega)
                val alpha = sinW / sqrt(2.0)
                val a0 = 1.0 + alpha
                b0 = ((1.0 - cosW) / 2.0 / a0).toFloat()
                b1 = ((1.0 - cosW) / a0).toFloat()
                b2 = b0
                a1 = (-2.0 * cosW / a0).toFloat()
                a2 = ((1.0 - alpha) / a0).toFloat()
                filterActive = true
            } else {
                filterActive = false
            }
            z1 = 0f
            z2 = 0f
        }

        private fun filter(x: Float): Float {
            if (!filterActive) return x
            val y = b0 * x + z1
            z1 = b1 * x - a1 * y + z2
            z2 = b2 * x - a2 * y
            return y
        }

        private fun ensureCapacity(required: Int) {
            if (buffer.size < required) {
                var nextSize = buffer.size
                while (nextSize < required) nextSize *= 2
                buffer = FloatArray(nextSize)
            }
        }

        /** Resamples [input] into [buffer] and returns the number of valid floats written. */
        fun consume(input: ByteBuffer): Int {
            val bytesPerSample = when (encoding) {
                AudioFormat.ENCODING_PCM_8BIT -> 1
                AudioFormat.ENCODING_PCM_16BIT -> 2
                AudioFormat.ENCODING_PCM_FLOAT -> 4
                else -> error("Unsupported decoded PCM format")
            }
            val frames = input.remaining() / (channels * bytesPerSample)
            if (frames <= 0) return 0
            val expectedOut = ((frames.toLong() * TARGET_SAMPLE_RATE + sampleRate - 1) / sampleRate).toInt() + 4
            ensureCapacity(expectedOut)
            input.order(ByteOrder.nativeOrder())
            var count = 0

            if (encoding == AudioFormat.ENCODING_PCM_16BIT) {
                val shortBuf = input.asShortBuffer()
                if (channels == 1 && sampleRate == TARGET_SAMPLE_RATE) {
                    for (i in 0 until frames) {
                        buffer[i] = shortBuf.get() * INV_SHORT_MAX
                    }
                    return frames
                }
                for (frame in 0 until frames) {
                    val mono = when (channels) {
                        1 -> shortBuf.get() * INV_SHORT_MAX

                        2 -> (shortBuf.get().toInt() + shortBuf.get().toInt()) * (0.5f * INV_SHORT_MAX)

                        else -> {
                            var sum = 0
                            repeat(channels) { sum += shortBuf.get().toInt() }
                            (sum.toFloat() / channels) * INV_SHORT_MAX
                        }
                    }
                    val current = filter(mono)
                    if (hasPrevious) {
                        while (phase < TARGET_SAMPLE_RATE) {
                            val t = phase.toFloat() * INV_TARGET_RATE
                            val interp = (previousSample + (current - previousSample) * t).coerceIn(-1f, 1f)
                            if (count >= buffer.size) buffer = buffer.copyOf(buffer.size * 2)
                            buffer[count++] = interp
                            phase += sampleRate
                        }
                        phase -= TARGET_SAMPLE_RATE
                    }
                    previousSample = current
                    hasPrevious = true
                }
                return count
            }

            repeat(frames) {
                var sum = 0f
                repeat(channels) {
                    sum += when (encoding) {
                        AudioFormat.ENCODING_PCM_8BIT -> ((input.get().toInt() and 0xff) - 128) / 128f
                        else -> input.float
                    }
                }
                val current = filter((sum / channels).coerceIn(-1f, 1f))
                if (hasPrevious) {
                    while (phase < TARGET_SAMPLE_RATE) {
                        val t = phase.toFloat() * INV_TARGET_RATE
                        val interp = (previousSample + (current - previousSample) * t).coerceIn(-1f, 1f)
                        if (count >= buffer.size) buffer = buffer.copyOf(buffer.size * 2)
                        buffer[count++] = interp
                        phase += sampleRate
                    }
                    phase -= TARGET_SAMPLE_RATE
                }
                previousSample = current
                hasPrevious = true
            }
            return count
        }

        private companion object {
            const val INV_SHORT_MAX = 1f / 32768f
            const val INV_TARGET_RATE = 1f / TARGET_SAMPLE_RATE
        }
    }

    private fun MediaFormat.intOr(key: String, fallback: Int): Int = if (containsKey(key)) getInteger(key) else fallback
}

/**
 * Zero-allocation adaptive silence detector over 16 kHz mono audio.
 * Adapts to each episode's noise floor (bounded within sensible limits) while preserving
 * deterministic behavior on clean silence.
 */
internal class SilenceDetector(private val timelineOffsetMs: Long) {
    private var windowAbsSum = 0L
    private var count = 0
    private var windowIndex = 0
    private var silentRunStartWindow: Int? = null
    private var observedWindows = 0
    private var speechMeanEwma = 0.0
    private val ranges = mutableListOf<LongRange>()

    fun accept(samples: ShortArray) {
        for (sample in samples) {
            windowAbsSum += abs(sample.toInt())
            count++
            if (count == WINDOW_SAMPLES) flushWindow()
        }
    }

    fun acceptFloats(samples: FloatArray, length: Int = samples.size) {
        for (i in 0 until length) {
            windowAbsSum += (abs(samples[i]) * 32767f).toLong()
            count++
            if (count == WINDOW_SAMPLES) flushWindow()
        }
    }

    fun snapshot(minEndMs: Long): List<LongRange> = ranges.filter { it.last >= minEndMs }

    fun finish(): List<LongRange> {
        closeSilentRun(windowIndex)
        return ranges.toList()
    }

    private fun flushWindow() {
        val mean = (windowAbsSum / WINDOW_SAMPLES).toInt()
        observedWindows++
        if (mean >= SILENCE_AMPLITUDE_THRESHOLD) {
            speechMeanEwma = if (speechMeanEwma == 0.0) {
                mean.toDouble()
            } else {
                speechMeanEwma * 0.96 + mean * 0.04
            }
        }
        val adaptiveThreshold = if (observedWindows >= ADAPTIVE_WARMUP_WINDOWS && speechMeanEwma > 0.0) {
            (speechMeanEwma * 0.12).toInt().coerceIn(MIN_ADAPTIVE_THRESHOLD, MAX_ADAPTIVE_THRESHOLD)
        } else {
            SILENCE_AMPLITUDE_THRESHOLD
        }
        if (mean < adaptiveThreshold) {
            if (silentRunStartWindow == null) silentRunStartWindow = windowIndex
        } else {
            closeSilentRun(windowIndex)
        }
        windowAbsSum = 0L
        count = 0
        windowIndex++
    }

    private fun closeSilentRun(endWindowIndex: Int) {
        val start = silentRunStartWindow ?: return
        silentRunStartWindow = null
        if (endWindowIndex - start >= MIN_SILENT_WINDOWS) {
            ranges += (timelineOffsetMs + start * WINDOW_MS)..(timelineOffsetMs + endWindowIndex * WINDOW_MS)
        }
    }

    companion object {
        const val WINDOW_SAMPLES = 1600 // 100 ms at 16 kHz
        const val MIN_SILENT_WINDOWS = 5 // 500 ms
        const val SILENCE_AMPLITUDE_THRESHOLD = 400
        private const val MIN_ADAPTIVE_THRESHOLD = 200
        private const val MAX_ADAPTIVE_THRESHOLD = 900
        private const val ADAPTIVE_WARMUP_WINDOWS = 30
        const val WINDOW_MS = 100L
    }
}
