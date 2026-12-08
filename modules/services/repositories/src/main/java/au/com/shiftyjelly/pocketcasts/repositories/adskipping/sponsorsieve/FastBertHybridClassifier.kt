package au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve

import android.content.Context
import au.com.shiftyjelly.pocketcasts.repositories.BuildConfig
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSpeechSegment
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdUtteranceBuilder
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import timber.log.Timber

/**
 * Build-time opt-in (`-PsponsorHybridFast=true`) to the ultra-fast 2-stage distilled text engine
 * (`fast-bert-tiny-v1` scout -> `fast-minilm-6l-v1` verifier), paired with SponsorSkipperNet v1.1
 * for downloaded episodes without transcripts.
 */
object FastBertHybridClassifier {
    val enabled: Boolean get() = BuildConfig.SPONSOR_HYBRID_FAST
    const val VERSION = "hybrid-fast-tiny-minilm6l-s448-th40-v1"
    private const val ASSET_FOLDER = "sponsorsieve-hybrid-fast"
    private const val IDLE_UNLOAD_MS = 60_000L

    private val hashes: Map<String, String> = mapOf(
        "tiny/model_int8.onnx" to "04367aa47be3499b60b73133bc8b5dc5cfa086fc5cef92aa601ca80181cb3e15",
        "tiny/config.json" to "a1d61994951da3c3b83ceb48187b0afc8b7cd42b5cc0ce1218d48c0ef8c966db",
        "minilm6l/model_int8.onnx" to "7406ec05876d588e624d2c2a4f17f22f1241ff66542eed3c85f5741d0a6bdba0",
        "minilm6l/config.json" to "4b0357fb7beb59cd6df61b753838cebad44c9a7ed0e7f8b5525807c5fcca73b5",
        "tokenizer.json" to "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    )

    private val installMutex = Mutex()
    private val classifyMutex = Mutex()
    private val idleScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var cachedEngine: FastBertHybridInference? = null
    private var cachedEngineKey: String? = null
    private var cachedTokenizer: BertWordPieceTokenizer? = null
    private var cachedTokenizerKey: String? = null
    private var prunedStaleDirectories = false
    private var idleUnloadJob: Job? = null

    suspend fun modelDirectory(context: Context): File = withContext(Dispatchers.IO) {
        installMutex.withLock {
            val root = context.noBackupFilesDir.canonicalFile
            val directory = File(root, VERSION)
            if (!prunedStaleDirectories) {
                prunedStaleDirectories = true
                root
                    .listFiles()
                    ?.filter { it != directory && it.name.startsWith("hybrid-fast-") && it.isDirectory }
                    ?.forEach { stale ->
                        runCatching { deleteStaleDirectory(stale) }
                            .onFailure { Timber.w(it, "Could not prune Hybrid Fast directory %s", stale.name) }
                    }
            }
            installSponsorSieveFiles(
                directory = directory,
                hashes = hashes,
                openAsset = { context.assets.open("$ASSET_FOLDER/$it") },
            )
            directory
        }
    }

    suspend fun classify(
        context: Context,
        segments: List<AdSpeechSegment>,
        silenceRangesMs: List<LongRange> = emptyList(),
        startHintMs: Long = 0L,
        excludedRangesMs: List<LongRange> = emptyList(),
        chapterBoundariesMs: List<Long> = emptyList(),
        onProgress: (Int) -> Unit = {},
        onPartialIntervals: ((List<AdSkipInterval>) -> Unit)? = null,
        shouldYield: () -> Boolean = { false },
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        if (shouldYield()) throw CancellationException("Hybrid Fast scan yielded")
        val utterances = AdUtteranceBuilder.build(segments, silenceRangesMs)
        if (utterances.isEmpty()) return@withContext emptyList()
        val effectiveSilences = if (silenceRangesMs.isNotEmpty()) {
            silenceRangesMs
        } else {
            inferWordGapSilences(segments)
        }
        classifyMutex.withLock {
            if (shouldYield()) throw CancellationException("Hybrid Fast scan yielded")
            val directory = modelDirectory(context)
            val engine = getOrCreateEngineLocked(directory)
            idleUnloadJob?.cancel()
            val started = System.nanoTime()
            try {
                val intervals = engine.infer(
                    utterances = utterances,
                    threshold = FastBertHybridInference.DEFAULT_VERIFIER_THRESHOLD,
                    silenceRangesMs = effectiveSilences,
                    chapterBoundariesMs = chapterBoundariesMs,
                    silenceSnapWindowMs = SponsorSieveSpanDecoder.DEFAULT_SILENCE_SNAP_WINDOW_MS,
                    startHintMs = startHintMs,
                    excludedRangesMs = excludedRangesMs,
                    onProgress = onProgress,
                    onPartialIntervals = onPartialIntervals,
                    shouldYield = shouldYield,
                )
                Timber.i(
                    "Hybrid Fast (%s): %d utterances (%d raw segments), %.2fs CPU scan, %d ad intervals",
                    VERSION,
                    utterances.size,
                    segments.size,
                    (System.nanoTime() - started) / 1e9,
                    intervals.size,
                )
                intervals
            } finally {
                scheduleIdleUnloadLocked()
            }
        }
    }

    fun releaseCachedModelAsync() {
        idleScope.launch {
            classifyMutex.withLock {
                idleUnloadJob?.cancel()
                closeEngineLocked()
            }
        }
    }

    private fun getOrCreateEngineLocked(directory: File): FastBertHybridInference {
        val engineKey = hashes.keys.joinToString("\n", prefix = "${directory.absolutePath}\n") {
            File(directory, it).cacheStamp()
        }
        val existing = cachedEngine
        if (existing != null && cachedEngineKey == engineKey) return existing
        closeEngineLocked()
        val tokenizerFile = File(directory, "tokenizer.json")
        val tokenizerKey = "${tokenizerFile.absolutePath}|${tokenizerFile.cacheStamp()}"
        val tokenizer = cachedTokenizer?.takeIf { cachedTokenizerKey == tokenizerKey }
            ?: BertWordPieceTokenizer.fromFile(tokenizerFile).also {
                cachedTokenizer = it
                cachedTokenizerKey = tokenizerKey
            }
        return FastBertHybridInference(
            directory = directory,
            tokenizer = tokenizer,
            cacheOptimizedModel = true,
        ).also {
            cachedEngine = it
            cachedEngineKey = engineKey
        }
    }

    private fun closeEngineLocked() {
        val engine = cachedEngine
        cachedEngine = null
        cachedEngineKey = null
        engine?.close()
    }

    private fun scheduleIdleUnloadLocked() {
        idleUnloadJob?.cancel()
        idleUnloadJob = idleScope.launch {
            delay(IDLE_UNLOAD_MS)
            classifyMutex.withLock {
                closeEngineLocked()
            }
        }
    }

    private fun inferWordGapSilences(segments: List<AdSpeechSegment>): List<LongRange> {
        if (segments.size < 2) return emptyList()
        val ordered = segments
            .filter { it.startMs >= 0L && it.endMs > it.startMs }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        val gaps = mutableListOf<LongRange>()
        for (i in 0 until ordered.lastIndex) {
            val a = ordered[i].endMs
            val b = ordered[i + 1].startMs
            if (b - a >= 700L) gaps += a..b
        }
        return gaps
    }

    private fun deleteStaleDirectory(file: File) {
        if (file.canonicalFile == file && file.isDirectory) {
            file.listFiles()?.forEach(::deleteStaleDirectory)
        }
        check(file.delete() || !file.exists()) { "Cannot remove stale Hybrid Fast file: ${file.name}" }
    }
}
