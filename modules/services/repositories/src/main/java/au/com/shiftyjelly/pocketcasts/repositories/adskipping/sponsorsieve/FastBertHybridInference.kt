package au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.NumberedUtterance
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.nio.LongBuffer
import kotlin.math.exp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import org.json.JSONObject
import timber.log.Timber

/**
 * Two-stage narrow ONNX transcript classifier (`fast-bert-tiny-v1` scout -> `fast-minilm-6l-v1`
 * verifier) using a shared WordPiece tokenizer and 512-token windows (`stride = 448`).
 *
 * Stage 1 scans the full episode at ~2.9 ms/window (desktop CPU 2t) and flags candidate utterance
 * ranges (`P(ad) >= 0.05`). Stage 2 runs MiniLM-6L only on overlapping windows (~22% of audio),
 * delivering a 12.1x speedup over 7L-v4 with 79.3% IoU break recall and 0 ad-free false skips.
 */
internal class FastBertHybridInference(
    directory: File,
    private val tokenizer: BertWordPieceTokenizer = BertWordPieceTokenizer.fromFile(File(directory, "tokenizer.json")),
    private val windowStride: Int = DEFAULT_WINDOW_STRIDE,
    private val scoutThreshold: Double = DEFAULT_SCOUT_THRESHOLD,
    private val scoutPadMs: Long = DEFAULT_SCOUT_PAD_MS,
    private val cacheOptimizedModel: Boolean = false,
) : Closeable {
    private val tinyDir = File(directory, "tiny")
    private val verifierDir = File(directory, "minilm6l")
    private val config = JSONObject(File(verifierDir, "config.json").readText(Charsets.UTF_8))
    private val clsId = config.optInt("cls_token_id", 101).toLong()
    private val sepId = config.optInt("sep_token_id", 102).toLong()
    private val environment = OrtEnvironment.getEnvironment()
    private val tinySession = openSession(tinyDir)
    private val verifierLock = Any()

    @Volatile
    private var verifierSession: OrtSession? = null

    @Volatile
    private var closed = false

    suspend fun infer(
        utterances: List<NumberedUtterance>,
        threshold: Double = DEFAULT_VERIFIER_THRESHOLD,
        silenceRangesMs: List<LongRange> = emptyList(),
        chapterBoundariesMs: List<Long> = emptyList(),
        silenceSnapWindowMs: Long = SponsorSieveSpanDecoder.DEFAULT_SILENCE_SNAP_WINDOW_MS,
        startHintMs: Long = 0L,
        excludedRangesMs: List<LongRange> = emptyList(),
        onProgress: (Int) -> Unit = {},
        onPartialIntervals: ((List<AdSkipInterval>) -> Unit)? = null,
        shouldYield: () -> Boolean = { false },
    ): List<AdSkipInterval> {
        val state = tokenizeUtterances(utterances, shouldYield) ?: return emptyList()
        val tokenIds = state.first
        val owner = state.second
        val totalTokens = tokenIds.size
        val body = WINDOW_SIZE - 2
        val rawStarts = SponsorSieveSpanDecoder.windowStarts(totalTokens, body, windowStride)
        val reusableIds = LongArray(WINDOW_SIZE)

        // Stage 1: Ultra-fast BERT-Tiny scout over all non-excluded windows (~5% of total latency).
        val scoutProbs = SponsorSieveWindowProbabilities(owner, utterances.size)
        for ((index, start) in rawStarts.withIndex()) {
            currentCoroutineContext().ensureActive()
            if (shouldYield()) throw CancellationException("Hybrid Fast scout yielded")
            val end = minOf(totalTokens, start + body)
            if (SponsorSieveSpanDecoder.isWindowExcluded(start, end, owner, utterances, excludedRangesMs)) {
                continue
            }
            val sliceLen = end - start
            val logits = runWindow(tinySession, tokenIds, start, sliceLen, reusableIds)
            accumulatePaidAdProbs(logits, start, sliceLen, scoutProbs)
            onProgress(((index + 1) * 15 / rawStarts.size).coerceIn(0, 15))
        }
        val scoutUnitProbs = scoutProbs.finalProbs()
        val candidateRanges = buildCandidateRanges(utterances, scoutUnitProbs, scoutThreshold, scoutPadMs)
        if (candidateRanges.isEmpty()) {
            onProgress(100)
            return emptyList()
        }

        // Stage 2: MiniLM-6L verifier only on windows overlapping scout candidates, ordered playhead-first.
        val orderedStarts = SponsorSieveSpanDecoder.orderWindowStartsAroundPlayhead(
            starts = rawStarts,
            windowBody = body,
            tokenOwner = owner,
            utterances = utterances,
            startHintMs = startHintMs,
        )
        val selectedStarts = orderedStarts.filter { start ->
            val end = minOf(totalTokens, start + body)
            if (SponsorSieveSpanDecoder.isWindowExcluded(start, end, owner, utterances, excludedRangesMs)) {
                return@filter false
            }
            val windowStartMs = utterances[owner[start]].startMs
            val windowEndMs = utterances[owner[end - 1]].endMs
            candidateRanges.any { range -> range.first < windowEndMs && range.last > windowStartMs }
        }
        if (selectedStarts.isEmpty()) {
            onProgress(100)
            return emptyList()
        }

        fun decode(adProbs: DoubleArray) = SponsorSieveSpanDecoder.decodeSpans(
            utterances = utterances,
            adProbs = adProbs,
            threshold = threshold,
            silenceRangesMs = silenceRangesMs,
            chapterBoundariesMs = chapterBoundariesMs,
            silenceSnapWindowMs = silenceSnapWindowMs,
        )

        var lastEmitted = emptyList<AdSkipInterval>()
        val verifier = getOrOpenVerifierSession()
        val verifierProbs = SponsorSieveWindowProbabilities(owner, utterances.size)
        for ((index, start) in selectedStarts.withIndex()) {
            currentCoroutineContext().ensureActive()
            if (shouldYield()) throw CancellationException("Hybrid Fast verifier yielded")
            val end = minOf(totalTokens, start + body)
            val sliceLen = end - start
            val logits = runWindow(verifier, tokenIds, start, sliceLen, reusableIds)
            accumulatePaidAdProbs(logits, start, sliceLen, verifierProbs)
            onProgress(15 + ((index + 1) * 85 / selectedStarts.size).coerceIn(0, 85))
            if (onPartialIntervals != null && index + 1 < selectedStarts.size) {
                val firstUnit = owner[start]
                val lastUnit = owner[end - 1]
                if (verifierProbs.updateUnits(firstUnit, lastUnit, threshold * 0.75)) {
                    val decoded = decode(verifierProbs.unitProbs)
                    if (decoded.isNotEmpty() && decoded != lastEmitted) {
                        lastEmitted = decoded
                        onPartialIntervals(decoded)
                    }
                }
            }
        }
        return decode(verifierProbs.finalProbs())
    }

    private suspend fun tokenizeUtterances(
        utterances: List<NumberedUtterance>,
        shouldYield: () -> Boolean,
    ): Pair<IntArray, IntArray>? {
        if (utterances.isEmpty()) return null
        val tokenIds = ArrayList<Int>(utterances.size * 20)
        val owner = ArrayList<Int>(utterances.size * 20)
        for ((index, utterance) in utterances.withIndex()) {
            currentCoroutineContext().ensureActive()
            if (shouldYield()) throw CancellationException("Hybrid Fast tokenization yielded")
            val encoded = tokenizer.encode(utterance.text)
            for (id in encoded) {
                tokenIds.add(id)
                owner.add(index)
            }
        }
        if (tokenIds.size < MIN_CONTEXT_TOKENS) return null
        return IntArray(tokenIds.size) { tokenIds[it] } to IntArray(owner.size) { owner[it] }
    }

    private fun runWindow(
        session: OrtSession,
        tokenIds: IntArray,
        start: Int,
        sliceLen: Int,
        reusableIds: LongArray,
    ): FloatArray {
        val seqLen = sliceLen + 2
        reusableIds[0] = clsId
        for (i in 0 until sliceLen) reusableIds[i + 1] = tokenIds[start + i].toLong()
        reusableIds[seqLen - 1] = sepId
        val shape = longArrayOf(1L, seqLen.toLong())
        val idsBuf = LongBuffer.wrap(reusableIds, 0, seqLen)
        return OnnxTensor.createTensor(environment, idsBuf, shape).use { idsTensor ->
            session.run(mapOf("input_ids" to idsTensor)).use { result ->
                val buffer = (result[0] as OnnxTensor).floatBuffer
                FloatArray(buffer.remaining()).also { buffer.get(it) }
            }
        }
    }

    private fun accumulatePaidAdProbs(
        logits: FloatArray,
        start: Int,
        sliceLen: Int,
        accumulator: SponsorSieveWindowProbabilities,
    ) {
        for (i in 0 until sliceLen) {
            val base = (i + 1) * NUM_LABELS
            val l0 = logits[base].toDouble()
            val l1 = logits[base + 1].toDouble()
            val l2 = logits[base + 2].toDouble()
            val maxLogit = maxOf(l0, maxOf(l1, l2))
            val e0 = exp(l0 - maxLogit)
            val e1 = exp(l1 - maxLogit)
            val e2 = exp(l2 - maxLogit)
            accumulator.add(start + i, e1 / (e0 + e1 + e2))
        }
    }

    private fun getOrOpenVerifierSession(): OrtSession {
        verifierSession?.let { return it }
        return synchronized(verifierLock) {
            check(!closed) { "FastBertHybridInference is closed" }
            verifierSession ?: openSession(verifierDir).also { verifierSession = it }
        }
    }

    private fun openSession(modelDir: File): OrtSession {
        val source = File(modelDir, "model_int8.onnx")
        if (!cacheOptimizedModel) {
            return createOptions().use { opts ->
                environment.createSession(source.absolutePath, opts)
            }
        }
        val cache = File(modelDir, OPTIMIZED_MODEL_NAME)
        val marker = File(modelDir, OPTIMIZED_MARKER_NAME)
        val sourceStamp = "${source.cacheStamp()}|${environment.version}|${System.getProperty("os.arch")}"
        if (cache.isFile && marker.matchesCacheMarker("$sourceStamp\n${cache.cacheStamp()}")) {
            val cached = runCatching {
                createOptions(OrtSession.SessionOptions.OptLevel.NO_OPT).use { opts ->
                    environment.createSession(cache.absolutePath, opts)
                }
            }.onFailure {
                Timber.w(it, "Cached Hybrid Fast ORT graph rejected in %s; rebuilding", modelDir.name)
                cache.delete()
                marker.delete()
            }.getOrNull()
            if (cached != null) return cached
        }
        cache.delete()
        marker.delete()
        val staged = try {
            File.createTempFile("model-optimized-", ".ort", modelDir)
        } catch (_: IOException) {
            return createOptions().use { opts ->
                environment.createSession(source.absolutePath, opts)
            }
        }
        val session = try {
            createOptions().use { opts ->
                opts.setOptimizedModelFilePath(staged.absolutePath)
                opts.addConfigEntry("session.save_model_format", "ORT")
                environment.createSession(source.absolutePath, opts)
            }
        } catch (error: OrtException) {
            Timber.w(error, "Could not serialize optimized Hybrid Fast ORT graph in %s; loading ONNX directly", modelDir.name)
            staged.delete()
            return createOptions().use { opts ->
                environment.createSession(source.absolutePath, opts)
            }
        } catch (error: Throwable) {
            staged.delete()
            throw error
        }
        if (staged.isFile && staged.length() > 0L) {
            val replaced = staged.renameTo(cache) || (cache.isFile && cache.delete() && staged.renameTo(cache))
            if (replaced) {
                marker.writeCacheMarker("$sourceStamp\n${cache.cacheStamp()}")
            } else {
                staged.delete()
            }
        } else {
            staged.delete()
        }
        return session
    }

    private fun createOptions(
        optLevel: OrtSession.SessionOptions.OptLevel = OrtSession.SessionOptions.OptLevel.ALL_OPT,
    ): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(2)
        setInterOpNumThreads(1)
        setOptimizationLevel(optLevel)
        setMemoryPatternOptimization(true)
        runCatching { addConfigEntry("session.intra_op.allow_spinning", "0") }
        runCatching { addConfigEntry("session.inter_op.allow_spinning", "0") }
    }

    override fun close() {
        val verifier = synchronized(verifierLock) {
            closed = true
            verifierSession.also { verifierSession = null }
        }
        runCatching { verifier?.close() }
        runCatching { tinySession.close() }
    }

    companion object {
        const val WINDOW_SIZE = 512
        const val DEFAULT_WINDOW_STRIDE = 448
        const val DEFAULT_SCOUT_THRESHOLD = 0.05
        const val DEFAULT_SCOUT_PAD_MS = 0L
        const val DEFAULT_VERIFIER_THRESHOLD = 0.40
        private const val MIN_CONTEXT_TOKENS = 32
        private const val NUM_LABELS = 3
        private const val OPTIMIZED_MODEL_NAME = "model_optimized.ort"
        private const val OPTIMIZED_MARKER_NAME = "model_optimized.verified"

        internal fun buildCandidateRanges(
            utterances: List<NumberedUtterance>,
            scoutUnitProbs: DoubleArray,
            scoutThreshold: Double,
            padMs: Long,
        ): List<LongRange> {
            val raw = mutableListOf<LongRange>()
            for (i in utterances.indices) {
                if (scoutUnitProbs[i] >= scoutThreshold) {
                    val u = utterances[i]
                    val start = (u.startMs - padMs).coerceAtLeast(0L)
                    val end = u.endMs + padMs
                    if (end > start) raw += start..end
                }
            }
            if (raw.isEmpty()) return emptyList()
            raw.sortBy { it.first }
            val merged = mutableListOf<LongRange>()
            for (range in raw) {
                val last = merged.lastOrNull()
                if (last != null && range.first <= last.last) {
                    merged[merged.lastIndex] = last.first..maxOf(last.last, range.last)
                } else {
                    merged += range
                }
            }
            return merged
        }
    }
}
