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

/**
 * Native ONNX CPU inference for SponsorSieve INT8 (ModernBERT token classification).
 * Tuned for MediaTek Dimensity 1080 (2 Cortex-A78 + 6 Cortex-A55):
 * - Uses two intra-op CPU threads and disables busy-spinning.
 * - Enables memory pattern reuse and caches the optimized graph for idle reloads.
 * - Auto-detects mask-free block-sliding ONNX exports (`input_ids` only) to avoid extra allocations.
 * - Supports playhead-first window ordering, chapter-excluded window skipping, and streaming partials.
 */
internal class SponsorSieveInference(
    directory: File,
    private val windowStride: Int = DEFAULT_WINDOW_STRIDE,
    enableXnnpack: Boolean = false,
    private val tokenizer: ModernBertTokenizer = ModernBertTokenizer.fromFile(File(directory, "tokenizer.json")),
    cacheOptimizedModel: Boolean = false,
) : Closeable {
    private val environment = OrtEnvironment.getEnvironment()
    private val config = JSONObject(File(directory, "config.json").readText(Charsets.UTF_8))
    private val clsId = config.optLong("cls_token_id", 50281L)
    private val sepId = config.optLong("sep_token_id", 50282L)
    private val nativeSession = if (cacheOptimizedModel) {
        openCachedSession(directory, enableXnnpack)
    } else {
        createSession(File(directory, "model_int8.onnx"), enableXnnpack)
    }
    private val session = nativeSession.session
    private val needsAttentionMask = session.inputNames.contains("attention_mask")

    suspend fun segmentAdProbs(
        utterances: List<NumberedUtterance>,
        startHintMs: Long = 0L,
        excludedRangesMs: List<LongRange> = emptyList(),
        onProgress: (Int) -> Unit = {},
    ): DoubleArray {
        val state = tokenizeUtterances(utterances) ?: return DoubleArray(utterances.size)
        return runWindows(
            utterances = utterances,
            tokenIds = state.first,
            owner = state.second,
            startHintMs = startHintMs,
            excludedRangesMs = excludedRangesMs,
            onProgress = onProgress,
        ).ad
    }

    suspend fun infer(
        utterances: List<NumberedUtterance>,
        threshold: Double = SponsorSieveSpanDecoder.DEFAULT_THRESHOLD,
        silenceRangesMs: List<LongRange> = emptyList(),
        chapterBoundariesMs: List<Long> = emptyList(),
        silenceSnapWindowMs: Long = 0L,
        startHintMs: Long = 0L,
        excludedRangesMs: List<LongRange> = emptyList(),
        onProgress: (Int) -> Unit = {},
        onPartialIntervals: ((List<AdSkipInterval>) -> Unit)? = null,
        smoothWindowMs: Long? = null,
        shortMinLengthSec: Double? = null,
        shortSpanMinProb: Double = SponsorSieveSpanDecoder.D1080_SHORT_SPAN_MIN_PROB,
        continueWithSelfPromo: Boolean = false,
        shouldYield: () -> Boolean = { false },
    ): List<AdSkipInterval> {
        val state = tokenizeUtterances(utterances) ?: return emptyList()

        fun decode(
            adProbs: DoubleArray,
            selfPromoProbs: DoubleArray?,
        ) = SponsorSieveSpanDecoder.decodeSpans(
            utterances = utterances,
            adProbs = adProbs,
            threshold = threshold,
            silenceRangesMs = silenceRangesMs,
            chapterBoundariesMs = chapterBoundariesMs,
            silenceSnapWindowMs = silenceSnapWindowMs,
            smoothWindowMs = smoothWindowMs,
            shortMinLengthSec = shortMinLengthSec,
            shortSpanMinProb = shortSpanMinProb,
            selfPromoProbs = selfPromoProbs,
        )

        var lastEmitted = emptyList<AdSkipInterval>()
        val probabilities = runWindows(
            utterances = utterances,
            tokenIds = state.first,
            owner = state.second,
            startHintMs = startHintMs,
            excludedRangesMs = excludedRangesMs,
            onProgress = onProgress,
            includeSelfPromo = continueWithSelfPromo,
            partialThreshold = threshold * 0.75,
            shouldYield = shouldYield,
            onWindowCompleted = onPartialIntervals?.let { emit ->
                { adProbs, selfPromoProbs ->
                    val decoded = decode(adProbs, selfPromoProbs)
                    if (decoded.isNotEmpty() && decoded != lastEmitted) {
                        lastEmitted = decoded
                        emit(decoded)
                    }
                }
            },
        )
        return decode(probabilities.ad, probabilities.selfPromo)
    }

    private suspend fun tokenizeUtterances(utterances: List<NumberedUtterance>): Pair<IntArray, IntArray>? {
        if (utterances.isEmpty()) return null
        val tokenIds = ArrayList<Int>(utterances.size * 20)
        val owner = ArrayList<Int>(utterances.size * 20)
        for ((index, utterance) in utterances.withIndex()) {
            currentCoroutineContext().ensureActive()
            val encoded = tokenizer.encode(" " + utterance.text.trim())
            for (id in encoded) {
                tokenIds.add(id)
                owner.add(index)
            }
        }
        if (tokenIds.size < MIN_CONTEXT_TOKENS) return null
        return IntArray(tokenIds.size) { tokenIds[it] } to IntArray(owner.size) { owner[it] }
    }

    private suspend fun runWindows(
        utterances: List<NumberedUtterance>,
        tokenIds: IntArray,
        owner: IntArray,
        startHintMs: Long,
        excludedRangesMs: List<LongRange>,
        onProgress: (Int) -> Unit,
        includeSelfPromo: Boolean = false,
        partialThreshold: Double = Double.POSITIVE_INFINITY,
        shouldYield: () -> Boolean = { false },
        onWindowCompleted: ((DoubleArray, DoubleArray?) -> Unit)? = null,
    ): WindowPredictions {
        val totalTokens = tokenIds.size
        val body = WINDOW_SIZE - 2
        val rawStarts = SponsorSieveSpanDecoder.windowStarts(totalTokens, body, windowStride)
        val orderedStarts = SponsorSieveSpanDecoder.orderWindowStartsAroundPlayhead(
            starts = rawStarts,
            windowBody = body,
            tokenOwner = owner,
            utterances = utterances,
            startHintMs = startHintMs,
        )
        val ad = SponsorSieveWindowProbabilities(owner, utterances.size)
        val selfPromo = if (includeSelfPromo) SponsorSieveWindowProbabilities(owner, utterances.size) else null
        val reusableIds = LongArray(WINDOW_SIZE)
        val reusableMask = if (needsAttentionMask) LongArray(WINDOW_SIZE) { 1L } else null

        for ((windowIndex, start) in orderedStarts.withIndex()) {
            currentCoroutineContext().ensureActive()
            if (shouldYield()) throw CancellationException("SponsorSieve scan yielded")
            val end = minOf(totalTokens, start + body)
            if (SponsorSieveSpanDecoder.isWindowExcluded(start, end, owner, utterances, excludedRangesMs)) {
                onProgress(((windowIndex + 1) * 100 / orderedStarts.size).coerceIn(0, 100))
                continue
            }
            val sliceLen = end - start
            val seqLen = sliceLen + 2
            reusableIds[0] = clsId
            for (i in 0 until sliceLen) reusableIds[i + 1] = tokenIds[start + i].toLong()
            reusableIds[seqLen - 1] = sepId

            val logits = runWindow(reusableIds, reusableMask, seqLen)
            // Output shape: [1, seqLen, 3]. Discard [CLS] at 0 and [SEP] at seqLen - 1.
            for (i in 0 until sliceLen) {
                val base = (i + 1) * NUM_LABELS
                val l0 = logits[base].toDouble()
                val l1 = logits[base + 1].toDouble()
                val l2 = logits[base + 2].toDouble()
                val maxLogit = maxOf(l0, maxOf(l1, l2))
                val e0 = exp(l0 - maxLogit)
                val e1 = exp(l1 - maxLogit)
                val e2 = exp(l2 - maxLogit)
                val total = e0 + e1 + e2
                ad.add(start + i, e1 / total)
                selfPromo?.add(start + i, e2 / total)
            }
            onProgress(((windowIndex + 1) * 100 / orderedStarts.size).coerceIn(0, 100))
            if (onWindowCompleted != null && windowIndex + 1 < orderedStarts.size) {
                val firstUnit = owner[start]
                val lastUnit = owner[end - 1]
                val shouldDecode = ad.updateUnits(firstUnit, lastUnit, partialThreshold)
                selfPromo?.updateUnits(firstUnit, lastUnit)
                if (shouldDecode) onWindowCompleted(ad.unitProbs, selfPromo?.unitProbs)
            }
        }

        return WindowPredictions(ad.finalProbs(), selfPromo?.finalProbs())
    }

    private data class WindowPredictions(
        val ad: DoubleArray,
        val selfPromo: DoubleArray?,
    )

    private fun runWindow(
        inputIds: LongArray,
        attentionMask: LongArray?,
        seqLen: Int,
    ): FloatArray {
        val shape = longArrayOf(1L, seqLen.toLong())
        val idsBuf = LongBuffer.wrap(inputIds, 0, seqLen)
        return OnnxTensor.createTensor(environment, idsBuf, shape).use { idsTensor ->
            if (attentionMask != null) {
                val maskBuf = LongBuffer.wrap(attentionMask, 0, seqLen)
                OnnxTensor.createTensor(environment, maskBuf, shape).use { maskTensor ->
                    session.run(mapOf("input_ids" to idsTensor, "attention_mask" to maskTensor)).use { result ->
                        val buffer = (result[0] as OnnxTensor).floatBuffer
                        FloatArray(buffer.remaining()).also { buffer.get(it) }
                    }
                }
            } else {
                session.run(mapOf("input_ids" to idsTensor)).use { result ->
                    val buffer = (result[0] as OnnxTensor).floatBuffer
                    FloatArray(buffer.remaining()).also { buffer.get(it) }
                }
            }
        }
    }

    override fun close() {
        nativeSession.close()
    }

    private fun openCachedSession(
        directory: File,
        enableXnnpack: Boolean,
    ): NativeSession {
        val model = File(directory, "model_int8.onnx")
        val optimized = File(directory, "model_optimized.ort")
        val marker = File(directory, "model_optimized.verified")
        // ALL_OPT can specialize the graph for the runtime's execution provider and CPU.
        val sourceStamp = "${model.cacheStamp()}|${environment.version}|${System.getProperty("os.arch")}|$enableXnnpack"

        fun cacheStamp() = "$sourceStamp\n${optimized.cacheStamp()}"

        if (optimized.isFile && marker.matchesCacheMarker(cacheStamp())) {
            try {
                return createSession(optimized, enableXnnpack)
            } catch (_: OrtException) {
                // ORT validates the serialized graph on load. Regenerate it from the verified ONNX.
            }
        }
        marker.delete()
        optimized.delete()

        val staged = try {
            File.createTempFile("model-optimized-", ".ort", directory)
        } catch (_: IOException) {
            return createSession(model, enableXnnpack)
        }
        try {
            val loaded = createSession(model, enableXnnpack, optimizedOutput = staged)
            if (staged.length() > 0L && staged.renameTo(optimized)) marker.writeCacheMarker(cacheStamp())
            return loaded
        } catch (_: OrtException) {
            // Some execution providers cannot serialize an optimized graph.
            return createSession(model, enableXnnpack)
        } finally {
            staged.delete()
        }
    }

    private fun createSession(
        model: File,
        enableXnnpack: Boolean,
        optimizedOutput: File? = null,
    ): NativeSession {
        val options = OrtSession.SessionOptions()
        try {
            val optimization = if (model.extension == "ort") {
                OrtSession.SessionOptions.OptLevel.NO_OPT
            } else {
                OrtSession.SessionOptions.OptLevel.ALL_OPT
            }
            options.setIntraOpNumThreads(2)
            options.setInterOpNumThreads(1)
            options.setOptimizationLevel(optimization)
            options.setMemoryPatternOptimization(true)
            options.addConfigEntry("session.intra_op.allow_spinning", "0")
            options.addConfigEntry("session.inter_op.allow_spinning", "0")
            if (enableXnnpack) {
                val _ = runCatching { options.addXnnpack(mapOf("intra_op_num_threads" to "2")) }
            }
            if (optimizedOutput != null) {
                options.setOptimizedModelFilePath(optimizedOutput.absolutePath)
                options.addConfigEntry("session.save_model_format", "ORT")
            }
            return NativeSession(environment.createSession(model.absolutePath, options), options)
        } catch (error: Throwable) {
            options.close()
            throw error
        }
    }

    private class NativeSession(
        val session: OrtSession,
        private val options: OrtSession.SessionOptions,
    ) : Closeable {
        override fun close() {
            try {
                session.close()
            } finally {
                options.close()
            }
        }
    }

    companion object {
        const val WINDOW_SIZE = 1024
        const val DEFAULT_WINDOW_STRIDE = 512
        const val D1080_WINDOW_STRIDE = 768
        const val MIN_CONTEXT_TOKENS = 80
        const val NUM_LABELS = 3
    }
}

/** Accumulates window predictions with equal weight per token, including unseen tokens as zero. */
internal class SponsorSieveWindowProbabilities(
    private val owner: IntArray,
    unitCount: Int,
) {
    private val tokenProbSums = DoubleArray(owner.size)
    private val tokenCounts = IntArray(owner.size)
    private val unitProbSums = DoubleArray(unitCount)
    private val unitTokenCounts = IntArray(unitCount).apply {
        for (unit in owner) this[unit]++
    }
    val unitProbs = DoubleArray(unitCount)

    fun add(
        token: Int,
        probability: Double,
    ) {
        val count = tokenCounts[token]
        val sum = tokenProbSums[token]
        val previous = if (count > 0) sum / count else 0.0
        val newSum = sum + probability
        val newCount = count + 1
        tokenProbSums[token] = newSum
        tokenCounts[token] = newCount
        unitProbSums[owner[token]] += newSum / newCount - previous
    }

    fun updateUnits(
        firstUnit: Int,
        lastUnit: Int,
        threshold: Double = Double.POSITIVE_INFINITY,
    ): Boolean {
        var thresholdExceeded = false
        for (unit in firstUnit..lastUnit) {
            val count = unitTokenCounts[unit]
            val probability = if (count > 0) unitProbSums[unit] / count else 0.0
            unitProbs[unit] = probability
            if (probability > threshold) thresholdExceeded = true
        }
        return thresholdExceeded
    }

    fun finalProbs(): DoubleArray {
        // Match the full-pass summation order exactly without retaining an extra per-token array.
        val sums = DoubleArray(unitTokenCounts.size)
        for (token in owner.indices) {
            val count = tokenCounts[token]
            if (count > 0) sums[owner[token]] += tokenProbSums[token] / count
        }
        return DoubleArray(sums.size) { unit ->
            val count = unitTokenCounts[unit]
            if (count > 0) sums[unit] / count else 0.0
        }
    }
}
