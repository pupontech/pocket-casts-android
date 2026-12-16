package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.IntBuffer
import kotlin.math.ceil
import kotlin.math.floor
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import org.json.JSONObject
import timber.log.Timber

/** Native ONNX CPU inference. Tensor contracts and window feathering follow upstream v1.1. */
internal class SponsorInference(
    directory: File,
    cacheOptimizedModel: Boolean = false,
) : Closeable {
    private val cmvn = JSONObject(File(directory, "sensevoice_cmvn.json").readText()).getJSONArray("cmvn")
    private val means = FloatArray(560) { cmvn.getJSONArray(0).getDouble(it).toFloat() }
    private val scales = FloatArray(560) { cmvn.getJSONArray(1).getDouble(it).toFloat() }
    private val environment = OrtEnvironment.getEnvironment()
    private val encoderSession = openModelSession(
        directory = directory,
        modelName = "sensevoice_encoder.onnx",
        optimizedName = "sensevoice_encoder_optimized.ort",
        cacheOptimizedModel = cacheOptimizedModel,
    )
    private val headSession = try {
        openModelSession(
            directory = directory,
            modelName = "sponsor_head.onnx",
            optimizedName = "sponsor_head_optimized.ort",
            cacheOptimizedModel = cacheOptimizedModel,
        )
    } catch (error: Throwable) {
        encoderSession.close()
        throw error
    }
    private val encoder = encoderSession.session
    private val head = headSession.session

    suspend fun infer(
        pcm: File,
        onProgress: (Int) -> Unit,
        shouldYield: () -> Boolean = { false },
    ): List<AdSkipInterval> {
        val sampleCount = pcm.length() / Float.SIZE_BYTES
        val duration = sampleCount.toDouble() / SAMPLE_RATE
        val steps = stepsForDuration(duration)
        val accumulator = FeatureAccumulator(steps)
        val scratch = SponsorAudioFeatures.Scratch()
        // A 30 s window can absorb a tail shorter than 6 s and has up to 2 s of context on each side.
        val samples = FloatArray(minOf(sampleCount, 40L * SAMPLE_RATE).toInt())
        val bytes = ByteArray(samples.size * Float.SIZE_BYTES)
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        var lastPercent = -1
        RandomAccessFile(pcm, "r").use { input ->
            var start = 0.0
            while (start < duration) {
                currentCoroutineContext().ensureActive()
                if (shouldYield()) throw CancellationException("SponsorSkipperNet inference yielded")
                var end = minOf(duration, start + 30)
                if (duration - end in 0.000001..5.999999) end = duration
                val sampleStart = Math.rint(maxOf(0.0, start - 2) * SAMPLE_RATE).toLong()
                val sampleEnd = minOf(sampleCount, Math.rint((end + 2) * SAMPLE_RATE).toLong())
                val windowSamples = (sampleEnd - sampleStart).toInt()
                input.seek(sampleStart * Float.SIZE_BYTES)
                input.readFully(bytes, 0, windowSamples * Float.SIZE_BYTES)
                buffer.rewind()
                buffer.get(samples, 0, windowSamples)
                val padStart = sampleStart.toDouble() / SAMPLE_RATE
                processWindow(samples, windowSamples, padStart, start, end, accumulator, scratch, steps)
                val percent = 20 + (end / duration * 65).toInt()
                if (percent != lastPercent) {
                    lastPercent = percent
                    onProgress(percent)
                }
                start = end
            }
        }
        return finishHeadAndDecode(accumulator, steps, duration, onProgress, shouldYield)
    }

    /**
     * Streams decoded audio through a rolling ~40 s in-memory window buffer, eliminating temporary
     * PCM file writes/reads (~491 MiB/hr) while preserving bit-exact windowing and tail-absorb parity.
     */
    suspend fun inferAudioFile(
        file: File,
        onProgress: (Int) -> Unit,
        shouldYield: () -> Boolean = { false },
    ): Pair<Long, List<AdSkipInterval>> {
        var estimatedDurationSec = 0.0
        return inferPcmStream(
            estimatedDurationSec = { estimatedDurationSec },
            onProgress = onProgress,
            shouldYield = shouldYield,
        ) { onSamples ->
            SponsorAudioDecoder.decodeStream(
                file = file,
                shouldYield = shouldYield,
                onDurationEstimated = { estimatedDurationSec = it },
                onSamples = onSamples,
            )
        }
    }

    internal suspend fun inferPcmStream(
        estimatedDurationSec: () -> Double,
        onProgress: (Int) -> Unit,
        shouldYield: () -> Boolean = { false },
        stream: suspend (onSamples: suspend (FloatArray, Int) -> Unit) -> Long,
    ): Pair<Long, List<AdSkipInterval>> {
        var accumulator: FeatureAccumulator? = null
        val scratch = SponsorAudioFeatures.Scratch()
        // Initial rolling buffer holds 40 s of 16 kHz mono float32 (~2.56 MiB).
        var rolling = FloatArray(40 * SAMPLE_RATE)
        var bufferStartSample = 0L
        var bufferedCount = 0
        var start = 0.0
        var lastPercent = -1

        fun getAccumulator(): FeatureAccumulator {
            val existing = accumulator
            if (existing != null) return existing
            val est = estimatedDurationSec()
            val initialSteps = if (est > 0.0) {
                minOf(INITIAL_MAX_STEPS, stepsForDuration(est) + 16)
            } else {
                1024
            }
            return FeatureAccumulator(initialSteps).also { accumulator = it }
        }

        val totalSamples = stream { chunk, count ->
            if (bufferedCount + count > rolling.size) {
                val needed = bufferedCount + count
                val grown = FloatArray(maxOf(needed, rolling.size + 4 * SAMPLE_RATE))
                rolling.copyInto(grown, 0, 0, bufferedCount)
                rolling = grown
            }
            chunk.copyInto(rolling, bufferedCount, 0, count)
            bufferedCount += count

            // Wait until 36 s past `start` is buffered so we know for certain the episode does not
            // end in a < 6 s tail that must be absorbed into this window.
            while (bufferStartSample + bufferedCount >= Math.rint((start + 36.0) * SAMPLE_RATE).toLong()) {
                currentCoroutineContext().ensureActive()
                if (shouldYield()) throw CancellationException("SponsorSkipperNet inference yielded")
                val end = start + 30.0
                val sampleStart = Math.rint(maxOf(0.0, start - 2.0) * SAMPLE_RATE).toLong()
                val sampleEnd = Math.rint((end + 2.0) * SAMPLE_RATE).toLong()
                val offset = (sampleStart - bufferStartSample).toInt()
                val windowSamples = (sampleEnd - sampleStart).toInt()
                if (offset > 0) {
                    rolling.copyInto(rolling, 0, offset, bufferedCount)
                    bufferedCount -= offset
                    bufferStartSample = sampleStart
                }
                val acc = getAccumulator()
                val padStart = sampleStart.toDouble() / SAMPLE_RATE
                val maxBin = ceil(end * 4).toInt()
                acc.ensureCapacity(maxBin)
                processWindow(rolling, windowSamples, padStart, start, end, acc, scratch, acc.capacity)
                start = end
                val nextSampleStart = Math.rint(maxOf(0.0, start - 2.0) * SAMPLE_RATE).toLong()
                val drop = (nextSampleStart - bufferStartSample).toInt()
                if (drop > 0) {
                    val remaining = (bufferedCount - drop).coerceAtLeast(0)
                    if (remaining > 0) {
                        rolling.copyInto(rolling, 0, drop, bufferedCount)
                    }
                    bufferedCount = remaining
                    bufferStartSample = nextSampleStart
                }
                val est = estimatedDurationSec()
                if (est > 0.0) {
                    val percent = (end / est * 85).toInt().coerceIn(0, 84)
                    if (percent > lastPercent) {
                        lastPercent = percent
                        onProgress(percent)
                    }
                }
            }
        }

        val duration = totalSamples.toDouble() / SAMPLE_RATE
        val steps = stepsForDuration(duration)
        val acc = getAccumulator()
        acc.ensureCapacity(steps)
        while (start < duration) {
            currentCoroutineContext().ensureActive()
            if (shouldYield()) throw CancellationException("SponsorSkipperNet inference yielded")
            var end = minOf(duration, start + 30.0)
            if (duration - end in 0.000001..5.999999) end = duration
            val sampleStart = Math.rint(maxOf(0.0, start - 2.0) * SAMPLE_RATE).toLong()
            val sampleEnd = minOf(totalSamples, Math.rint((end + 2.0) * SAMPLE_RATE).toLong())
            val offset = (sampleStart - bufferStartSample).toInt()
            val windowSamples = (sampleEnd - sampleStart).toInt()
            if (offset > 0) {
                rolling.copyInto(rolling, 0, offset, bufferedCount)
                bufferedCount -= offset
                bufferStartSample = sampleStart
            }
            val padStart = sampleStart.toDouble() / SAMPLE_RATE
            processWindow(rolling, windowSamples, padStart, start, end, acc, scratch, steps)
            val percent = (end / duration * 85).toInt().coerceIn(0, 85)
            if (percent > lastPercent) {
                lastPercent = percent
                onProgress(percent)
            }
            start = end
        }
        return totalSamples to finishHeadAndDecode(acc, steps, duration, onProgress, shouldYield)
    }

    private fun processWindow(
        samples: FloatArray,
        windowSamples: Int,
        padStart: Double,
        start: Double,
        end: Double,
        accumulator: FeatureAccumulator,
        scratch: SponsorAudioFeatures.Scratch,
        maxSteps: Int,
    ) {
        val fbFlat = SponsorAudioFeatures.fbankFlat(samples, windowSamples, scratch)
        val fbFrames = fbFlat.size / 80
        if (fbFrames <= 0) return
        val speech = SponsorAudioFeatures.lfrFlat(fbFlat, fbFrames, means, scales)
        val encoded = encode(speech)
        val features = accumulator.features
        val counts = accumulator.counts
        for (frame in 0 until encoded.size / 512) {
            val time = padStart + (frame + 0.5) * 0.06
            val bin = floor(time * 4).toInt()
            if (time < start - 1e-6 || time >= end + 1e-6 || bin !in 0 until maxSteps) continue
            val featBase = bin * 512
            val encBase = frame * 512
            for (channel in 0 until 512) features[featBase + channel] += encoded[encBase + channel]
            counts[bin]++
        }
        val acoustic = accumulator.acoustic
        val acousticCounts = accumulator.acousticCounts
        for (bin in floor(start * 4).toInt() until minOf(maxSteps, ceil(end * 4).toInt())) {
            val mid = (bin + 0.5) * 0.25
            if (mid < start - 1e-6 || mid >= end + 1e-6) continue
            SponsorAudioFeatures.acousticInto(
                samples = samples,
                fbFlat = fbFlat,
                fbFrameCount = fbFrames,
                startSec = padStart,
                bin = bin,
                sampleCount = windowSamples,
                dest = acoustic,
                destOffset = bin * 8,
                scratch = scratch,
            )
            acousticCounts[bin] = 1
        }
    }

    private suspend fun finishHeadAndDecode(
        accumulator: FeatureAccumulator,
        steps: Int,
        duration: Double,
        onProgress: (Int) -> Unit,
        shouldYield: () -> Boolean,
    ): List<AdSkipInterval> {
        val features = accumulator.features
        val acoustic = accumulator.acoustic
        val counts = accumulator.counts
        val acousticCounts = accumulator.acousticCounts
        for (bin in 0 until steps) {
            val count = counts[bin]
            if (count > 0) {
                val base = bin * 512
                val inv = count.toFloat()
                for (c in 0 until 512) features[base + c] /= inv
            }
        }
        fillGaps(features, counts, steps, 512)
        fillGaps(acoustic, acousticCounts, steps, 8)
        val frames = FloatArray(steps * 5)
        val boundaries = FloatArray(steps * 10)
        val offsets = FloatArray(steps * 10)
        val weights = FloatArray(steps)
        val video = FloatArray(5)
        val starts = headWindowStarts(steps)
        for ((index, start) in starts.withIndex()) {
            currentCoroutineContext().ensureActive()
            if (shouldYield()) throw CancellationException("SponsorSkipperNet head yielded")
            val end = minOf(steps, start + 4800)
            val length = end - start
            val values = score(
                features.copyOfRange(start * 512, end * 512),
                acoustic.copyOfRange(start * 8, end * 8),
                SponsorAudioFeatures.positions(length, duration, start),
                length,
            )
            for (i in 0 until length) {
                var weight = 1f
                if (length > 600) {
                    if (index > 0 && i < 600) weight = 0.05f + 0.95f * i / 599
                    if (index < starts.lastIndex && i >= length - 600) weight = 1f - 0.95f * (i - length + 600) / 599
                }
                weights[start + i] += weight
                for (c in 0 until 5) frames[(start + i) * 5 + c] += values[0][i * 5 + c] * weight
                for (c in 0 until 10) {
                    boundaries[(start + i) * 10 + c] += values[1][i * 10 + c] * weight
                    offsets[(start + i) * 10 + c] += values[2][i * 10 + c] * weight
                }
            }
            for (c in 0 until 5) video[c] = maxOf(video[c], values[3][c])
            onProgress(85 + ((index + 1) * 14 / starts.size))
        }
        for (i in 0 until steps) {
            val weight = weights[i].coerceAtLeast(1e-6f)
            for (c in 0 until 5) frames[i * 5 + c] /= weight
            for (c in 0 until 10) {
                boundaries[i * 10 + c] /= weight
                offsets[i * 10 + c] /= weight
            }
        }
        currentCoroutineContext().ensureActive()
        return SponsorSegmentDecoder.decode(frames, boundaries, offsets, video, duration)
    }

    private class FeatureAccumulator(initialCapacity: Int) {
        var capacity: Int = initialCapacity.coerceIn(1, MAX_STEPS)
            private set
        var features = FloatArray(capacity * 512)
            private set
        var acoustic = FloatArray(capacity * 8)
            private set
        var counts = IntArray(capacity)
            private set
        var acousticCounts = IntArray(capacity)
            private set

        fun ensureCapacity(requiredSteps: Int) {
            if (requiredSteps <= capacity) return
            require(requiredSteps <= MAX_STEPS) { "Episode is too long for the experimental audio detector" }
            val increment = maxOf(1024, minOf(capacity / 4, 4096))
            val next = minOf(MAX_STEPS, maxOf(requiredSteps, capacity + increment))
            features = features.copyOf(next * 512)
            acoustic = acoustic.copyOf(next * 8)
            counts = counts.copyOf(next)
            acousticCounts = acousticCounts.copyOf(next)
            capacity = next
        }
    }

    private fun encode(speech: FloatArray): FloatArray {
        val frames = speech.size / 560
        return floatTensor(speech, 1, frames.toLong(), 560).use { tensor ->
            OnnxTensor.createTensor(environment, IntBuffer.wrap(intArrayOf(frames)), longArrayOf(1)).use { lengths ->
                encoder.run(mapOf("speech" to tensor, "speech_lengths" to lengths)).use { result ->
                    floats(result[0] as OnnxTensor)
                }
            }
        }
    }

    private fun score(
        feats: FloatArray,
        acoustic: FloatArray,
        positions: FloatArray,
        steps: Int,
    ): List<FloatArray> = floatTensor(feats, 1, steps.toLong(), 512).use { f ->
        floatTensor(acoustic, 1, steps.toLong(), 8).use { a ->
            floatTensor(positions, 1, steps.toLong(), 3).use { p ->
                floatTensor(FloatArray(steps) { 1f }, 1, steps.toLong()).use { mask ->
                    val inputs = mapOf("feats" to f, "acoustic_feats" to a, "pos_feats" to p, "mask" to mask)
                    head.run(inputs).use { result ->
                        (0 until 4).map { floats(result[it] as OnnxTensor) }
                    }
                }
            }
        }
    }

    private fun floatTensor(
        values: FloatArray,
        vararg shape: Long,
    ) = OnnxTensor.createTensor(environment, FloatBuffer.wrap(values), shape)

    private fun floats(tensor: OnnxTensor): FloatArray {
        val buffer = tensor.floatBuffer
        return FloatArray(buffer.remaining()).also { buffer.get(it) }
    }

    override fun close() {
        encoderSession.use {
            headSession.close()
        }
    }

    private fun openModelSession(
        directory: File,
        modelName: String,
        optimizedName: String,
        cacheOptimizedModel: Boolean,
    ): NativeSession {
        val source = File(directory, modelName)
        if (!cacheOptimizedModel) return createModelSession(source)
        val optimized = File(directory, optimizedName)
        val marker = File(directory, "$optimizedName.verified")
        val sourceStamp = "${source.cacheStamp()}|${environment.version}|${System.getProperty("os.arch")}"

        fun expectedMarker() = "$sourceStamp\n${optimized.cacheStamp()}"

        if (optimized.isFile && runCatching { marker.readText(Charsets.UTF_8) }.getOrNull() == expectedMarker()) {
            try {
                return createModelSession(optimized)
            } catch (error: OrtException) {
                Timber.w(error, "Cached SponsorSkipperNet ORT graph rejected for %s; rebuilding", modelName)
            }
        }
        marker.delete()
        optimized.delete()

        val staged = try {
            File.createTempFile("model-optimized-", ".ort", directory)
        } catch (_: IOException) {
            return createModelSession(source)
        }
        try {
            val loaded = createModelSession(source, optimizedOutput = staged)
            if (staged.length() > 0L && (staged.renameTo(optimized) || (optimized.isFile && optimized.delete() && staged.renameTo(optimized)))) {
                runCatching { marker.writeText(expectedMarker(), Charsets.UTF_8) }
            }
            return loaded
        } catch (_: OrtException) {
            return createModelSession(source)
        } finally {
            staged.delete()
        }
    }

    private fun createModelSession(
        model: File,
        optimizedOutput: File? = null,
    ): NativeSession {
        val options = OrtSession.SessionOptions()
        try {
            val optLevel = if (model.extension == "ort") {
                OrtSession.SessionOptions.OptLevel.NO_OPT
            } else {
                OrtSession.SessionOptions.OptLevel.ALL_OPT
            }
            options.setIntraOpNumThreads(2)
            options.setInterOpNumThreads(1)
            options.setOptimizationLevel(optLevel)
            options.setMemoryPatternOptimization(true)
            runCatching { options.addConfigEntry("session.intra_op.allow_spinning", "0") }
            runCatching { options.addConfigEntry("session.inter_op.allow_spinning", "0") }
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

    private fun File.cacheStamp(): String = "${length()}:${lastModified()}"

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
        private const val SAMPLE_RATE = 16_000
        private const val MAX_STEPS = 100_000
        private const val INITIAL_MAX_STEPS = 16_384

        internal fun stepsForDuration(durationSeconds: Double): Int {
            val steps = ceil(durationSeconds * 4).toInt()
            require(steps in 1..MAX_STEPS) { "Episode is too long for the experimental audio detector" }
            return steps
        }

        internal fun headWindowStarts(steps: Int): List<Int> {
            require(steps > 0)
            val starts = mutableListOf<Int>()
            var start = 0
            while (start < steps) {
                if (start + 4800 >= steps) {
                    starts += maxOf(0, steps - 4800)
                    break
                }
                starts += start
                start += 3600
            }
            return starts
        }

        private fun fillGaps(
            values: FloatArray,
            counts: IntArray,
            steps: Int,
            width: Int,
        ) {
            for (i in 1 until steps) {
                if (counts[i] == 0 && counts[i - 1] > 0) {
                    values.copyInto(values, i * width, (i - 1) * width, i * width)
                    counts[i] = 1
                }
            }
            for (i in steps - 2 downTo 0) {
                if (counts[i] == 0 && counts[i + 1] > 0) {
                    values.copyInto(values, i * width, (i + 1) * width, (i + 2) * width)
                    counts[i] = 1
                }
            }
        }
    }
}
