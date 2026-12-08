package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import java.io.Closeable
import java.io.File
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

/** Native ONNX CPU inference. Tensor contracts and window feathering follow upstream v1.1. */
internal class SponsorInference(
    directory: File,
) : Closeable {
    private val cmvn = JSONObject(File(directory, "sensevoice_cmvn.json").readText()).getJSONArray("cmvn")
    private val means = FloatArray(560) { cmvn.getJSONArray(0).getDouble(it).toFloat() }
    private val scales = FloatArray(560) { cmvn.getJSONArray(1).getDouble(it).toFloat() }
    private val environment = OrtEnvironment.getEnvironment()
    private val options = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(2)
        setInterOpNumThreads(1)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        setMemoryPatternOptimization(true)
        val _ = runCatching { addConfigEntry("session.intra_op.allow_spinning", "0") }
    }
    private val encoder = try {
        environment.createSession(File(directory, "sensevoice_encoder.onnx").absolutePath, options)
    } catch (error: Throwable) {
        options.close()
        throw error
    }
    private val head = try {
        environment.createSession(File(directory, "sponsor_head.onnx").absolutePath, options)
    } catch (error: Throwable) {
        encoder.close()
        options.close()
        throw error
    }

    suspend fun infer(
        pcm: File,
        onProgress: (Int) -> Unit,
        shouldYield: () -> Boolean = { false },
    ): List<AdSkipInterval> {
        val sampleCount = pcm.length() / Float.SIZE_BYTES
        val duration = sampleCount.toDouble() / SAMPLE_RATE
        val steps = stepsForDuration(duration)
        val features = FloatArray(steps * 512)
        val acoustic = FloatArray(steps * 8)
        val counts = IntArray(steps)
        val acousticCounts = IntArray(steps)
        // A 30 s window can absorb a tail shorter than 6 s and has up to 2 s of context on each side.
        val samples = FloatArray(minOf(sampleCount, 40L * SAMPLE_RATE).toInt())
        val bytes = ByteArray(samples.size * Float.SIZE_BYTES)
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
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
                val fb = SponsorAudioFeatures.fbank(samples, windowSamples)
                if (fb.isNotEmpty()) {
                    val speech = SponsorAudioFeatures.lfr(fb, means, scales)
                    val encoded = encode(speech)
                    for (frame in 0 until encoded.size / 512) {
                        val time = padStart + (frame + 0.5) * 0.06
                        val bin = floor(time * 4).toInt()
                        if (time < start - 1e-6 || time >= end + 1e-6 || bin !in 0 until steps) continue
                        for (channel in 0 until 512) features[bin * 512 + channel] += encoded[frame * 512 + channel]
                        counts[bin]++
                    }
                    for (bin in floor(start * 4).toInt() until minOf(steps, ceil(end * 4).toInt())) {
                        val mid = (bin + 0.5) * 0.25
                        if (mid < start - 1e-6 || mid >= end + 1e-6) continue
                        SponsorAudioFeatures
                            .acoustic(samples, fb, padStart, bin, windowSamples)
                            .copyInto(acoustic, bin * 8)
                        acousticCounts[bin] = 1
                    }
                }
                onProgress(20 + (end / duration * 65).toInt())
                start = end
            }
        }
        for (bin in 0 until steps) {
            if (counts[bin] > 0) for (c in 0 until 512) features[bin * 512 + c] /= counts[bin].toFloat()
        }
        fillGaps(features, counts, 512)
        fillGaps(acoustic, acousticCounts, 8)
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
        options.use {
            encoder.use {
                head.close()
            }
        }
    }

    companion object {
        private const val SAMPLE_RATE = 16_000

        internal fun stepsForDuration(durationSeconds: Double): Int {
            val steps = ceil(durationSeconds * 4).toInt()
            require(steps in 1..100_000) { "Episode is too long for the experimental audio detector" }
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
            width: Int,
        ) {
            for (i in 1 until counts.size) {
                if (counts[i] == 0 && counts[i - 1] > 0) {
                    values.copyInto(values, i * width, (i - 1) * width, i * width)
                    counts[i] = 1
                }
            }
            for (i in counts.size - 2 downTo 0) {
                if (counts[i] == 0 && counts[i + 1] > 0) {
                    values.copyInto(values, i * width, (i + 1) * width, (i + 2) * width)
                    counts[i] = 1
                }
            }
        }
    }
}
