package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.sin
import kotlin.math.sqrt

/** Kaldi Fbank, LFR and acoustic cues ported from SponsorSkipperNet's MIT-licensed inference/predict.py. */
internal object SponsorAudioFeatures {
    private const val FRAME = 400
    private const val SHIFT = 160
    private const val FFT = 512
    private const val MELS = 80

    private class MelBand(
        val startBin: Int,
        val endBin: Int,
        val weights: DoubleArray,
    )

    private class FftStage(
        val length: Int,
        val real: DoubleArray,
        val imag: DoubleArray,
    )

    private val window = DoubleArray(FRAME) { 0.54 - 0.46 * cos(2 * PI * it / (FRAME - 1)) }

    private fun mel(hz: Double) = 1127.0 * ln(1 + hz / 700)

    private val banks = Array(MELS) { band ->
        val delta = (mel(8000.0) - mel(20.0)) / (MELS + 1)
        val left = mel(20.0) + band * delta
        val weights = DoubleArray(FFT / 2) { bin ->
            val freq = mel(bin * 16000.0 / FFT)
            minOf((freq - left) / delta, (left + 2 * delta - freq) / delta).coerceAtLeast(0.0)
        }
        val startBin = weights.indexOfFirst { it > 0.0 }.coerceAtLeast(0)
        val endBin = weights.indexOfLast { it > 0.0 } + 1
        MelBand(startBin, endBin, weights.copyOfRange(startBin, endBin))
    }
    private val fftBits = Integer.numberOfTrailingZeros(FFT)
    private val fftSwapIndices = IntArray(FFT) { Integer.reverse(it) ushr (Int.SIZE_BITS - fftBits) }
    private val fftStages = Array(fftBits) { stage ->
        val length = 2 shl stage
        val angle = -2 * PI / length
        val stepReal = cos(angle)
        val stepImag = sin(angle)
        val real = DoubleArray(length / 2)
        val imag = DoubleArray(length / 2)
        real[0] = 1.0
        // Use the same recurrence as the per-frame FFT to preserve floating-point rounding.
        for (i in 1 until real.size) {
            real[i] = real[i - 1] * stepReal - imag[i - 1] * stepImag
            imag[i] = real[i - 1] * stepImag + imag[i - 1] * stepReal
        }
        FftStage(length, real, imag)
    }

    fun fbank(
        samples: FloatArray,
        sampleCount: Int = samples.size,
    ): Array<FloatArray> {
        require(sampleCount in 0..samples.size)
        if (sampleCount < FRAME) return emptyArray()
        val real = DoubleArray(FFT)
        val imag = DoubleArray(FFT)
        val power = DoubleArray(FFT / 2)
        return Array(1 + (sampleCount - FRAME) / SHIFT) { frame ->
            val start = frame * SHIFT
            var mean = 0.0
            for (i in 0 until FRAME) mean += samples[start + i] * 32768.0
            mean /= FRAME
            real.fill(0.0, fromIndex = FRAME)
            imag.fill(0.0)
            var previous = samples[start] * 32768.0 - mean
            for (i in 0 until FRAME) {
                val current = samples[start + i] * 32768.0 - mean
                real[i] = (if (i == 0) current * 0.03 else current - 0.97 * previous) * window[i]
                previous = current
            }
            fft(real, imag)
            for (i in power.indices) power[i] = real[i] * real[i] + imag[i] * imag[i]
            FloatArray(MELS) { band ->
                val bank = banks[band]
                var energy = 0.0
                for (bin in bank.startBin until bank.endBin) energy += power[bin] * bank.weights[bin - bank.startBin]
                ln(energy.coerceAtLeast(1.1920928955078125e-7)).toFloat()
            }
        }
    }

    fun lfr(
        fbank: Array<FloatArray>,
        means: FloatArray,
        scales: FloatArray,
    ): FloatArray {
        require(means.size == 560 && scales.size == 560)
        if (fbank.isEmpty()) return FloatArray(0)
        val frames = (fbank.size + 5) / 6
        return FloatArray(frames * 560) { index ->
            val frame = index / 560
            val channel = index % 560
            val source = (frame * 6 + channel / MELS - 3).coerceIn(fbank.indices)
            (fbank[source][channel % MELS] + means[channel]) * scales[channel]
        }
    }

    fun acoustic(
        samples: FloatArray,
        fb: Array<FloatArray>,
        startSec: Double,
        bin: Int,
        sampleCount: Int = samples.size,
    ): FloatArray {
        require(sampleCount in 0..samples.size)
        val t0 = bin * 0.25 - startSec
        val t1 = t0 + 0.25
        val s0 = Math.rint(t0 * 16000).toInt().coerceIn(0, sampleCount)
        val s1 = Math.rint(t1 * 16000).toInt().coerceIn(0, sampleCount)
        if (s1 <= s0) return FloatArray(8)

        fun rms(
            a: Int,
            b: Int,
        ): Double {
            var sum = 0.0
            for (i in a until b) sum += samples[i].toDouble() * samples[i]
            return sqrt(sum / (b - a))
        }
        val out = FloatArray(8)
        out[0] = ((log10(rms(s0, s1) + 1e-5) + 2.5) / 2).coerceIn(-2.0, 2.0).toFloat()
        val subLength = maxOf(1, (s1 - s0) / 10)
        val logs = mutableListOf<Double>()
        var silent = 0
        for (k in 0 until 10) {
            val a = s0 + k * subLength
            if (a >= s1) break
            val b = if (k == 9) s1 else minOf(s1, a + subLength)
            val r = rms(a, b)
            if (r < 0.008) silent++
            logs += log10(r + 1e-5)
        }
        out[1] = silent.toFloat() / logs.size
        val logMean = logs.average()
        out[2] = sqrt(logs.sumOf { (it - logMean) * (it - logMean) } / logs.size).coerceIn(0.0, 2.0).toFloat()
        var crossings = 0
        for (i in s0 until s1 - 1) if ((samples[i] >= 0) != (samples[i + 1] >= 0)) crossings++
        out[3] = (crossings * 4.0 / maxOf(1, s1 - s0 - 1)).coerceIn(0.0, 2.0).toFloat()
        val f0 = ceil((t0 - 0.0125 - 1e-9) / 0.01).toInt().coerceIn(0, fb.size)
        val f1 = ceil((t1 - 0.0125 - 1e-9) / 0.01).toInt().coerceIn(0, fb.size)
        if (f1 > f0) {
            val melMeans = DoubleArray(MELS) { m -> (f0 until f1).sumOf { fb[it][m].toDouble() } / (f1 - f0) }
            val overall = melMeans.average()
            out[4] = ((melMeans.take(20).average() - overall) / 10).coerceIn(-2.0, 2.0).toFloat()
            out[5] = ((melMeans.drop(55).average() - overall) / 10).coerceIn(-2.0, 2.0).toFloat()
            if (f1 - f0 >= 2) {
                var flux = 0.0
                for (f in f0 + 1 until f1) {
                    var square = 0.0
                    for (m in 0 until MELS) {
                        val difference = fb[f][m].toDouble() - fb[f - 1][m]
                        square += difference * difference
                    }
                    flux += sqrt(square)
                }
                out[6] = (flux / (f1 - f0 - 1) / 30).coerceIn(0.0, 2.5).toFloat()
            }
            out[7] = (sqrt(melMeans.sumOf { (it - overall) * (it - overall) } / MELS) / 5)
                .coerceIn(0.0, 2.5)
                .toFloat()
        }
        return out
    }

    fun positions(
        steps: Int,
        durationSec: Double,
        offset: Int,
    ): FloatArray {
        val duration = maxOf(durationSec, (offset + steps) * 0.25, 1.0)
        return FloatArray(steps * 3) { index ->
            val time = (offset + index / 3 + 0.5) * 0.25
            when (index % 3) {
                0 -> time / duration
                1 -> time / 600
                else -> (duration - time) / 600
            }.coerceIn(0.0, 1.0).toFloat()
        }
    }

    private fun fft(
        real: DoubleArray,
        imag: DoubleArray,
    ) {
        for (i in 1 until FFT) {
            val j = fftSwapIndices[i]
            if (i < j) {
                val temp = real[i]
                real[i] = real[j]
                real[j] = temp
            }
        }
        for (stage in fftStages) {
            for (start in 0 until FFT step stage.length) {
                for (k in stage.real.indices) {
                    val ur = stage.real[k]
                    val ui = stage.imag[k]
                    val a = start + k
                    val b = a + stage.real.size
                    val vr = real[b] * ur - imag[b] * ui
                    val vi = real[b] * ui + imag[b] * ur
                    real[b] = real[a] - vr
                    imag[b] = imag[a] - vi
                    real[a] += vr
                    imag[a] += vi
                }
            }
        }
    }
}
