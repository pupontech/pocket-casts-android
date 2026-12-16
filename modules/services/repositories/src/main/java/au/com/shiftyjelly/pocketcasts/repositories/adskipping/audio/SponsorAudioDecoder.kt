package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/** Decodes compressed audio to 16 kHz mono float32 PCM, streaming chunks directly to inference or disk. */
internal object SponsorAudioDecoder {
    private const val PCM_BUFFER_BYTES = 64 * 1024

    suspend fun decode(
        file: File,
        target: File,
        onProgress: (Int) -> Unit,
        shouldYield: () -> Boolean = { false },
    ): Long {
        val bytes = ByteBuffer.allocate(PCM_BUFFER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        val floats = bytes.asFloatBuffer()
        return BufferedOutputStream(FileOutputStream(target), PCM_BUFFER_BYTES).use { output ->
            decodeStream(
                file = file,
                onDecodeProgress = onProgress,
                shouldYield = shouldYield,
            ) { samples, count ->
                for (start in 0 until count step floats.capacity()) {
                    val length = minOf(count - start, floats.capacity())
                    floats.clear()
                    floats.put(samples, start, length)
                    output.write(bytes.array(), 0, length * Float.SIZE_BYTES)
                }
            }
        }
    }

    suspend fun decodeStream(
        file: File,
        onDecodeProgress: ((Int) -> Unit)? = null,
        shouldYield: () -> Boolean = { false },
        onDurationEstimated: (Double) -> Unit = {},
        onSamples: suspend (FloatArray, Int) -> Unit,
    ): Long {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            extractor.setDataSource(file.absolutePath)
            val track = (0 until extractor.trackCount).firstOrNull {
                extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
            } ?: error("No audio track")
            extractor.selectTrack(track)
            val format = extractor.getTrackFormat(track)
            val durationUs = format.longOr(MediaFormat.KEY_DURATION, 0L)
            if (durationUs > 0L) {
                val estimatedSec = durationUs / 1_000_000.0
                SponsorInference.stepsForDuration(estimatedSec)
                onDurationEstimated(estimatedSec)
            }
            val decoder = MediaCodec.createDecoderByType(checkNotNull(format.getString(MediaFormat.KEY_MIME)))
            codec = decoder
            decoder.configure(format, null, null, 0)
            decoder.start()
            val resampler = DownloadedAudioTranscriber.MonoFloatResampler(
                format.intOr(MediaFormat.KEY_CHANNEL_COUNT, 1),
                format.intOr(MediaFormat.KEY_SAMPLE_RATE, 16000),
                AudioFormat.ENCODING_PCM_16BIT,
            )
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            var total = 0L
            var lastPercent = -1
            var lastOutputNs = System.nanoTime()
            while (!outputDone) {
                currentCoroutineContext().ensureActive()
                if (shouldYield()) throw CancellationException("SponsorSkipperNet decode yielded")
                check(System.nanoTime() - lastOutputNs < 30_000_000_000L) { "Audio decoder stalled" }
                if (!inputDone) {
                    val index = decoder.dequeueInputBuffer(5_000)
                    if (index >= 0) {
                        val buffer = checkNotNull(decoder.getInputBuffer(index))
                        val size = extractor.readSampleData(buffer, 0)
                        if (size < 0) {
                            decoder.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            decoder.queueInputBuffer(index, 0, size, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }
                when (val index = decoder.dequeueOutputBuffer(info, 5_000)) {
                    MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val decoded = decoder.outputFormat
                        resampler.configure(
                            decoded.intOr(MediaFormat.KEY_CHANNEL_COUNT, 1),
                            decoded.intOr(MediaFormat.KEY_SAMPLE_RATE, 16000),
                            decoded.intOr(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT),
                        )
                    }

                    else -> {
                        if (index >= 0) {
                            lastOutputNs = System.nanoTime()
                            var sampleCount = 0
                            try {
                                if (info.size > 0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0) {
                                    val buffer = checkNotNull(decoder.getOutputBuffer(index))
                                    buffer.position(info.offset)
                                    buffer.limit(info.offset + info.size)
                                    sampleCount = resampler.consume(buffer.slice().order(ByteOrder.LITTLE_ENDIAN))
                                    total += sampleCount
                                    if (onDecodeProgress != null && durationUs > 0) {
                                        val percent = (info.presentationTimeUs * 20 / durationUs).toInt().coerceIn(0, 20)
                                        if (percent != lastPercent) {
                                            lastPercent = percent
                                            onDecodeProgress(percent)
                                        }
                                    }
                                }
                                outputDone = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                            } finally {
                                decoder.releaseOutputBuffer(index, false)
                            }
                            if (sampleCount > 0) {
                                onSamples(resampler.buffer, sampleCount)
                                lastOutputNs = System.nanoTime()
                            }
                        }
                    }
                }
            }
            check(total >= 400) { "Audio is too short" }
            return total
        } finally {
            codec?.let {
                runCatching { it.stop() }
                it.release()
            }
            extractor.release()
        }
    }

    private fun MediaFormat.intOr(
        key: String,
        fallback: Int,
    ) = if (containsKey(key)) getInteger(key) else fallback

    private fun MediaFormat.longOr(
        key: String,
        fallback: Long,
    ) = if (containsKey(key)) getLong(key) else fallback
}
