package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSpeechSegment
import java.io.File
import java.io.FileDescriptor
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer

/** Runs Vosk on a downloaded media file without sending audio off-device. */
object DownloadedAudioTranscriber {
    private const val TARGET_SAMPLE_RATE = 16_000
    private const val INPUT_TIMEOUT_US = 10_000L
    private const val OUTPUT_TIMEOUT_US = 10_000L
    private const val MAX_OUTPUT_BUFFER_BYTES = 1_048_576
    private const val PARTIAL_EMIT_INTERVAL_US = 45_000_000L

    private val modelLock = Any()
    private var cachedModelPath: String? = null
    private var cachedModel: Model? = null

    private fun obtainModel(modelDir: File): Model = synchronized(modelLock) {
        val path = modelDir.absolutePath
        val existing = cachedModel
        if (existing != null && cachedModelPath == path) {
            return existing
        }
        runCatching { existing?.close() }
        val loaded = Model(path)
        cachedModelPath = path
        cachedModel = loaded
        loaded
    }

    /** [modelDir] must be an unpacked Vosk model directory provisioned by the app. */
    suspend fun transcribe(
        source: FileDescriptor,
        modelDir: File,
        onProgress: (Int) -> Unit = {},
        onPartialSegments: (List<AdSpeechSegment>) -> Unit = {},
    ): List<AdSpeechSegment> = withContext(Dispatchers.IO) {
        require(modelDir.isDirectory) { "Vosk model directory is unavailable" }

        val output = mutableListOf<AdSpeechSegment>()
        val model = obtainModel(modelDir)
        Recognizer(model, TARGET_SAMPLE_RATE.toFloat()).use { recognizer ->
            recognizer.setWords(true)
            decode(source, recognizer, output, onProgress, onPartialSegments)
        }
        onProgress(100)
        output
            .filter { it.endMs > it.startMs && it.text.isNotBlank() }
            .sortedBy { it.startMs }
    }

    private suspend fun decode(
        source: FileDescriptor,
        recognizer: Recognizer,
        output: MutableList<AdSpeechSegment>,
        onProgress: (Int) -> Unit,
        onPartialSegments: (List<AdSpeechSegment>) -> Unit,
    ) {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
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
            val resampler = MonoPcmResampler(decodedChannels, decodedSampleRate, pcmEncoding)

            while (!outputEnded) {
                coroutineContext.ensureActive()
                if (!inputEnded) {
                    val inputIndex = codec.dequeueInputBuffer(INPUT_TIMEOUT_US)
                    if (inputIndex >= 0) {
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

                val outputIndex = codec.dequeueOutputBuffer(info, OUTPUT_TIMEOUT_US)
                when {
                    outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val format = codec.outputFormat
                        decodedSampleRate = format.intOr(MediaFormat.KEY_SAMPLE_RATE, decodedSampleRate)
                        decodedChannels = format.intOr(MediaFormat.KEY_CHANNEL_COUNT, decodedChannels)
                        pcmEncoding = format.intOr(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
                        resampler.configure(decodedChannels, decodedSampleRate, pcmEncoding)
                    }

                    outputIndex >= 0 -> {
                        if (info.size > MAX_OUTPUT_BUFFER_BYTES) {
                            throw IllegalStateException("Decoder returned an unexpectedly large audio buffer")
                        }
                        val buffer = codec.getOutputBuffer(outputIndex)
                        if (buffer != null && info.size > 0) {
                            if (firstOutputTimeUs == null) firstOutputTimeUs = info.presentationTimeUs
                            buffer.position(info.offset)
                            buffer.limit(info.offset + info.size)
                            val pcm16 = resampler.consume(buffer.slice())
                            if (pcm16.isNotEmpty() && recognizer.acceptWaveForm(pcm16, pcm16.size)) {
                                appendWords(recognizer.result, output, firstOutputTimeUs / 1000L)
                            }
                            if (info.presentationTimeUs >= nextPartialEmitUs && output.size > lastEmittedWordCount) {
                                nextPartialEmitUs = info.presentationTimeUs + PARTIAL_EMIT_INTERVAL_US
                                lastEmittedWordCount = output.size
                                onPartialSegments(output.toList())
                            }
                        }
                        outputEnded = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                        codec.releaseOutputBuffer(outputIndex, false)
                    }
                }
            }
            appendWords(recognizer.finalResult, output, (firstOutputTimeUs ?: 0L) / 1000L)
        } finally {
            runCatching { codec?.stop() }
            codec?.release()
            extractor.release()
        }
    }

    /** Fast stateful mono resampler keeping source phase across MediaCodec output buffers. */
    private class MonoPcmResampler(
        private var channels: Int,
        private var sampleRate: Int,
        private var encoding: Int,
    ) {
        private var phase = 0L
        private var previousSample = 0
        private var hasPrevious = false

        fun configure(channels: Int, sampleRate: Int, encoding: Int) {
            require(channels > 0 && sampleRate > 0)
            this.channels = channels
            this.sampleRate = sampleRate
            this.encoding = encoding
        }

        fun consume(input: ByteBuffer): ShortArray {
            val bytesPerSample = when (encoding) {
                AudioFormat.ENCODING_PCM_8BIT -> 1
                AudioFormat.ENCODING_PCM_16BIT -> 2
                AudioFormat.ENCODING_PCM_FLOAT -> 4
                else -> error("Unsupported decoded PCM format")
            }
            val frames = input.remaining() / (channels * bytesPerSample)
            if (frames <= 0) return ShortArray(0)
            val capacity = ((frames.toLong() * TARGET_SAMPLE_RATE + sampleRate - 1) / sampleRate).toInt() + 2
            var output = ShortArray(capacity)
            input.order(ByteOrder.nativeOrder())
            var count = 0

            if (encoding == AudioFormat.ENCODING_PCM_16BIT) {
                val shortBuf = input.asShortBuffer()
                if (channels == 1 && sampleRate == TARGET_SAMPLE_RATE) {
                    val direct = ShortArray(frames)
                    shortBuf.get(direct)
                    return direct
                }
                for (frame in 0 until frames) {
                    val current = if (channels == 1) {
                        shortBuf.get().toInt()
                    } else if (channels == 2) {
                        (shortBuf.get().toInt() + shortBuf.get().toInt()) shr 1
                    } else {
                        var sum = 0
                        repeat(channels) { sum += shortBuf.get().toInt() }
                        sum / channels
                    }
                    if (hasPrevious) {
                        while (phase < TARGET_SAMPLE_RATE) {
                            val interp = previousSample + (((current - previousSample) * phase) / TARGET_SAMPLE_RATE).toInt()
                            if (count >= output.size) output = output.copyOf(output.size * 2)
                            output[count++] = interp.coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
                            phase += sampleRate
                        }
                        phase -= TARGET_SAMPLE_RATE
                    }
                    previousSample = current
                    hasPrevious = true
                }
                return if (count == output.size) output else output.copyOf(count)
            }

            repeat(frames) {
                var sum = 0f
                repeat(channels) {
                    sum += when (encoding) {
                        AudioFormat.ENCODING_PCM_8BIT -> ((input.get().toInt() and 0xff) - 128) / 128f
                        else -> input.float
                    }
                }
                val current = ((sum / channels).coerceIn(-1f, 1f) * Short.MAX_VALUE).toInt()
                if (hasPrevious) {
                    while (phase < TARGET_SAMPLE_RATE) {
                        val interp = previousSample + (((current - previousSample) * phase) / TARGET_SAMPLE_RATE).toInt()
                        if (count >= output.size) output = output.copyOf(output.size * 2)
                        output[count++] = interp.coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
                        phase += sampleRate
                    }
                    phase -= TARGET_SAMPLE_RATE
                }
                previousSample = current
                hasPrevious = true
            }
            return if (count == output.size) output else output.copyOf(count)
        }
    }

    private fun appendWords(json: String, output: MutableList<AdSpeechSegment>, timelineOffsetMs: Long) {
        val result = JSONObject(json).optJSONArray("result") ?: return
        for (index in 0 until result.length()) {
            val word = result.optJSONObject(index) ?: continue
            val text = word.optString("word").trim()
            if (text.isEmpty()) continue
            val start = (word.optDouble("start", -1.0) * 1000).toLong()
            val end = (word.optDouble("end", -1.0) * 1000).toLong()
            if (start >= 0 && end > start) {
                output += AdSpeechSegment(start + timelineOffsetMs, end + timelineOffsetMs, text)
            }
        }
    }

    private fun MediaFormat.intOr(key: String, fallback: Int): Int = if (containsKey(key)) getInteger(key) else fallback
}
