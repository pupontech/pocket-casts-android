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
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLongArray
import kotlin.coroutines.coroutineContext
import kotlin.math.abs
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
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
    private const val PARTIAL_LOOKBACK_MS = 3 * 60 * 1000L
    private const val MIN_CHUNKED_DURATION_US = 5 * 60 * 1_000_000L
    private const val CHUNK_DURATION_US = 10 * 60 * 1_000_000L
    private const val CHUNK_OVERLAP_US = 15 * 1_000_000L
    private const val CHUNK_PROGRESS_STEP_US = 10 * 1_000_000L
    private const val MAX_CONCURRENT_CHUNKS = 3
    private const val IDLE_UNLOAD_TIMEOUT_MS = 60_000L

    /** [segments] are ordered by start time; [silenceRangesMs] are low-energy pauses snap-able ad edges. */
    data class TranscriptionResult(
        val segments: List<AdSpeechSegment>,
        val silenceRangesMs: List<LongRange>,
    )

    private data class ChunkResult(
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

    private val decoderBudget = DecoderBudget(MAX_CONCURRENT_CHUNKS)
    private val modelLock = Any()
    private var cachedModelPath: String? = null
    private var cachedModel: Model? = null
    private val activeRefs = AtomicInteger(0)
    private val unloadScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    @Volatile
    private var unloadJob: Job? = null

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

    /** Reclaims the cached native Vosk model (~150 MB). Safe to call any time; reloads lazily on next scan. */
    fun releaseCachedModel() {
        synchronized(modelLock) {
            if (activeRefs.get() > 0) return
            runCatching { cachedModel?.close() }
            cachedModel = null
            cachedModelPath = null
        }
    }

    private fun onTranscribeStarted() {
        activeRefs.incrementAndGet()
        unloadJob?.cancel()
    }

    private fun onTranscribeFinished() {
        if (activeRefs.decrementAndGet() == 0) {
            unloadJob = unloadScope.launch {
                delay(IDLE_UNLOAD_TIMEOUT_MS)
                if (activeRefs.get() == 0) releaseCachedModel()
            }
        }
    }

    /**
     * Backwards-compatible single-stream entry point for callers that already hold a [FileDescriptor].
     * Short files (< 5 minutes) are also routed through this path from [transcribe].
     */
    suspend fun transcribe(
        source: FileDescriptor,
        modelDir: File,
        onProgress: (Int) -> Unit = {},
        onPartialSegments: (List<AdSpeechSegment>) -> Unit = {},
    ): List<AdSpeechSegment> = withContext(Dispatchers.IO) {
        require(modelDir.isDirectory) { "Vosk model directory is unavailable" }
        onTranscribeStarted()
        try {
            val model = obtainModel(modelDir)
            decoderBudget.withDecoder(background = false) {
                transcribeSingleStream(source, model, onProgress) { segments, _ ->
                    onPartialSegments(segments)
                }.segments
            }
        } finally {
            onTranscribeFinished()
        }
    }

    /**
     * Transcribes a downloaded episode file. Long files are split into overlapping chunks decoded in
     * playhead-first order with up to [MAX_CONCURRENT_CHUNKS] concurrent workers sharing one Vosk model.
     */
    suspend fun transcribe(
        file: File,
        modelDir: File,
        startHintMs: Long = 0L,
        background: Boolean = false,
        onProgress: (Int) -> Unit = {},
        onPartialSegments: (segments: List<AdSpeechSegment>, silenceRangesMs: List<LongRange>) -> Unit = { _, _ -> },
    ): TranscriptionResult = withContext(Dispatchers.IO) {
        require(modelDir.isDirectory) { "Vosk model directory is unavailable" }
        require(file.isFile && file.canRead()) { "Episode file is unavailable" }

        val durationUs = probeDurationUs(file)
        onTranscribeStarted()
        try {
            val model = obtainModel(modelDir)
            if (durationUs < MIN_CHUNKED_DURATION_US) {
                return@withContext decoderBudget.withDecoder(background) {
                    file.inputStream().use { input -> transcribeSingleStream(input.fd, model, onProgress, onPartialSegments) }
                }
            }
            return@withContext transcribeChunked(
                file = file,
                model = model,
                startHintMs = startHintMs,
                durationUs = durationUs,
                background = background,
                onProgress = onProgress,
                onPartialSegments = onPartialSegments,
            )
        } finally {
            onTranscribeFinished()
        }
    }

    private suspend fun transcribeSingleStream(
        source: FileDescriptor,
        model: Model,
        onProgress: (Int) -> Unit,
        onPartialSegments: (List<AdSpeechSegment>, List<LongRange>) -> Unit,
    ): TranscriptionResult {
        val output = mutableListOf<AdSpeechSegment>()
        val silenceRanges = mutableListOf<LongRange>()
        Recognizer(model, TARGET_SAMPLE_RATE.toFloat()).use { recognizer ->
            recognizer.setWords(true)
            decode(source, recognizer, output, silenceRanges, onProgress, onPartialSegments)
        }
        onProgress(100)
        return TranscriptionResult(
            segments = output
                .filter { it.endMs > it.startMs && it.text.isNotBlank() }
                .sortedBy { it.startMs },
            silenceRangesMs = silenceRanges.sortedBy { it.first },
        )
    }

    private suspend fun transcribeChunked(
        file: File,
        model: Model,
        startHintMs: Long,
        durationUs: Long,
        background: Boolean,
        onProgress: (Int) -> Unit,
        onPartialSegments: (List<AdSpeechSegment>, List<LongRange>) -> Unit,
    ): TranscriptionResult = coroutineScope {
        val chunks = buildChunks(durationUs)
        val order = playheadFirstOrder(chunks, startHintMs)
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
            val percent = ((totalUs * 100L) / durationUs).toInt().coerceIn(0, 99)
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
                val partialSilence = chunks
                    .asSequence()
                    .filter { it.index in completed && it.primaryEndMs > windowStartMs && it.primaryStartUs / 1000L < windowEndMs }
                    .flatMap { silenceByChunk[it.index].orEmpty().asSequence() }
                    .filter { it.last >= windowStartMs && it.first <= windowEndMs }
                    .sortedBy { it.first }
                    .toList()
                if (partialSegments.isNotEmpty()) {
                    onPartialSegments(partialSegments, partialSilence)
                }
            }
        }

        val next = AtomicInteger()
        List(minOf(MAX_CONCURRENT_CHUNKS, order.size)) {
            async(Dispatchers.IO) {
                while (true) {
                    val slot = next.getAndIncrement()
                    if (slot >= order.size) break
                    val index = order[slot]
                    val chunk = chunks[index]
                    val result = decoderBudget.withDecoder(background) {
                        decodeChunk(
                            file = file,
                            model = model,
                            decodeStartUs = chunk.decodeStartUs,
                            decodeEndUs = chunk.decodeEndUs,
                            primaryStartUs = chunk.primaryStartUs,
                            primaryEndUs = chunk.primaryEndUs,
                            isLastChunk = index == chunks.lastIndex,
                            onDecodedPrimaryUs = { decodedUs -> reportChunkProgress(index, decodedUs) },
                        )
                    }
                    segmentsByChunk[index] = result.segments
                    silenceByChunk[index] = result.silenceRangesMs
                    completed += index
                    reportChunkProgress(index, chunk.primaryEndUs - chunk.primaryStartUs)
                    emitPartial(chunk)
                }
            }
        }.awaitAll()

        val segments = chunks.flatMap { segmentsByChunk[it.index].orEmpty() }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        val silenceRangesMs = chunks.flatMap { silenceByChunk[it.index].orEmpty() }
            .sortedBy { it.first }
        onProgress(100)
        TranscriptionResult(segments, silenceRangesMs)
    }

    internal fun buildChunks(durationUs: Long): List<ChunkSpec> {
        val count = ((durationUs + CHUNK_DURATION_US - 1) / CHUNK_DURATION_US).toInt().coerceAtLeast(1)
        return List(count) { index ->
            val primaryStartUs = index * CHUNK_DURATION_US
            val primaryEndUs = minOf((index + 1) * CHUNK_DURATION_US, durationUs)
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

    private suspend fun decodeChunk(
        file: File,
        model: Model,
        decodeStartUs: Long,
        decodeEndUs: Long,
        primaryStartUs: Long,
        primaryEndUs: Long,
        isLastChunk: Boolean,
        onDecodedPrimaryUs: (Long) -> Unit,
    ): ChunkResult {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        val segments = mutableListOf<AdSpeechSegment>()
        val silenceRanges = mutableListOf<LongRange>()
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
            extractor.seekTo(decodeStartUs, MediaExtractor.SEEK_TO_CLOSEST_SYNC)

            val primaryLengthUs = (primaryEndUs - primaryStartUs).coerceAtLeast(0L)
            val keepRangeMs = (primaryStartUs / 1000L)..(if (isLastChunk) Long.MAX_VALUE else (primaryEndUs / 1000L - 1))
            Recognizer(model, TARGET_SAMPLE_RATE.toFloat()).use { recognizer ->
                recognizer.setWords(true)
                val info = MediaCodec.BufferInfo()
                var inputEnded = false
                var outputEnded = false
                var decodedSampleRate = inputFormat.intOr(MediaFormat.KEY_SAMPLE_RATE, TARGET_SAMPLE_RATE)
                var decodedChannels = inputFormat.intOr(MediaFormat.KEY_CHANNEL_COUNT, 1)
                var pcmEncoding = AudioFormat.ENCODING_PCM_16BIT
                var firstOutputTimeUs: Long? = null
                var lastProgressReportedUs = 0L
                val resampler = MonoPcmResampler(decodedChannels, decodedSampleRate, pcmEncoding)
                var silenceDetector: SilenceDetector? = null

                while (!outputEnded) {
                    coroutineContext.ensureActive()
                    if (!inputEnded) {
                        val inputIndex = codec.dequeueInputBuffer(INPUT_TIMEOUT_US)
                        if (inputIndex >= 0) {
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
                                if (firstOutputTimeUs == null) {
                                    firstOutputTimeUs = info.presentationTimeUs
                                    silenceDetector = SilenceDetector(firstOutputTimeUs / 1000L)
                                }
                                buffer.position(info.offset)
                                buffer.limit(info.offset + info.size)
                                val pcm16 = resampler.consume(buffer.slice())
                                silenceDetector?.accept(pcm16)
                                if (pcm16.isNotEmpty() && recognizer.acceptWaveForm(pcm16, pcm16.size)) {
                                    appendWords(recognizer.result, segments, firstOutputTimeUs / 1000L, keepRangeMs)
                                }
                            }
                            outputEnded = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                            codec.releaseOutputBuffer(outputIndex, false)
                        }
                    }
                }
                appendWords(recognizer.finalResult, segments, (firstOutputTimeUs ?: decodeStartUs) / 1000L, keepRangeMs)
                silenceRanges += silenceDetector?.finish().orEmpty()
            }
        } finally {
            runCatching { codec?.stop() }
            codec?.release()
            extractor.release()
        }
        return ChunkResult(segments, silenceRanges)
    }

    private suspend fun decode(
        source: FileDescriptor,
        recognizer: Recognizer,
        output: MutableList<AdSpeechSegment>,
        silenceOutput: MutableList<LongRange>,
        onProgress: (Int) -> Unit,
        onPartialSegments: (List<AdSpeechSegment>, List<LongRange>) -> Unit,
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
            var silenceDetector: SilenceDetector? = null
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
                            if (firstOutputTimeUs == null) {
                                firstOutputTimeUs = info.presentationTimeUs
                                silenceDetector = SilenceDetector(firstOutputTimeUs / 1000L)
                            }
                            buffer.position(info.offset)
                            buffer.limit(info.offset + info.size)
                            val pcm16 = resampler.consume(buffer.slice())
                            silenceDetector?.accept(pcm16)
                            if (pcm16.isNotEmpty() && recognizer.acceptWaveForm(pcm16, pcm16.size)) {
                                appendWords(recognizer.result, output, firstOutputTimeUs / 1000L)
                            }
                            if (info.presentationTimeUs >= nextPartialEmitUs && output.size > lastEmittedWordCount) {
                                nextPartialEmitUs = info.presentationTimeUs + PARTIAL_EMIT_INTERVAL_US
                                lastEmittedWordCount = output.size
                                val windowStartMs = info.presentationTimeUs / 1000L - PARTIAL_LOOKBACK_MS
                                onPartialSegments(
                                    output.filter { it.startMs >= windowStartMs },
                                    silenceDetector?.snapshot(windowStartMs).orEmpty(),
                                )
                            }
                        }
                        outputEnded = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                        codec.releaseOutputBuffer(outputIndex, false)
                    }
                }
            }
            appendWords(recognizer.finalResult, output, (firstOutputTimeUs ?: 0L) / 1000L)
            silenceOutput += silenceDetector?.finish().orEmpty()
        } finally {
            runCatching { codec?.stop() }
            codec?.release()
            extractor.release()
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

    private fun appendWords(
        json: String,
        output: MutableList<AdSpeechSegment>,
        timelineOffsetMs: Long,
        keepRangeMs: LongRange? = null,
    ) {
        val result = JSONObject(json).optJSONArray("result") ?: return
        for (index in 0 until result.length()) {
            val word = result.optJSONObject(index) ?: continue
            val text = word.optString("word").trim()
            if (text.isEmpty()) continue
            val start = (word.optDouble("start", -1.0) * 1000).toLong()
            val end = (word.optDouble("end", -1.0) * 1000).toLong()
            if (start < 0 || end <= start) continue
            val absStart = start + timelineOffsetMs
            val absEnd = end + timelineOffsetMs
            if (keepRangeMs != null && absStart !in keepRangeMs) continue
            output += AdSpeechSegment(absStart, absEnd, text)
        }
    }

    private fun MediaFormat.intOr(key: String, fallback: Int): Int = if (containsKey(key)) getInteger(key) else fallback
}

/** Detects contiguous low-energy (silence) runs in 16 kHz mono PCM across buffers. */
internal class SilenceDetector(private val timelineOffsetMs: Long) {
    private val window = IntArray(WINDOW_SAMPLES)
    private var count = 0
    private var windowIndex = 0
    private var silentRunStartWindow: Int? = null
    private val ranges = mutableListOf<LongRange>()

    fun accept(samples: ShortArray) {
        for (sample in samples) {
            window[count++] = abs(sample.toInt())
            if (count == WINDOW_SAMPLES) flushWindow()
        }
    }

    fun snapshot(minEndMs: Long): List<LongRange> = ranges.filter { it.last >= minEndMs }

    fun finish(): List<LongRange> {
        closeSilentRun(windowIndex)
        return ranges.toList()
    }

    private fun flushWindow() {
        val mean = window.sum() / WINDOW_SAMPLES
        if (mean < SILENCE_AMPLITUDE_THRESHOLD) {
            if (silentRunStartWindow == null) silentRunStartWindow = windowIndex
        } else {
            closeSilentRun(windowIndex)
        }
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
        const val WINDOW_MS = 100L
    }
}
