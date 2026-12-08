package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve.SponsorSieveClassifier
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import okio.HashingSink
import okio.blackholeSink
import okio.buffer

internal fun classifierIdentity(config: LlmConfig): String = when {
    SponsorSieveClassifier.enabled -> SponsorSieveClassifier.VERSION
    config.isConfigured -> "${config.provider.name}\u0000${config.resolvedBaseUrl}\u0000${config.resolvedModel}"
    else -> "local"
}

internal fun transcriptCacheKey(
    episodeUuid: String,
    segments: List<AdSpeechSegment>,
    config: LlmConfig,
    chapterBoundariesMs: List<Long> = emptyList(),
    excludedRangesMs: List<LongRange> = emptyList(),
): String {
    val digest = HashingSink.sha256(blackholeSink())
    digest.buffer().use { output ->
        fun writeString(value: String) {
            val bytes = value.toByteArray(Charsets.UTF_8)
            output.writeInt(bytes.size)
            output.write(bytes)
        }
        writeString(episodeUuid)
        writeString(classifierIdentity(config))
        for (segment in segments) {
            output.writeLong(segment.startMs)
            output.writeLong(segment.endMs)
            writeString(segment.text)
        }
    }
    val chapterContext = sponsorSieveCacheContext(chapterBoundariesMs, excludedRangesMs)
    return "transcript-v2-${digest.hash.hex()}$chapterContext"
}

internal fun sponsorSieveCacheContext(chapterBoundariesMs: List<Long>, excludedRangesMs: List<LongRange>): String {
    if (!SponsorSieveClassifier.enabled) return ""
    val snapBoundaries = if (SponsorSieveClassifier.isDimensity1080Tuned) chapterBoundariesMs else emptyList()
    if (snapBoundaries.isEmpty() && excludedRangesMs.isEmpty()) return ""

    val digest = HashingSink.sha256(blackholeSink())
    digest.buffer().use { output ->
        output.writeInt(snapBoundaries.size)
        snapBoundaries.forEach { output.writeLong(it) }
        output.writeInt(excludedRangesMs.size)
        excludedRangesMs.forEach {
            output.writeLong(it.first)
            output.writeLong(it.last)
        }
    }
    return "-${digest.hash.hex()}"
}

internal class TranscriptClassificationCache(private val directory: File, private val maxEntries: Int) {
    private val active = ConcurrentHashMap<String, CompletableDeferred<List<AdSkipInterval>?>>()
    private val writeCount = AtomicInteger(0)

    suspend fun getOrClassify(key: String, classify: suspend () -> List<AdSkipInterval>?): List<AdSkipInterval>? {
        val entry = File(directory, key)
        while (true) {
            val result = CompletableDeferred<List<AdSkipInterval>?>()
            val existing = active.putIfAbsent(key, result)
            if (existing != null) {
                try {
                    return existing.await()
                } catch (_: CancellationException) {
                    currentCoroutineContext().ensureActive()
                    // The owner was cancelled. Allow a surviving caller to take over.
                    active.remove(key, existing)
                    continue
                }
            }
            try {
                val intervals = AdSkipCache.read(entry)?.also {
                    val _ = runCatching { entry.setLastModified(System.currentTimeMillis()) }
                } ?: classify()?.also {
                    AdSkipCache.write(entry, it)
                    if (writeCount.incrementAndGet() % PRUNE_INTERVAL == 0) {
                        AdSkipCache.prune(directory, maxEntries)
                    }
                }
                result.complete(intervals)
                return intervals
            } catch (error: Throwable) {
                result.completeExceptionally(error)
                throw error
            } finally {
                active.remove(key, result)
            }
        }
    }

    private companion object {
        const val PRUNE_INTERVAL = 16
    }
}

/**
 * Compact gzipped LRU cache of raw on-device ASR [DownloadedAudioTranscriber.TranscriptionResult]s
 * (~50-100 KB per hour of speech). Kept separate from interval classification so toggling/changing
 * LLM providers or recovering from an offline LLM failure re-classifies in ~1 s without re-running ASR.
 */
internal object AsrTranscriptCache {
    private const val MAGIC = 0x50434153 // "PCAS"
    private const val FORMAT_VERSION = 1

    fun read(entry: File): DownloadedAudioTranscriber.TranscriptionResult? {
        if (!entry.isFile || entry.length() < 12) return null
        return try {
            DataInputStream(GZIPInputStream(BufferedInputStream(entry.inputStream()))).use { input ->
                if (input.readInt() != MAGIC || input.readInt() != FORMAT_VERSION) return@use null
                val segmentCount = input.readInt()
                if (segmentCount < 0 || segmentCount > 250_000) return@use null
                val segments = List(segmentCount) {
                    AdSpeechSegment(
                        startMs = input.readLong(),
                        endMs = input.readLong(),
                        text = input.readUTF(),
                    )
                }
                val silenceCount = input.readInt()
                if (silenceCount < 0 || silenceCount > 100_000) return@use null
                val silences = List(silenceCount) {
                    val start = input.readLong()
                    val end = input.readLong()
                    start..end
                }
                DownloadedAudioTranscriber.TranscriptionResult(segments, silences)
            }
        } catch (_: Exception) {
            null
        }
    }

    fun write(entry: File, transcript: DownloadedAudioTranscriber.TranscriptionResult) {
        val directory = requireNotNull(entry.parentFile)
        directory.mkdirs()
        val staging = File.createTempFile("asr", ".tmp", directory)
        try {
            DataOutputStream(GZIPOutputStream(BufferedOutputStream(staging.outputStream()))).use { output ->
                output.writeInt(MAGIC)
                output.writeInt(FORMAT_VERSION)
                output.writeInt(transcript.segments.size)
                for (segment in transcript.segments) {
                    output.writeLong(segment.startMs)
                    output.writeLong(segment.endMs)
                    output.writeUTF(segment.text.take(1024))
                }
                output.writeInt(transcript.silenceRangesMs.size)
                for (range in transcript.silenceRangesMs) {
                    output.writeLong(range.first)
                    output.writeLong(range.last)
                }
            }
            if (!staging.renameTo(entry)) {
                entry.delete()
                staging.renameTo(entry)
            }
        } finally {
            staging.delete()
        }
    }
}
