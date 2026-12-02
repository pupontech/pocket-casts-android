package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import java.io.File
import java.util.concurrent.ConcurrentHashMap
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import okio.HashingSink
import okio.blackholeSink
import okio.buffer

internal fun classifierIdentity(config: LlmConfig): String = if (config.isConfigured) "${config.provider.name}\u0000${config.resolvedBaseUrl}\u0000${config.resolvedModel}" else "local"

internal fun transcriptCacheKey(episodeUuid: String, segments: List<AdSpeechSegment>, config: LlmConfig): String {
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
    return "transcript-v1-${digest.hash.hex()}"
}

internal class TranscriptClassificationCache(private val directory: File, private val maxEntries: Int) {
    private val active = ConcurrentHashMap<String, CompletableDeferred<List<AdSkipInterval>?>>()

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
                val intervals = AdSkipCache.read(entry)?.also { entry.setLastModified(System.currentTimeMillis()) } ?: classify()?.also {
                    AdSkipCache.write(entry, it)
                    AdSkipCache.prune(directory, maxEntries)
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
}
