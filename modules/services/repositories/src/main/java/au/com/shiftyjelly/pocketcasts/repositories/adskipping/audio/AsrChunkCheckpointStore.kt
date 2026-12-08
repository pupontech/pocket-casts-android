package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSpeechSegment
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream
import okio.HashingSink
import okio.blackholeSink
import okio.buffer

/**
 * Atomic, bounded on-disk checkpoint store for individual ASR transcription chunks.
 *
 * Keyed strictly by downloaded-media fingerprint, ASR model version, and versioned chunk boundaries
 * (never by classifier identity), so resuming after cancellation skips already-decoded chunks and
 * classifier changes reuse the exact same transcription data.
 */
internal class AsrChunkCheckpointStore(
    private val rootDir: File,
    private val maxSessions: Int = DEFAULT_MAX_SESSIONS,
    private val maxTotalBytes: Long = DEFAULT_MAX_TOTAL_BYTES,
) {
    private val activeSessions = ConcurrentHashMap<String, AtomicInteger>()

    data class SessionKey(
        val fingerprint: String,
        val modelVersion: String,
        val durationUs: Long,
        val chunkDurationUs: Long = DownloadedAudioTranscriber.CHUNK_DURATION_US,
        val chunkOverlapUs: Long = DownloadedAudioTranscriber.CHUNK_OVERLAP_US,
        val boundarySchemaVersion: Int = BOUNDARY_SCHEMA_VERSION,
    ) {
        fun directoryName(): String {
            val digest = HashingSink.sha256(blackholeSink())
            digest.buffer().use { out ->
                fun writeStr(value: String) {
                    val bytes = value.toByteArray(Charsets.UTF_8)
                    out.writeInt(bytes.size)
                    out.write(bytes)
                }
                out.writeInt(boundarySchemaVersion)
                writeStr(modelVersion)
                writeStr(fingerprint)
                out.writeLong(durationUs)
                out.writeLong(chunkDurationUs)
                out.writeLong(chunkOverlapUs)
            }
            return "ckpt-v$boundarySchemaVersion-${digest.hash.hex().take(32)}"
        }
    }

    inner class Session internal constructor(
        private val sessionId: String,
        private val sessionDir: File,
    ) : AutoCloseable {
        @Volatile
        private var closed = false

        fun read(chunk: DownloadedAudioTranscriber.ChunkSpec): DownloadedAudioTranscriber.ChunkResult? {
            val file = chunkFile(chunk.index)
            if (!file.isFile || file.length() < MIN_VALID_BYTES) {
                if (file.exists()) file.delete()
                return null
            }
            return try {
                DataInputStream(GZIPInputStream(BufferedInputStream(file.inputStream()))).use { input ->
                    if (input.readInt() != MAGIC || input.readInt() != FORMAT_VERSION) {
                        file.delete()
                        return@use null
                    }
                    val index = input.readInt()
                    val primaryStartUs = input.readLong()
                    val primaryEndUs = input.readLong()
                    val decodeStartUs = input.readLong()
                    val decodeEndUs = input.readLong()
                    if (index != chunk.index ||
                        primaryStartUs != chunk.primaryStartUs ||
                        primaryEndUs != chunk.primaryEndUs ||
                        decodeStartUs != chunk.decodeStartUs ||
                        decodeEndUs != chunk.decodeEndUs
                    ) {
                        file.delete()
                        return@use null
                    }
                    val segmentCount = input.readInt()
                    if (segmentCount < 0 || segmentCount > MAX_SEGMENTS_PER_CHUNK) {
                        file.delete()
                        return@use null
                    }
                    val segments = List(segmentCount) {
                        AdSpeechSegment(
                            startMs = input.readLong(),
                            endMs = input.readLong(),
                            text = input.readUTF(),
                        )
                    }
                    val silenceCount = input.readInt()
                    if (silenceCount < 0 || silenceCount > MAX_SILENCES_PER_CHUNK) {
                        file.delete()
                        return@use null
                    }
                    val silences = List(silenceCount) {
                        val start = input.readLong()
                        val end = input.readLong()
                        start..end
                    }
                    DownloadedAudioTranscriber.ChunkResult(segments, silences)
                }
            } catch (_: Exception) {
                file.delete()
                null
            }
        }

        fun write(chunk: DownloadedAudioTranscriber.ChunkSpec, result: DownloadedAudioTranscriber.ChunkResult) {
            sessionDir.mkdirs()
            val target = chunkFile(chunk.index)
            val staging = File.createTempFile("chunk-${chunk.index}-", ".tmp", sessionDir)
            try {
                DataOutputStream(GZIPOutputStream(BufferedOutputStream(staging.outputStream()))).use { output ->
                    output.writeInt(MAGIC)
                    output.writeInt(FORMAT_VERSION)
                    output.writeInt(chunk.index)
                    output.writeLong(chunk.primaryStartUs)
                    output.writeLong(chunk.primaryEndUs)
                    output.writeLong(chunk.decodeStartUs)
                    output.writeLong(chunk.decodeEndUs)
                    output.writeInt(result.segments.size)
                    for (segment in result.segments) {
                        output.writeLong(segment.startMs)
                        output.writeLong(segment.endMs)
                        output.writeUTF(segment.text.take(1024))
                    }
                    output.writeInt(result.silenceRangesMs.size)
                    for (range in result.silenceRangesMs) {
                        output.writeLong(range.first)
                        output.writeLong(range.last)
                    }
                }
                if (!staging.renameTo(target)) {
                    target.delete()
                    staging.renameTo(target)
                }
                val _ = runCatching { sessionDir.setLastModified(System.currentTimeMillis()) }
            } finally {
                staging.delete()
            }
        }

        /** Removes this session's checkpoints once the full episode transcript is persisted. */
        fun deleteAll() {
            sessionDir.deleteRecursively()
        }

        override fun close() {
            if (closed) return
            closed = true
            releaseSession(sessionId)
        }

        private fun chunkFile(index: Int): File = File(sessionDir, "chunk-$index.gz")
    }

    fun openSession(key: SessionKey): Session {
        val id = key.directoryName()
        activeSessions.compute(id) { _, count ->
            (count ?: AtomicInteger(0)).also { it.incrementAndGet() }
        }
        val dir = File(rootDir, id)
        if (dir.isDirectory) {
            val _ = runCatching { dir.setLastModified(System.currentTimeMillis()) }
        }
        return Session(id, dir)
    }

    /**
     * Enforces [maxSessions] and [maxTotalBytes] across stored checkpoint directories while
     * strictly skipping any session currently held open by an active scan.
     */
    fun pruneInactive() {
        val dirs = rootDir.listFiles()?.filter { it.isDirectory } ?: return
        val inactive = dirs
            .filterNot { isActive(it.name) }
            .sortedByDescending { lastActivityMs(it) }
        val activeBytes = dirs
            .filter { isActive(it.name) }
            .sumOf { directorySizeBytes(it) }
        var keptSessions = dirs.size - inactive.size
        var runningBytes = activeBytes
        for (dir in inactive) {
            val size = directorySizeBytes(dir)
            val overCount = keptSessions >= maxSessions
            val overBytes = runningBytes + size > maxTotalBytes
            if (overCount || overBytes) {
                dir.deleteRecursively()
            } else {
                keptSessions++
                runningBytes += size
            }
        }
    }

    internal fun isActive(sessionId: String): Boolean = (activeSessions[sessionId]?.get() ?: 0) > 0

    private fun releaseSession(sessionId: String) {
        activeSessions.computeIfPresent(sessionId) { _, count ->
            if (count.decrementAndGet() <= 0) null else count
        }
    }

    private fun lastActivityMs(dir: File): Long {
        val newestChild = dir.listFiles()?.maxOfOrNull { it.lastModified() } ?: 0L
        return maxOf(dir.lastModified(), newestChild)
    }

    private fun directorySizeBytes(dir: File): Long = dir.listFiles()?.sumOf { if (it.isFile) it.length() else 0L } ?: 0L

    companion object {
        private const val MAGIC = 0x5043434B // "PCCK"
        private const val FORMAT_VERSION = 1
        const val BOUNDARY_SCHEMA_VERSION = 1
        private const val MIN_VALID_BYTES = 12L
        private const val MAX_SEGMENTS_PER_CHUNK = 100_000
        private const val MAX_SILENCES_PER_CHUNK = 50_000
        const val DEFAULT_MAX_SESSIONS = 8
        const val DEFAULT_MAX_TOTAL_BYTES = 8L * 1024L * 1024L
    }
}
