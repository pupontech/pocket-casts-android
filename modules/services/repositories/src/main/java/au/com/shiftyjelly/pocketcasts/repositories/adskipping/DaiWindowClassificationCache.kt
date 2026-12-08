package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.security.MessageDigest

/** Disk-backed LRU cache for classifications of individual dynamically inserted audio windows. */
class DaiWindowClassificationCache(
    private val directory: File,
    private val maxEntries: Int = DEFAULT_MAX_ENTRIES,
) {
    init {
        require(maxEntries > 0) { "maxEntries must be positive" }
    }

    @Synchronized
    fun get(
        fileFingerprint: String,
        windowStartMs: Long,
        windowEndMs: Long,
        asrModelVersionId: String,
        classifierIdentity: String,
    ): List<AdSkipInterval>? {
        val entry = entryFile(fileFingerprint, windowStartMs, windowEndMs, asrModelVersionId, classifierIdentity)
        if (!entry.isFile) return null
        val intervals = try {
            DataInputStream(BufferedInputStream(entry.inputStream())).use { input ->
                require(input.readInt() == MAGIC) { "Invalid DAI cache magic" }
                val version = input.readInt()
                require(version in 1..FORMAT_VERSION) { "Unsupported DAI cache version" }
                val count = input.readInt()
                require(count in 0..MAX_INTERVALS) { "Invalid interval count" }
                List(count) {
                    val startMs = input.readLong()
                    val endMs = input.readLong()
                    val hasReturnCue = input.readBoolean()
                    val playbackAction = if (version >= 2) {
                        val ordinal = input.readInt()
                        AdPlaybackAction.entries.getOrNull(ordinal)
                            ?: throw IllegalArgumentException("Invalid cached playbackAction")
                    } else {
                        AdPlaybackAction.AUTO_ELIGIBLE
                    }
                    require(startMs >= 0 && endMs > startMs) { "Invalid cached interval" }
                    AdSkipInterval(startMs, endMs, hasReturnCue, playbackAction)
                }.also { require(input.read() == -1) { "Unexpected trailing cache data" } }
            }
        } catch (_: Exception) {
            entry.delete()
            return null
        }
        entry.setLastModified(System.currentTimeMillis())
        return intervals
    }

    @Synchronized
    fun put(
        fileFingerprint: String,
        windowStartMs: Long,
        windowEndMs: Long,
        asrModelVersionId: String,
        classifierIdentity: String,
        intervals: List<AdSkipInterval>,
    ) {
        require(windowStartMs >= 0 && windowEndMs > windowStartMs) { "Invalid DAI window" }
        require(intervals.size <= MAX_INTERVALS) { "Too many intervals" }
        if (!directory.exists() && !directory.mkdirs()) return
        val entry = entryFile(fileFingerprint, windowStartMs, windowEndMs, asrModelVersionId, classifierIdentity)
        val temporary = File(directory, "${entry.name}.tmp")
        try {
            DataOutputStream(BufferedOutputStream(temporary.outputStream())).use { output ->
                output.writeInt(MAGIC)
                output.writeInt(FORMAT_VERSION)
                output.writeInt(intervals.size)
                intervals.forEach { interval ->
                    output.writeLong(interval.startMs)
                    output.writeLong(interval.endMs)
                    output.writeBoolean(interval.hasReturnCue)
                    output.writeInt(interval.playbackAction.ordinal)
                }
            }
            if (!temporary.renameTo(entry)) {
                // Replacing an existing file is not atomic on every supported filesystem.
                if (entry.exists() && !entry.delete()) return
                if (!temporary.renameTo(entry)) return
            }
            prune()
        } finally {
            temporary.delete()
        }
    }

    @Synchronized
    fun prune() {
        directory.listFiles { file -> file.isFile && file.name.endsWith(ENTRY_SUFFIX) }
            .orEmpty()
            .sortedByDescending(File::lastModified)
            .drop(maxEntries)
            .forEach(File::delete)
    }

    private fun entryFile(
        fileFingerprint: String,
        windowStartMs: Long,
        windowEndMs: Long,
        asrModelVersionId: String,
        classifierIdentity: String,
    ): File {
        val key = listOf(
            fileFingerprint,
            windowStartMs.toString(),
            windowEndMs.toString(),
            asrModelVersionId,
            classifierIdentity,
        ).joinToString("\u0000")
        val digest = MessageDigest.getInstance("SHA-256").digest(key.toByteArray(Charsets.UTF_8))
        val filename = digest.joinToString("") { "%02x".format(it) } + ENTRY_SUFFIX
        return File(directory, filename)
    }

    private companion object {
        const val MAGIC = 0x44414943 // DAIC
        const val FORMAT_VERSION = 2
        const val MAX_INTERVALS = 10_000
        const val ENTRY_SUFFIX = ".dai-cache"
        const val DEFAULT_MAX_ENTRIES = 256
    }
}
