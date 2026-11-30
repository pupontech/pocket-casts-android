package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import android.system.Os
import android.system.OsConstants
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.InputStream
import java.security.MessageDigest
import javax.inject.Inject
import javax.inject.Singleton
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import timber.log.Timber

@Singleton
class AdSkipAnalysis @Inject constructor(
    @ApplicationContext private val context: Context,
    private val model: EnglishAdSpeechModel,
) {
    private val mutex = Mutex()

    val modelState: StateFlow<EnglishAdSpeechModel.State> = model.state

    suspend fun intervals(
        file: File,
        onProgress: (Int) -> Unit = {},
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        mutex.withLock {
            // Downloads can be replaced while queued. Hash and decode the same open inode.
            file.inputStream().use { source ->
                val opened = Os.fstat(source.fd)
                val cache = File(context.cacheDir, CACHE_DIR_NAME)
                val entry = File(cache, source.digest())
                val cached = readIntervals(entry)
                val intervals = cached ?: run {
                    Os.lseek(source.fd, 0L, OsConstants.SEEK_SET)
                    val modelDir = model.directory()
                    val transcript = DownloadedAudioTranscriber.transcribe(source.fd, modelDir, onProgress)
                    val detected = AdDetector.detect(transcript)
                    Timber.i(
                        "AdSkipAnalysis: transcribed %s (%d words) -> %d interval(s): %s",
                        file.name,
                        transcript.size,
                        detected.size,
                        detected.joinToString { "${it.startMs}..${it.endMs}ms(return=${it.hasReturnCue})" },
                    )
                    detected
                }
                if (cached != null) {
                    Timber.i(
                        "AdSkipAnalysis: cache hit for %s -> %d interval(s): %s",
                        file.name,
                        cached.size,
                        cached.joinToString { "${it.startMs}..${it.endMs}ms(return=${it.hasReturnCue})" },
                    )
                }
                val current = Os.stat(file.absolutePath)
                if (current.st_ino != opened.st_ino || current.st_dev != opened.st_dev ||
                    current.st_size != opened.st_size || current.st_mtime != opened.st_mtime
                ) {
                    return@withLock emptyList()
                }
                if (cached == null) writeIntervals(entry, intervals)
                intervals
            }
        }
    }

    private companion object {
        const val CACHE_DIR_NAME = "ad-skip-v3"
    }

    private suspend fun InputStream.digest(): String {
        val sha = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(64 * 1024)
        while (true) {
            coroutineContext.ensureActive()
            val count = read(buffer)
            if (count < 0) break
            sha.update(buffer, 0, count)
        }
        return sha.digest().joinToString("") { "%02x".format(it) }
    }

    private fun readIntervals(entry: File): List<AdSkipInterval>? {
        if (!entry.isFile) return null
        if (entry.length() < 4) return null
        return DataInputStream(entry.inputStream().buffered()).use { input ->
            val count = input.readInt()
            if (count < 0 || entry.length() != 4L + count * 17L) return null
            List(count) { AdSkipInterval(input.readLong(), input.readLong(), input.readBoolean()) }
        }
    }

    private fun writeIntervals(entry: File, intervals: List<AdSkipInterval>) {
        val directory = requireNotNull(entry.parentFile)
        directory.mkdirs()
        val staging = File.createTempFile("intervals", ".tmp", directory)
        try {
            DataOutputStream(staging.outputStream().buffered()).use { output ->
                output.writeInt(intervals.size)
                for (interval in intervals) {
                    output.writeLong(interval.startMs)
                    output.writeLong(interval.endMs)
                    output.writeBoolean(interval.hasReturnCue)
                }
            }
            staging.renameTo(entry)
        } finally {
            staging.delete()
        }
    }
}
