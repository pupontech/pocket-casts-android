package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.zip.ZipInputStream
import javax.inject.Inject
import javax.inject.Singleton
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** Installs the small English Vosk model on first explicit request, in app-private no-backup storage. */
@Singleton
class EnglishAdSpeechModel @Inject constructor(
    @ApplicationContext private val context: Context,
) {
    private val installMutex = Mutex()

    /** Returns the installed model directory, downloading and validating it if needed. */
    suspend fun directory(): File = installMutex.withLock {
        withContext(Dispatchers.IO) {
            val root = context.noBackupFilesDir
            val target = File(root, MODEL_DIRECTORY)
            if (isInstalled(target)) return@withContext target

            val archive = File(root, "$MODEL_DIRECTORY.zip.part")
            val extraction = File(root, "$MODEL_DIRECTORY.installing")
            val previous = File(root, "$MODEL_DIRECTORY.previous")
            archive.delete()
            extraction.deleteRecursively()
            previous.deleteRecursively()
            try {
                downloadAndVerify(archive)
                extractVerifiedArchive(archive, extraction)
                val modelDirectory = File(extraction, MODEL_DIRECTORY)
                check(isInstalled(modelDirectory)) { "The downloaded archive did not contain a usable model" }

                if (target.exists() && !target.renameTo(previous)) {
                    error("Unable to stage the existing speech model")
                }
                if (!modelDirectory.renameTo(target)) {
                    if (previous.exists()) previous.renameTo(target)
                    error("Unable to publish the speech model")
                }
                previous.deleteRecursively()
                extraction.deleteRecursively()
                target
            } finally {
                archive.delete()
                extraction.deleteRecursively()
                if (previous.exists() && !target.exists()) previous.renameTo(target)
            }
        }
    }

    private suspend fun downloadAndVerify(destination: File) {
        val connection = (URL(MODEL_URL).openConnection() as HttpURLConnection).apply {
            connectTimeout = CONNECT_TIMEOUT_MS
            readTimeout = READ_TIMEOUT_MS
            instanceFollowRedirects = false
            requestMethod = "GET"
        }
        try {
            check(connection.url.protocol == "https") { "Model download must use HTTPS" }
            connection.connect()
            check(connection.responseCode == HttpURLConnection.HTTP_OK) {
                "Model download failed with HTTP ${connection.responseCode}"
            }
            val digest = MessageDigest.getInstance("SHA-256")
            var totalBytes = 0L
            BufferedInputStream(connection.inputStream).use { input ->
                FileOutputStream(destination).use { fileOutput ->
                    BufferedOutputStream(fileOutput).use { output ->
                        val buffer = ByteArray(BUFFER_SIZE)
                        while (true) {
                            coroutineContext.ensureActive()
                            val count = input.read(buffer)
                            if (count < 0) break
                            totalBytes += count
                            check(totalBytes <= EXPECTED_ARCHIVE_SIZE) { "Model archive exceeds expected size" }
                            digest.update(buffer, 0, count)
                            output.write(buffer, 0, count)
                        }
                    }
                }
            }
            check(totalBytes == EXPECTED_ARCHIVE_SIZE) { "Model archive size did not match the pinned size" }
            check(digest.digest().toHex() == EXPECTED_SHA256) { "Model archive checksum did not match" }
        } finally {
            connection.disconnect()
        }
    }

    private suspend fun extractVerifiedArchive(archive: File, destination: File) {
        check(destination.mkdirs()) { "Unable to create model staging directory" }
        val root = destination.canonicalFile
        ZipInputStream(BufferedInputStream(archive.inputStream())).use { zip ->
            val buffer = ByteArray(BUFFER_SIZE)
            while (true) {
                coroutineContext.ensureActive()
                val entry = zip.nextEntry ?: break
                val relativePath = entry.name.replace('\\', '/')
                check(!relativePath.startsWith('/') && !Regex("^[A-Za-z]:").containsMatchIn(relativePath)) {
                    "Archive contains an absolute path"
                }
                val output = File(destination, relativePath).canonicalFile
                check(output.path.startsWith(root.path + File.separator)) { "Archive path escapes model staging directory" }
                if (entry.isDirectory) {
                    check(output.isDirectory || output.mkdirs()) { "Unable to create model directory" }
                } else {
                    check(output.parentFile?.isDirectory == true || output.parentFile?.mkdirs() == true) {
                        "Unable to create model file parent"
                    }
                    FileOutputStream(output).use { fileOutput ->
                        BufferedOutputStream(fileOutput).use { stream ->
                            while (true) {
                                coroutineContext.ensureActive()
                                val count = zip.read(buffer)
                                if (count < 0) break
                                stream.write(buffer, 0, count)
                            }
                        }
                    }
                }
                zip.closeEntry()
            }
        }
    }

    private fun isInstalled(directory: File): Boolean =
        directory.isDirectory && File(directory, "am/final.mdl").isFile

    private fun ByteArray.toHex(): String = joinToString("") { byte -> "%02x".format(byte) }

    private companion object {
        const val MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
        const val MODEL_DIRECTORY = "vosk-model-small-en-us-0.15"
        const val EXPECTED_SHA256 = "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498"
        const val EXPECTED_ARCHIVE_SIZE = 41_205_931L
        const val CONNECT_TIMEOUT_MS = 15_000
        const val READ_TIMEOUT_MS = 30_000
        const val BUFFER_SIZE = 64 * 1024
    }
}
