package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import au.com.shiftyjelly.pocketcasts.servers.di.Raw
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest
import javax.inject.Inject
import javax.inject.Singleton
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request

data class ClassifierPackageArtifact(
    val fileName: String,
    val url: String,
    val expectedSize: Long,
    val expectedSha256: String,
)

data class ClassifierPackageManifest(val versionId: String, val artifacts: List<ClassifierPackageArtifact>)

sealed interface State {
    data object NotInstalled : State
    data class Downloading(val versionId: String, val progressPercent: Int) : State
    data class Verifying(val versionId: String) : State
    data class Installed(val versionId: String, val activeDirectory: File) : State
    data class Failed(val message: String) : State
}

@Singleton
class LocalAdClassifierPackageManager(
    private val rootDirectory: File,
    private val okHttpClient: OkHttpClient,
    private val selfTest: suspend (File) -> Boolean = { true },
) {
    @Inject
    constructor(
        @ApplicationContext context: Context,
        @Raw okHttpClient: OkHttpClient,
    ) : this(File(context.noBackupFilesDir, "ad-classifier-packages"), okHttpClient)

    private val mutex = Mutex()
    private val mutableState = MutableStateFlow<State>(readInstalledState() ?: State.NotInstalled)
    val state: StateFlow<State> = mutableState.asStateFlow()

    suspend fun install(manifest: ClassifierPackageManifest): Boolean = mutex.withLock {
        val staging = File(rootDirectory, "staging-${manifest.versionId}")
        try {
            validateManifest(manifest)
            withContext(Dispatchers.IO) {
                rootDirectory.mkdirs()
                staging.deleteRecursively()
                check(staging.mkdirs()) { "Unable to create package staging directory" }
            }
            val totalBytes = manifest.artifacts.sumOf { it.expectedSize }.coerceAtLeast(1L)
            var downloadedBytes = 0L
            manifest.artifacts.forEach { artifact ->
                mutableState.value = State.Downloading(manifest.versionId, ((downloadedBytes * 100) / totalBytes).toInt())
                val file = File(staging, artifact.fileName)
                download(artifact, file)
                downloadedBytes += artifact.expectedSize
                mutableState.value = State.Downloading(manifest.versionId, ((downloadedBytes * 100) / totalBytes).toInt())
            }
            coroutineContext.ensureActive()
            mutableState.value = State.Verifying(manifest.versionId)
            check(selfTest(staging)) { "Classifier package golden self-test failed" }
            coroutineContext.ensureActive()
            promote(staging, manifest.versionId)
            mutableState.value = State.Installed(manifest.versionId, activeDirectory()!!)
            true
        } catch (cancelled: CancellationException) {
            withContext(Dispatchers.IO) { staging.deleteRecursively() }
            mutableState.value = readInstalledState() ?: State.Failed("Classifier package installation cancelled")
            throw cancelled
        } catch (failure: Exception) {
            withContext(Dispatchers.IO) { staging.deleteRecursively() }
            mutableState.value = readInstalledState() ?: State.Failed(failure.message ?: "Classifier package installation failed")
            false
        }
    }

    suspend fun rollback(): Boolean = mutex.withLock {
        withContext(Dispatchers.IO) {
            val active = File(rootDirectory, ACTIVE_DIR)
            val previous = File(rootDirectory, PREVIOUS_DIR)
            if (!previous.isDirectory) return@withContext false
            val previousVersion = readVersion(previous) ?: return@withContext false
            if (!runCatching { selfTest(previous) }.getOrDefault(false)) return@withContext false
            val temporary = File(rootDirectory, "rollback-active")
            temporary.deleteRecursively()
            if (active.exists() && !active.renameTo(temporary)) return@withContext false
            if (!previous.renameTo(active)) {
                if (temporary.exists()) temporary.renameTo(active)
                return@withContext false
            }
            if (temporary.exists()) {
                temporary.renameTo(previous)
            } else {
                previous.deleteRecursively()
            }
            writeVersion(previousVersion)
            mutableState.value = State.Installed(previousVersion, active)
            true
        }
    }

    fun activeDirectory(): File? = File(rootDirectory, ACTIVE_DIR).takeIf { it.isDirectory && activeVersionId() != null }

    fun activeVersionId(): String? {
        val active = File(rootDirectory, ACTIVE_DIR)
        return if (active.isDirectory) readVersion(active) ?: readVersionMarker() else null
    }

    suspend fun deleteAll() = mutex.withLock {
        withContext(Dispatchers.IO) {
            rootDirectory.deleteRecursively()
            mutableState.value = State.NotInstalled
        }
    }

    private suspend fun download(artifact: ClassifierPackageArtifact, destination: File) = withContext(Dispatchers.IO) {
        val request = Request.Builder().url(artifact.url).build()
        okHttpClient.newCall(request).execute().use { response ->
            check(response.isSuccessful) { "Package download failed with HTTP ${response.code}" }
            val body = checkNotNull(response.body) { "Package download returned no content" }
            body.byteStream().use { input ->
                FileOutputStream(destination).use { output ->
                    val digest = MessageDigest.getInstance("SHA-256")
                    val buffer = ByteArray(BUFFER_SIZE)
                    var size = 0L
                    while (true) {
                        coroutineContext.ensureActive()
                        val count = input.read(buffer)
                        if (count < 0) break
                        size += count
                        check(size <= artifact.expectedSize) { "Package artifact exceeds expected size: ${artifact.fileName}" }
                        digest.update(buffer, 0, count)
                        output.write(buffer, 0, count)
                    }
                    output.fd.sync()
                    check(size == artifact.expectedSize) { "Package artifact size mismatch: ${artifact.fileName}" }
                    val actualHash = digest.digest().joinToString("") { "%02x".format(it) }
                    check(actualHash.equals(artifact.expectedSha256, ignoreCase = true)) {
                        "Package artifact SHA-256 mismatch: ${artifact.fileName}"
                    }
                }
            }
        }
    }

    private suspend fun promote(staging: File, versionId: String) = withContext(Dispatchers.IO) {
        val active = File(rootDirectory, ACTIVE_DIR)
        val previous = File(rootDirectory, PREVIOUS_DIR)
        previous.deleteRecursively()
        if (active.exists()) check(active.renameTo(previous)) { "Unable to preserve active classifier package" }
        if (!staging.renameTo(active)) {
            if (previous.exists()) previous.renameTo(active)
            error("Unable to activate classifier package")
        }
        try {
            writeVersion(versionId)
            File(active, VERSION_FILE).writeText(versionId)
        } catch (failure: Exception) {
            active.deleteRecursively()
            if (previous.exists()) previous.renameTo(active)
            throw failure
        }
    }

    private fun validateManifest(manifest: ClassifierPackageManifest) {
        require(manifest.versionId.matches(Regex("[A-Za-z0-9._-]{1,128}"))) { "Invalid package version" }
        require(manifest.artifacts.isNotEmpty()) { "Package manifest has no artifacts" }
        require(manifest.artifacts.map { it.fileName }.distinct().size == manifest.artifacts.size) { "Duplicate artifact file name" }
        manifest.artifacts.forEach { artifact ->
            require(File(artifact.fileName).name == artifact.fileName && artifact.fileName !in setOf(".", "..")) {
                "Invalid package artifact file name"
            }
            require(artifact.expectedSize >= 0L) { "Invalid package artifact size" }
            require(artifact.expectedSha256.matches(Regex("[a-fA-F0-9]{64}"))) { "Invalid package artifact SHA-256" }
            val url = Request.Builder().url(artifact.url).build().url
            require(url.isHttps || (url.host in setOf("localhost", "127.0.0.1", "::1"))) {
                "Package artifact URL must use HTTPS"
            }
        }
    }

    private fun readInstalledState(): State? = activeVersionId()?.let { version ->
        activeDirectory()?.let { State.Installed(version, it) }
    }

    private fun readVersion(directory: File): String? = File(directory, VERSION_FILE).takeIf { it.isFile }?.readText()?.trim()

    private fun readVersionMarker(): String? = File(rootDirectory, ACTIVE_VERSION_FILE)
        .takeIf { it.isFile }?.readText()?.trim()?.takeIf { it.isNotEmpty() }

    private fun writeVersion(versionId: String) {
        val marker = File(rootDirectory, ACTIVE_VERSION_FILE)
        val temporary = File(rootDirectory, "$ACTIVE_VERSION_FILE.tmp")
        temporary.writeText(versionId)
        check(temporary.renameTo(marker) || temporary.copyTo(marker, overwrite = true).exists()) {
            "Unable to write active package version marker"
        }
        temporary.delete()
    }

    private companion object {
        const val ACTIVE_DIR = "active"
        const val PREVIOUS_DIR = "previous"
        const val VERSION_FILE = "version.txt"
        const val ACTIVE_VERSION_FILE = "active-version.txt"
        const val BUFFER_SIZE = 64 * 1024
    }
}
