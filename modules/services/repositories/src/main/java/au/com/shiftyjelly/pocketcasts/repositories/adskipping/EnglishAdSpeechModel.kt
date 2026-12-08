package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import au.com.shiftyjelly.pocketcasts.coroutines.di.ApplicationScope
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.SponsorSkipperAudio
import au.com.shiftyjelly.pocketcasts.servers.di.Raw
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.util.concurrent.TimeUnit
import javax.inject.Inject
import javax.inject.Singleton
import kotlin.coroutines.coroutineContext
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.Callback
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response

/**
 * Installs the selected on-device Sherpa-ONNX English speech recognizer (Small Zipformer INT8 or
 * NVIDIA Parakeet TDT-CTC 110M INT8) and Silero VAD v5 into app-private no-backup storage.
 * Downloads each pinned INT8 model file directly over HTTPS with Range resume and SHA-256 verification.
 */
@Singleton
class EnglishAdSpeechModel @Inject constructor(
    @ApplicationContext private val context: Context,
    @Raw rawHttpClient: OkHttpClient,
    @ApplicationScope applicationScope: CoroutineScope,
    private val adSkipPreferences: AdSkipPreferences,
) {
    sealed interface State {
        data object NotDownloaded : State
        data class Downloading(val downloadedBytes: Long, val totalBytes: Long) : State {
            val progressPercent: Int
                get() = if (totalBytes > 0L) ((downloadedBytes * 100L) / totalBytes).toInt().coerceIn(0, 100) else 0
        }
        data object Extracting : State
        data object Installed : State
        data class Failed(val message: String) : State
    }

    private data class ModelArtifact(
        val fileName: String,
        val url: String,
        val expectedSize: Long,
        val expectedSha256: String,
    )

    private val httpClient: OkHttpClient by lazy {
        rawHttpClient.newBuilder()
            .followRedirects(false)
            .followSslRedirects(false)
            .connectTimeout(CONNECT_TIMEOUT_MS, TimeUnit.MILLISECONDS)
            .readTimeout(READ_TIMEOUT_MS, TimeUnit.MILLISECONDS)
            .build()
    }

    private val installMutex = Mutex()
    private val _state = MutableStateFlow<State>(State.NotDownloaded)
    val state: StateFlow<State> = _state.asStateFlow()

    val activePreset: AsrModelPreset
        get() = adSkipPreferences.getAsrModelPreset()

    val activeModelVersionId: String
        get() = activePreset.versionId

    init {
        // Avoid synchronous disk I/O on the Main thread during cold start.
        applicationScope.launch(Dispatchers.IO) {
            refreshInstallState(activePreset)
        }
        applicationScope.launch(Dispatchers.IO) {
            var lastPreset = activePreset
            adSkipPreferences.changes
                .drop(1)
                .collect {
                    val current = activePreset
                    if (current != lastPreset) {
                        lastPreset = current
                        refreshInstallState(current)
                    }
                }
        }
    }

    private fun refreshInstallState(preset: AsrModelPreset) {
        if (SponsorSkipperAudio.enabled) {
            _state.value = State.Installed
            return
        }
        val target = File(context.noBackupFilesDir, preset.directoryName)
        _state.value = if (isInstalledDir(target, preset)) State.Installed else State.NotDownloaded
    }

    suspend fun ensureInstalled(): Result<File> = try {
        Result.success(directory())
    } catch (error: CancellationException) {
        throw error
    } catch (error: Exception) {
        Result.failure(error)
    }

    /** Checks installation on IO without triggering a download. */
    suspend fun isInstalled(): Boolean = withContext(Dispatchers.IO) {
        if (SponsorSkipperAudio.enabled) return@withContext true
        val preset = activePreset
        val installed = isInstalledDir(File(context.noBackupFilesDir, preset.directoryName), preset)
        if (installed) {
            _state.compareAndSet(State.NotDownloaded, State.Installed)
        }
        installed
    }

    /** Returns the installed model directory, downloading and validating files if needed. */
    suspend fun directory(): File = installMutex.withLock {
        withContext(Dispatchers.IO) {
            if (SponsorSkipperAudio.enabled) return@withContext SponsorSkipperAudio.modelDirectory(context)
            val preset = activePreset
            val artifacts = artifactsFor(preset)
            val totalExpectedBytes = artifacts.sumOf { it.expectedSize }
            val root = context.noBackupFilesDir
            val target = File(root, preset.directoryName)
            if (isInstalledDir(target, preset)) {
                cleanupLegacyVoskModel(root)
                _state.value = State.Installed
                return@withContext target
            }

            val staging = File(root, "${preset.directoryName}.installing")
            val previous = File(root, "${preset.directoryName}.previous")
            previous.deleteRecursively()
            check(staging.isDirectory || staging.mkdirs()) { "Unable to create model staging directory" }

            val remainingBytes = artifacts.sumOf { artifact ->
                val staged = File(staging, artifact.fileName)
                val part = File(staging, "${artifact.fileName}.part")
                when {
                    staged.isFile && staged.length() == artifact.expectedSize -> 0L
                    part.isFile && part.length() < artifact.expectedSize -> artifact.expectedSize - part.length()
                    else -> artifact.expectedSize
                }
            }
            check(root.usableSpace >= remainingBytes + MIN_FREE_SPACE_BUFFER_BYTES) {
                "Insufficient storage space for speech recognition model"
            }

            var keepPartialOnCancel = false
            try {
                var completedBytes = 0L
                var lastReportedPercent = -1

                fun reportBytes(downloadedBytes: Long) {
                    val clamped = downloadedBytes.coerceIn(0L, totalExpectedBytes)
                    val percent = ((clamped * 100L) / totalExpectedBytes).toInt().coerceIn(0, 100)
                    if (percent != lastReportedPercent) {
                        lastReportedPercent = percent
                        _state.value = State.Downloading(clamped, totalExpectedBytes)
                    }
                }

                reportBytes(0L)
                for (artifact in artifacts) {
                    coroutineContext.ensureActive()
                    val destination = File(staging, artifact.fileName)
                    if (destination.isFile &&
                        destination.length() == artifact.expectedSize &&
                        sha256Hex(destination) == artifact.expectedSha256
                    ) {
                        completedBytes += artifact.expectedSize
                        reportBytes(completedBytes)
                        continue
                    }
                    destination.delete()
                    val part = File(staging, "${artifact.fileName}.part")
                    downloadAndVerifyArtifact(
                        artifact = artifact,
                        partFile = part,
                        destination = destination,
                        onFileProgress = { fileBytes -> reportBytes(completedBytes + fileBytes) },
                    )
                    completedBytes += artifact.expectedSize
                    reportBytes(completedBytes)
                }

                _state.value = State.Extracting
                check(isInstalledDir(staging, preset)) { "The downloaded speech model is incomplete" }

                if (target.exists() && !target.renameTo(previous)) {
                    error("Unable to stage the existing speech model")
                }
                if (!staging.renameTo(target)) {
                    if (previous.exists()) previous.renameTo(target)
                    error("Unable to publish the speech model")
                }
                previous.deleteRecursively()
                cleanupLegacyVoskModel(root)
                _state.value = State.Installed
                target
            } catch (error: CancellationException) {
                // Keep verified files and .part files so the next install resumes smoothly.
                keepPartialOnCancel = true
                _state.value = if (isInstalledDir(target, preset)) State.Installed else State.NotDownloaded
                throw error
            } catch (error: Exception) {
                _state.value = State.Failed(error.message ?: error.javaClass.simpleName)
                throw error
            } finally {
                if (!keepPartialOnCancel && !isInstalledDir(target, preset)) {
                    // Leave verified files for resume on transient failures, only clean stale backups.
                    if (previous.exists() && !target.exists()) previous.renameTo(target)
                }
            }
        }
    }

    private suspend fun downloadAndVerifyArtifact(
        artifact: ModelArtifact,
        partFile: File,
        destination: File,
        onFileProgress: (Long) -> Unit,
    ) {
        var resumeFrom = if (partFile.isFile && partFile.length() in 1L until artifact.expectedSize) {
            partFile.length()
        } else {
            partFile.delete()
            0L
        }
        onFileProgress(resumeFrom)

        var retriedRange = false
        while (true) {
            val response = executeHttpsGet(artifact.url, resumeFrom)
            response.use { res ->
                when (res.code) {
                    206 -> {
                        check(resumeFrom > 0L) { "Unexpected HTTP 206 without Range request" }
                        streamBodyToFile(
                            response = res,
                            partFile = partFile,
                            append = true,
                            initialBytes = resumeFrom,
                            expectedSize = artifact.expectedSize,
                            onFileProgress = onFileProgress,
                        )
                    }

                    200 -> {
                        streamBodyToFile(
                            response = res,
                            partFile = partFile,
                            append = false,
                            initialBytes = 0L,
                            expectedSize = artifact.expectedSize,
                            onFileProgress = onFileProgress,
                        )
                    }

                    416 -> {
                        check(!retriedRange) { "Model download range error (HTTP 416) for ${artifact.fileName}" }
                        retriedRange = true
                        partFile.delete()
                        resumeFrom = 0L
                        onFileProgress(0L)
                        continue
                    }

                    else -> error("Model download failed with HTTP ${res.code} for ${artifact.fileName}")
                }
            }
            break
        }

        check(partFile.length() == artifact.expectedSize) {
            "Model file ${artifact.fileName} size did not match pinned size"
        }
        val actualHash = sha256Hex(partFile)
        if (actualHash != artifact.expectedSha256) {
            partFile.delete()
            error("Model file ${artifact.fileName} checksum did not match")
        }
        destination.delete()
        check(partFile.renameTo(destination)) { "Unable to finalize model file ${artifact.fileName}" }
    }

    private suspend fun executeHttpsGet(initialUrl: String, resumeFromBytes: Long): Response {
        var currentUrl = initialUrl.toHttpUrlOrNull() ?: error("Invalid model URL")
        var hops = 0
        while (true) {
            coroutineContext.ensureActive()
            check(currentUrl.isHttps) { "Model download must use HTTPS" }
            val requestBuilder = Request.Builder()
                .url(currentUrl)
                .get()
            if (resumeFromBytes > 0L) {
                requestBuilder.header("Range", "bytes=$resumeFromBytes-")
            }
            val response = httpClient.newCall(requestBuilder.build()).awaitResponse()
            if (response.code in REDIRECT_STATUS_CODES) {
                val location = response.header("Location")
                response.close()
                check(hops < MAX_REDIRECT_HOPS) { "Model download exceeded $MAX_REDIRECT_HOPS redirects" }
                require(!location.isNullOrBlank()) { "Redirect missing Location header" }
                val nextUrl = currentUrl.resolve(location) ?: error("Invalid redirect URL")
                check(nextUrl.isHttps) { "Model download redirect must use HTTPS" }
                currentUrl = nextUrl
                hops++
                continue
            }
            return response
        }
    }

    private suspend fun streamBodyToFile(
        response: Response,
        partFile: File,
        append: Boolean,
        initialBytes: Long,
        expectedSize: Long,
        onFileProgress: (Long) -> Unit,
    ) {
        val body = response.body
        var totalBytes = initialBytes
        BufferedInputStream(body.byteStream()).use { input ->
            FileOutputStream(partFile, append).use { fileOutput ->
                BufferedOutputStream(fileOutput).use { output ->
                    val buffer = ByteArray(BUFFER_SIZE)
                    while (true) {
                        coroutineContext.ensureActive()
                        val count = input.read(buffer)
                        if (count < 0) break
                        totalBytes += count
                        check(totalBytes <= expectedSize) { "Model file exceeds expected size" }
                        output.write(buffer, 0, count)
                        onFileProgress(totalBytes)
                    }
                }
            }
        }
    }

    private suspend fun Call.awaitResponse(): Response = suspendCancellableCoroutine { continuation ->
        continuation.invokeOnCancellation { cancel() }
        enqueue(
            object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    if (continuation.isActive) {
                        continuation.resumeWithException(e)
                    }
                }

                override fun onResponse(call: Call, response: Response) {
                    if (continuation.isActive) {
                        continuation.resume(response)
                    } else {
                        response.close()
                    }
                }
            },
        )
    }

    private suspend fun sha256Hex(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(BUFFER_SIZE)
        BufferedInputStream(FileInputStream(file)).use { input ->
            while (true) {
                coroutineContext.ensureActive()
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { byte -> "%02x".format(byte.toInt() and 0xff) }
    }

    private fun cleanupLegacyVoskModel(root: File) {
        val _ = runCatching {
            for (legacyDir in listOf(LEGACY_VOSK_DIRECTORY, LEGACY_GIGASPEECH_DIRECTORY)) {
                File(root, legacyDir).deleteRecursively()
                File(root, "$legacyDir.zip.part").delete()
                File(root, "$legacyDir.installing").deleteRecursively()
                File(root, "$legacyDir.previous").deleteRecursively()
            }
        }
    }

    companion object {
        const val MODEL_VERSION_ID = "sherpa-zipformer-small-en-int8-v2"
        const val MODEL_DIRECTORY = "sherpa-onnx-zipformer-small-en-int8-v2"
        const val ENCODER_FILE = "encoder.int8.onnx"
        const val DECODER_FILE = "decoder.onnx"
        const val JOINER_FILE = "joiner.int8.onnx"
        const val NEMO_CTC_MODEL_FILE = "model.int8.onnx"
        const val TOKENS_FILE = "tokens.txt"
        const val SILERO_VAD_FILE = "silero_vad_v5.onnx"

        private const val LEGACY_VOSK_DIRECTORY = "vosk-model-small-en-us-0.15"
        private const val LEGACY_GIGASPEECH_DIRECTORY = "sherpa-onnx-zipformer-gigaspeech-en-int8-v1"
        private const val HF_SMALL_ZIPFORMER_BASE = "https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26/resolve/main"
        private const val HF_PARAKEET_CTC_110M_BASE = "https://huggingface.co/VocaHQ/sherpa-onnx-nemo-parakeet-tdt-ctc-110m-en-int8/resolve/main"
        private const val GH_ASR_MODELS_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"

        private val SILERO_VAD_ARTIFACT = ModelArtifact(
            fileName = SILERO_VAD_FILE,
            url = "$GH_ASR_MODELS_BASE/silero_vad_v5.onnx",
            expectedSize = 2_313_101L,
            expectedSha256 = "6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396",
        )

        private val ZIPFORMER_SMALL_ARTIFACTS = listOf(
            ModelArtifact(
                fileName = ENCODER_FILE,
                url = "$HF_SMALL_ZIPFORMER_BASE/encoder-epoch-99-avg-1.int8.onnx",
                expectedSize = 26_015_366L,
                expectedSha256 = "3a6ac78a31cc2c60ca8c1e2e2f43c878fbbcaf051ada4900e0a42ef8ba53d375",
            ),
            ModelArtifact(
                fileName = DECODER_FILE,
                url = "$HF_SMALL_ZIPFORMER_BASE/decoder-epoch-99-avg-1.onnx",
                expectedSize = 2_092_621L,
                expectedSha256 = "1621a13eaa7f6fc52380f025ee2a6a05b56a87754ab5a0f4f580a3928f3467a2",
            ),
            ModelArtifact(
                fileName = JOINER_FILE,
                url = "$HF_SMALL_ZIPFORMER_BASE/joiner-epoch-99-avg-1.int8.onnx",
                expectedSize = 259_335L,
                expectedSha256 = "6b183b6ec656e4d3ca6b86d0aeca992dac14df80aae6b416d7c068d0ff2bd4d7",
            ),
            ModelArtifact(
                fileName = TOKENS_FILE,
                url = "$HF_SMALL_ZIPFORMER_BASE/tokens.txt",
                expectedSize = 5_048L,
                expectedSha256 = "49e3c2646595fd907228b3c6787069658f67b17377c60aeb8619c4551b2316fb",
            ),
            SILERO_VAD_ARTIFACT,
        )

        private val PARAKEET_CTC_110M_ARTIFACTS = listOf(
            ModelArtifact(
                fileName = NEMO_CTC_MODEL_FILE,
                url = "$HF_PARAKEET_CTC_110M_BASE/model.int8.onnx",
                expectedSize = 131_652_171L,
                expectedSha256 = "9177a9146cf32ee0cc8152276ef95116f312018d316be37ccf57f7efea81fc1a",
            ),
            ModelArtifact(
                fileName = TOKENS_FILE,
                url = "$HF_PARAKEET_CTC_110M_BASE/tokens.txt",
                expectedSize = 9_953L,
                expectedSha256 = "450e56bd2f036fe5b6aa821865838cc5aa9d8b0106134ce9a9ba0664abe6cd10",
            ),
            SILERO_VAD_ARTIFACT,
        )

        private const val MIN_FREE_SPACE_BUFFER_BYTES = 32L * 1024 * 1024
        private const val CONNECT_TIMEOUT_MS = 15_000L
        private const val READ_TIMEOUT_MS = 30_000L
        private const val BUFFER_SIZE = 64 * 1024
        private const val MAX_REDIRECT_HOPS = 5
        private val REDIRECT_STATUS_CODES = setOf(301, 302, 303, 307, 308)

        private fun artifactsFor(preset: AsrModelPreset): List<ModelArtifact> = when (preset) {
            AsrModelPreset.ZIPFORMER_SMALL -> ZIPFORMER_SMALL_ARTIFACTS
            AsrModelPreset.PARAKEET_CTC_110M -> PARAKEET_CTC_110M_ARTIFACTS
        }

        fun detectPreset(directory: File): AsrModelPreset? {
            if (!directory.isDirectory) return null
            return AsrModelPreset.entries.firstOrNull { isInstalledDir(directory, it) }
        }

        fun isInstalledDir(directory: File, preset: AsrModelPreset? = null): Boolean {
            if (!directory.isDirectory) return false
            if (preset != null) {
                return artifactsFor(preset).all { artifact ->
                    val file = File(directory, artifact.fileName)
                    file.isFile && file.length() == artifact.expectedSize
                }
            }
            return AsrModelPreset.entries.any { isInstalledDir(directory, it) }
        }
    }
}
