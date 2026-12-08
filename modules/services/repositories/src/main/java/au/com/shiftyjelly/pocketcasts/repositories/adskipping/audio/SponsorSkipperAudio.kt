package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import android.content.Context
import au.com.shiftyjelly.pocketcasts.repositories.BuildConfig
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import java.io.Closeable
import java.io.File
import java.io.InputStream
import java.security.MessageDigest
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import timber.log.Timber

/** Build-time opt-in to the bundled, pinned SponsorSkipperNet v1.1 audio-only detector. */
object SponsorSkipperAudio {
    val enabled: Boolean get() = BuildConfig.SPONSOR_SKIPPER_V1_1 || BuildConfig.SPONSOR_HYBRID_FAST
    val audioOnlyMode: Boolean get() = BuildConfig.SPONSOR_SKIPPER_V1_1 && !BuildConfig.SPONSOR_HYBRID_FAST
    const val VERSION = "sponsorskipper-v1.1-9ebce61-decoder1-sponsor085"
    private const val IDLE_UNLOAD_MS = 60_000L
    private val installMutex = Mutex()
    private val scanMutex = Mutex()
    private val inferenceCache = InferenceCache(CoroutineScope(SupervisorJob() + Dispatchers.IO), ::SponsorInference)
    private val hashes = mapOf(
        "sensevoice_encoder.onnx" to "c9e6e4eee9361bc2c1c03cd583c47e1380f4a17307ff7cb59f68a2c2f802b339",
        "sponsor_head.onnx" to "84e585a8db24ff0dd588b953c66d3312619a9d9f54b1c6307ba0505854aa924f",
        "sensevoice_cmvn.json" to "206ceba4aea86c3be877cb970350007146bc0e7b034fc6bdd77b7815e746e6ab",
        "sponsor_head_meta.json" to "a4b90fd277534b158f1e0a41f570e3d7ad9ffdd6e9d7a4e5d7ace190cb2548b9",
    )

    suspend fun modelDirectory(context: Context): File = withContext(Dispatchers.IO) {
        installMutex.withLock {
            val directory = File(context.noBackupFilesDir, VERSION)
            ensureModelInstalled(directory, hashes) { name ->
                context.assets.open("sponsorskipper-v1.1/$name")
            }
            pruneStaleModels(directory)
            directory
        }
    }

    internal suspend fun ensureModelInstalled(
        directory: File,
        hashes: Map<String, String>,
        openAsset: (String) -> InputStream,
    ) {
        check(directory.isDirectory || directory.mkdirs()) { "Cannot create SponsorSkipperNet directory" }
        val marker = File(directory, ".verified")
        val existingMetadata = installMetadata(directory, hashes)
        if (existingMetadata != null && runCatching { marker.readText() }.getOrNull() == existingMetadata) return

        for ((name, expected) in hashes) {
            currentCoroutineContext().ensureActive()
            val target = File(directory, name)
            if (target.isFile && digest(target) == expected) continue
            val staged = File(directory, "$name.part")
            try {
                openAsset(name).use { input ->
                    staged.outputStream().use { input.copyTo(it) }
                }
                check(digest(staged) == expected) { "SponsorSkipperNet checksum mismatch: $name" }
                replaceFile(staged, target)
            } finally {
                staged.delete()
            }
        }
        val markerStage = File(directory, ".verified.part")
        try {
            markerStage.writeText(checkNotNull(installMetadata(directory, hashes)))
            replaceFile(markerStage, marker)
        } finally {
            markerStage.delete()
        }
    }

    private fun installMetadata(
        directory: File,
        hashes: Map<String, String>,
    ): String? {
        val records = StringBuilder()
        for ((name, expected) in hashes) {
            val file = File(directory, name)
            if (!file.isFile) return null
            records
                .append(name)
                .append('\t')
                .append(file.length())
                .append('\t')
                .append(file.lastModified())
                .append('\t')
                .append(expected)
                .append('\n')
        }
        return records.toString()
    }

    private fun replaceFile(
        staged: File,
        target: File,
    ) {
        // Android replaces the file in one rename. Some host filesystems require removing the old target first.
        if (staged.renameTo(target)) return
        check(target.isFile && target.delete() && staged.renameTo(target)) {
            "Cannot install SponsorSkipperNet file: $target"
        }
    }

    internal fun pruneStaleModels(directory: File) {
        val siblings = directory.parentFile?.listFiles().orEmpty()
        for (sibling in siblings) {
            if (sibling != directory && sibling.name.startsWith("sponsorskipper-") && sibling.isDirectory) {
                sibling.deleteRecursively()
            }
        }
    }

    suspend fun classify(
        context: Context,
        file: File,
        onProgress: (Int) -> Unit,
        shouldYield: () -> Boolean = { false },
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        if (shouldYield()) throw CancellationException("SponsorSkipperNet scan yielded")
        scanMutex.withLock {
            if (shouldYield()) throw CancellationException("SponsorSkipperNet scan yielded")
            val directory = modelDirectory(context)
            val pcm = File.createTempFile("sponsorskipper-", ".pcm", context.cacheDir)
            val started = System.nanoTime()
            try {
                val samples = SponsorAudioDecoder.decode(file, pcm, onProgress, shouldYield)
                val intervals = inferenceCache.withModel(directory) { it.infer(pcm, onProgress, shouldYield) }
                Timber.i(
                    "SponsorSkipperNet v1.1: %.1fs audio, %.1fs CPU scan, %d sponsor intervals",
                    samples / 16000.0,
                    (System.nanoTime() - started) / 1e9,
                    intervals.size,
                )
                intervals
            } finally {
                pcm.delete()
            }
        }
    }

    fun releaseCachedModelAsync() {
        inferenceCache.releaseAsync()
    }

    internal class InferenceCache<T : Closeable>(
        private val scope: CoroutineScope,
        private val create: (File) -> T,
    ) {
        private val mutex = Mutex()
        private var cachedDir: File? = null
        private var cachedModel: T? = null
        private var idleUnload: Job? = null

        suspend fun <R> withModel(
            directory: File,
            use: suspend (T) -> R,
        ): R = mutex.withLock {
            idleUnload?.cancel()
            try {
                if (cachedDir != directory) {
                    closeModel()
                    cachedModel = create(directory)
                    cachedDir = directory
                }
                use(checkNotNull(cachedModel))
            } finally {
                idleUnload = scope.launch {
                    delay(IDLE_UNLOAD_MS)
                    mutex.withLock { closeModel() }
                }
            }
        }

        fun releaseAsync() {
            scope.launch {
                mutex.withLock {
                    idleUnload?.cancel()
                    idleUnload = null
                    closeModel()
                }
            }
        }

        private fun closeModel() {
            val existing = cachedModel
            cachedModel = null
            cachedDir = null
            existing?.close()
        }
    }

    private fun digest(file: File): String {
        val hash = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                hash.update(buffer, 0, count)
            }
        }
        return hash.digest().joinToString("") { "%02x".format(it) }
    }
}
