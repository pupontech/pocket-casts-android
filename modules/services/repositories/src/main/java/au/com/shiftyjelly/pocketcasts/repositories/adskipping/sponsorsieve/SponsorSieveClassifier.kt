package au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve

import android.content.Context
import au.com.shiftyjelly.pocketcasts.repositories.BuildConfig
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipInterval
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSpeechSegment
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdUtteranceBuilder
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

/**
 * Build-time opt-in to the bundled, pinned SponsorSieve INT8 transcript ad classifier.
 * Supports both upstream 22L (`-PsponsorSieveInt8=true`) and the distilled 7L block-attention
 * Dimensity 1080 build (`-PsponsorSieveD1080=true`), with 60-second idle session unloading.
 */
object SponsorSieveClassifier {
    val enabled: Boolean get() = BuildConfig.SPONSOR_SIEVE_INT8 ||
        BuildConfig.SPONSOR_SIEVE_D1080 ||
        BuildConfig.SPONSOR_HYBRID_FAST
    val isDimensity1080Tuned: Boolean get() = BuildConfig.SPONSOR_SIEVE_D1080 || BuildConfig.SPONSOR_HYBRID_FAST
    val isHybridFast: Boolean get() = BuildConfig.SPONSOR_HYBRID_FAST

    val VERSION: String
        get() = when {
            isHybridFast -> FastBertHybridClassifier.VERSION
            BuildConfig.SPONSOR_SIEVE_D1080 -> "sponsorsieve-d1080-7lv4-blk-s768-th60-r2"
            else -> "sponsorsieve-int8-9be56f2-ad050-min20"
        }

    private val assetFolder: String
        get() = if (isDimensity1080Tuned) "sponsorsieve-d1080-7l" else "sponsorsieve-int8"

    private val hashes: Map<String, String>
        get() = if (isDimensity1080Tuned) {
            mapOf(
                "model_int8.onnx" to "4d9e40c4e3378fc6dfd82deab4d1c393e946867bc7e34ebb9d5d73aaf3d4b986",
                "tokenizer.json" to "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
                "config.json" to "919f06a5424f6a5aaef587155f71333a2accd4f7ae6ac57f0c4971ff7a08688a",
            )
        } else {
            mapOf(
                "model_int8.onnx" to "521f995d537798f5db05648414453e2c94aca9118c1c288712dfec9d94f59956",
                "tokenizer.json" to "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
                "config.json" to "49f624f2fa1ce8a713268d0ab5deba2d720ca5abc031446ced0e370b0cd45f78",
            )
        }

    private const val IDLE_UNLOAD_MS = 60_000L
    private val installMutex = Mutex()
    private val classifyMutex = Mutex()
    private val idleScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var cachedEngine: SponsorSieveInference? = null
    private var cachedEngineKey: String? = null
    private var cachedTokenizer: ModernBertTokenizer? = null
    private var cachedTokenizerKey: String? = null
    private var prunedStaleDirectories = false
    private var idleUnloadJob: Job? = null

    suspend fun modelDirectory(context: Context): File = withContext(Dispatchers.IO) {
        installMutex.withLock {
            val root = context.noBackupFilesDir.canonicalFile
            val directory = File(root, VERSION)
            if (!prunedStaleDirectories) {
                prunedStaleDirectories = true
                root
                    .listFiles()
                    ?.filter { it != directory && it.name.startsWith("sponsorsieve-") && it.isDirectory }
                    ?.forEach { stale ->
                        runCatching { deleteStaleDirectory(stale) }
                            .onFailure { Timber.w(it, "Could not prune SponsorSieve directory %s", stale.name) }
                    }
            }
            installSponsorSieveFiles(directory, hashes, openAsset = { context.assets.open("$assetFolder/$it") })
            directory
        }
    }

    suspend fun classify(
        context: Context,
        segments: List<AdSpeechSegment>,
        silenceRangesMs: List<LongRange> = emptyList(),
        startHintMs: Long = 0L,
        excludedRangesMs: List<LongRange> = emptyList(),
        chapterBoundariesMs: List<Long> = emptyList(),
        onProgress: (Int) -> Unit = {},
        onPartialIntervals: ((List<AdSkipInterval>) -> Unit)? = null,
        shouldYield: () -> Boolean = { false },
    ): List<AdSkipInterval> = withContext(Dispatchers.IO) {
        if (isHybridFast) {
            return@withContext FastBertHybridClassifier.classify(
                context = context,
                segments = segments,
                silenceRangesMs = silenceRangesMs,
                startHintMs = startHintMs,
                excludedRangesMs = excludedRangesMs,
                chapterBoundariesMs = chapterBoundariesMs,
                onProgress = onProgress,
                onPartialIntervals = onPartialIntervals,
                shouldYield = shouldYield,
            )
        }
        if (shouldYield()) throw CancellationException("SponsorSieve scan yielded")
        val tuned = isDimensity1080Tuned
        // Benchmark-selected coarse utterance decoding outperformed fine phrase decoding on the
        // independent MinusPod set (19.42 vs 22.49 editorial s/h; 73.4% vs 64.9% IoU break precision).
        val utterances = AdUtteranceBuilder.build(segments, silenceRangesMs)
        if (utterances.isEmpty()) return@withContext emptyList()
        val effectiveSilences = if (silenceRangesMs.isNotEmpty()) {
            silenceRangesMs
        } else {
            inferWordGapSilences(segments)
        }
        classifyMutex.withLock {
            if (isHybridFast) {
                return@withContext FastBertHybridClassifier.classify(
                    context = context,
                    segments = segments,
                    silenceRangesMs = silenceRangesMs,
                    startHintMs = startHintMs,
                    excludedRangesMs = excludedRangesMs,
                    chapterBoundariesMs = chapterBoundariesMs,
                    onProgress = onProgress,
                    onPartialIntervals = onPartialIntervals,
                    shouldYield = shouldYield,
                )
            }
            if (shouldYield()) throw CancellationException("SponsorSieve scan yielded")
            val directory = modelDirectory(context)
            val engine = getOrCreateEngineLocked(directory)
            idleUnloadJob?.cancel()
            val started = System.nanoTime()
            val threshold = if (tuned) {
                SponsorSieveSpanDecoder.D1080_THRESHOLD
            } else {
                SponsorSieveSpanDecoder.DEFAULT_THRESHOLD
            }
            val snapMs = if (tuned) SponsorSieveSpanDecoder.DEFAULT_SILENCE_SNAP_WINDOW_MS else 0L
            try {
                val intervals = engine.infer(
                    utterances = utterances,
                    threshold = threshold,
                    silenceRangesMs = effectiveSilences,
                    chapterBoundariesMs = if (tuned) chapterBoundariesMs else emptyList(),
                    silenceSnapWindowMs = snapMs,
                    startHintMs = startHintMs,
                    excludedRangesMs = excludedRangesMs,
                    onProgress = onProgress,
                    onPartialIntervals = onPartialIntervals,
                    shouldYield = shouldYield,
                )
                Timber.i(
                    "SponsorSieve (%s): %d utterances (%d raw segments), %.2fs CPU scan, %d ad intervals",
                    VERSION,
                    utterances.size,
                    segments.size,
                    (System.nanoTime() - started) / 1e9,
                    intervals.size,
                )
                intervals
            } finally {
                scheduleIdleUnloadLocked()
            }
        }
    }

    fun releaseCachedModelAsync() {
        if (isHybridFast) {
            FastBertHybridClassifier.releaseCachedModelAsync()
        }
        idleScope.launch {
            classifyMutex.withLock {
                idleUnloadJob?.cancel()
                closeEngineLocked()
            }
        }
    }

    private fun getOrCreateEngineLocked(directory: File): SponsorSieveInference {
        val engineKey = hashes.keys.joinToString("\n", prefix = "${directory.absolutePath}\n") {
            File(directory, it).cacheStamp()
        }
        val existing = cachedEngine
        if (existing != null && cachedEngineKey == engineKey) return existing
        closeEngineLocked()
        val tokenizerFile = File(directory, "tokenizer.json")
        val tokenizerKey = "${tokenizerFile.absolutePath}|${tokenizerFile.cacheStamp()}"
        val tokenizer = cachedTokenizer?.takeIf { cachedTokenizerKey == tokenizerKey }
            ?: ModernBertTokenizer.fromFile(tokenizerFile).also {
                cachedTokenizer = it
                cachedTokenizerKey = tokenizerKey
            }
        val stride = if (isDimensity1080Tuned) {
            SponsorSieveInference.D1080_WINDOW_STRIDE
        } else {
            SponsorSieveInference.DEFAULT_WINDOW_STRIDE
        }
        return SponsorSieveInference(
            directory = directory,
            windowStride = stride,
            tokenizer = tokenizer,
            cacheOptimizedModel = true,
        ).also {
            cachedEngine = it
            cachedEngineKey = engineKey
        }
    }

    private fun closeEngineLocked() {
        val engine = cachedEngine
        cachedEngine = null
        cachedEngineKey = null
        engine?.close()
    }

    private fun scheduleIdleUnloadLocked() {
        idleUnloadJob?.cancel()
        idleUnloadJob = idleScope.launch {
            delay(IDLE_UNLOAD_MS)
            classifyMutex.withLock {
                closeEngineLocked()
            }
        }
    }

    private fun inferWordGapSilences(segments: List<AdSpeechSegment>): List<LongRange> {
        if (segments.size < 2) return emptyList()
        val ordered = segments
            .filter { it.startMs >= 0L && it.endMs > it.startMs }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        val gaps = mutableListOf<LongRange>()
        for (i in 0 until ordered.lastIndex) {
            val a = ordered[i].endMs
            val b = ordered[i + 1].startMs
            if (b - a >= 700L) gaps += a..b
        }
        return gaps
    }

    private fun deleteStaleDirectory(file: File) {
        // Do not traverse a symbolic link out of the model directory.
        if (file.canonicalFile == file && file.isDirectory) {
            file.listFiles()?.forEach(::deleteStaleDirectory)
        }
        check(file.delete() || !file.exists()) { "Cannot remove stale SponsorSieve file: ${file.name}" }
    }
}

internal suspend fun installSponsorSieveFiles(
    directory: File,
    hashes: Map<String, String>,
    openAsset: (String) -> InputStream,
    digest: (File) -> String = ::sponsorSieveDigest,
) {
    check(directory.isDirectory || directory.mkdirs()) { "Cannot create SponsorSieve directory" }
    val marker = File(directory, ".verified")

    fun markerContents() = hashes.entries.joinToString("\n") { (name, expected) ->
        "${File(directory, name).cacheStamp()}|$expected"
    }
    if (hashes.keys.all { File(directory, it).isFile } && marker.matchesCacheMarker(markerContents())) return

    for ((name, expected) in hashes) {
        currentCoroutineContext().ensureActive()
        val target = File(directory, name)
        target.parentFile?.let { parent ->
            check(parent.isDirectory || parent.mkdirs()) { "Cannot create SponsorSieve directory: ${parent.name}" }
        }
        if (target.isFile && digest(target) == expected) continue
        val staged = File(directory, "$name.part")
        try {
            openAsset(name).use { input ->
                staged.outputStream().use { input.copyTo(it) }
            }
            check(digest(staged) == expected) { "SponsorSieve checksum mismatch: $name" }
            check(staged.replaceFile(target)) { "Cannot install SponsorSieve model: $name" }
        } finally {
            staged.delete()
        }
    }
    marker.writeCacheMarker(markerContents())
}

internal fun File.cacheStamp(): String = "$name|${length()}|${lastModified()}"

internal fun File.matchesCacheMarker(expected: String): Boolean = isFile &&
    length() == expected.toByteArray(Charsets.UTF_8).size.toLong() &&
    runCatching { readText() == expected }.getOrDefault(false)

internal fun File.writeCacheMarker(contents: String) {
    val _ = runCatching {
        val staged = File.createTempFile("sponsorsieve-marker-", ".part", parentFile)
        try {
            staged.writeText(contents)
            staged.replaceFile(this)
        } finally {
            staged.delete()
        }
    }
}

// Android replaces the destination atomically. Some host filesystems require deleting it first.
private fun File.replaceFile(target: File): Boolean = renameTo(target) ||
    (target.isFile && target.delete() && renameTo(target))

private fun sponsorSieveDigest(file: File): String {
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
