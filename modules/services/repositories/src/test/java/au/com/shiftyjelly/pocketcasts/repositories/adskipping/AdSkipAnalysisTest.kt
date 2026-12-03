package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import au.com.shiftyjelly.pocketcasts.repositories.fingerprint.FingerprintTimingManager
import au.com.shiftyjelly.pocketcasts.repositories.shownotes.ShowNotesManager
import au.com.shiftyjelly.pocketcasts.repositories.transcript.TranscriptManager
import dagger.Lazy
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.mockito.kotlin.any
import org.mockito.kotlin.anyOrNull
import org.mockito.kotlin.mock
import org.mockito.kotlin.whenever

class AdSkipAnalysisTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun `fast fingerprint is deterministic and sensitive to content changes`() {
        val file = temporaryFolder.newFile("episode.mp3")
        file.writeBytes(ByteArray(300_000) { (it % 251).toByte() })

        val first = fastAdSkipFingerprint(file)
        val second = fastAdSkipFingerprint(file)

        assertEquals(first, second)

        file.appendBytes(byteArrayOf(1))
        assertNotEquals(first, fastAdSkipFingerprint(file))
    }

    @Test
    fun `cache round trips intervals and rejects corrupt entries`() {
        val directory = temporaryFolder.newFolder("cache")
        val entry = File(directory, "fingerprint")
        val intervals = listOf(
            AdSkipInterval(1_000, 5_000, hasReturnCue = true),
            AdSkipInterval(9_000, 12_000, hasReturnCue = false),
        )

        AdSkipCache.write(entry, intervals)
        assertEquals(intervals, AdSkipCache.read(entry))

        entry.writeBytes(byteArrayOf(1, 2, 3))
        assertNull(AdSkipCache.read(entry))
    }

    @Test
    fun `cache prunes to the most recently used entries`() {
        val directory = temporaryFolder.newFolder("cache")
        val base = 1_000_000L
        (0 until 10).forEach { index ->
            val file = File(directory, "entry-$index")
            AdSkipCache.write(file, listOf(AdSkipInterval(index.toLong(), index.toLong() + 1, hasReturnCue = false)))
            file.setLastModified(base + index * 1000L)
        }

        AdSkipCache.prune(directory, maxEntries = 3)

        val remaining = directory.listFiles().orEmpty().map { it.name }.sorted()
        assertEquals(listOf("entry-7", "entry-8", "entry-9"), remaining)
    }

    @Test
    fun `merge combines overlapping intervals and keeps disjoint ones`() {
        val merged = mergeAdSkipIntervals(
            listOf(
                AdSkipInterval(0, 10_000, hasReturnCue = true),
                AdSkipInterval(9_000, 20_000, hasReturnCue = false),
                AdSkipInterval(30_000, 40_000, hasReturnCue = false),
            ),
        )

        assertEquals(
            listOf(
                AdSkipInterval(0, 20_000, hasReturnCue = false),
                AdSkipInterval(30_000, 40_000, hasReturnCue = false),
            ),
            merged,
        )
    }

    @Test
    fun `simultaneous scans share classification and persist confirmed empty results`() = runTest {
        val directory = temporaryFolder.newFolder()
        val cache = TranscriptClassificationCache(directory, 4)
        val release = CompletableDeferred<Unit>()
        var calls = 0
        val scans = List(2) {
            async(start = CoroutineStart.UNDISPATCHED) {
                cache.getOrClassify("key") {
                    calls++
                    release.await()
                    emptyList()
                }
            }
        }
        release.complete(Unit)
        for (scan in scans) assertEquals(emptyList<AdSkipInterval>(), scan.await())
        assertEquals(1, calls)
        val reopened = TranscriptClassificationCache(directory, 4)
        assertEquals(emptyList<AdSkipInterval>(), reopened.getOrClassify("key") { error("Cache miss") })
        assertNull(reopened.getOrClassify("failure") { null })
        assertEquals(emptyList<AdSkipInterval>(), reopened.getOrClassify("failure") { emptyList() })
    }

    @Test
    fun `transcript identity tracks content times model and endpoint without using the secret`() {
        val config = LlmConfig(true, LlmProvider.CUSTOM, "secret", "https://a.example/chat", "model")
        val speech = AdSpeechSegment(100, 200, "ad")
        fun key(c: LlmConfig = config, s: AdSpeechSegment = speech) = transcriptCacheKey("episode", listOf(s), c)
        assertEquals(key(), key(config.copy(apiKey = "rotated")))
        assertNotEquals(key(), key(config.copy(baseUrl = "https://b.example/chat")))
        assertNotEquals(key(), key(config.copy(model = "other")))
        assertNotEquals(key(), key(config.copy(enabled = false)))
        assertNotEquals(key(), key(s = speech.copy(text = "replacement")))
        assertNotEquals(key(), key(s = speech.copy(endMs = 201)))
    }

    @Test
    fun `asr transcript cache gzipped round trip preserves segments and silences`() {
        val dir = temporaryFolder.newFolder("asr-cache")
        val entry = File(dir, "sample.gz")
        val original = au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber.TranscriptionResult(
            segments = listOf(
                AdSpeechSegment(1_000L, 1_500L, "sponsored"),
                AdSpeechSegment(1_500L, 2_000L, "by"),
            ),
            silenceRangesMs = listOf(0L..900L, 2_100L..3_000L),
        )

        AsrTranscriptCache.write(entry, original)
        assertEquals(original, AsrTranscriptCache.read(entry))

        entry.writeBytes(byteArrayOf(0, 1, 2, 3))
        assertNull(AsrTranscriptCache.read(entry))
    }

    @Test
    fun `detectDaiInsertionGaps identifies injected playback audio gaps`() {
        val entries = listOf(
            au.com.shiftyjelly.pocketcasts.repositories.fingerprint.FingerprintTimingManager.TimeMappingEntry(
                playbackTime = 100.0,
                referenceTime = 100.0,
            ),
            au.com.shiftyjelly.pocketcasts.repositories.fingerprint.FingerprintTimingManager.TimeMappingEntry(
                playbackTime = 120.0,
                referenceTime = 120.0,
            ),
            // 60s dynamically inserted ad: playback advances 65s while reference advances 5s
            au.com.shiftyjelly.pocketcasts.repositories.fingerprint.FingerprintTimingManager.TimeMappingEntry(
                playbackTime = 185.0,
                referenceTime = 125.0,
            ),
            au.com.shiftyjelly.pocketcasts.repositories.fingerprint.FingerprintTimingManager.TimeMappingEntry(
                playbackTime = 205.0,
                referenceTime = 145.0,
            ),
        )

        val gaps = detectDaiInsertionGaps(entries)

        assertEquals(listOf(120_000L..185_000L), gaps)
    }

    @Test
    fun `foreground attachment promotes background scan playhead and classifier change reuses transcript`() = runTest {
        val noBackupDir = temporaryFolder.newFolder("no-backup")
        val cacheDir = temporaryFolder.newFolder("cache-dir")
        val modelDir = temporaryFolder.newFolder("model-dir")
        val audioFile = temporaryFolder.newFile("podcast-72m.mp3").apply {
            writeBytes(ByteArray(128 * 1024) { (it % 211).toByte() })
        }

        val context = mock<Context>()
        whenever(context.noBackupFilesDir).thenReturn(noBackupDir)
        whenever(context.cacheDir).thenReturn(cacheDir)
        val model = mock<EnglishAdSpeechModel>()
        whenever(model.directory()).thenReturn(modelDir)
        val llmClassifier = mock<LlmAdClassifier>()
        val llmIntervals = listOf(AdSkipInterval(56 * 60 * 1000L + 20_000L, 56 * 60 * 1000L + 50_000L, hasReturnCue = true))
        whenever(llmClassifier.classify(any(), any(), any(), anyOrNull())).thenReturn(llmIntervals)
        val prefs = mock<AdSkipPreferences>()
        var currentConfig = LlmConfig(false, LlmProvider.OPENAI, "", "", "")
        whenever(prefs.getLlmConfig()).thenAnswer { currentConfig }
        whenever(prefs.getAsrModelPreset()).thenReturn(AsrModelPreset.ZIPFORMER_SMALL)

        val analysis = AdSkipAnalysis(
            context = context,
            model = model,
            showNotesManager = Lazy { mock<ShowNotesManager>() },
            transcriptManager = Lazy { mock<TranscriptManager>() },
            fingerprintTimingManager = Lazy { mock<FingerprintTimingManager>() },
            llmAdClassifier = llmClassifier,
            adSkipPreferences = prefs,
        )

        val durationUs = 72 * 60 * 1_000_000L
        val chunks = DownloadedAudioTranscriber.buildChunks(durationUs)
        val chunk0Started = CompletableDeferred<Unit>()
        val releaseChunk0 = CompletableDeferred<Unit>()
        val claimedOrder = CopyOnWriteArrayList<Int>()
        val asrRuns = AtomicInteger(0)
        var activePlayheadHint: au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.PlayheadHint? = null

        analysis.transcribeOverride = { _, _, _, playheadHint, _, _, onTranscriptReady, onProgress, onPartialSegments ->
            activePlayheadHint = playheadHint
            asrRuns.incrementAndGet()
            DownloadedAudioTranscriber.executeChunkedTranscription(
                chunks = chunks,
                durationUs = durationUs,
                playheadHint = playheadHint,
                workerCount = 1,
                onProgress = onProgress,
                onPartialSegments = onPartialSegments,
                workerDispatcher = Dispatchers.Default,
            ) { _, chunk, _ ->
                claimedOrder += chunk.index
                if (chunk.index == 0) {
                    chunk0Started.complete(Unit)
                    releaseChunk0.await()
                }
                val baseMs = chunk.primaryStartUs / 1000L
                DownloadedAudioTranscriber.ChunkResult(
                    segments = listOf(AdSpeechSegment(baseMs + 1_000L, baseMs + 2_000L, "chunk${chunk.index}")),
                    silenceRangesMs = emptyList(),
                )
            }.also(onTranscriptReady)
        }

        val bgJob = async(Dispatchers.Default) { analysis.backgroundScan(audioFile) }
        chunk0Started.await()

        val fgJob = async(Dispatchers.Default) {
            analysis.intervals(audioFile, startHintMs = 56 * 60 * 1000L)
        }
        val deadline = System.currentTimeMillis() + 5_000L
        while ((activePlayheadHint?.currentHintMs() ?: 0L) < 56 * 60 * 1000L && System.currentTimeMillis() < deadline) {
            Thread.sleep(5L)
        }
        releaseChunk0.complete(Unit)

        val bgResult = bgJob.await()
        val fgResult = fgJob.await()

        assertEquals(bgResult, fgResult)
        assertEquals(1, asrRuns.get())
        assertEquals(0, claimedOrder[0])
        assertEquals(7, claimedOrder[1])
        assertEquals((0..8).toSet(), claimedOrder.toSet())

        // Changing classifier (local -> LLM) must reuse persisted ASR transcript with zero new ASR runs.
        currentConfig = LlmConfig(true, LlmProvider.OPENAI, "test-key", "https://api.openai.com/v1", "gpt-4o-mini")
        val reclassified = analysis.intervals(audioFile, startHintMs = 0L)
        assertEquals(llmIntervals, reclassified)
        assertEquals(1, asrRuns.get())
        assertTrue(reclassified.isNotEmpty())
    }
}
