package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.Context
import au.com.shiftyjelly.pocketcasts.models.to.Transcript
import au.com.shiftyjelly.pocketcasts.models.to.TranscriptEntry
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.SponsorSkipperAudio
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve.SponsorSieveClassifier
import au.com.shiftyjelly.pocketcasts.repositories.fingerprint.FingerprintTimingManager
import au.com.shiftyjelly.pocketcasts.repositories.shownotes.ShowNotesManager
import au.com.shiftyjelly.pocketcasts.repositories.transcript.TranscriptManager
import au.com.shiftyjelly.pocketcasts.servers.shownotes.ShowNotesState
import dagger.Lazy
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeFalse
import org.junit.Assume.assumeTrue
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
        assumeFalse(SponsorSieveClassifier.enabled)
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
    fun `transcript identity separates chapter-snapped results and excluded windows`() {
        val segments = adSegments()
        val unsnapped = transcriptCacheKey("episode", segments, localConfig)
        val chapters = listOf(10_000L, 17_000L)
        val snapped = transcriptCacheKey("episode", segments, localConfig, chapters)
        if (SponsorSieveClassifier.isDimensity1080Tuned) {
            assertNotEquals(unsnapped, snapped)
            assertNotEquals(snapped, transcriptCacheKey("episode", segments, localConfig, listOf(10_000L, 18_000L)))
        } else {
            assertEquals(unsnapped, snapped)
        }
        val excluded = transcriptCacheKey("episode", segments, localConfig, chapters, listOf(10_000L..17_000L))
        assertEquals(!SponsorSieveClassifier.enabled, snapped == excluded)
    }

    @Test
    fun `asr transcript cache gzipped round trip preserves segments and silences`() {
        val dir = temporaryFolder.newFolder("asr-cache")
        val entry = File(dir, "sample.gz")
        val original = DownloadedAudioTranscriber.TranscriptionResult(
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
        assumeFalse(SponsorSieveClassifier.enabled || SponsorSkipperAudio.enabled)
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
        val llmIntervals = listOf(
            AdSkipInterval(56 * 60 * 1000L + 20_000L, 56 * 60 * 1000L + 50_000L, hasReturnCue = true),
        )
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

    @Test
    fun `shadow classifier records comparison without altering primary intervals`() = runTest {
        assumeFalse(SponsorSieveClassifier.enabled || SponsorSkipperAudio.enabled)
        val noBackupDir = temporaryFolder.newFolder("shadow-no-backup")
        val cacheDir = temporaryFolder.newFolder("shadow-cache")
        val modelDir = temporaryFolder.newFolder("shadow-model")
        val audioFile = temporaryFolder.newFile("shadow-ep.mp3").apply {
            writeBytes(ByteArray(32 * 1024) { it.toByte() })
        }

        val context = mock<Context>()
        whenever(context.noBackupFilesDir).thenReturn(noBackupDir)
        whenever(context.cacheDir).thenReturn(cacheDir)
        val model = mock<EnglishAdSpeechModel>()
        whenever(model.directory()).thenReturn(modelDir)
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.getLlmConfig()).thenReturn(LlmConfig(false, LlmProvider.OPENAI, "", "", ""))
        whenever(prefs.getAsrModelPreset()).thenReturn(AsrModelPreset.ZIPFORMER_SMALL)

        val analysis = AdSkipAnalysis(
            context = context,
            model = model,
            showNotesManager = Lazy { mock<ShowNotesManager>() },
            transcriptManager = Lazy { mock<TranscriptManager>() },
            fingerprintTimingManager = Lazy { mock<FingerprintTimingManager>() },
            llmAdClassifier = mock(),
            adSkipPreferences = prefs,
        )
        analysis.transcribeOverride = { _, _, _, _, _, _, onTranscriptReady, _, _ ->
            DownloadedAudioTranscriber.TranscriptionResult(
                segments = listOf(AdSpeechSegment(0L, 5_000L, "Normal podcast intro.")),
                silenceRangesMs = emptyList(),
            ).also(onTranscriptReady)
        }
        analysis.shadowClassifierProvider = {
            "tier1-shadow-v1" to object : AdTranscriptClassifier {
                override fun classify(
                    segments: List<AdSpeechSegment>,
                    silenceRangesMs: List<LongRange>,
                    episodeContext: EpisodeAdContext?,
                ): List<ClassifiedAdInterval> = listOf(
                    ClassifiedAdInterval(
                        startMs = 0L,
                        endMs = 5_000L,
                        hasReturnCue = false,
                        provenance = AdDetectionProvenance.LOCAL_CLASSIFIER,
                        playbackAction = AdPlaybackAction.SUGGEST_ONLY,
                        confidence = 0.88,
                        timingConfidence = 0.5,
                    ),
                )
            }
        }

        val primary = analysis.intervals(audioFile)
        assertTrue(primary.isEmpty())
        val shadowDir = java.io.File(noBackupDir, "ad-skip-v6/shadow")
        val summaries = AdClassifierShadowRecorder(shadowDir).readRecords()
        assertEquals(1, summaries.size)
        assertEquals("local", summaries.single().primarySource)
        assertEquals("tier1-shadow-v1", summaries.single().shadowVersion)
        assertEquals(0, summaries.single().primaryCount)
        assertEquals(1, summaries.single().shadowCount)
        assertEquals(5_000L, summaries.single().shadowOnlyMs)

        val shadowFailureFile = temporaryFolder.newFile("shadow-failure.mp3").apply {
            writeBytes(ByteArray(32 * 1024) { (it * 7).toByte() })
        }
        analysis.shadowClassifierProvider = { error("shadow model failure") }
        assertTrue(analysis.intervals(shadowFailureFile).isEmpty())
    }

    @Test
    fun `scanDaiWindows reuses cached intervals on second call`() = runTest {
        assumeFalse(SponsorSkipperAudio.enabled)
        val noBackupDir = temporaryFolder.newFolder("dai-no-backup")
        val cacheDir = temporaryFolder.newFolder("dai-cache")
        val modelDir = temporaryFolder.newFolder("dai-model")
        val audioFile = temporaryFolder.newFile("dai-ep.mp3").apply {
            writeBytes(ByteArray(32 * 1024) { (it * 3).toByte() })
        }

        val context = mock<Context>()
        whenever(context.noBackupFilesDir).thenReturn(noBackupDir)
        whenever(context.cacheDir).thenReturn(cacheDir)
        val model = mock<EnglishAdSpeechModel>()
        whenever(model.isInstalled()).thenReturn(true)
        whenever(model.directory()).thenReturn(modelDir)
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.getLlmConfig()).thenReturn(LlmConfig(false, LlmProvider.OPENAI, "", "", ""))
        whenever(prefs.getAsrModelPreset()).thenReturn(AsrModelPreset.ZIPFORMER_SMALL)

        val analysis = AdSkipAnalysis(
            context = context,
            model = model,
            showNotesManager = Lazy { mock<ShowNotesManager>() },
            transcriptManager = Lazy { mock<TranscriptManager>() },
            fingerprintTimingManager = Lazy { mock<FingerprintTimingManager>() },
            llmAdClassifier = mock(),
            adSkipPreferences = prefs,
        )
        val calls = AtomicInteger(0)
        val expected = listOf(AdSkipInterval(125_000L, 155_000L, hasReturnCue = true))
        analysis.daiWindowClassifierOverride = { _, _, _, _ ->
            calls.incrementAndGet()
            expected
        }

        val first = analysis.scanDaiWindows(audioFile, listOf(120_000L..180_000L))
        val second = analysis.scanDaiWindows(audioFile, listOf(120_000L..180_000L))

        assertEquals(expected, first)
        assertEquals(expected, second)
        assertEquals(1, calls.get())
    }

    @Test
    fun `fast-first cascade emits partial rule intervals during ASR before scan completes`() = runTest {
        assumeFalse(SponsorSieveClassifier.enabled || SponsorSkipperAudio.enabled)
        val analysis = newAnalysis()
        val transcript = DownloadedAudioTranscriber.TranscriptionResult(adSegments(), emptyList())
        val receivedPartials = mutableListOf<List<AdSkipInterval>>()
        analysis.transcribeOverride = { _, _, _, _, _, _, onTranscriptReady, _, onPartialSegments ->
            onPartialSegments(transcript.segments, transcript.silenceRangesMs)
            assertTrue(receivedPartials.single().isNotEmpty())
            transcript.also(onTranscriptReady)
        }

        val finalIntervals = analysis.intervals(
            temporaryFolder.newFile(),
            onPartialIntervals = { receivedPartials += it },
        )

        assertEquals(finalIntervals, receivedPartials.single())
        assertTrue(finalIntervals.all { it.playbackAction == AdPlaybackAction.AUTO_ELIGIBLE })
    }

    @Test
    fun `LLM scan publishes rule candidates as suggestions until classification completes`() = runTest {
        assumeFalse(SponsorSieveClassifier.enabled || SponsorSkipperAudio.enabled)
        val llm = mock<LlmAdClassifier>()
        val confirmed = listOf(AdSkipInterval(70_000L, 90_000L, true))
        whenever(llm.classify(any(), any(), any(), anyOrNull())).thenReturn(confirmed)
        val analysis = newAnalysis(config = llmConfig, llm = llm)
        val transcript = DownloadedAudioTranscriber.TranscriptionResult(adSegments(), emptyList())
        val receivedPartials = mutableListOf<List<AdSkipInterval>>()
        analysis.transcribeOverride = { _, _, _, _, _, _, onTranscriptReady, _, onPartialSegments ->
            onPartialSegments(transcript.segments, transcript.silenceRangesMs)
            transcript.also(onTranscriptReady)
        }

        val finalIntervals = analysis.intervals(
            temporaryFolder.newFile(),
            onPartialIntervals = { receivedPartials += it },
        )

        assertTrue(receivedPartials.single().isNotEmpty())
        assertTrue(receivedPartials.single().all { it.playbackAction == AdPlaybackAction.SUGGEST_ONLY })
        assertEquals(confirmed, finalIntervals)
    }

    @Test
    fun `neural snapshots replace earlier rule and neural intervals in ASR partials`() = runTest {
        assumeTrue(SponsorSieveClassifier.enabled && !SponsorSkipperAudio.enabled)
        val analysis = newAnalysis()
        val chapters = listOf(20_000L, 30_000L)
        val excluded = listOf(20_000L..30_000L)
        val first = listOf(AdSkipInterval(45_000L, 65_000L, true))
        val revised = listOf(AdSkipInterval(47_000L, 60_000L, true))
        val transcript = DownloadedAudioTranscriber.TranscriptionResult(adSegments(), emptyList())
        val receivedPartials = mutableListOf<List<AdSkipInterval>>()
        analysis.transcribeOverride = { _, _, _, _, _, _, onTranscriptReady, _, onPartialSegments ->
            onPartialSegments(transcript.segments, transcript.silenceRangesMs)
            transcript.also(onTranscriptReady)
        }
        analysis.classifyWithSponsorSieve = { _, _, _, _, ranges, boundaries, _, publish ->
            assertEquals(excluded, ranges)
            assertEquals(chapters, boundaries)
            requireNotNull(publish)(first)
            publish(revised)
            revised
        }

        val finalIntervals = analysis.intervals(
            file = temporaryFolder.newFile(),
            onPartialIntervals = { receivedPartials += it },
            chapterBoundariesMs = chapters,
            excludedRangesMs = excluded,
        )

        assertEquals(3, receivedPartials.size)
        assertTrue(receivedPartials.first().isNotEmpty())
        assertTrue(receivedPartials.first().all { it.playbackAction == AdPlaybackAction.SUGGEST_ONLY })
        assertEquals(listOf(first, revised), receivedPartials.drop(1))
        assertEquals(revised, finalIntervals)
    }

    @Test
    fun `transcript failure preserves show note intervals and discards provisional rules`() = runTest {
        assumeTrue(SponsorSieveClassifier.enabled)
        val showNotes = mock<ShowNotesManager>()
        val html = "<p>0:40 Ad break</p><p>1:00 Interview</p>"
        whenever(showNotes.loadShowNotes("podcast", "episode")).thenReturn(ShowNotesState.Loaded(html))
        val transcript = mock<TranscriptManager>()
        whenever(transcript.observeIsTranscriptAvailable("episode", preferMinusPod = false)).thenReturn(flowOf(true))
        val entries = adSegments().map { TranscriptEntry.Text(it.text, it.startMs, it.endMs) }
        whenever(transcript.loadTranscript("episode", preferMinusPod = false)).thenReturn(Transcript.TextPreview.copy(entries = entries))
        val analysis = newAnalysis(showNotes = showNotes, transcript = transcript)
        val excluded = listOf(90_000L..110_000L)
        analysis.classifyWithSponsorSieve = { _, _, _, _, ranges, _, _, _ ->
            assertEquals(excluded, ranges)
            error("Transient neural failure")
        }
        val partials = mutableListOf<List<AdSkipInterval>>()

        val result = analysis.fastAnalysis(
            "podcast",
            "episode",
            120_000L,
            onPartialIntervals = { partials += it },
            excludedRangesMs = excluded,
        )

        val expected = listOf(AdSkipInterval(40_000L, 60_000L, true))
        val rulePartials = partials.single() - expected.toSet()
        assertTrue(rulePartials.isNotEmpty())
        assertTrue(rulePartials.all { it.playbackAction == AdPlaybackAction.SUGGEST_ONLY })
        assertEquals(expected, result.intervals)
        assertEquals(expected, result.showNotesIntervals)
        assertFalse(result.shouldSkipLocalTranscription)

        analysis.classifyWithSponsorSieve = { _, _, _, _, _, _, _, _ ->
            throw CancellationException("transcript canceled")
        }
        val canceled = runCatching { analysis.fastAnalysis("podcast", "episode", 120_000L) }
        assertTrue(canceled.exceptionOrNull() is CancellationException)
    }

    @Test
    fun `short DAI uses padded context and clips neural detections to edges around the window`() = runTest {
        assumeTrue(SponsorSieveClassifier.enabled && !SponsorSkipperAudio.enabled)
        val analysis = newAnalysis()
        analysis.transcribeDaiWindow = { _, _, start, end, _ ->
            assertEquals(0L, start)
            assertEquals(45_000L, end)
            DownloadedAudioTranscriber.TranscriptionResult(adSegments(), emptyList())
        }
        analysis.classifyWithSponsorSieve = { _, _, _, _, _, _, _, _ ->
            listOf(AdSkipInterval(0L, 4_000L, true), AdSkipInterval(5_000L, 40_000L, true))
        }

        val result = analysis.scanDaiWindows(temporaryFolder.newFile(), listOf(8_000L..30_000L))

        assertEquals(listOf(AdSkipInterval(5_000L, 33_000L, true)), result)
    }

    @Test
    fun `short DAI falls back to rule detections inside the window when neural results are empty`() = runTest {
        assumeTrue(SponsorSieveClassifier.enabled && !SponsorSkipperAudio.enabled)
        val analysis = newAnalysis()
        val inside = adSegments()
        val before = inside.map { it.copy(startMs = it.startMs - 10_000L, endMs = it.endMs - 10_000L) }
        analysis.transcribeDaiWindow = { _, _, _, _, _ ->
            DownloadedAudioTranscriber.TranscriptionResult(before + inside, emptyList())
        }
        analysis.classifyWithSponsorSieve = { _, _, _, _, _, _, _, _ -> emptyList() }

        val result = analysis.scanDaiWindows(temporaryFolder.newFile(), listOf(9_000L..29_000L))

        assertTrue(result.isNotEmpty())
        assertEquals(AdDetector.detect(inside), result)
    }

    @Test
    fun `downloaded audio SponsorSieve failure falls back to rules without poisoning neural cache`() = runTest {
        assumeTrue(SponsorSieveClassifier.enabled && !SponsorSkipperAudio.enabled)
        val analysis = newAnalysis()
        val segments = adSegments()
        analysis.transcribeOverride = { _, _, _, _, _, _, onReady, _, _ ->
            DownloadedAudioTranscriber.TranscriptionResult(segments, emptyList()).also(onReady)
        }
        var calls = 0
        val expectedNeural = listOf(AdSkipInterval(10_000L, 32_000L, false))
        analysis.classifyWithSponsorSieve = { _, _, _, _, _, _, _, _ ->
            calls++
            if (calls == 1) error("ORT OOM") else expectedNeural
        }
        val file = temporaryFolder.newFile("episode.mp3").apply { writeBytes(ByteArray(32)) }

        val first = analysis.intervals(file)
        assertEquals(AdDetector.detect(segments), first)

        val second = analysis.intervals(file)
        assertEquals(expectedNeural, second)
        assertEquals(2, calls)
    }

    @Test
    fun `failed DAI LLM classification is retried and a confirmed empty response is cached`() = runTest {
        assumeFalse(SponsorSieveClassifier.enabled || SponsorSkipperAudio.enabled)
        val llm = mock<LlmAdClassifier>()
        whenever(llm.classify(any(), any(), any(), anyOrNull())).thenReturn(null).thenReturn(emptyList())
        val analysis = newAnalysis(config = llmConfig, llm = llm)
        var transcriptions = 0
        analysis.transcribeDaiWindow = { _, _, start, end, _ ->
            transcriptions++
            assertEquals(9_000L, start)
            assertEquals(29_000L, end)
            DownloadedAudioTranscriber.TranscriptionResult(adSegments(), emptyList())
        }
        val file = temporaryFolder.newFile()
        val windows = listOf(9_000L..29_000L)

        assertTrue(analysis.scanDaiWindows(file, windows).isNotEmpty())
        assertTrue(analysis.scanDaiWindows(file, windows).isEmpty())
        assertTrue(analysis.scanDaiWindows(file, windows).isEmpty())
        assertEquals(2, transcriptions)
    }

    private suspend fun newAnalysis(
        config: LlmConfig = localConfig,
        llm: LlmAdClassifier = mock(),
        showNotes: ShowNotesManager = mock(),
        transcript: TranscriptManager = mock(),
    ): AdSkipAnalysis {
        val context = mock<Context>()
        whenever(context.noBackupFilesDir).thenReturn(temporaryFolder.newFolder())
        whenever(context.cacheDir).thenReturn(temporaryFolder.newFolder())
        val model = mock<EnglishAdSpeechModel>()
        whenever(model.isInstalled()).thenReturn(true)
        whenever(model.directory()).thenReturn(temporaryFolder.newFolder())
        val prefs = mock<AdSkipPreferences>()
        whenever(prefs.getLlmConfig()).thenReturn(config)
        whenever(prefs.getAsrModelPreset()).thenReturn(AsrModelPreset.ZIPFORMER_SMALL)
        return AdSkipAnalysis(context, model, Lazy { showNotes }, Lazy { transcript }, Lazy { mock() }, llm, prefs)
    }

    private fun adSegments() = listOf(
        AdSpeechSegment(10_000L, 12_000L, "This episode is sponsored by Acme."),
        AdSpeechSegment(12_000L, 15_000L, "Go to acme.com/podcast and use code PODCAST for 20% off."),
        AdSpeechSegment(15_000L, 17_000L, "Now back to the show."),
    )

    private val localConfig = LlmConfig(false, LlmProvider.OPENAI, "", "", "")
    private val llmConfig = localConfig.copy(enabled = true, apiKey = "test-key")
}
