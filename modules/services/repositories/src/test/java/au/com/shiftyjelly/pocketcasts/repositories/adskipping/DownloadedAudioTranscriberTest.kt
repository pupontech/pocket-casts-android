package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.AsrChunkCheckpointStore
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DecoderBudget
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.PlayheadHint
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.SilenceDetector
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

@OptIn(ExperimentalCoroutinesApi::class)
class DownloadedAudioTranscriberTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun `playback gets the next shared decoder and cancellation releases capacity`() = runTest {
        val budget = DecoderBudget(3)
        val release = CompletableDeferred<Unit>()
        var active = 0
        val order = mutableListOf<String>()
        val running = List(3) {
            launch(start = CoroutineStart.UNDISPATCHED) {
                budget.withDecoder(background = true) {
                    active++
                    try {
                        release.await()
                    } finally {
                        active--
                    }
                }
            }
        }
        val queued = listOf(true, false).map { background ->
            launch(start = CoroutineStart.UNDISPATCHED) {
                budget.withDecoder(background) {
                    assertEquals(2, active)
                    order += if (background) "download" else "playback"
                }
            }
        }
        assertEquals(emptyList<String>(), order)
        running.first().cancel()
        queued.forEach { it.join() }
        assertEquals(listOf("playback", "download"), order)
        release.complete(Unit)
    }

    @Test
    fun `silence detector finds a contiguous low energy run of at least five hundred ms`() {
        val detector = SilenceDetector(timelineOffsetMs = 0L)
        val silence = ShortArray(SilenceDetector.WINDOW_SAMPLES * 6)
        val loud = ShortArray(SilenceDetector.WINDOW_SAMPLES * 3) { 10_000.toShort() }
        detector.accept(silence)
        detector.accept(loud)
        detector.accept(ShortArray(SilenceDetector.WINDOW_SAMPLES))

        assertEquals(listOf(0L..600L), detector.finish())
    }

    @Test
    fun `silence detector ignores runs shorter than the minimum duration`() {
        val detector = SilenceDetector(timelineOffsetMs = 1_000L)
        detector.accept(ShortArray(SilenceDetector.WINDOW_SAMPLES * 4))

        assertEquals(emptyList<LongRange>(), detector.finish())
    }

    @Test
    fun `chunks cover the episode with overlap and non overlapping primary ranges`() {
        val durationUs = 25 * 60 * 1_000_000L
        val chunks = DownloadedAudioTranscriber.buildChunks(durationUs)

        assertEquals(4, chunks.size)
        assertEquals(0L, chunks.first().primaryStartUs)
        assertEquals(durationUs, chunks.last().primaryEndUs)
        chunks.zipWithNext { current, next -> assertEquals(current.primaryEndUs, next.primaryStartUs) }
        chunks.forEach { chunk -> assertTrue(chunk.decodeEndUs >= chunk.decodeStartUs) }
    }

    @Test
    fun `playhead first ordering starts at the hint chunk then goes forward then earlier`() {
        val durationUs = 40 * 60 * 1_000_000L
        val chunks = DownloadedAudioTranscriber.buildChunks(durationUs)

        val order = DownloadedAudioTranscriber.playheadFirstOrder(chunks, startHintMs = 17 * 60 * 1000L)

        assertEquals(listOf(2, 3, 4, 1, 0), order)
    }

    @Test
    fun `speech batcher coalesces short gaps with zero padding and splits on long gaps`() {
        val flushed = mutableListOf<Triple<Int, Long, Long>>()
        val batcher = DownloadedAudioTranscriber.SpeechBatcher(
            sampleRate = 1_000,
            maxGapMs = 1_000L,
            maxBatchMs = 10_000L,
        ) { samples, startMs, endMs ->
            flushed += Triple(samples.size, startMs, endMs)
        }

        batcher.add(FloatArray(2_000) { 0.5f }, startMs = 1_000L, endMs = 3_000L)
        batcher.add(FloatArray(1_500) { 0.5f }, startMs = 3_500L, endMs = 5_000L) // 500ms gap -> coalesced
        batcher.add(FloatArray(1_000) { 0.5f }, startMs = 7_000L, endMs = 8_000L) // 2000ms gap -> flushes previous
        batcher.flush()

        assertEquals(
            listOf(
                Triple(4_000, 1_000L, 5_000L),
                Triple(1_000, 7_000L, 8_000L),
            ),
            flushed,
        )
    }

    @Test
    fun `tokensToWordSegments reconstructs lowercase BPE words with accurate timestamps and keepRange`() {
        val tokens = arrayOf("<blk>", "\u2581THIS", "\u2581SPONSOR", "ED", "\u2581BY", "\u2581", "A", "C", "ME")
        val timestamps = floatArrayOf(0.0f, 0.1f, 0.4f, 0.7f, 0.9f, 1.1f, 1.15f, 1.25f, 1.35f)

        val words = DownloadedAudioTranscriber.tokensToWordSegments(
            tokens = tokens,
            timestampsSec = timestamps,
            segmentStartMs = 10_000L,
            segmentEndMs = 11_600L,
            keepRangeMs = 10_200L..12_000L,
        )

        assertEquals(
            listOf(
                AdSpeechSegment(10_400L, 10_900L, "sponsored"),
                AdSpeechSegment(10_900L, 11_100L, "by"),
                AdSpeechSegment(11_100L, 11_600L, "acme"),
            ),
            words,
        )
    }

    @Test
    fun `anti aliased mono float resampler downsamples 48kHz stereo to 16kHz mono`() {
        val resampler = DownloadedAudioTranscriber.MonoFloatResampler(
            channels = 2,
            sampleRate = 48_000,
            encoding = android.media.AudioFormat.ENCODING_PCM_16BIT,
        )
        val inputFrames = 4800 // 100ms at 48 kHz
        val bytes = java.nio.ByteBuffer.allocate(inputFrames * 2 * 2).order(java.nio.ByteOrder.nativeOrder())
        repeat(inputFrames) {
            bytes.putShort(8_000)
            bytes.putShort(8_000)
        }
        bytes.flip()

        val outputCount = resampler.consume(bytes)

        // Expect ~1600 output samples (100ms at 16 kHz)
        assertTrue("Expected ~1600 samples, got $outputCount", outputCount in 1595..1605)
    }

    @Test
    fun `silence detector accepts float samples and merges overlapping silence ranges`() {
        val detector = SilenceDetector(timelineOffsetMs = 0L)
        detector.acceptFloats(FloatArray(SilenceDetector.WINDOW_SAMPLES * 6))
        detector.acceptFloats(FloatArray(SilenceDetector.WINDOW_SAMPLES * 2) { 0.5f })

        assertEquals(listOf(0L..600L), detector.finish())
        assertEquals(
            listOf(100L..800L, 1_000L..1_500L),
            DownloadedAudioTranscriber.mergeSilenceRanges(listOf(100L..500L, 400L..800L, 1_000L..1_500L)),
        )
    }

    @Test
    fun `promoting playhead mid-scan reorders unclaimed chunks to minute 56 while preserving chunk 0 and final intervals`() = runTest {
        val durationUs = 72 * 60 * 1_000_000L
        val chunks = DownloadedAudioTranscriber.buildChunks(durationUs)
        assertEquals(9, chunks.size)

        // Synthetic sponsor read inside chunk 7 (minute 56..64) and normal speech elsewhere.
        fun syntheticChunk(chunk: DownloadedAudioTranscriber.ChunkSpec): DownloadedAudioTranscriber.ChunkResult {
            val baseMs = chunk.primaryStartUs / 1000L
            return if (chunk.index == 7) {
                val words = listOf(
                    "this", "episode", "is", "brought", "to", "you", "by", "acme",
                    "go", "to", "acme", "dot", "com", "slash", "pod", "and", "use",
                    "promo", "code", "save", "twenty", "percent", "off", "today",
                    "now", "back", "to", "the", "show",
                )
                val segs = words.mapIndexed { idx, w ->
                    val start = baseMs + 20_000L + idx * 1_000L
                    AdSpeechSegment(start, start + 900L, w)
                }
                DownloadedAudioTranscriber.ChunkResult(
                    segments = segs,
                    silenceRangesMs = listOf((baseMs + 19_000L)..(baseMs + 20_000L), (baseMs + 49_000L)..(baseMs + 50_000L)),
                )
            } else {
                DownloadedAudioTranscriber.ChunkResult(
                    segments = listOf(AdSpeechSegment(baseMs + 1_000L, baseMs + 2_000L, "discussion")),
                    silenceRangesMs = listOf((baseMs + 5_000L)..(baseMs + 5_600L)),
                )
            }
        }

        // Uninterrupted baseline scan.
        val baselineResult = DownloadedAudioTranscriber.executeChunkedTranscription(
            chunks = chunks,
            durationUs = durationUs,
            playheadHint = PlayheadHint(0L),
            workerCount = 1,
            workerDispatcher = StandardTestDispatcher(testScheduler),
            decodeChunk = { _, chunk, _ -> syntheticChunk(chunk) },
        )
        val baselineIntervals = AdDetector.detect(baselineResult.segments, baselineResult.silenceRangesMs)
        assertTrue("Expected sponsor interval in baseline", baselineIntervals.isNotEmpty())

        // Background scan starts at 0; while chunk 0 is in flight, playback resumes at minute 56.
        val chunk0Started = CompletableDeferred<Unit>()
        val releaseChunk0 = CompletableDeferred<Unit>()
        val claimedOrder = CopyOnWriteArrayList<Int>()
        val hint = PlayheadHint(0L)
        var firstRelevantMarkerTimeMs: Long? = null
        val startVirtualMs = testScheduler.currentTime

        val scanDeferred = async {
            DownloadedAudioTranscriber.executeChunkedTranscription(
                chunks = chunks,
                durationUs = durationUs,
                playheadHint = hint,
                workerCount = 1,
                workerDispatcher = StandardTestDispatcher(testScheduler),
                onPartialSegments = { segs, silences ->
                    val detected = AdDetector.detect(segs, silences)
                    if (firstRelevantMarkerTimeMs == null && detected.any { it.startMs >= 56 * 60 * 1000L }) {
                        firstRelevantMarkerTimeMs = testScheduler.currentTime - startVirtualMs
                    }
                },
                decodeChunk = { _, chunk, _ ->
                    claimedOrder += chunk.index
                    if (chunk.index == 0) {
                        chunk0Started.complete(Unit)
                        releaseChunk0.await()
                    }
                    delay(1_000L)
                    syntheticChunk(chunk)
                },
            )
        }

        chunk0Started.await()
        hint.promote(56 * 60 * 1000L)
        releaseChunk0.complete(Unit)

        val promotedResult = scanDeferred.await()
        val totalScanTimeMs = testScheduler.currentTime - startVirtualMs
        val promotedIntervals = AdDetector.detect(promotedResult.segments, promotedResult.silenceRangesMs)

        // Chunk 0 stayed in flight, next claimed chunk covered minute 56 (chunk 7), every chunk decoded once.
        assertEquals(0, claimedOrder[0])
        assertEquals(7, claimedOrder[1])
        assertEquals(9, claimedOrder.size)
        assertEquals((0..8).toSet(), claimedOrder.toSet())
        assertEquals(baselineResult, promotedResult)
        assertEquals(baselineIntervals, promotedIntervals)
        assertTrue(
            "Expected first relevant marker (${firstRelevantMarkerTimeMs}ms) well before total scan (${totalScanTimeMs}ms)",
            (firstRelevantMarkerTimeMs ?: Long.MAX_VALUE) < totalScanTimeMs / 2,
        )
    }

    @Test
    fun `checkpointing resumes remaining chunks including empty chunks handles corruption and isolates changed downloads`() = runTest {
        val durationUs = 40 * 60 * 1_000_000L // 5 chunks
        val chunks = DownloadedAudioTranscriber.buildChunks(durationUs)
        val storeDir = temporaryFolder.newFolder("checkpoints")
        val store = AsrChunkCheckpointStore(storeDir, maxSessions = 2, maxTotalBytes = 1024 * 1024)

        val fileV1 = temporaryFolder.newFile("episode-same-uuid.mp3").apply {
            writeBytes(ByteArray(128 * 1024) { (it % 199).toByte() })
        }
        val fpV1 = fastAdSkipFingerprint(fileV1)
        val keyV1 = AsrChunkCheckpointStore.SessionKey(
            fingerprint = fpV1,
            modelVersion = EnglishAdSpeechModel.MODEL_VERSION_ID,
            durationUs = durationUs,
        )

        fun syntheticChunk(chunk: DownloadedAudioTranscriber.ChunkSpec): DownloadedAudioTranscriber.ChunkResult {
            val baseMs = chunk.primaryStartUs / 1000L
            return when (chunk.index) {
                1 -> DownloadedAudioTranscriber.ChunkResult(emptyList(), emptyList())

                // valid empty chunk
                3 -> {
                    val words = listOf(
                        "sponsored", "by", "widget", "visit", "widget", "dot", "com",
                        "slash", "show", "use", "code", "widget", "for", "twenty",
                        "percent", "off", "back", "to", "the", "episode",
                    )
                    DownloadedAudioTranscriber.ChunkResult(
                        segments = words.mapIndexed { i, w ->
                            AdSpeechSegment(baseMs + 10_000L + i * 1_000L, baseMs + 10_900L + i * 1_000L, w)
                        },
                        silenceRangesMs = listOf((baseMs + 9_000L)..(baseMs + 10_000L), (baseMs + 30_000L)..(baseMs + 31_000L)),
                    )
                }

                else -> DownloadedAudioTranscriber.ChunkResult(
                    segments = listOf(AdSpeechSegment(baseMs + 500L, baseMs + 1_500L, "word${chunk.index}")),
                    silenceRangesMs = listOf((baseMs + 2_000L)..(baseMs + 2_600L)),
                )
            }
        }

        // Uninterrupted baseline.
        val baseline = DownloadedAudioTranscriber.executeChunkedTranscription(
            chunks = chunks,
            durationUs = durationUs,
            playheadHint = PlayheadHint(0L),
            workerCount = 1,
            workerDispatcher = StandardTestDispatcher(testScheduler),
            decodeChunk = { _, chunk, _ -> syntheticChunk(chunk) },
        )
        val baselineIntervals = AdDetector.detect(baseline.segments, baseline.silenceRangesMs)

        // First run: cancel after 2 completed chunks (0 and valid empty chunk 1).
        val firstRunDecoded = mutableListOf<Int>()
        try {
            store.openSession(keyV1).use { session ->
                DownloadedAudioTranscriber.executeChunkedTranscription(
                    chunks = chunks,
                    durationUs = durationUs,
                    playheadHint = PlayheadHint(0L),
                    workerCount = 1,
                    checkpointSession = session,
                    workerDispatcher = StandardTestDispatcher(testScheduler),
                    decodeChunk = { _, chunk, _ ->
                        if (firstRunDecoded.size == 2) throw CancellationException("simulated cancel")
                        firstRunDecoded += chunk.index
                        syntheticChunk(chunk)
                    },
                )
            }
        } catch (_: CancellationException) {
            // expected
        }
        assertEquals(listOf(0, 1), firstRunDecoded)

        // Second run: resumes and decodes ONLY remaining chunks 2, 3, 4 (chunk 1 empty checkpoint reused!).
        val resumedDecoded = mutableListOf<Int>()
        val resumed = store.openSession(keyV1).use { session ->
            DownloadedAudioTranscriber.executeChunkedTranscription(
                chunks = chunks,
                durationUs = durationUs,
                playheadHint = PlayheadHint(0L),
                workerCount = 1,
                checkpointSession = session,
                workerDispatcher = StandardTestDispatcher(testScheduler),
                decodeChunk = { _, chunk, _ ->
                    resumedDecoded += chunk.index
                    syntheticChunk(chunk)
                },
            )
        }
        assertEquals(listOf(2, 3, 4), resumedDecoded)
        assertEquals(baseline, resumed)
        assertEquals(baselineIntervals, AdDetector.detect(resumed.segments, resumed.silenceRangesMs))

        // Corrupt chunk 0 checkpoint -> only chunk 0 re-decodes and recovers cleanly.
        val sessionDir = File(storeDir, keyV1.directoryName())
        File(sessionDir, "chunk-0.gz").writeBytes(byteArrayOf(0x1f, 0x00, 0x42, 0x99.toByte()))
        val afterCorruptDecoded = mutableListOf<Int>()
        val afterCorrupt = store.openSession(keyV1).use { session ->
            DownloadedAudioTranscriber.executeChunkedTranscription(
                chunks = chunks,
                durationUs = durationUs,
                playheadHint = PlayheadHint(0L),
                workerCount = 1,
                checkpointSession = session,
                workerDispatcher = StandardTestDispatcher(testScheduler),
                decodeChunk = { _, chunk, _ ->
                    afterCorruptDecoded += chunk.index
                    syntheticChunk(chunk)
                },
            )
        }
        assertEquals(listOf(0), afterCorruptDecoded)
        assertEquals(baseline, afterCorrupt)

        // Changed download using the SAME episode file path/UUID -> different fingerprint, fresh decode.
        fileV1.writeBytes(ByteArray(128 * 1024) { ((it + 7) % 199).toByte() })
        val fpV2 = fastAdSkipFingerprint(fileV1)
        assertNotEquals(fpV1, fpV2)
        val keyV2 = keyV1.copy(fingerprint = fpV2)
        val changedDownloadDecoded = mutableListOf<Int>()
        store.openSession(keyV2).use { session ->
            DownloadedAudioTranscriber.executeChunkedTranscription(
                chunks = chunks,
                durationUs = durationUs,
                playheadHint = PlayheadHint(0L),
                workerCount = 1,
                checkpointSession = session,
                workerDispatcher = StandardTestDispatcher(testScheduler),
                decodeChunk = { _, chunk, _ ->
                    changedDownloadDecoded += chunk.index
                    syntheticChunk(chunk)
                },
            )
        }
        assertEquals(listOf(0, 1, 2, 3, 4), changedDownloadDecoded)

        // Pruning bounds sessions to maxSessions=2 while NEVER evicting an active session mid-scan.
        val activeKey = keyV1.copy(fingerprint = "active-scan-fp")
        val oldKey = keyV1.copy(fingerprint = "old-scan-fp")
        store.openSession(oldKey).use { it.write(chunks[0], syntheticChunk(chunks[0])) }
        val oldDir = File(storeDir, oldKey.directoryName())
        oldDir.listFiles()?.forEach { it.setLastModified(1_000L) }
        oldDir.setLastModified(1_000L)

        store.openSession(activeKey).use { activeSession ->
            activeSession.write(chunks[0], syntheticChunk(chunks[0]))
            // Make active directory appear oldest on disk; prune must still protect it!
            val activeDir = File(storeDir, activeKey.directoryName())
            activeDir.listFiles()?.forEach { it.setLastModified(1L) }
            activeDir.setLastModified(1L)
            store.pruneInactive()
            assertTrue(activeDir.isDirectory)
            assertFalse(oldDir.exists())
        }
    }

    @Test
    fun `model release coordinator schedules zero idle jobs and defers release during active scans`() {
        var scheduledCount = 0
        var lastDelayMs = -1L
        var pendingAction: (() -> Unit)? = null
        var releaseCount = 0
        val coordinator = DownloadedAudioTranscriber.ModelReleaseCoordinator(
            idleUnloadDelayMs = 60_000L,
            scheduleJob = { delayMs, action ->
                scheduledCount++
                lastDelayMs = delayMs
                pendingAction = action
                Job()
            },
        )

        // Repeated release requests while idle and unloaded schedule zero jobs.
        repeat(20) {
            assertFalse(coordinator.requestReleaseAsync { releaseCount++ })
        }
        assertEquals(0, scheduledCount)
        assertEquals(0, releaseCount)

        // Active scan loads model; disabling mid-scan defers release without unloading live model.
        coordinator.onTranscribeStarted()
        coordinator.onModelLoaded()
        assertFalse(coordinator.requestReleaseAsync { coordinator.releaseNowIfIdle { releaseCount++ } })
        assertEquals(0, scheduledCount)
        assertEquals(0, releaseCount)

        // When scan finishes, deferred release schedules immediately (delay 0ms) and unloads safely.
        coordinator.onTranscribeFinished { coordinator.releaseNowIfIdle { releaseCount++ } }
        assertEquals(1, scheduledCount)
        assertEquals(0L, lastDelayMs)
        pendingAction?.invoke()
        assertEquals(1, releaseCount)

        // Subsequent release requests once unloaded schedule zero additional jobs.
        repeat(10) {
            assertFalse(coordinator.requestReleaseAsync { coordinator.releaseNowIfIdle { releaseCount++ } })
        }
        assertEquals(1, scheduledCount)
    }
}
