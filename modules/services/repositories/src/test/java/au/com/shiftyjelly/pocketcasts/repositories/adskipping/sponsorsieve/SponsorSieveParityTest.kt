package au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve

import au.com.shiftyjelly.pocketcasts.repositories.adskipping.NumberedUtterance
import java.io.File
import kotlin.math.abs
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class SponsorSieveParityTest {
    @Test
    fun `modernbert byte-level BPE tokenizer matches huggingface tokenizers`() {
        val modelDir = modelDirOrSkip()
        val tokenizer = ModernBertTokenizer.fromFile(File(modelDir, "tokenizer.json"))
        val cases = JSONArray(resource("tokenizer_cases.json").bufferedReader().use { it.readText() })
        for (i in 0 until cases.length()) {
            val case = cases.getJSONObject(i)
            val text = case.getString("text")
            val expectedIds = case.getJSONArray("ids")
            val expected = IntArray(expectedIds.length()) { expectedIds.getInt(it) }
            val actual = tokenizer.encode(text)
            assertArrayEquals("tokenizer case $i: ${text.take(40)}", expected, actual)
        }
    }

    @Test
    fun `span decoder matches upstream segments_to_spans`() {
        val cases = JSONArray(resource("span_cases.json").bufferedReader().use { it.readText() })
        for (i in 0 until cases.length()) {
            val case = cases.getJSONObject(i)
            val segsJson = case.getJSONArray("segments")
            val utterances = List(segsJson.length()) { idx ->
                val obj = segsJson.getJSONObject(idx)
                NumberedUtterance(
                    index = idx,
                    startMs = Math.round(obj.getDouble("start") * 1000.0),
                    endMs = Math.round(obj.getDouble("end") * 1000.0),
                    text = obj.getString("text"),
                )
            }
            val probsJson = case.getJSONArray("probs")
            val probs = DoubleArray(probsJson.length()) { probsJson.getDouble(it) }
            val actual = SponsorSieveSpanDecoder.decodeSpans(utterances, probs)
            val expected = case.getJSONArray("expected")
            assertEquals("span case $i count", expected.length(), actual.size)
            for (s in actual.indices) {
                val exp = expected.getJSONObject(s)
                assertEquals("span case $i start", Math.round(exp.getDouble("start") * 1000.0), actual[s].startMs)
                assertEquals("span case $i end", Math.round(exp.getDouble("end") * 1000.0), actual[s].endMs)
            }
        }
    }

    @Test
    fun `window starts cover sequence with overlap`() {
        assertEquals(listOf(0), SponsorSieveSpanDecoder.windowStarts(500, 1022, 512))
        assertEquals(listOf(0), SponsorSieveSpanDecoder.windowStarts(1022, 1022, 512))
        assertEquals(listOf(0, 178), SponsorSieveSpanDecoder.windowStarts(1200, 1022, 512))
        assertEquals(listOf(0, 512, 1024, 1478), SponsorSieveSpanDecoder.windowStarts(2500, 1022, 512))
    }

    @Test
    fun `end-to-end native ONNX inference matches upstream python reference`() = runBlocking {
        val modelDir = modelDirOrSkip()
        val fixture = JSONObject(resource("e2e_episode.json").bufferedReader().use { it.readText() })
        val segsJson = fixture.getJSONArray("segments")
        val utterances = List(segsJson.length()) { idx ->
            val obj = segsJson.getJSONObject(idx)
            NumberedUtterance(
                index = idx,
                startMs = Math.round(obj.getDouble("start") * 1000.0),
                endMs = Math.round(obj.getDouble("end") * 1000.0),
                text = obj.getString("text"),
            )
        }
        val expectedTokenIdsJson = fixture.getJSONArray("token_ids")
        val expectedTokenIds = IntArray(expectedTokenIdsJson.length()) { expectedTokenIdsJson.getInt(it) }
        val tokenizer = ModernBertTokenizer.fromFile(File(modelDir, "tokenizer.json"))
        val actualTokenIds = utterances.flatMap { tokenizer.encode(" " + it.text.trim()).asIterable() }.toIntArray()
        assertArrayEquals("e2e token_ids must match HuggingFace tokenizers exactly", expectedTokenIds, actualTokenIds)

        val expectedProbsJson = fixture.getJSONArray("segment_ad_probs")
        val expectedSpansJson = fixture.getJSONArray("expected_spans")

        val progress = mutableListOf<Int>()
        val (adProbs, intervals) = SponsorSieveInference(modelDir).use { engine ->
            val probs = engine.segmentAdProbs(utterances) { progress += it }
            probs to SponsorSieveSpanDecoder.decodeSpans(utterances, probs)
        }

        assertEquals(expectedProbsJson.length(), adProbs.size)
        for (i in adProbs.indices) {
            val expectedProb = expectedProbsJson.getDouble(i)
            // INT8 dynamic quantization kernels vary slightly across ORT 1.23.2 (Android/JVM) vs 1.32.0 (Python),
            // while preserving exact segment classification and span boundaries.
            assertTrue(
                "segment $i prob mismatch: expected=$expectedProb actual=${adProbs[i]}",
                abs(expectedProb - adProbs[i]) <= 0.08,
            )
            assertEquals("segment $i threshold side", expectedProb >= 0.5, adProbs[i] >= 0.5)
        }
        assertEquals(expectedSpansJson.length(), intervals.size)
        for (i in intervals.indices) {
            val exp = expectedSpansJson.getJSONObject(i)
            assertEquals(Math.round(exp.getDouble("start") * 1000.0), intervals[i].startMs)
            assertEquals(Math.round(exp.getDouble("end") * 1000.0), intervals[i].endMs)
        }
        assertTrue(progress.isNotEmpty())
        assertEquals(100, progress.last())
    }

    @Test
    fun `directional silence and chapter boundary snapping tighten ad edges within window`() {
        val utterances = List(5) { idx ->
            NumberedUtterance(idx, idx * 8_000L, (idx + 1) * 8_000L, "seg $idx")
        }
        val probs = doubleArrayOf(0.05, 0.90, 0.95, 0.92, 0.05)
        // Raw span is 8_000..32_000; start snaps to silence end (10_100), end snaps to silence start (30_800).
        val silences = listOf(9_200L..10_100L, 30_800L..31_500L)
        val snapped = SponsorSieveSpanDecoder.decodeSpans(
            utterances = utterances,
            adProbs = probs,
            silenceRangesMs = silences,
            silenceSnapWindowMs = 3_000L,
        )
        assertEquals(1, snapped.size)
        assertEquals(10_100L, snapped[0].startMs)
        assertEquals(30_800L, snapped[0].endMs)

        // Closer chapter boundary overrides farther silence edge.
        val chapterSnapped = SponsorSieveSpanDecoder.decodeSpans(
            utterances = utterances,
            adProbs = probs,
            silenceRangesMs = silences,
            chapterBoundariesMs = listOf(8_500L, 31_700L),
            silenceSnapWindowMs = 3_000L,
        )
        assertEquals(8_500L, chapterSnapped[0].startMs)
        assertEquals(31_700L, chapterSnapped[0].endMs)
    }

    @Test
    fun `playhead window ordering radiates outward from listener position`() {
        val utterances = List(4) { idx ->
            NumberedUtterance(idx, idx * 60_000L, (idx + 1) * 60_000L, "u$idx")
        }
        val owner = IntArray(400) { it / 100 }
        val starts = listOf(0, 100, 200, 300)
        // Playhead at 150s falls inside utterance 2 (window start 200).
        val ordered = SponsorSieveSpanDecoder.orderWindowStartsAroundPlayhead(
            starts = starts,
            windowBody = 100,
            tokenOwner = owner,
            utterances = utterances,
            startHintMs = 150_000L,
        )
        assertEquals(listOf(200, 300, 100, 0), ordered)
    }

    @Test
    fun `excluded chapter ranges skip fully covered windows only`() {
        val utterances = List(4) { idx ->
            NumberedUtterance(idx, idx * 30_000L, (idx + 1) * 30_000L, "u$idx")
        }
        val owner = IntArray(40) { it / 10 }
        val sponsorChapter = listOf(30_000L..60_000L)
        assertTrue(SponsorSieveSpanDecoder.isWindowExcluded(10, 20, owner, utterances, sponsorChapter))
        assertFalse(SponsorSieveSpanDecoder.isWindowExcluded(5, 20, owner, utterances, sponsorChapter))
    }

    @Test
    fun `distilled D1080 7L block-attention ONNX model isolates sponsor span and rejects editorial speech`() = runBlocking {
        val path = System.getProperty("sponsorsieve.d1080ModelDir").orEmpty()
        val dir = File(path)
        assumeTrue(
            "Prepare D1080 7L bundle to run ONNX test",
            path.isNotEmpty() && File(dir, "model_int8.onnx").isFile && File(dir, "tokenizer.json").isFile,
        )
        val editorialLines = listOf(
            "Welcome back to Tech Weekly, the podcast where we unpack distributed systems and mobile engineering.",
            "Today we are talking about SQLite write-ahead logging, query planners, and how databases handle crash recovery.",
            "In our last benchmark, switching from rollback journals to WAL mode cut p99 write latency by more than sixty percent.",
            "Readers never block writers in WAL mode, which makes background sync threads much easier to reason about on Android.",
            "When we profiled our mobile database on Android devices, checkpointing took less than four milliseconds per commit.",
            "The biggest win came from batching write transactions and keeping index pages warm in the page cache.",
        )
        val adLines = listOf(
            "Before we dive into the rest of the benchmark results, let's take a quick break to thank today's sponsor.",
            "This episode is brought to you by BetterHelp. If you've been feeling overwhelmed or burned out lately, therapy can help.",
            "BetterHelp connects you with a licensed therapist online so you can get support from the comfort of your home.",
            "Visit betterhelp.com/techweekly today to get ten percent off your first month. That is betterhelp.com/techweekly.",
            "Thanks again to BetterHelp for supporting the show. Now let's get back to our conversation about storage engines.",
        )
        val allLines = editorialLines + editorialLines + editorialLines + adLines + editorialLines + editorialLines
        val utterances = allLines.mapIndexed { idx, text ->
            NumberedUtterance(idx, idx * 8_000L, (idx + 1) * 8_000L, text)
        }
        val adStartMs = 18 * 8_000L
        val adEndMs = 23 * 8_000L
        val pureEditorial = (editorialLines + editorialLines + editorialLines).mapIndexed { idx, text ->
            NumberedUtterance(idx, idx * 8_000L, (idx + 1) * 8_000L, text)
        }

        SponsorSieveInference(
            directory = dir,
            windowStride = SponsorSieveInference.D1080_WINDOW_STRIDE,
        ).use { engine ->
            assertTrue(
                "pure editorial episode must produce 0 skips",
                engine.infer(pureEditorial, threshold = SponsorSieveSpanDecoder.D1080_THRESHOLD).isEmpty(),
            )
            val intervals = engine.infer(utterances, threshold = SponsorSieveSpanDecoder.D1080_THRESHOLD)
            assertEquals("expected exactly 1 sponsor span", 1, intervals.size)
            assertTrue("span start ${intervals[0].startMs} near $adStartMs", abs(intervals[0].startMs - adStartMs) <= 16_000L)
            assertTrue("span end ${intervals[0].endMs} near $adEndMs", abs(intervals[0].endMs - adEndMs) <= 16_000L)

            // Verify robustness on lowercase, unpunctuated on-device ASR output.
            val asrNoisy = utterances.map { u ->
                u.copy(text = u.text.replace(Regex("[.,!?;:'\"-]"), "").lowercase())
            }
            val noisyIntervals = engine.infer(asrNoisy, threshold = SponsorSieveSpanDecoder.D1080_THRESHOLD)
            assertEquals("expected exactly 1 sponsor span on ASR-noisy input", 1, noisyIntervals.size)
            assertTrue("noisy start ${noisyIntervals[0].startMs} near $adStartMs", abs(noisyIntervals[0].startMs - adStartMs) <= 16_000L)
            assertTrue("noisy end ${noisyIntervals[0].endMs} near $adEndMs", abs(noisyIntervals[0].endMs - adEndMs) <= 16_000L)
        }
    }

    private fun modelDirOrSkip(): File {
        val path = System.getProperty("sponsorsieve.modelDir").orEmpty()
        val dir = File(path)
        assumeTrue(
            "Prepare pinned SponsorSieve bundle to run ONNX/tokenizer tests",
            path.isNotEmpty() && File(dir, "model_int8.onnx").isFile && File(dir, "tokenizer.json").isFile,
        )
        return dir
    }

    private fun resource(name: String) = checkNotNull(javaClass.classLoader?.getResourceAsStream("sponsorsieve/$name"))
}
