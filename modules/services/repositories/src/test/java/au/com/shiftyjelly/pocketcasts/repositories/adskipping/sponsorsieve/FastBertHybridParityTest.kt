package au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve

import au.com.shiftyjelly.pocketcasts.repositories.adskipping.NumberedUtterance
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class FastBertHybridParityTest {
    @get:Rule
    val temp = TemporaryFolder()

    @Test
    fun `wordpiece tokenizer matches HuggingFace tokenizers on accents URLs and punctuation`() {
        val modelDir = hybridModelDirOrSkip()
        val tokenizer = BertWordPieceTokenizer.fromFile(File(modelDir, "tokenizer.json"))
        val cases = listOf(
            "This episode is brought to you by BetterHelp. Visit betterhelp.com/podcast for 10% off!" to intArrayOf(
                2023, 2792, 2003, 2716, 2000, 2017, 2011, 2488, 16001, 2361, 1012, 3942, 2488, 16001, 2361, 1012,
                4012, 1013, 16110, 2005, 2184, 1003, 2125, 999,
            ),
            "Café résumé naïve — don't forget code PODCAST2026 at checkout, it's $9.99/mo." to intArrayOf(
                7668, 13746, 15743, 1517, 2123, 1005, 1056, 5293, 3642, 16110, 11387, 23833, 2012, 4638, 5833,
                1010, 2009, 1005, 1055, 1002, 1023, 1012, 5585, 1013, 9587, 1012,
            ),
            "Welcome back to the show! Today we're reviewing the Dimensity 1080 e-ink phone." to intArrayOf(
                6160, 2067, 2000, 1996, 2265, 999, 2651, 2057, 1005, 2128, 15252, 1996, 27211, 3619, 3012, 10715,
                2692, 1041, 1011, 10710, 3042, 1012,
            ),
            "Use promo-code: SAVE_25 (limited time only) ... thank you!" to intArrayOf(
                2224, 19430, 1011, 3642, 1024, 3828, 1035, 2423, 1006, 3132, 2051, 2069, 1007, 1012, 1012, 1012,
                4067, 2017, 999,
            ),
            "hello world   \t  multiple   spaces\nand newlines" to intArrayOf(
                7592,
                2088,
                3674,
                7258,
                1998,
                2047,
                12735,
            ),
        )
        for ((text, expected) in cases) {
            assertArrayEquals("Mismatch for: $text", expected, tokenizer.encode(text))
        }
    }

    @Test
    fun `candidate range builder merges overlapping scout hits`() {
        val utterances = listOf(
            NumberedUtterance(0, 0L, 5_000L, "intro"),
            NumberedUtterance(1, 5_000L, 10_000L, "ad 1"),
            NumberedUtterance(2, 10_000L, 15_000L, "ad 2"),
            NumberedUtterance(3, 50_000L, 55_000L, "editorial"),
            NumberedUtterance(4, 90_000L, 95_000L, "ad 3"),
        )
        val merged = FastBertHybridInference.buildCandidateRanges(
            utterances = utterances,
            scoutUnitProbs = doubleArrayOf(0.01, 0.12, 0.40, 0.02, 0.08),
            scoutThreshold = 0.05,
            padMs = 0L,
        )
        assertEquals(listOf(5_000L..15_000L, 90_000L..95_000L), merged)
    }

    @Test
    fun `two-stage ONNX hybrid detects sponsor break caches ORT graphs and honors yield`() = runBlocking {
        val source = hybridModelDirOrSkip()
        val copyDir = temp.newFolder()
        listOf("tiny/model_int8.onnx", "tiny/config.json", "minilm6l/model_int8.onnx", "minilm6l/config.json", "tokenizer.json")
            .forEach { rel ->
                val dest = File(copyDir, rel)
                dest.parentFile?.mkdirs()
                File(source, rel).copyTo(dest)
            }

        val utterances = buildList {
            var t = 0L
            repeat(6) {
                add(NumberedUtterance(size, t, t + 6_000L, "We analyzed the quarterly engineering metrics and discussed the upcoming software architecture changes."))
                t += 6_000L
            }
            val adLines = listOf(
                "This episode is brought to you by BetterHelp online therapy.",
                "If you have been feeling overwhelmed, BetterHelp connects you with a licensed therapist from home.",
                "Visit betterhelp.com/podcast today to get 10 percent off your first month.",
                "That is betterhelp.com/podcast and use promo code PODCAST at checkout for 10 percent off.",
                "Thanks again to BetterHelp for sponsoring today's episode, now let's get back to the show.",
            )
            for (line in adLines) {
                add(NumberedUtterance(size, t, t + 7_000L, line))
                t += 7_000L
            }
            repeat(6) {
                add(NumberedUtterance(size, t, t + 6_000L, "Returning to our conversation on battery life, the benchmark showed steady improvements across devices."))
                t += 6_000L
            }
        }

        val firstRun = FastBertHybridInference(copyDir, cacheOptimizedModel = true).use { engine ->
            engine.infer(utterances)
        }
        assertTrue("Expected sponsor break detection, got $firstRun", firstRun.isNotEmpty())
        assertTrue("Detected interval should overlap ad region (36s..71s): $firstRun", firstRun.any { it.startMs < 71_000L && it.endMs > 36_000L })
        val tinyCache = File(copyDir, "tiny/model_optimized.ort")
        val verifierCache = File(copyDir, "minilm6l/model_optimized.ort")
        assertTrue(tinyCache.length() > 0L)
        assertTrue(verifierCache.length() > 0L)
        val tinyModifiedBefore = tinyCache.lastModified()
        val verifierModifiedBefore = verifierCache.lastModified()

        // Second run reuses cached .ort graphs without rebuilding and produces identical intervals.
        val secondRun = FastBertHybridInference(copyDir, cacheOptimizedModel = true).use { engine ->
            engine.infer(utterances)
        }
        assertEquals(firstRun, secondRun)
        assertEquals("Expected tiny .ort graph to be reused, not rebuilt", tinyModifiedBefore, tinyCache.lastModified())
        assertEquals("Expected minilm6l .ort graph to be reused, not rebuilt", verifierModifiedBefore, verifierCache.lastModified())

        // Ad-free transcript should not eagerly open/optimize the MiniLM-6L verifier session.
        val cleanCopyDir = temp.newFolder()
        listOf("tiny/model_int8.onnx", "tiny/config.json", "minilm6l/model_int8.onnx", "minilm6l/config.json", "tokenizer.json")
            .forEach { rel ->
                val dest = File(cleanCopyDir, rel)
                dest.parentFile?.mkdirs()
                File(source, rel).copyTo(dest)
            }
        val cleanUtterances = List(12) { index ->
            NumberedUtterance(
                index,
                index * 6_000L,
                (index + 1) * 6_000L,
                "We analyzed the quarterly engineering metrics and discussed software architecture changes.",
            )
        }
        val cleanRun = FastBertHybridInference(cleanCopyDir, cacheOptimizedModel = true).use { engine ->
            engine.infer(cleanUtterances)
        }
        assertTrue("Expected no ads for clean transcript, got $cleanRun", cleanRun.isEmpty())
        assertTrue(File(cleanCopyDir, "tiny/model_optimized.ort").length() > 0L)
        assertFalse(
            "Verifier should remain unopened when scout finds no candidates",
            File(cleanCopyDir, "minilm6l/model_optimized.ort").exists(),
        )

        // Cooperative yield cancels cleanly.
        val yielded = runCatching {
            FastBertHybridInference(copyDir, cacheOptimizedModel = true).use { engine ->
                engine.infer(utterances, shouldYield = { true })
            }
        }
        assertTrue(yielded.exceptionOrNull() is CancellationException)
    }

    private fun hybridModelDirOrSkip(): File {
        val path = System.getProperty("sponsorsieve.hybridFastModelDir").orEmpty()
        val dir = File(path)
        val required = listOf("tiny/model_int8.onnx", "tiny/config.json", "minilm6l/model_int8.onnx", "minilm6l/config.json", "tokenizer.json")
        assumeTrue(path.isNotEmpty() && required.all { File(dir, it).isFile })
        return dir
    }
}
