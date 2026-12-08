package au.com.shiftyjelly.pocketcasts.repositories.adskipping.sponsorsieve

import au.com.shiftyjelly.pocketcasts.repositories.adskipping.NumberedUtterance
import java.io.File
import java.security.MessageDigest
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class SponsorSieveRuntimeTest {
    @get:Rule
    val temp = TemporaryFolder()

    @Test
    fun `incremental probabilities match a full pass with overlapping playhead-first windows`() {
        val owner = intArrayOf(0, 0, 0, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5)
        val unitCount = 7
        val incremental = SponsorSieveWindowProbabilities(owner, unitCount)
        val sums = DoubleArray(owner.size)
        val counts = IntArray(owner.size)

        fun reference() = SponsorSieveSpanDecoder.segmentAdProbs(
            owner,
            DoubleArray(owner.size) { i -> if (counts[i] > 0) sums[i] / counts[i] else 0.0 },
            unitCount,
        )

        val starts = listOf(4, 7, 1, 0)
        for ((window, start) in starts.withIndex()) {
            val end = minOf(start + 5, owner.size)
            for (token in start until end) {
                val probability = ((token + window * 5) % 13) / 13.0
                incremental.add(token, probability)
                sums[token] += probability
                counts[token]++
            }
            val firstUnit = owner[start]
            val lastUnit = owner[end - 1]
            val fullPass = reference()
            assertEquals(
                (firstUnit..lastUnit).any { fullPass[it] > 0.5 },
                incremental.updateUnits(firstUnit, lastUnit, threshold = 0.5),
            )
            assertArrayEquals(fullPass, incremental.unitProbs, 1e-15)
            assertArrayEquals(fullPass, incremental.finalProbs(), 0.0)
        }
    }

    @Test
    fun `verification marker skips hashes and detects changed size mtime and expected digest`() = runBlocking {
        val dir = temp.newFolder()
        val assets = mutableMapOf("model_int8.onnx" to "good", "tokenizer.json" to "tokenizer")
        val digests = mutableListOf<String>()
        val extractions = mutableListOf<String>()

        suspend fun install() = installSponsorSieveFiles(
            dir,
            hashes = assets.mapValues { digest(it.value.toByteArray()) },
            openAsset = { name ->
                extractions += name
                assets.getValue(name).byteInputStream()
            },
            digest = { file ->
                digests += file.name
                digest(file.readBytes())
            },
        )

        install()
        assertEquals(listOf("model_int8.onnx", "tokenizer.json"), extractions)
        val model = File(dir, "model_int8.onnx")
        val marker = File(dir, ".verified")
        assertTrue(marker.readLines().contains("${model.cacheStamp()}|${digest("good".toByteArray())}"))
        digests.clear()
        extractions.clear()
        install()
        assertTrue(digests.isEmpty())
        assertTrue(extractions.isEmpty())

        val originalMtime = model.lastModified()
        model.writeText("different length")
        assertTrue(model.setLastModified(originalMtime))
        install()
        assertEquals("good", model.readText())
        assertEquals(listOf("model_int8.onnx", "model_int8.onnx.part", "tokenizer.json"), digests)

        digests.clear()
        val validMtime = model.lastModified()
        model.writeText("evil")
        assertTrue(model.setLastModified(validMtime - 10_000L))
        install()
        assertEquals("good", model.readText())
        assertEquals(listOf("model_int8.onnx", "model_int8.onnx.part", "tokenizer.json"), digests)

        digests.clear()
        assets["model_int8.onnx"] = "new!"
        install()
        assertEquals("new!", model.readText())
        assertEquals(listOf("model_int8.onnx", "model_int8.onnx.part", "tokenizer.json"), digests)

        digests.clear()
        extractions.clear()
        marker.writeText("corrupt marker")
        install()
        assertEquals(listOf("model_int8.onnx", "tokenizer.json"), digests)
        assertTrue(extractions.isEmpty())
    }

    @Test
    fun `optimized graph reloads and falls back when ORT rejects its contents`() = runBlocking {
        val path = System.getProperty("sponsorsieve.d1080ModelDir").orEmpty()
        val source = File(path)
        val files = listOf("model_int8.onnx", "tokenizer.json", "config.json")
        assumeTrue(path.isNotEmpty() && files.all { File(source, it).isFile })
        val dir = temp.newFolder()
        files.forEach { File(source, it).copyTo(File(dir, it)) }
        val units = List(10) { i ->
            NumberedUtterance(i, i * 2_000L, (i + 1) * 2_000L, "The host resumed coverage of the baseball game.")
        }
        val tokenizer = ModernBertTokenizer.fromFile(File(dir, "tokenizer.json"))

        suspend fun predict() = SponsorSieveInference(dir, tokenizer = tokenizer, cacheOptimizedModel = true).use {
            it.segmentAdProbs(units)
        }

        val expected = predict()
        assertTrue(expected.any { it > 0.0 })
        val cache = File(dir, "model_optimized.ort")
        val marker = File(dir, "model_optimized.verified")
        assertTrue("ORT should serialize an optimized graph", cache.length() > 0L)
        val sourceStamp = marker.readLines().first()
        val originalMtime = cache.lastModified() - 10_000L
        assertTrue(cache.setLastModified(originalMtime))
        marker.writeText("$sourceStamp\n${cache.cacheStamp()}")
        assertArrayEquals(expected, predict(), 1e-6)
        assertEquals("cached model should be reused", originalMtime, cache.lastModified())

        cache.writeText("invalid ORT graph")
        val invalidStamp = cache.cacheStamp()
        marker.writeText("$sourceStamp\n$invalidStamp")
        assertArrayEquals(expected, predict(), 1e-6)
        assertFalse("ORT should rebuild the graph from ONNX", invalidStamp == cache.cacheStamp())
    }

    private fun digest(bytes: ByteArray): String = MessageDigest
        .getInstance("SHA-256")
        .digest(bytes)
        .joinToString("") { "%02x".format(it) }
}
