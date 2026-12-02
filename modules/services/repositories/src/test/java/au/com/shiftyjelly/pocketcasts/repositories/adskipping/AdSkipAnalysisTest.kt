package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import java.io.File
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.async
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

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
}
