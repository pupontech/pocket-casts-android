package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import java.io.File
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
                AdSkipInterval(0, 20_000, hasReturnCue = true),
                AdSkipInterval(30_000, 40_000, hasReturnCue = false),
            ),
            merged,
        )
    }
}
