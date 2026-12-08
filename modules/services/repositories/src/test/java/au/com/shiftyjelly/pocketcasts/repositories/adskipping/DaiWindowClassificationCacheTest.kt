package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class DaiWindowClassificationCacheTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    private val result = listOf(AdSkipInterval(1_100, 3_500, hasReturnCue = true))

    @Test
    fun `cache miss then hit round trips intervals`() {
        val cache = DaiWindowClassificationCache(temporaryFolder.newFolder(), maxEntries = 4)
        assertNull(cache.get(FINGERPRINT, 1_000, 5_000, MODEL, CLASSIFIER))
        cache.put(FINGERPRINT, 1_000, 5_000, MODEL, CLASSIFIER, result)
        assertEquals(result, cache.get(FINGERPRINT, 1_000, 5_000, MODEL, CLASSIFIER))
    }

    @Test
    fun `preserves suggest-only and auto-skip playback actions`() {
        val cache = DaiWindowClassificationCache(temporaryFolder.newFolder())
        val mixed = listOf(
            AdSkipInterval(1_100, 2_000, hasReturnCue = false, playbackAction = AdPlaybackAction.SUGGEST_ONLY),
            AdSkipInterval(2_500, 4_000, hasReturnCue = true, playbackAction = AdPlaybackAction.AUTO_ELIGIBLE),
        )
        cache.put(FINGERPRINT, 1_000, 5_000, MODEL, CLASSIFIER, mixed)
        assertEquals(mixed, cache.get(FINGERPRINT, 1_000, 5_000, MODEL, CLASSIFIER))
    }

    @Test
    fun `empty result is cached`() {
        val cache = DaiWindowClassificationCache(temporaryFolder.newFolder())
        cache.put(FINGERPRINT, 1_000, 5_000, MODEL, CLASSIFIER, emptyList())
        assertEquals(emptyList<AdSkipInterval>(), cache.get(FINGERPRINT, 1_000, 5_000, MODEL, CLASSIFIER))
    }

    @Test
    fun `key isolates model classifier and window`() {
        val cache = DaiWindowClassificationCache(temporaryFolder.newFolder())
        cache.put(FINGERPRINT, 1_000, 5_000, MODEL, CLASSIFIER, result)
        assertNull(cache.get(FINGERPRINT, 1_000, 5_000, "asr-v2", CLASSIFIER))
        assertNull(cache.get(FINGERPRINT, 1_000, 5_000, MODEL, "classifier-v2"))
        assertNull(cache.get(FINGERPRINT, 2_000, 5_000, MODEL, CLASSIFIER))
    }

    @Test
    fun `corrupt entry is discarded as miss`() {
        val directory = temporaryFolder.newFolder()
        val cache = DaiWindowClassificationCache(directory)
        cache.put(FINGERPRINT, 1_000, 5_000, MODEL, CLASSIFIER, result)
        directory.listFiles()!!.single().writeBytes(byteArrayOf(1, 2, 3))
        assertNull(cache.get(FINGERPRINT, 1_000, 5_000, MODEL, CLASSIFIER))
        assertTrue(directory.listFiles().orEmpty().isEmpty())
    }

    @Test
    fun `prunes least recently used entries above limit`() {
        val directory = temporaryFolder.newFolder()
        val cache = DaiWindowClassificationCache(directory, maxEntries = 2)
        cache.put(FINGERPRINT, 1_000, 2_000, MODEL, CLASSIFIER, result)
        val oldEntry = directory.listFiles()!!.single()
        oldEntry.setLastModified(1_000L)
        cache.put(FINGERPRINT, 2_000, 3_000, MODEL, CLASSIFIER, result)
        cache.get(FINGERPRINT, 2_000, 3_000, MODEL, CLASSIFIER)
        cache.put(FINGERPRINT, 3_000, 4_000, MODEL, CLASSIFIER, result)
        assertEquals(2, directory.listFiles { file: File -> file.extension == "dai-cache" }!!.size)
        assertTrue(!oldEntry.exists())
    }

    private companion object {
        const val FINGERPRINT = "file-hash"
        const val MODEL = "asr-v1"
        const val CLASSIFIER = "classifier-v1"
    }
}
