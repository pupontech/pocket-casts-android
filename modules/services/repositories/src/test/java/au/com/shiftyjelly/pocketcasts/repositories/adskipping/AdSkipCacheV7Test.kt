package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import java.io.File
import java.nio.file.Files
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class AdSkipCacheV7Test {
    @Test
    fun `round trips empty results and provenance metadata`() {
        val directory = Files.createTempDirectory("ad-skip-cache").toFile()
        try {
            val entry = File(directory, "cache")
            AdSkipCache.writeClassified(entry, emptyList())
            assertEquals(emptyList<ClassifiedAdInterval>(), AdSkipCache.readClassified(entry))
            val interval = ClassifiedAdInterval(
                10,
                20,
                false,
                AdDetectionProvenance.LOCAL_CLASSIFIER,
                AdPlaybackAction.SUGGEST_ONLY,
                0.91,
                0.73,
            )
            AdSkipCache.writeClassified(entry, listOf(interval))
            assertEquals(listOf(interval), AdSkipCache.readClassified(entry))
            assertEquals(false, AdSkipCache.read(entry)?.single()?.hasReturnCue)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun `corrupt data returns cache miss`() {
        val directory = Files.createTempDirectory("ad-skip-cache-corrupt").toFile()
        try {
            val entry = File(directory, "broken")
            entry.writeBytes(byteArrayOf(1, 2, 3, 4, 5))
            assertNull(AdSkipCache.readClassified(entry))
        } finally {
            directory.deleteRecursively()
        }
    }
}
