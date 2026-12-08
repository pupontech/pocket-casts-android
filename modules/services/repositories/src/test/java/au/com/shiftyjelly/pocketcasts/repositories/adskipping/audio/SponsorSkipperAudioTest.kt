package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import java.io.Closeable
import java.io.File
import java.security.MessageDigest
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

@OptIn(ExperimentalCoroutinesApi::class)
class SponsorSkipperAudioTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun `model is reused until 60 seconds after its last use`() = runTest {
        val cache = SponsorSkipperAudio.InferenceCache(backgroundScope) { TestModel() }
        val directory = File("models")
        val first = cache.withModel(directory) { it }
        runCurrent()
        advanceTimeBy(59_000)
        assertSame(first, cache.withModel(directory) { it })
        advanceTimeBy(59_999)
        assertEquals(0, first.closeCount)
        advanceTimeBy(1)
        runCurrent()
        assertEquals(1, first.closeCount)
        assertNotSame(first, cache.withModel(directory) { it })
    }

    @Test
    fun `async release waits for an active inference and closes it once`() = runTest {
        val model = TestModel()
        val cache = SponsorSkipperAudio.InferenceCache(backgroundScope) { model }
        val done = CompletableDeferred<Unit>()
        val directory = File("models")
        val inference = launch {
            cache.withModel(directory) {
                done.await()
                assertEquals(0, model.closeCount)
            }
        }
        runCurrent()
        cache.releaseAsync()
        runCurrent()
        assertEquals(0, model.closeCount)
        done.complete(Unit)
        inference.join()
        runCurrent()
        advanceTimeBy(60_001)
        assertEquals(1, model.closeCount)
    }

    @Test
    fun `verification marker records the installed model and changed files are repaired`() = runTest {
        val directory = temporaryFolder.newFolder(SponsorSkipperAudio.VERSION)
        val expectedData = "verified model".toByteArray()
        val expectedHash = MessageDigest
            .getInstance("SHA-256")
            .digest(expectedData)
            .joinToString("") { "%02x".format(it) }
        val target = File(directory, "model.onnx")
        val hashes = mapOf(target.name to expectedHash)
        var reads = 0

        suspend fun install() {
            SponsorSkipperAudio.ensureModelInstalled(directory, hashes) {
                reads++
                expectedData.inputStream()
            }
        }

        install()
        val marker = File(directory, ".verified")
        val metadata = listOf(target.name, target.length(), target.lastModified(), expectedHash)
        assertEquals(metadata.joinToString("\t", postfix = "\n"), marker.readText())
        install()
        assertEquals(1, reads)

        val originalTimestamp = target.lastModified()
        target.writeBytes(ByteArray(expectedData.size))
        assertTrue(target.setLastModified(originalTimestamp - 60_000L))
        install()
        assertEquals(2, reads)
        assertTrue(target.readBytes().contentEquals(expectedData))
        assertFalse(File(directory, ".verified.part").exists())
    }

    @Test
    fun `pruning keeps the current model and unrelated paths`() {
        val current = temporaryFolder.newFolder(SponsorSkipperAudio.VERSION)
        val stale = temporaryFolder.newFolder("sponsorskipper-old")
        File(stale, "model.onnx").writeText("old")
        val unrelated = temporaryFolder.newFolder("sponsorsieve")
        val file = temporaryFolder.newFile("sponsorskipper-pcm")

        SponsorSkipperAudio.pruneStaleModels(current)

        assertTrue(current.isDirectory)
        assertTrue(unrelated.isDirectory)
        assertTrue(file.isFile)
        assertFalse(stale.exists())
    }

    private class TestModel : Closeable {
        var closeCount = 0
            private set

        override fun close() {
            closeCount++
        }
    }
}
