package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import kotlinx.coroutines.test.runTest
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class LocalAdClassifierPackageManagerTest {
    private lateinit var server: MockWebServer
    private lateinit var root: File
    private lateinit var client: OkHttpClient

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
        root = Files.createTempDirectory("classifier-package-test").toFile()
        client = OkHttpClient.Builder().build()
    }

    @After
    fun tearDown() {
        server.shutdown()
        root.deleteRecursively()
    }

    @Test
    fun `install verifies artifact hash and becomes active`() = runTest {
        val bytes = "golden package".toByteArray()
        server.enqueue(MockResponse().setBody(okio.Buffer().write(bytes)))
        var selfTestDirectory: File? = null
        val manager = manager { directory ->
            selfTestDirectory = directory
            true
        }

        assertTrue(manager.install(manifest("v1", bytes)))

        assertEquals(State.Installed("v1", File(root, "active")), manager.state.value)
        assertEquals("v1", manager.activeVersionId())
        assertEquals(bytes.toList(), File(File(root, "active"), "weights.bin").readBytes().toList())
        assertNotNull(selfTestDirectory)
    }

    @Test
    fun `hash mismatch removes staging and leaves active untouched`() = runTest {
        installVersion("v1", "existing".toByteArray())
        val bytes = "changed".toByteArray()
        server.enqueue(MockResponse().setBody(okio.Buffer().write(bytes)))
        val manager = manager()

        assertFalse(manager.install(manifest("v2", bytes, expectedBytes = "different".toByteArray())))

        assertEquals("v1", manager.activeVersionId())
        assertEquals("existing", File(File(root, "active"), "weights.bin").readText())
        assertFalse(File(root, "staging-v2").exists())
    }

    @Test
    fun `self test failure removes staging and preserves active package`() = runTest {
        installVersion("v1", "existing".toByteArray())
        val bytes = "candidate".toByteArray()
        server.enqueue(MockResponse().setBody(okio.Buffer().write(bytes)))
        val manager = manager { false }

        assertFalse(manager.install(manifest("v2", bytes)))

        assertEquals("v1", manager.activeVersionId())
        assertEquals("existing", File(File(root, "active"), "weights.bin").readText())
        assertFalse(File(root, "staging-v2").exists())
    }

    @Test
    fun `rollback restores previous active package`() = runTest {
        installVersion("v1", "first".toByteArray())
        installVersion("v2", "second".toByteArray())
        val manager = manager { directory -> File(directory, "weights.bin").readText() == "first" }

        assertTrue(manager.rollback())

        assertEquals("v1", manager.activeVersionId())
        assertEquals("first", File(File(root, "active"), "weights.bin").readText())
        assertEquals(State.Installed("v1", File(root, "active")), manager.state.value)
    }

    @Test
    fun `active package reloads offline in fresh manager`() = runTest {
        installVersion("v1", "offline".toByteArray())
        server.takeRequest()
        val freshManager = manager()

        assertEquals("v1", freshManager.activeVersionId())
        assertEquals(File(root, "active"), freshManager.activeDirectory())
        assertNull(server.takeRequest(1, java.util.concurrent.TimeUnit.MILLISECONDS))
    }

    private fun manager(selfTest: suspend (File) -> Boolean = { true }) = LocalAdClassifierPackageManager(root, client, selfTest)

    private suspend fun installVersion(version: String, bytes: ByteArray) {
        server.enqueue(MockResponse().setBody(okio.Buffer().write(bytes)))
        assertTrue(manager().install(manifest(version, bytes)))
    }

    private fun manifest(version: String, bytes: ByteArray, expectedBytes: ByteArray = bytes) = ClassifierPackageManifest(
        versionId = version,
        artifacts = listOf(
            ClassifierPackageArtifact(
                fileName = "weights.bin",
                url = server.url("/$version").toString(),
                expectedSize = expectedBytes.size.toLong(),
                expectedSha256 = sha256(expectedBytes),
            ),
        ),
    )

    private fun sha256(bytes: ByteArray) = MessageDigest.getInstance("SHA-256")
        .digest(bytes).joinToString("") { "%02x".format(it) }
}
