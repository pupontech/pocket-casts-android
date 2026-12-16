package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class SponsorSkipperParityTest {
    @Test
    fun `audio features match upstream numpy reference`() {
        val samples = fixture("samples")
        val fb = SponsorAudioFeatures.fbank(samples)
        near(fixture("fbank"), fb.flatMap { it.asIterable() }.toFloatArray(), 0.00001f)
        near(fixture("lfr"), SponsorAudioFeatures.lfr(fb, fixture("means"), fixture("scales")), 0.00001f)
        val acoustic = (0 until 3).flatMap { SponsorAudioFeatures.acoustic(samples, fb, 0.0, it).asIterable() }
        near(fixture("acoustic"), acoustic.toFloatArray(), 0.00001f)
    }

    @Test
    fun `audio features ignore unused samples when a PCM read buffer is reused`() {
        val samples = fixture("samples")
        val reusedBuffer = samples + FloatArray(4_000) { 0.5f }
        val expected = SponsorAudioFeatures.fbank(samples)
        val actual = SponsorAudioFeatures.fbank(reusedBuffer, samples.size)
        assertEquals(expected.size, actual.size)
        for (frame in expected.indices) near(expected[frame], actual[frame], 0f)
        for (bin in 0..samples.size / 4_000) {
            near(
                SponsorAudioFeatures.acoustic(samples, expected, 0.0, bin),
                SponsorAudioFeatures.acoustic(reusedBuffer, actual, 0.0, bin, samples.size),
                0f,
            )
        }
    }

    @Test
    fun `duration guard accepts the largest supported timestep count`() {
        assertEquals(1, SponsorInference.stepsForDuration(1.0 / 16_000))
        assertEquals(100_000, SponsorInference.stepsForDuration(25_000.0))
        assertThrows(IllegalArgumentException::class.java) { SponsorInference.stepsForDuration(25_000.000001) }
    }

    @Test
    fun `sponsor boundaries match upstream decoder including short spans and splits`() {
        val cases = JSONArray(resource("decoder.json").bufferedReader().use { it.readText() })
        for (i in 0 until cases.length()) {
            val case = cases.getJSONObject(i)
            val actual = SponsorSegmentDecoder.decode(
                floats(case.getJSONArray("frames")),
                floats(case.getJSONArray("boundaries")),
                floats(case.getJSONArray("offsets")),
                floats(case.getJSONArray("video")),
                case.getDouble("duration"),
            )
            val expected = case.getJSONArray("expected")
            assertEquals("case $i", expected.length(), actual.size)
            for (s in actual.indices) {
                val interval = expected.getJSONObject(s)
                assertEquals("case $i start", Math.round(interval.getDouble("start") * 1000.0), actual[s].startMs)
                assertEquals("case $i end", Math.round(interval.getDouble("end") * 1000.0), actual[s].endMs)
            }
        }
    }

    @Test
    fun `encoder chunk tail and head overlap work with native ONNX models`() = runBlocking {
        val path = System.getProperty("sponsorskipper.modelDir").orEmpty()
        assumeTrue(
            "Prepare pinned model bundle to run ONNX smoke test",
            path.isNotEmpty() && File(path, "sponsor_head.onnx").isFile,
        )
        val pcm = File.createTempFile("sponsorskipper-test", ".pcm")
        try {
            // Two encoder windows, including a merged short tail. Silence must not produce sponsor skips.
            pcm.outputStream().use { output -> repeat(66) { output.write(ByteArray(16000 * 4)) } }
            val progress = mutableListOf<Int>()
            val intervals = SponsorInference(File(path)).use {
                it.infer(pcm, onProgress = { percent -> progress += percent })
            }
            assertTrue(intervals.isEmpty())
            assertTrue(progress.isNotEmpty())
            assertTrue(progress.zipWithNext().all { (a, b) -> b >= a })

            // Verify rolling-buffer streaming path matches disk-based infer across merged short tails
            // and underestimated VBR durations (e.g., 63 s audio with a 30 s header estimate).
            val pcm63 = File.createTempFile("sponsorskipper-63s", ".pcm")
            try {
                val totalSamples63 = 63 * 16_000
                val chunkBytes = ByteArray(16_000 * 4)
                pcm63.outputStream().use { output -> repeat(63) { output.write(chunkBytes) } }
                SponsorInference(File(path)).use { inference ->
                    val diskIntervals = inference.infer(pcm63, onProgress = {})
                    val streamProgress = mutableListOf<Int>()
                    val (streamSamples, streamIntervals) = inference.inferPcmStream(
                        estimatedDurationSec = { 30.0 },
                        onProgress = { percent -> streamProgress += percent },
                    ) { onSamples ->
                        val chunk = FloatArray(4_096)
                        var remaining = totalSamples63
                        while (remaining > 0) {
                            val n = minOf(chunk.size, remaining)
                            onSamples(chunk, n)
                            remaining -= n
                        }
                        totalSamples63.toLong()
                    }
                    assertEquals(totalSamples63.toLong(), streamSamples)
                    assertEquals(diskIntervals, streamIntervals)
                    assertTrue(streamProgress.isNotEmpty())
                    assertTrue(streamProgress.zipWithNext().all { (a, b) -> b >= a })
                }
            } finally {
                pcm63.delete()
            }
        } finally {
            pcm.delete()
        }
    }

    @Test
    fun `head windows cover long episodes with overlap`() {
        assertEquals(listOf(0), SponsorInference.headWindowStarts(400))
        assertEquals(listOf(0, 200), SponsorInference.headWindowStarts(5000))
        assertEquals(listOf(0, 3600, 7200, 9600), SponsorInference.headWindowStarts(14400))
    }

    private fun near(
        expected: FloatArray,
        actual: FloatArray,
        tolerance: Float,
    ) {
        assertEquals(expected.size, actual.size)
        for (i in expected.indices) {
            assertTrue("index $i: ${expected[i]} != ${actual[i]}", abs(expected[i] - actual[i]) <= tolerance)
        }
    }

    private fun resource(name: String): InputStream {
        return checkNotNull(javaClass.classLoader?.getResourceAsStream("sponsorskipper/$name"))
    }

    private fun fixture(name: String): FloatArray {
        val bytes = resource("$name.f32").use { it.readBytes() }
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(buffer.remaining()).also { buffer.get(it) }
    }

    private fun floats(array: JSONArray) = FloatArray(array.length()) { array.getDouble(it).toFloat() }
}
