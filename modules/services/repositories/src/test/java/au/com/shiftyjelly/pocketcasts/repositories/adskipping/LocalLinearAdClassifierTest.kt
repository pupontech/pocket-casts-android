package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LocalLinearAdClassifierTest {
    @Test
    fun `scores matching words and emits suggest only decoded interval`() {
        val classifier = LocalLinearAdClassifier(model())
        val result = classifier.classify(
            listOf(
                AdSpeechSegment(0, 2_000, "acme"),
                AdSpeechSegment(2_000, 4_000, "acme"),
                AdSpeechSegment(4_000, 6_000, "acme"),
            ),
            emptyList(),
        )
        assertEquals(1, result.size)
        assertEquals(AdDetectionProvenance.LOCAL_CLASSIFIER, result.single().provenance)
        assertEquals(AdPlaybackAction.SUGGEST_ONLY, result.single().playbackAction)
        assertFalse(result.single().hasReturnCue)
        assertFalse(result.single().toAdSkipInterval().hasReturnCue)
        assertEquals(
            AdPlaybackAction.SUGGEST_ONLY,
            result.single().toAdSkipInterval().playbackAction,
        )
    }

    @Test
    fun `golden vectors are verified`() {
        val json = """
            {
              "cases": [{
                "segments": [
                  {"start_ms": 0, "end_ms": 2000, "text": "acme"},
                  {"start_ms": 2000, "end_ms": 4000, "text": "acme"},
                  {"start_ms": 4000, "end_ms": 6000, "text": "acme"}
                ],
                "expected_utterance_probs": [[0.9993295, 0.00033525, 0.00033525]],
                "expected_intervals": [{"start_ms": 0, "end_ms": 6000}],
                "tolerance": 0.0001
              }]
            }
        """.trimIndent()
        assertTrue(LocalLinearAdClassifier(model()).verifyGoldenVectors(json))
    }

    @Test
    fun `hysteresis drops a candidate below continue threshold`() {
        val low = model().copy(startThreshold = 0.7, continueThreshold = 0.6)
        val result = LocalLinearAdClassifier(low).classify(
            listOf(AdSpeechSegment(0, 8_000, "unseen")),
            emptyList(),
        )
        assertTrue(result.isEmpty())
    }

    @Test
    fun `python exported parity fixture matches kotlin scorer and decoder`() {
        val parityDirPath = System.getenv("ADSKIP_PARITY_DIR")
            ?: System.getProperty("adskip.parity.dir")
            ?: return
        val parityDir = File(parityDirPath)
        val modelJson = File(parityDir, "linear_model.json").readText()
        val goldenJson = File(parityDir, "golden_vectors.json").readText()
        val classifier = LocalLinearAdClassifier(LocalLinearModel.fromJson(modelJson))
        assertTrue(
            "Python exported golden vectors failed Kotlin parity check",
            classifier.verifyGoldenVectors(goldenJson),
        )
    }

    private fun model() = LocalLinearModel(
        vocabulary = mapOf("acme" to 0),
        idf = doubleArrayOf(1.0),
        weights = listOf(doubleArrayOf(8.0, 0.0, 0.0), doubleArrayOf(0.0, 0.0, 0.0), doubleArrayOf(0.0, 0.0, 0.0)),
        bias = doubleArrayOf(0.0, 0.0, 0.0),
        paidAdIndex = 0,
        startThreshold = 0.5,
        continueThreshold = 0.4,
        minDurationMs = 5_000,
    )
}
