package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import org.junit.Assert.assertEquals
import org.junit.Test

class LlmAdClassifierTest {
    private fun utterances(): List<NumberedUtterance> = listOf(
        NumberedUtterance(0, 0, 5_000, "intro"),
        NumberedUtterance(1, 5_000, 15_000, "this episode is sponsored by acme"),
        NumberedUtterance(2, 15_000, 25_000, "visit acme dot com and use promo code"),
        NumberedUtterance(3, 25_000, 30_000, "back to the show"),
        NumberedUtterance(4, 30_000, 40_000, "main topic"),
    )

    private fun openAiBody(content: String): String {
        val escaped = content
            .replace("\\", "\\\\")
            .replace("\"", "\\\"")
            .replace("\n", "\\n")
        return "{\"choices\":[{\"message\":{\"content\":\"$escaped\"}}]}"
    }

    @Test
    fun `maps valid ad spans to millisecond intervals`() {
        val result = parseAndValidateResponse(
            openAiBody("""{"ads":[{"start_index":1,"end_index":2,"confidence":0.9}]}"""),
            utterances(),
        )

        assertEquals(listOf(AdSkipInterval(5_000, 25_000, hasReturnCue = true)), result)
    }

    @Test
    fun `strips markdown code fences from content`() {
        val content = "```json\n{\"ads\":[{\"start_index\":1,\"end_index\":2,\"confidence\":0.8}]}\n```"

        val result = parseAndValidateResponse(openAiBody(content), utterances())

        assertEquals(listOf(AdSkipInterval(5_000, 25_000, hasReturnCue = false)), result)
    }

    @Test
    fun `rejects out of range indices`() {
        val result = parseAndValidateResponse(
            openAiBody("""{"ads":[{"start_index":0,"end_index":9,"confidence":0.9}]}"""),
            utterances(),
        )

        assertEquals(emptyList<AdSkipInterval>(), result)
    }

    @Test
    fun `rejects end index before start index`() {
        val result = parseAndValidateResponse(
            openAiBody("""{"ads":[{"start_index":3,"end_index":1,"confidence":0.9}]}"""),
            utterances(),
        )

        assertEquals(emptyList<AdSkipInterval>(), result)
    }

    @Test
    fun `rejects low confidence spans`() {
        val result = parseAndValidateResponse(
            openAiBody("""{"ads":[{"start_index":1,"end_index":2,"confidence":0.69}]}"""),
            utterances(),
        )

        assertEquals(emptyList<AdSkipInterval>(), result)
    }

    @Test
    fun `rejects spans longer than five minutes`() {
        val long = listOf(
            NumberedUtterance(0, 0, 60_000, "a"),
            NumberedUtterance(1, 60_000, 400_000, "b"),
        )

        val result = parseAndValidateResponse(
            openAiBody("""{"ads":[{"start_index":0,"end_index":1,"confidence":0.9}]}"""),
            long,
        )

        assertEquals(emptyList<AdSkipInterval>(), result)
    }

    @Test
    fun `merges overlapping spans and marks high confidence as return cue`() {
        val result = parseAndValidateResponse(
            openAiBody(
                """{"ads":[{"start_index":1,"end_index":2,"confidence":0.8},{"start_index":2,"end_index":3,"confidence":0.9}]}""",
            ),
            utterances(),
        )

        assertEquals(listOf(AdSkipInterval(5_000, 30_000, hasReturnCue = true)), result)
    }

    @Test
    fun `distinguishes malformed responses from confirmed empty results`() {
        assertEquals(null, parseAndValidateResponse("not json", utterances()))
        assertEquals(null, parseAndValidateResponse(openAiBody("not json content"), utterances()))
        assertEquals(null, parseAndValidateResponse(openAiBody("{}"), utterances()))
        assertEquals(emptyList<AdSkipInterval>(), parseAndValidateResponse(openAiBody("""{"ads":[]}"""), utterances()))
    }

    @Test
    fun `groups segments into roughly ten second utterances`() {
        val segments = listOf(
            AdSpeechSegment(0, 4_000, "one two three"),
            AdSpeechSegment(4_100, 9_000, "four five six"),
            AdSpeechSegment(10_000, 14_000, "seven eight"),
            AdSpeechSegment(14_100, 18_000, "nine ten"),
        )

        val result = groupUtterances(segments)

        assertEquals(2, result.size)
        assertEquals("one two three four five six", result[0].text)
        assertEquals(0L, result[0].startMs)
        assertEquals(9_000L, result[0].endMs)
        assertEquals("seven eight nine ten", result[1].text)
        assertEquals(10_000L, result[1].startMs)
        assertEquals(18_000L, result[1].endMs)
    }

    @Test
    fun `chunks utterances with overlap`() {
        val utterances = (0 until 1_000).map { NumberedUtterance(it, it * 1000L, it * 1000L + 500, "u$it") }

        val chunks = chunkUtterances(utterances)

        assertEquals(3, chunks.size)
        assertEquals(LLM_CHUNK_SIZE, chunks[0].size)
        assertEquals(LLM_CHUNK_SIZE, chunks[1].size)
        assertEquals(70, chunks[2].size)
        assertEquals(LLM_CHUNK_SIZE - LLM_CHUNK_OVERLAP, chunks[1].first().index)
        assertEquals((LLM_CHUNK_SIZE - LLM_CHUNK_OVERLAP) * 2, chunks[2].first().index)
    }

    @Test
    fun `groups utterances cleanly at silence pauses`() {
        val segments = listOf(
            AdSpeechSegment(0, 1_500, "show content"),
            AdSpeechSegment(1_600, 2_500, "ends here"),
            AdSpeechSegment(3_400, 5_000, "this episode is sponsored by acme"),
        )

        val result = groupUtterances(segments, silenceRangesMs = listOf(2_500L..3_300L))

        assertEquals(2, result.size)
        assertEquals("show content ends here", result[0].text)
        assertEquals("this episode is sponsored by acme", result[1].text)
    }

    @Test
    fun `request body disables thinking on gemini 2_5 and omits temperature on openai reasoning models`() {
        val gemini25 = buildLlmRequestBody(
            LlmConfig(true, LlmProvider.GEMINI, "k", "", "gemini-2.5-flash-lite"),
            "prompt",
        )
        org.junit.Assert.assertTrue(gemini25.contains("\"reasoning_effort\":\"none\""))
        org.junit.Assert.assertTrue(gemini25.contains("\"response_format\":{\"type\":\"json_object\"}"))

        val gemini3 = buildLlmRequestBody(
            LlmConfig(true, LlmProvider.GEMINI, "k", "", "gemini-3.5-flash-lite"),
            "prompt",
        )
        org.junit.Assert.assertTrue(gemini3.contains("\"reasoning_effort\":\"low\""))

        val gpt5Nano = buildLlmRequestBody(
            LlmConfig(true, LlmProvider.OPENAI, "k", "", "gpt-5-nano"),
            "prompt",
        )
        org.junit.Assert.assertFalse(gpt5Nano.contains("\"temperature\""))
        org.junit.Assert.assertTrue(gpt5Nano.contains("\"max_completion_tokens\""))
        org.junit.Assert.assertTrue(gpt5Nano.contains("\"reasoning_effort\":\"minimal\""))

        val custom = buildLlmRequestBody(
            LlmConfig(true, LlmProvider.CUSTOM, "k", "https://example.com/v1/chat/completions", "local-model"),
            "prompt",
        )
        org.junit.Assert.assertFalse(custom.contains("\"response_format\""))
        org.junit.Assert.assertTrue(custom.contains("\"temperature\":0.0"))
    }

    @Test
    fun `merges overlapping intervals`() {
        val result = mergeIntervals(
            listOf(
                AdSkipInterval(0, 10_000, hasReturnCue = false),
                AdSkipInterval(5_000, 20_000, hasReturnCue = true),
            ),
        )

        assertEquals(listOf(AdSkipInterval(0, 20_000, hasReturnCue = true)), result)
    }
}
