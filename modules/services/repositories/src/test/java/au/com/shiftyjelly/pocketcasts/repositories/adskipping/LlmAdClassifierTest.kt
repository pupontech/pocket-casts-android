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
        val utterances = (0 until 250).map { NumberedUtterance(it, it * 1000L, it * 1000L + 500, "u$it") }

        val chunks = chunkUtterances(utterances)

        assertEquals(3, chunks.size)
        assertEquals(120, chunks[0].size)
        assertEquals(120, chunks[1].size)
        assertEquals(30, chunks[2].size)
        assertEquals(110, chunks[1].first().index)
        assertEquals(220, chunks[2].first().index)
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
