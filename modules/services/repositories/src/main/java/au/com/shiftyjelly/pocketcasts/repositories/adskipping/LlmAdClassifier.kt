package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import com.squareup.moshi.JsonReader
import com.squareup.moshi.JsonWriter
import java.util.concurrent.TimeUnit
import javax.inject.Inject
import javax.inject.Singleton
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okio.Buffer

/** A numbered, timestamped utterance sent to the LLM and used to map its indices back to millisecond offsets. */
data class NumberedUtterance(
    val index: Int,
    val startMs: Long,
    val endMs: Long,
    val text: String,
)

private const val MIN_CONFIDENCE = 0.7
private const val RETURN_CUE_CONFIDENCE = 0.85
private const val MAX_AD_DURATION_MS = 300_000L
private const val TARGET_UTTERANCE_MS = 8_000L
private const val MAX_UTTERANCE_WORDS = 40
private const val CHUNK_SIZE = 120
private const val CHUNK_OVERLAP = 10
private const val CONNECT_TIMEOUT_SECONDS = 10L
private const val READ_TIMEOUT_SECONDS = 30L
private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
private const val SYSTEM_PROMPT = "You detect advertisements, sponsor reads, and promotions in podcast transcripts. Respond with JSON only, no prose, using the exact schema {\"ads\":[{\"start_index\":0,\"end_index\":3,\"confidence\":0.9}]}."
private const val USER_PROMPT_PREFIX = "Classify the ad spans in these numbered, timestamped utterances. start_index and end_index are inclusive utterance indices."

/**
 * Parses an OpenAI chat-completions response and maps validated start/end index spans back to exact
 * millisecond intervals. Returns an empty list on any malformed input or invalid span.
 */
internal fun parseAndValidateResponse(
    jsonBody: String,
    utterances: List<NumberedUtterance>,
): List<AdSkipInterval> {
    if (utterances.isEmpty()) return emptyList()
    val content = extractMessageContent(jsonBody) ?: return emptyList()
    val spans = runCatching { parseAdSpans(stripCodeFences(content)) }.getOrDefault(emptyList())
    return toIntervals(spans, utterances)
}

/** Groups raw speech segments into roughly 5-10 second numbered utterances. */
internal fun groupUtterances(segments: List<AdSpeechSegment>): List<NumberedUtterance> {
    if (segments.isEmpty()) return emptyList()
    val utterances = mutableListOf<NumberedUtterance>()
    var startMs = segments.first().startMs
    var endMs = segments.first().endMs
    val words = mutableListOf<String>()
    var index = 0
    for (segment in segments) {
        val finalize = words.isNotEmpty() &&
            (segment.startMs - startMs >= TARGET_UTTERANCE_MS || words.size >= MAX_UTTERANCE_WORDS)
        if (finalize) {
            utterances += NumberedUtterance(index++, startMs, endMs, words.joinToString(" "))
            startMs = segment.startMs
            endMs = segment.endMs
            words.clear()
        } else if (words.isEmpty()) {
            startMs = segment.startMs
            endMs = segment.endMs
        }
        words += segment.text.trim()
        endMs = maxOf(endMs, segment.endMs)
    }
    if (words.isNotEmpty()) {
        utterances += NumberedUtterance(index, startMs, endMs, words.joinToString(" "))
    }
    return utterances
}

/** Splits utterances into bounded chunks with overlap so prompt context is preserved at boundaries. */
internal fun chunkUtterances(utterances: List<NumberedUtterance>): List<List<NumberedUtterance>> {
    if (utterances.isEmpty()) return emptyList()
    val chunks = mutableListOf<List<NumberedUtterance>>()
    var start = 0
    while (start < utterances.size) {
        val end = minOf(start + CHUNK_SIZE, utterances.size)
        chunks += utterances.subList(start, end).toList()
        if (end >= utterances.size) break
        start = end - CHUNK_OVERLAP
    }
    return chunks
}

/** Merges overlapping or touching ad intervals, preserving the strongest return-cue signal. */
internal fun mergeIntervals(intervals: List<AdSkipInterval>): List<AdSkipInterval> {
    if (intervals.isEmpty()) return emptyList()
    val merged = mutableListOf<AdSkipInterval>()
    for (interval in intervals) {
        val previous = merged.lastOrNull()
        if (previous != null && interval.startMs <= previous.endMs) {
            merged[merged.lastIndex] = AdSkipInterval(
                startMs = previous.startMs,
                endMs = maxOf(previous.endMs, interval.endMs),
                hasReturnCue = previous.hasReturnCue || interval.hasReturnCue,
            )
        } else {
            merged += interval
        }
    }
    return merged
}

/**
 * Optional AI transcript classifier that classifies numbered timestamped utterances into exact ad
 * intervals via any OpenAI-compatible chat-completions endpoint. Runs only when explicitly enabled
 * and configured, never sends raw audio, and returns null on any failure so callers fall back to
 * the local [AdDetector].
 */
@Singleton
class LlmAdClassifier @Inject constructor(
    private val preferences: AdSkipPreferences,
) {
    private val client by lazy {
        OkHttpClient.Builder()
            .connectTimeout(CONNECT_TIMEOUT_SECONDS, TimeUnit.SECONDS)
            .readTimeout(READ_TIMEOUT_SECONDS, TimeUnit.SECONDS)
            .build()
    }

    suspend fun classify(segments: List<AdSpeechSegment>): List<AdSkipInterval>? {
        val config = preferences.getLlmConfig()
        if (!config.isConfigured) return null
        val ordered = segments
            .filter { it.startMs >= 0 && it.endMs > it.startMs && it.text.isNotBlank() }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        if (ordered.isEmpty()) return null
        val utterances = groupUtterances(ordered)
        if (utterances.isEmpty()) return null
        return withContext(Dispatchers.IO) {
            val collected = mutableListOf<AdSkipInterval>()
            for (chunk in chunkUtterances(utterances)) {
                coroutineContext.ensureActive()
                val local = chunk.mapIndexed { index, utterance -> utterance.copy(index = index) }
                val responseBody = execute(config, buildPrompt(local)) ?: return@withContext null
                if (extractMessageContent(responseBody) == null) return@withContext null
                collected += parseAndValidateResponse(responseBody, local)
            }
            mergeIntervals(collected.sortedBy(AdSkipInterval::startMs))
        }
    }

    private fun execute(config: LlmConfig, prompt: String): String? {
        if (!config.resolvedBaseUrl.startsWith("https://")) return null
        return runCatching {
            val request = Request.Builder()
                .url(config.resolvedBaseUrl)
                .header("Authorization", "Bearer ${config.apiKey}")
                .header("Content-Type", "application/json")
                .post(buildRequestBody(config, prompt).toRequestBody(JSON_MEDIA_TYPE))
                .build()
            client.newCall(request).execute().use { response ->
                if (response.isSuccessful) response.body.string() else null
            }
        }.getOrNull()
    }

    private fun buildRequestBody(config: LlmConfig, prompt: String): String {
        val buffer = Buffer()
        JsonWriter.of(buffer).use { writer ->
            writer.beginObject()
            writer.name("model").value(config.resolvedModel)
            writer.name("messages").beginArray()
            writer.beginObject()
            writer.name("role").value("system")
            writer.name("content").value(SYSTEM_PROMPT)
            writer.endObject()
            writer.beginObject()
            writer.name("role").value("user")
            writer.name("content").value(prompt)
            writer.endObject()
            writer.endArray()
            writer.name("temperature").value(0.0)
            writer.endObject()
        }
        return buffer.readUtf8()
    }

    private fun buildPrompt(utterances: List<NumberedUtterance>): String = buildString {
        append(USER_PROMPT_PREFIX)
        append("\n\n")
        utterances.forEach { utterance ->
            append(formatUtterance(utterance))
            append('\n')
        }
    }

    private fun formatUtterance(utterance: NumberedUtterance): String {
        val startSec = utterance.startMs / 1000
        val endSec = utterance.endMs / 1000
        return "[${utterance.index}|$startSec-$endSec] ${utterance.text}"
    }
}

private data class RawAdSpan(
    val startIndex: Int,
    val endIndex: Int,
    val confidence: Double,
)

private fun extractMessageContent(jsonBody: String): String? = runCatching {
    JsonReader.of(Buffer().writeUtf8(jsonBody)).use { reader ->
        reader.beginObject()
        var content: String? = null
        while (reader.hasNext()) {
            when (reader.nextName()) {
                "choices" -> content = readFirstChoiceContent(reader) ?: content
                else -> reader.skipValue()
            }
        }
        reader.endObject()
        content
    }
}.getOrNull()

private fun readFirstChoiceContent(reader: JsonReader): String? {
    reader.beginArray()
    var content: String? = null
    if (reader.hasNext()) {
        reader.beginObject()
        while (reader.hasNext()) {
            when (reader.nextName()) {
                "message" -> content = readMessageContent(reader)
                else -> reader.skipValue()
            }
        }
        reader.endObject()
    }
    while (reader.hasNext()) {
        reader.skipValue()
    }
    reader.endArray()
    return content
}

private fun readMessageContent(reader: JsonReader): String? {
    reader.beginObject()
    var content: String? = null
    while (reader.hasNext()) {
        when (reader.nextName()) {
            "content" -> content = reader.nextString()
            else -> reader.skipValue()
        }
    }
    reader.endObject()
    return content
}

private fun stripCodeFences(content: String): String {
    val text = content.trim()
    val start = text.indexOf('{')
    val end = text.lastIndexOf('}')
    return if (start >= 0 && end > start) text.substring(start, end + 1) else text
}

private fun parseAdSpans(content: String): List<RawAdSpan> {
    val spans = mutableListOf<RawAdSpan>()
    JsonReader.of(Buffer().writeUtf8(content)).use { reader ->
        reader.beginObject()
        while (reader.hasNext()) {
            when (reader.nextName()) {
                "ads" -> {
                    reader.beginArray()
                    while (reader.hasNext()) {
                        readAdSpan(reader)?.let(spans::add)
                    }
                    reader.endArray()
                }

                else -> reader.skipValue()
            }
        }
        reader.endObject()
    }
    return spans
}

private fun readAdSpan(reader: JsonReader): RawAdSpan? {
    var startIndex = -1
    var endIndex = -1
    var confidence = -1.0
    reader.beginObject()
    while (reader.hasNext()) {
        when (reader.nextName()) {
            "start_index" -> startIndex = reader.nextIntOrNull() ?: -1
            "end_index" -> endIndex = reader.nextIntOrNull() ?: -1
            "confidence" -> confidence = reader.nextDoubleOrNull() ?: -1.0
            else -> reader.skipValue()
        }
    }
    reader.endObject()
    return if (startIndex >= 0 && endIndex >= 0 && confidence >= 0.0) {
        RawAdSpan(startIndex, endIndex, confidence)
    } else {
        null
    }
}

private fun JsonReader.nextIntOrNull(): Int? = when (peek()) {
    JsonReader.Token.NUMBER -> nextInt()

    JsonReader.Token.STRING -> nextString().toIntOrNull()

    else -> {
        skipValue()
        null
    }
}

private fun JsonReader.nextDoubleOrNull(): Double? = when (peek()) {
    JsonReader.Token.NUMBER -> nextDouble()

    JsonReader.Token.STRING -> nextString().toDoubleOrNull()

    else -> {
        skipValue()
        null
    }
}

private fun toIntervals(spans: List<RawAdSpan>, utterances: List<NumberedUtterance>): List<AdSkipInterval> {
    val intervals = spans.mapNotNull { span ->
        val valid = span.startIndex in utterances.indices &&
            span.endIndex in utterances.indices &&
            span.endIndex >= span.startIndex &&
            span.confidence >= MIN_CONFIDENCE
        if (!valid) return@mapNotNull null
        val startMs = utterances[span.startIndex].startMs
        val endMs = utterances[span.endIndex].endMs
        if (endMs - startMs > MAX_AD_DURATION_MS) return@mapNotNull null
        AdSkipInterval(
            startMs = startMs,
            endMs = endMs,
            hasReturnCue = span.confidence >= RETURN_CUE_CONFIDENCE,
        )
    }
    return mergeIntervals(intervals.sortedBy(AdSkipInterval::startMs))
}
