package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import au.com.shiftyjelly.pocketcasts.servers.di.Raw
import com.squareup.moshi.JsonReader
import com.squareup.moshi.JsonWriter
import java.io.IOException
import java.util.Locale
import java.util.concurrent.TimeUnit
import javax.inject.Inject
import javax.inject.Singleton
import kotlin.coroutines.coroutineContext
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okio.Buffer
import timber.log.Timber

/** A numbered, timestamped utterance sent to the LLM and used to map its indices back to millisecond offsets. */
data class NumberedUtterance(
    val index: Int,
    val startMs: Long,
    val endMs: Long,
    val text: String,
)

/** Optional episode metadata included in the LLM prompt to prevent false positives on topical reviews. */
data class EpisodeAdContext(
    val podcastTitle: String? = null,
    val episodeTitle: String? = null,
)

private const val MIN_CONFIDENCE = 0.7
private const val RETURN_CUE_CONFIDENCE = 0.85
private const val MAX_AD_DURATION_MS = 300_000L
private const val TARGET_UTTERANCE_MS = 8_000L
private const val MIN_PAUSE_SPLIT_UTTERANCE_MS = 2_000L
private const val PAUSE_SPLIT_GAP_MS = 700L
private const val SENTENCE_SPLIT_UTTERANCE_MS = 5_000L
private const val MAX_UTTERANCE_WORDS = 40
internal const val LLM_CHUNK_SIZE = 480
internal const val LLM_CHUNK_OVERLAP = 15
private const val MAX_CHUNK_CHARS = 42_000
private const val MAX_CONCURRENT_CHUNKS = 3
private const val MAX_ATTEMPTS = 2
private const val INITIAL_RETRY_DELAY_MS = 600L
private const val MAX_RESPONSE_TOKENS = 1024
private const val CONNECT_TIMEOUT_SECONDS = 10L
private const val READ_TIMEOUT_SECONDS = 30L
private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
private const val SYSTEM_PROMPT = "You detect advertisements, sponsor reads, dynamically inserted commercials, and paid promotions in podcast transcripts. " +
    "Do NOT flag editorial discussion, product reviews, or show topics matching the episode title. " +
    "Use confidence >= 0.85 only when both start and end boundaries of the ad are clear; use 0.70-0.84 when boundaries are uncertain. " +
    "Respond with JSON only, no prose, using the exact schema {\"ads\":[{\"start_index\":0,\"end_index\":3,\"confidence\":0.9}]}."
private const val USER_PROMPT_PREFIX = "Classify the ad spans in these numbered utterances. start_index and end_index are inclusive utterance indices."

/**
 * Parses an OpenAI chat-completions response and maps validated start/end index spans back to exact
 * millisecond intervals. A malformed response returns null so it can be retried.
 */
internal fun parseAndValidateResponse(
    jsonBody: String,
    utterances: List<NumberedUtterance>,
): List<AdSkipInterval>? {
    if (utterances.isEmpty()) return null
    val content = extractMessageContent(jsonBody) ?: return null
    val spans = runCatching { parseAdSpans(stripCodeFences(content)) }.getOrNull() ?: return null
    return toIntervals(spans, utterances)
}

/**
 * Groups raw speech segments into roughly 5-10 second numbered utterances, preferring natural
 * silence pauses and sentence endings so ad boundaries align cleanly with utterance edges.
 */
internal fun groupUtterances(
    segments: List<AdSpeechSegment>,
    silenceRangesMs: List<LongRange> = emptyList(),
): List<NumberedUtterance> {
    if (segments.isEmpty()) return emptyList()
    val validSilences = silenceRangesMs.filter { it.last - it.first >= PAUSE_SPLIT_GAP_MS }.sortedBy { it.first }
    val utterances = mutableListOf<NumberedUtterance>()
    var startMs = segments.first().startMs
    var endMs = segments.first().endMs
    val words = mutableListOf<String>()
    var index = 0
    for (segment in segments) {
        val text = segment.text.trim()
        if (text.isEmpty()) continue
        if (words.isNotEmpty()) {
            val elapsedMs = segment.startMs - startMs
            val gapMs = segment.startMs - endMs
            val hasSilenceGap = gapMs >= PAUSE_SPLIT_GAP_MS ||
                (validSilences.isNotEmpty() && hasSilenceBetween(validSilences, endMs, segment.startMs))
            val endsSentence = words.last().let { it.endsWith('.') || it.endsWith('?') || it.endsWith('!') }
            val finalize = elapsedMs >= TARGET_UTTERANCE_MS ||
                words.size >= MAX_UTTERANCE_WORDS ||
                (hasSilenceGap && elapsedMs >= MIN_PAUSE_SPLIT_UTTERANCE_MS) ||
                (endsSentence && elapsedMs >= SENTENCE_SPLIT_UTTERANCE_MS)
            if (finalize) {
                utterances += NumberedUtterance(index++, startMs, endMs, words.joinToString(" "))
                startMs = segment.startMs
                endMs = segment.endMs
                words.clear()
            }
        } else {
            startMs = segment.startMs
            endMs = segment.endMs
        }
        words += text
        endMs = maxOf(endMs, segment.endMs)
    }
    if (words.isNotEmpty()) {
        utterances += NumberedUtterance(index, startMs, endMs, words.joinToString(" "))
    }
    return utterances
}

private fun hasSilenceBetween(sortedSilences: List<LongRange>, prevEndMs: Long, nextStartMs: Long): Boolean {
    var low = 0
    var high = sortedSilences.size
    while (low < high) {
        val mid = (low + high) ushr 1
        if (sortedSilences[mid].last < prevEndMs) low = mid + 1 else high = mid
    }
    return low < sortedSilences.size && sortedSilences[low].first <= nextStartMs
}

/**
 * Splits utterances into large context-friendly chunks (up to ~60 minutes / 480 utterances or
 * [MAX_CHUNK_CHARS] characters) with overlap so most 1-hour episodes run in a single LLM request.
 */
internal fun chunkUtterances(
    utterances: List<NumberedUtterance>,
    chunkSize: Int = LLM_CHUNK_SIZE,
    overlap: Int = LLM_CHUNK_OVERLAP,
    maxChars: Int = MAX_CHUNK_CHARS,
): List<List<NumberedUtterance>> {
    if (utterances.isEmpty()) return emptyList()
    val safeOverlap = overlap.coerceIn(0, (chunkSize - 1).coerceAtLeast(0))
    val chunks = mutableListOf<List<NumberedUtterance>>()
    var start = 0
    while (start < utterances.size) {
        var end = start
        var chars = 0
        while (end < utterances.size && end - start < chunkSize) {
            val lineLen = utterances[end].text.length + 14
            if (end > start && chars + lineLen > maxChars) break
            chars += lineLen
            end++
        }
        chunks += utterances.subList(start, end).toList()
        if (end >= utterances.size) break
        start = maxOf(start + 1, end - safeOverlap)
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
            merged[merged.lastIndex] = previous.union(interval)
        } else {
            merged += interval
        }
    }
    return merged
}

internal fun buildLlmRequestBody(config: LlmConfig, prompt: String): String {
    val model = config.resolvedModel
    val lowerModel = model.lowercase(Locale.US)
    val isOpenAiReasoning = lowerModel.startsWith("gpt-5") ||
        lowerModel.startsWith("o1") ||
        lowerModel.startsWith("o3") ||
        lowerModel.startsWith("o4")
    val isGeminiEndpoint = config.provider == LlmProvider.GEMINI ||
        config.resolvedBaseUrl.contains("generativelanguage.googleapis.com", ignoreCase = true)
    val isGemini25 = isGeminiEndpoint && lowerModel.startsWith("gemini-2.5")
    val isGemini3Plus = isGeminiEndpoint && (lowerModel.startsWith("gemini-3") || lowerModel.startsWith("gemini-4"))
    val supportsJsonObjectFormat = config.provider != LlmProvider.CUSTOM

    val buffer = Buffer()
    JsonWriter.of(buffer).use { writer ->
        writer.beginObject()
        writer.name("model").value(model)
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
        when {
            isOpenAiReasoning -> {
                // OpenAI reasoning models reject temperature=0.0 and prefer max_completion_tokens.
                writer.name("reasoning_effort").value(if (lowerModel.startsWith("gpt-5")) "minimal" else "low")
                writer.name("max_completion_tokens").value(MAX_RESPONSE_TOKENS.toLong())
            }

            isGemini25 -> {
                // Disable Gemini 2.5 default thinking budget to avoid 5-15x latency & 6x output cost.
                writer.name("reasoning_effort").value("none")
                writer.name("temperature").value(0.0)
                writer.name("max_tokens").value(MAX_RESPONSE_TOKENS.toLong())
            }

            isGemini3Plus -> {
                // Gemini 3+ models reject reasoning_effort="none"; use "low" instead.
                writer.name("reasoning_effort").value("low")
                writer.name("temperature").value(0.0)
                writer.name("max_tokens").value(MAX_RESPONSE_TOKENS.toLong())
            }

            else -> {
                writer.name("temperature").value(0.0)
                writer.name("max_tokens").value(MAX_RESPONSE_TOKENS.toLong())
            }
        }
        if (supportsJsonObjectFormat) {
            writer.name("response_format").beginObject()
            writer.name("type").value("json_object")
            writer.endObject()
        }
        writer.endObject()
    }
    return buffer.readUtf8()
}

/**
 * Optional BYOK AI transcript classifier that classifies numbered timestamped utterances into exact
 * ad intervals via OpenAI-compatible chat-completions endpoints. Runs only when explicitly enabled
 * and configured, never sends raw audio, executes chunks in parallel with retry/cancellation, and
 * returns null if all chunks fail so callers fall back to [AdDetector] without poisoning the cache.
 */
@Singleton
class LlmAdClassifier @Inject constructor(
    @Raw rawHttpClient: OkHttpClient,
) {
    constructor() : this(OkHttpClient())

    private val client by lazy {
        rawHttpClient.newBuilder()
            .followRedirects(false)
            .followSslRedirects(false)
            .connectTimeout(CONNECT_TIMEOUT_SECONDS, TimeUnit.SECONDS)
            .readTimeout(READ_TIMEOUT_SECONDS, TimeUnit.SECONDS)
            .build()
    }

    suspend fun classify(
        segments: List<AdSpeechSegment>,
        config: LlmConfig,
        silenceRangesMs: List<LongRange> = emptyList(),
        episodeContext: EpisodeAdContext? = null,
    ): List<AdSkipInterval>? {
        if (!config.isConfigured) return null
        val ordered = segments
            .filter { it.startMs >= 0 && it.endMs > it.startMs && it.text.isNotBlank() }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        if (ordered.isEmpty()) return null
        val utterances = groupUtterances(ordered, silenceRangesMs)
        if (utterances.isEmpty()) return null

        return withContext(Dispatchers.IO) {
            val chunks = chunkUtterances(utterances)
            val semaphore = Semaphore(MAX_CONCURRENT_CHUNKS)
            val results = coroutineScope {
                chunks.map { chunk ->
                    async {
                        semaphore.withPermit {
                            classifyChunkWithRetry(config, chunk, episodeContext)
                        }
                    }
                }.awaitAll()
            }

            val succeededCount = results.count { it != null }
            if (succeededCount == 0) return@withContext null

            val collected = mutableListOf<AdSkipInterval>()
            for (index in chunks.indices) {
                val chunkIntervals = results[index]
                if (chunkIntervals != null) {
                    collected += chunkIntervals
                } else {
                    // Preserve already-classified chunks and locally classify only the failed slice.
                    val chunkStart = chunks[index].first().startMs
                    val chunkEnd = chunks[index].last().endMs
                    val sliceSegments = ordered.filter { it.startMs >= chunkStart && it.endMs <= chunkEnd }
                    val sliceSilences = silenceRangesMs.filter { it.last >= chunkStart && it.first <= chunkEnd }
                    collected += AdDetector.detect(sliceSegments, sliceSilences)
                }
            }
            val merged = mergeIntervals(collected.sortedBy(AdSkipInterval::startMs))
            AdDetector.snapIntervalsToSilence(merged, silenceRangesMs)
        }
    }

    private suspend fun classifyChunkWithRetry(
        config: LlmConfig,
        chunk: List<NumberedUtterance>,
        episodeContext: EpisodeAdContext?,
    ): List<AdSkipInterval>? {
        val local = chunk.mapIndexed { index, utterance -> utterance.copy(index = index) }
        val prompt = buildPrompt(local, episodeContext)
        for (attempt in 1..MAX_ATTEMPTS) {
            coroutineContext.ensureActive()
            val response = execute(config, prompt)
            if (response.body != null) {
                val parsed = parseAndValidateResponse(response.body, local)
                if (parsed != null) return parsed
                Timber.w("LlmAdClassifier: malformed JSON response (attempt %d/%d, model=%s)", attempt, MAX_ATTEMPTS, config.resolvedModel)
            } else if (!response.retryable) {
                return null
            }
            if (attempt < MAX_ATTEMPTS) {
                delay(INITIAL_RETRY_DELAY_MS * attempt)
            }
        }
        return null
    }

    private data class HttpOutcome(
        val body: String?,
        val retryable: Boolean,
    )

    private suspend fun execute(config: LlmConfig, prompt: String): HttpOutcome {
        if (!config.resolvedBaseUrl.startsWith("https://")) return HttpOutcome(null, retryable = false)
        val request = try {
            Request.Builder()
                .url(config.resolvedBaseUrl)
                .header("Authorization", "Bearer ${config.apiKey}")
                .header("Content-Type", "application/json")
                .post(buildLlmRequestBody(config, prompt).toRequestBody(JSON_MEDIA_TYPE))
                .build()
        } catch (error: IllegalArgumentException) {
            Timber.w(error, "LlmAdClassifier: invalid endpoint URL")
            return HttpOutcome(null, retryable = false)
        }
        return try {
            client.newCall(request).awaitResponse().use { response ->
                val text = response.body.string()
                if (response.isSuccessful) {
                    HttpOutcome(text, retryable = false)
                } else {
                    val retryable = response.code == 429 || response.code == 408 || response.code >= 500
                    Timber.w(
                        "LlmAdClassifier: HTTP %d from %s (model=%s, retryable=%s): %s",
                        response.code,
                        config.provider.name,
                        config.resolvedModel,
                        retryable,
                        text.take(240),
                    )
                    HttpOutcome(null, retryable = retryable)
                }
            }
        } catch (error: CancellationException) {
            throw error
        } catch (error: IOException) {
            Timber.w(error, "LlmAdClassifier: network error for %s", config.provider.name)
            HttpOutcome(null, retryable = true)
        } catch (error: Exception) {
            Timber.w(error, "LlmAdClassifier: unexpected failure for %s", config.provider.name)
            HttpOutcome(null, retryable = false)
        }
    }

    private suspend fun Call.awaitResponse(): Response = suspendCancellableCoroutine { continuation ->
        continuation.invokeOnCancellation { cancel() }
        enqueue(
            object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    if (continuation.isActive) {
                        continuation.resumeWithException(e)
                    }
                }

                override fun onResponse(call: Call, response: Response) {
                    if (continuation.isActive) {
                        continuation.resume(response)
                    } else {
                        response.close()
                    }
                }
            },
        )
    }

    private fun buildPrompt(
        utterances: List<NumberedUtterance>,
        episodeContext: EpisodeAdContext?,
    ): String = buildString {
        append(USER_PROMPT_PREFIX)
        if (episodeContext != null && (!episodeContext.podcastTitle.isNullOrBlank() || !episodeContext.episodeTitle.isNullOrBlank())) {
            append("\nContext:")
            episodeContext.podcastTitle?.takeIf { it.isNotBlank() }?.let { append(" Podcast=\"").append(it.take(120)).append('"') }
            episodeContext.episodeTitle?.takeIf { it.isNotBlank() }?.let { append(" Episode=\"").append(it.take(160)).append('"') }
        }
        append("\n\n")
        utterances.forEach { utterance ->
            append(formatUtterance(utterance))
            append('\n')
        }
    }

    private fun formatUtterance(utterance: NumberedUtterance): String {
        val startSec = utterance.startMs / 1000
        return "[${utterance.index}|${startSec}s] ${utterance.text}"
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
            "content" -> {
                if (reader.peek() == JsonReader.Token.STRING) {
                    content = reader.nextString()
                } else {
                    reader.skipValue()
                }
            }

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
    var foundAds = false
    JsonReader.of(Buffer().writeUtf8(content)).use { reader ->
        reader.beginObject()
        while (reader.hasNext()) {
            when (reader.nextName()) {
                "ads" -> {
                    foundAds = true
                    reader.beginArray()
                    while (reader.hasNext()) {
                        spans += requireNotNull(readAdSpan(reader))
                    }
                    reader.endArray()
                }

                else -> reader.skipValue()
            }
        }
        reader.endObject()
    }
    require(foundAds)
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
