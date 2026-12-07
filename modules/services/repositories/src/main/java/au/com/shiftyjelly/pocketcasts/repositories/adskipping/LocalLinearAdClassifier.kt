package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import com.squareup.moshi.Moshi
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/** Portable sparse linear model contract shared with scripts/ad_classifier. */
data class LocalLinearModel(
    val vocabulary: Map<String, Int>,
    val idf: DoubleArray,
    val weights: List<DoubleArray>,
    val bias: DoubleArray,
    val paidAdIndex: Int,
    val startThreshold: Double,
    val continueThreshold: Double,
    val contextWindowMs: Long = 20_000L,
    val pauseGapMs: Long = 700L,
    val maxGapMs: Long = 12_000L,
    val minDurationMs: Long = 5_000L,
    val maxDurationMs: Long = 300_000L,
    val silenceSnapWindowMs: Long = 3_000L,
    val extraFeatures: List<String> = listOf("has_leading_pause", "has_trailing_pause"),
) {
    init {
        require(vocabulary.values.all { it in idf.indices })
        require(weights.size == 3 && weights.all { it.size == idf.size + extraFeatures.size })
        require(bias.size == 3 && paidAdIndex in 0..2)
        require(startThreshold in 0.0..1.0 && continueThreshold in 0.0..1.0)
    }

    companion object {
        fun fromJson(json: String): LocalLinearModel {
            val root = jsonAdapter.fromJson(json).asObject()
            val vocabularyObject = root.objectValue("vocabulary")
            val vocabulary = buildMap {
                vocabularyObject.forEach { (key, value) -> put(key as String, value.asInt()) }
            }
            val decoder = root["decoder"]?.asObject() ?: root
            return LocalLinearModel(
                vocabulary = vocabulary,
                idf = root.arrayValue("idf").toDoubleArray(),
                weights = root.arrayValue("weights").map { it.asArray().toDoubleArray() },
                bias = root.arrayValue("bias").toDoubleArray(),
                paidAdIndex = root.intValue("paid_ad_index", 0),
                startThreshold = decoder.doubleValue("start_threshold"),
                continueThreshold = decoder.doubleValue("continue_threshold"),
                contextWindowMs = root.longValue("context_window_ms", 15_000L),
                pauseGapMs = root.longValue("pause_gap_ms", 700L),
                maxGapMs = decoder.longValue("max_gap_ms", 12_000L),
                minDurationMs = decoder.longValue("min_duration_ms", 5_000L),
                maxDurationMs = decoder.longValue("max_duration_ms", 300_000L),
                silenceSnapWindowMs = decoder.longValue("silence_snap_window_ms", 3_000L),
                extraFeatures = root["extra_features"]?.asArray()?.map { it as String }
                    ?: listOf("has_leading_pause", "has_trailing_pause"),
            )
        }

        private val jsonAdapter = Moshi.Builder().build().adapter(Map::class.java)

        private fun Any?.asObject() = this as? Map<*, *> ?: error("Expected JSON object")
        private fun Any?.asArray() = this as? List<*> ?: error("Expected JSON array")
        private fun Map<*, *>.objectValue(key: String) = get(key).asObject()
        private fun Map<*, *>.arrayValue(key: String) = get(key).asArray()
        private fun Map<*, *>.intValue(key: String, default: Int) = (get(key) as? Number)?.toInt() ?: default
        private fun Map<*, *>.longValue(key: String, default: Long) = (get(key) as? Number)?.toLong() ?: default
        private fun Map<*, *>.doubleValue(key: String) = (get(key) as? Number)?.toDouble() ?: error("Missing $key")
        private fun Any?.asInt() = (this as? Number)?.toInt() ?: error("Expected integer")
        private fun List<*>.toDoubleArray() = DoubleArray(size) { (this[it] as Number).toDouble() }
    }
}

class LocalLinearAdClassifier(private val model: LocalLinearModel) : AdTranscriptClassifier {
    override fun classify(
        segments: List<AdSpeechSegment>,
        silenceRangesMs: List<LongRange>,
        episodeContext: EpisodeAdContext?,
    ): List<ClassifiedAdInterval> {
        @Suppress("UNUSED_VARIABLE")
        val ignoredEpisodeContext = episodeContext
        val ordered = segments.filter { it.startMs >= 0 && it.endMs > it.startMs && it.text.isNotBlank() }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        val utterances = AdUtteranceBuilder.build(ordered, silenceRangesMs)
        if (utterances.isEmpty()) return emptyList()
        val probabilities = utterances.indices.map { index ->
            scoreProbabilities(index, utterances, silenceRangesMs)[model.paidAdIndex]
        }
        return decode(utterances, probabilities, silenceRangesMs)
    }

    private fun scoreProbabilities(
        index: Int,
        utterances: List<NumberedUtterance>,
        silences: List<LongRange>,
    ): DoubleArray {
        val target = utterances[index]
        val features = linkedMapOf<Int, Double>()
        fun add(token: String) {
            model.vocabulary[token]?.let { features[it] = (features[it] ?: 0.0) + 1.0 }
        }
        val words = tokenize(target.text)
        words.forEach(::add)
        words.zipWithNext().forEach { (first, second) -> add("$first $second") }
        for (neighbor in utterances.indices) {
            if (neighbor == index) continue
            val range = if (neighbor < index) (neighbor + 1)..index else (index + 1)..neighbor
            val sameWindow = range.all { utteranceIndex ->
                utterances[utteranceIndex].startMs - utterances[utteranceIndex - 1].endMs < CONTIGUOUS_WINDOW_GAP_MS
            }
            val midpointDistance = kotlin.math.abs(
                (utterances[neighbor].startMs + utterances[neighbor].endMs) / 2 -
                    (target.startMs + target.endMs) / 2,
            )
            if (sameWindow && midpointDistance <= model.contextWindowMs) {
                tokenize(utterances[neighbor].text).forEach { add("ctx:$it") }
            }
        }
        val norm = sqrt(
            features.entries.sumOf { (id, count) ->
                val value = (1.0 + ln(count)) * model.idf[id]
                value * value
            },
        )
        val vector = DoubleArray(model.idf.size + model.extraFeatures.size)
        if (norm > 0) features.forEach { (id, count) -> vector[id] = (1.0 + ln(count)) * model.idf[id] / norm }
        val pauses = listOf(
            (index > 0 && target.startMs - utterances[index - 1].endMs >= model.pauseGapMs) ||
                silences.any {
                    it.last - it.first >= model.pauseGapMs && it.first < target.startMs &&
                        it.last > target.startMs - model.pauseGapMs
                },
            (index + 1 < utterances.size && utterances[index + 1].startMs - target.endMs >= model.pauseGapMs) ||
                silences.any {
                    it.last - it.first >= model.pauseGapMs && it.first < target.endMs + model.pauseGapMs &&
                        it.last > target.endMs
                },
        )
        model.extraFeatures.forEachIndexed { featureIndex, name ->
            vector[model.idf.size + featureIndex] = when (name) {
                "has_leading_pause" -> if (pauses[0]) 1.0 else 0.0
                "has_trailing_pause" -> if (pauses[1]) 1.0 else 0.0
                else -> 0.0
            }
        }
        val logits = DoubleArray(3) { classIndex ->
            model.bias[classIndex] + vector.indices.sumOf { vector[it] * model.weights[classIndex][it] }
        }
        val max = logits.maxOrNull() ?: 0.0
        val denominator = logits.sumOf { exp(it - max) }
        return DoubleArray(3) { exp(logits[it] - max) / denominator }
    }

    private fun decode(
        utterances: List<NumberedUtterance>,
        probabilities: List<Double>,
        silences: List<LongRange>,
    ): List<ClassifiedAdInterval> {
        val result = mutableListOf<ClassifiedAdInterval>()
        var start: Int? = null
        var end = 0
        fun flush() {
            val first = start ?: return
            val origFrom = utterances[first].startMs
            val origTo = utterances[end].endMs
            if (origTo - origFrom < model.minDurationMs) {
                start = null
                return
            }
            val startEdges = silences.flatMap { listOf(it.first, it.last) }
                .filter { kotlin.math.abs(it - origFrom) <= model.silenceSnapWindowMs }
            val endEdges = silences.flatMap { listOf(it.first, it.last) }
                .filter { kotlin.math.abs(it - origTo) <= model.silenceSnapWindowMs }
            val from = startEdges.minByOrNull { kotlin.math.abs(it - origFrom) } ?: origFrom
            val to = endEdges.minByOrNull { kotlin.math.abs(it - origTo) } ?: origTo
            if (to - from in model.minDurationMs..model.maxDurationMs) {
                result += ClassifiedAdInterval(
                    from,
                    to,
                    false,
                    AdDetectionProvenance.LOCAL_CLASSIFIER,
                    AdPlaybackAction.SUGGEST_ONLY,
                    probabilities.subList(first, end + 1).max(),
                    0.5,
                )
            }
            start = null
        }
        utterances.indices.forEach { index ->
            val previous = if (index > 0) utterances[index - 1] else null
            val gap = previous?.let { utterances[index].startMs - it.endMs } ?: 0L
            if (start != null && gap > model.maxGapMs) flush()
            if (start == null) {
                if (probabilities[index] >= model.startThreshold) {
                    start = index
                    end = index
                }
            } else if (probabilities[index] >= model.continueThreshold) {
                val currentStart = requireNotNull(start)
                if (utterances[index].endMs - utterances[currentStart].startMs > model.maxDurationMs) {
                    flush()
                    if (probabilities[index] >= model.startThreshold) {
                        start = index
                        end = index
                    }
                } else {
                    end = index
                }
            } else {
                flush()
            }
        }
        flush()
        return result
    }

    fun verifyGoldenVectors(goldenJson: String): Boolean = runCatching {
        val vectors = jsonAdapter.fromJson(goldenJson).asObject().arrayValue("cases")
        vectors.all { rawVector ->
            val vector = rawVector.asObject()
            val segments = vector.arrayValue("segments").map { rawSegment ->
                val item = rawSegment.asObject()
                AdSpeechSegment(
                    item.number("start_ms").toLong(),
                    item.number("end_ms").toLong(),
                    item["text"] as String,
                )
            }
            val silences = (vector["silence_ranges_ms"] as? List<*>)?.map { rawRange ->
                val range = rawRange.asArray()
                range[0].asLong()..range[1].asLong()
            } ?: emptyList()
            val utterances = AdUtteranceBuilder.build(segments, silences)
            val probabilities = utterances.indices.map { scoreProbabilities(it, utterances, silences) }
            val expectedProbabilities = vector.arrayValue("expected_utterance_probs")
            val tolerance = vector.number("tolerance", 1e-4)
            if (probabilities.size != expectedProbabilities.size || probabilities.indices.any { utteranceIndex ->
                    val expected = expectedProbabilities[utteranceIndex].asArray()
                    probabilities[utteranceIndex].indices.any { classIndex ->
                        kotlin.math.abs(
                            probabilities[utteranceIndex][classIndex] - expected[classIndex].asDouble(),
                        ) > tolerance
                    }
                }
            ) {
                return@all false
            }
            val actual = decode(utterances, probabilities.map { it[model.paidAdIndex] }, silences)
            val expected = vector.arrayValue("expected_intervals")
            actual.size == expected.size && actual.indices.all { intervalIndex ->
                val value = expected[intervalIndex].asObject()
                kotlin.math.abs(actual[intervalIndex].startMs - value.number("start_ms").toLong()) <= tolerance &&
                    kotlin.math.abs(actual[intervalIndex].endMs - value.number("end_ms").toLong()) <= tolerance
            }
        }
    }.getOrDefault(false)

    private fun tokenize(text: String): List<String> = tokenRegex.findAll(text.lowercase()).map { it.value }.toList()

    private companion object {
        const val CONTIGUOUS_WINDOW_GAP_MS = 30_000L
        val tokenRegex = Regex("[a-z0-9]+(?:'[a-z0-9]+)?")
        val jsonAdapter = Moshi.Builder().build().adapter(Map::class.java)
        fun Any?.asObject() = this as? Map<*, *> ?: error("Expected JSON object")
        fun Any?.asArray() = this as? List<*> ?: error("Expected JSON array")
        fun Map<*, *>.arrayValue(key: String) = get(key).asArray()
        fun Map<*, *>.number(key: String, default: Double? = null) = (get(key) as? Number)?.toDouble() ?: default ?: error("Missing $key")
        fun Any?.asLong() = (this as? Number)?.toLong() ?: error("Expected number")
        fun Any?.asDouble() = (this as? Number)?.toDouble() ?: error("Expected number")
    }
}
