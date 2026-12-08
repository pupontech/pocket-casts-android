package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import com.squareup.moshi.Moshi
import kotlin.system.measureNanoTime

fun main() {
    val adapter = Moshi.Builder().build().adapter(Map::class.java)
    val records = generateSequence(::readlnOrNull).map { line ->
        val row = requireNotNull(adapter.fromJson(line))
        val segments = (row["segments"] as List<*>).map { value ->
            val segment = value as Map<*, *>
            AdSpeechSegment(
                (segment["start_ms"] as Number).toLong(),
                (segment["end_ms"] as Number).toLong(),
                segment["text"] as String,
            )
        }
        val silences = (row["silence_ranges_ms"] as? List<*>).orEmpty().map { value ->
            val pair = value as List<*>
            (pair[0] as Number).toLong()..(pair[1] as Number).toLong()
        }
        Triple(row["episode_id"] as String, segments, silences)
    }.toList()
    records.take(4).forEach { (_, segments, silences) -> AdDetector.detect(segments, silences) }
    for ((id, segments, silences) in records) {
        val intervals: List<AdSkipInterval>
        val elapsed = measureNanoTime { intervals = AdDetector.detect(segments, silences) }
        println(
            adapter.toJson(
                mapOf(
                    "episode_id" to id,
                    "elapsed_ns" to elapsed,
                    "intervals" to intervals.map { listOf(it.startMs, it.endMs) },
                ),
            ),
        )
    }
}
