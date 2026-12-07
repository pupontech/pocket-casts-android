package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import com.squareup.moshi.Moshi
import java.io.File
import org.junit.Assert.assertTrue
import org.junit.Test

class AdDetectorBaselineReplayTest {
    @Test
    fun `replays supplied JSONL corpus or synthetic baseline`() {
        val inputPath = System.getenv("ADSKIP_REPLAY_INPUT") ?: System.getProperty("adskip.replay.input")
        val input = inputPath?.let(::File)?.takeIf(File::isFile)?.readLines()?.filter(String::isNotBlank)
        val rows = if (input.isNullOrEmpty()) {
            listOf(
                Triple(
                    "synthetic-ep-1" to "synthetic-sha",
                    listOf(
                        AdSpeechSegment(10_000, 12_000, "This episode is sponsored by Acme."),
                        AdSpeechSegment(12_000, 15_000, "Use the code PODCAST for 20% off."),
                        AdSpeechSegment(15_000, 17_000, "And now, back to the show."),
                    ),
                    emptyList<LongRange>(),
                ),
            )
        } else {
            input.map { line ->
                val record = requireNotNull(jsonAdapter.fromJson(line))
                val episodeId = record["episode_id"] as? String ?: ""
                val audioSha = record["audio_sha256"] as? String ?: ""
                val segments = record["segments"] as List<*>
                val parsedSegments = segments.map {
                    val segment = it as Map<*, *>
                    AdSpeechSegment(
                        (segment["start_ms"] as Number).toLong(),
                        (segment["end_ms"] as Number).toLong(),
                        segment["text"] as String,
                    )
                }
                val silences = (record["silence_ranges_ms"] as? List<*>)?.map { rawRange ->
                    val range = rawRange as List<*>
                    (range[0] as Number).toLong()..(range[1] as Number).toLong()
                } ?: emptyList()
                Triple(episodeId to audioSha, parsedSegments, silences)
            }
        }
        val result = rows.map { (ids, segments, silences) ->
            ids to AdDetector.detect(segments, silences)
        }
        assertTrue(result.isNotEmpty())
        val outputPath = System.getenv("ADSKIP_REPLAY_OUTPUT") ?: System.getProperty("adskip.replay.output")
        outputPath?.let { path ->
            File(path).apply { parentFile?.mkdirs() }.writeText(
                result.joinToString("\n") { (ids, intervals) ->
                    jsonAdapter.toJson(
                        mapOf(
                            "episode_id" to ids.first,
                            "audio_sha256" to ids.second,
                            "intervals" to intervals.map { interval ->
                                mapOf(
                                    "start_ms" to interval.startMs,
                                    "end_ms" to interval.endMs,
                                    "has_return_cue" to interval.hasReturnCue,
                                )
                            },
                        ),
                    )
                } + "\n",
            )
        }
    }

    private companion object {
        val jsonAdapter = Moshi.Builder().build().adapter(Map::class.java)
    }
}
