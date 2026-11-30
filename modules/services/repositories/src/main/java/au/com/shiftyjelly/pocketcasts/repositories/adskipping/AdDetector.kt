package au.com.shiftyjelly.pocketcasts.repositories.adskipping

/** A timestamped transcript fragment supplied by an offline speech recognizer. */
data class AdSpeechSegment(
    val startMs: Long,
    val endMs: Long,
    val text: String,
)

/** A candidate ad interval. [hasReturnCue] is true only when a return-to-show anchor is present. */
data class AdSkipInterval(
    val startMs: Long,
    val endMs: Long,
    val hasReturnCue: Boolean,
)

/** Live player-facing status for on-device ad skipping on the active downloaded episode. */
sealed interface AdSkipUiStatus {
    data object Hidden : AdSkipUiStatus
    data class DownloadingModel(val progressPercent: Int) : AdSkipUiStatus
    data object ExtractingModel : AdSkipUiStatus
    data class Scanning(val progressPercent: Int) : AdSkipUiStatus
    data class AdDetected(val interval: AdSkipInterval) : AdSkipUiStatus
    data class SkippingSponsorChapters(val count: Int) : AdSkipUiStatus
    data class Ready(val adCount: Int, val nextAdStartMs: Long?) : AdSkipUiStatus
    data class Failed(val message: String) : AdSkipUiStatus
}

/** Conservative, offline sponsor-read detector. It uses transcript wording only; it does not skip audio. */
object AdDetector {
    private const val MAX_AD_DURATION_MS = 3 * 60 * 1000L
    private const val MAX_SPONSOR_TO_CTA_MS = 120 * 1000L
    private const val MAX_WORD_GAP_MS = 8_000L
    private const val TRAILING_PAUSE_BOUNDARY_MS = 1_000L
    private const val MAX_TRAILING_AFTER_CTA_MS = 4_000L
    private const val MULTI_CTA_WINDOW_MS = 35_000L
    private const val MULTI_CTA_LOOKBACK_MS = 40_000L
    private const val LEADING_PAUSE_BOUNDARY_MS = 2_000L

    private val sponsorPattern = Regex(
        "\\b(sponsored by|thanks to (our )?sponsors?|" +
            "thanks to [a-z0-9' -]{1,40} for (sponsoring|supporting)|" +
            "brought to you (in part )?by|" +
            "(a |quick )?word from (our|today'?s) sponsors?|" +
            "this (episode|show|podcast|message) is (sponsored|brought to you|supported|made possible) by|" +
            "support for ([a-z0-9' -]{1,45} )?(comes?|is) from|" +
            "(the following|this) message (comes?|is brought to you) from|" +
            "(the following|this) message is brought to you by|" +
            "messages? from our sponsors?|" +
            "more coming after (the|a quick|this) break|" +
            "right after (the|a quick|this) break|" +
            "(we'?ll|we will) be right back|" +
            "supported by|made possible by|today'?s sponsors?)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val ctaPattern = Regex(
        "\\b((use|enter|mention) (the )?(promo |offer |discount )?code\\b|" +
            "offer code\\b|" +
            "(visit|go to|head to|head over to|check out|learn more at|find out more at|sign up at|get started at|more at|available at) " +
            "([a-z0-9-]+ ){1,4}dot (com|net|org|io|co|fm|ai|gov|edu)\\b|" +
            "(visit|go to|head to|check out|learn more at) (https?://)?(www\\.)?[a-z0-9-]+\\.(com|net|org|io|co|fm|ai|gov|edu)\\b|" +
            "dot (com|net|org|io|co|fm|ai) slash\\b|" +
            "get (\\d+%|\\$?\\d+ off)\\b|" +
            "(percent|dollars|bucks) off\\b|" +
            "download (the )?([a-z0-9-]+ )?app\\b|" +
            "on the [a-z0-9-]+ app\\b|" +
            "wherever you (get|listen to) (your )?podcasts?\\b|" +
            "free trial\\b|terms (and conditions )?apply\\b|" +
            "link in the (show )?notes\\b|at checkout\\b|" +
            "money back guarantee\\b|sign up today\\b|learn more (at|today)\\b|" +
            "find out more\\b)",
        RegexOption.IGNORE_CASE,
    )
    private val strongCommercialCtaPattern = Regex(
        "\\b((use|enter|mention) (the )?(promo |offer |discount )?code\\b|" +
            "offer code\\b|" +
            "(visit|go to|head to|head over to|check out|learn more at|find out more at|sign up at|get started at) " +
            "([a-z0-9-]+ ){1,4}dot (com|net|org|io|co|fm|ai|gov|edu)\\b|" +
            "dot (com|net|org|io|co|fm|ai) slash\\b|" +
            "get (\\d+%|\\$?\\d+ off)\\b|" +
            "(percent|dollars|bucks) off\\b|" +
            "free trial\\b|terms (and conditions )?apply\\b|" +
            "money back guarantee\\b|at checkout\\b)",
        RegexOption.IGNORE_CASE,
    )
    private val returnPattern = Regex(
        "\\b(back to (the )?(show|episode|conversation|story)|back with (the )?(show|episode)|" +
            "let('s| us) get back to|where were we|back to our discussion|" +
            "now,? back to|welcome back)\\b",
        RegexOption.IGNORE_CASE,
    )

    /** Returns likely sponsor reads, retaining candidates without a clear ending for review. */
    fun detect(segments: List<AdSpeechSegment>): List<AdSkipInterval> {
        val ordered = segments
            .filter { it.startMs >= 0 && it.endMs > it.startMs && it.text.isNotBlank() }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        val raw = buildTranscriptChunks(ordered).flatMap(::detectInChunk)
            .sortedBy(AdSkipInterval::startMs)
        return mergeOverlapping(raw)
    }

    private fun detectInChunk(segments: List<AdSpeechSegment>): List<AdSkipInterval> {
        if (segments.isEmpty()) return emptyList()
        val transcript = StringBuilder()
        val segmentRanges = ArrayList<IntRange>(segments.size)
        segments.forEach { segment ->
            if (transcript.isNotEmpty()) transcript.append(' ')
            val start = transcript.length
            transcript.append(segment.text.trim())
            segmentRanges += start until transcript.length
        }
        val text = transcript.toString()
        val results = mutableListOf<AdSkipInterval>()
        var sponsor = sponsorPattern.find(text)
        while (sponsor != null) {
            val sponsorSegment = segmentAt(segmentRanges, sponsor.range.first)
            val sponsorTime = segments[sponsorSegment].startMs
            val firstCta = ctaPattern.find(text, sponsor.range.last + 1)
            if (firstCta != null) {
                val firstCtaSegment = segmentAt(segmentRanges, firstCta.range.first)
                val firstCtaStartTime = segments[firstCtaSegment].startMs
                val returnAnchor = returnPattern.find(text, sponsor.range.last + 1)
                val returnSegment = returnAnchor?.let { segmentAt(segmentRanges, it.range.first) }
                val returnTime = returnSegment?.let { segments[it].startMs }
                val returnPrecedesCta = returnAnchor != null && returnAnchor.range.first < firstCta.range.first

                // Collect any subsequent CTAs inside the same ad read before a return cue or next sponsor.
                val nextSponsor = sponsorPattern.find(text, firstCta.range.last + 1)
                val searchEndChar = listOfNotNull(returnAnchor?.range?.first, nextSponsor?.range?.first).minOrNull() ?: text.length
                var lastCta = firstCta
                var probe = ctaPattern.find(text, firstCta.range.last + 1)
                while (probe != null && probe.range.last < searchEndChar) {
                    val probeEndSeg = segmentAt(segmentRanges, probe.range.last)
                    val probeEndTime = segments[probeEndSeg].endMs
                    if (probeEndTime - sponsorTime <= MAX_AD_DURATION_MS) {
                        lastCta = probe
                        probe = ctaPattern.find(text, probe.range.last + 1)
                    } else {
                        break
                    }
                }
                val lastCtaEndSegment = segmentAt(segmentRanges, lastCta.range.last)
                val ctaTime = segments[lastCtaEndSegment].endMs

                val bounded = firstCtaStartTime >= sponsorTime &&
                    firstCtaStartTime - sponsorTime <= MAX_SPONSOR_TO_CTA_MS &&
                    ctaTime - sponsorTime <= MAX_AD_DURATION_MS &&
                    !returnPrecedesCta &&
                    (
                        returnTime == null ||
                            (returnTime > sponsorTime && returnTime - sponsorTime <= MAX_AD_DURATION_MS)
                        )
                if (bounded && ctaTime > sponsorTime) {
                    val hasReturn = returnTime != null && returnTime >= ctaTime
                    val end = if (hasReturn) {
                        returnTime
                    } else {
                        extendToNaturalPause(segments, lastCtaEndSegment, sponsorTime)
                    }
                    if (end > sponsorTime) {
                        results += AdSkipInterval(
                            sponsorTime,
                            end,
                            hasReturnCue = hasReturn,
                        )
                    }
                }
            }
            sponsor = sponsorPattern.find(text, sponsor.range.last + 1)
        }

        // Catch dynamically inserted commercials without a "sponsored by" intro when 2+ strong CTAs cluster together.
        val commercialMatches = strongCommercialCtaPattern.findAll(text).toList()
        var i = 0
        while (i + 1 < commercialMatches.size) {
            val first = commercialMatches[i]
            val firstSeg = segmentAt(segmentRanges, first.range.first)
            val firstTime = segments[firstSeg].startMs
            var lastIdx = i
            var j = i + 1
            while (j < commercialMatches.size) {
                val cand = commercialMatches[j]
                val candSeg = segmentAt(segmentRanges, cand.range.last)
                val candEnd = segments[candSeg].endMs
                if (candEnd - firstTime <= MULTI_CTA_WINDOW_MS) {
                    lastIdx = j
                    j++
                } else {
                    break
                }
            }
            if (lastIdx > i) {
                val lastMatch = commercialMatches[lastIdx]
                val lastEndSeg = segmentAt(segmentRanges, lastMatch.range.last)
                val startTime = lookbackToNaturalPause(segments, firstSeg)
                val endTime = extendToNaturalPause(segments, lastEndSeg, startTime)
                val alreadyCovered = results.any { firstTime in it.startMs..it.endMs || endTime in it.startMs..it.endMs }
                if (!alreadyCovered && endTime > startTime && endTime - startTime <= MAX_AD_DURATION_MS) {
                    results += AdSkipInterval(startTime, endTime, hasReturnCue = false)
                }
                i = lastIdx + 1
            } else {
                i++
            }
        }
        return results
    }

    private fun lookbackToNaturalPause(
        segments: List<AdSpeechSegment>,
        ctaStartIndex: Int,
    ): Long {
        val ctaStartMs = segments[ctaStartIndex].startMs
        var startMs = ctaStartMs
        var index = ctaStartIndex - 1
        while (index >= 0) {
            val current = segments[index]
            val next = segments[index + 1]
            val gap = next.startMs - current.endMs
            if (gap >= LEADING_PAUSE_BOUNDARY_MS) {
                break
            }
            if (ctaStartMs - current.startMs > MULTI_CTA_LOOKBACK_MS) {
                break
            }
            startMs = current.startMs
            index--
        }
        return startMs
    }

    private fun extendToNaturalPause(
        segments: List<AdSpeechSegment>,
        ctaEndIndex: Int,
        sponsorStartMs: Long,
    ): Long {
        val ctaEndMs = segments[ctaEndIndex].endMs
        var endMs = ctaEndMs
        var index = ctaEndIndex + 1
        while (index < segments.size) {
            val prev = segments[index - 1]
            val current = segments[index]
            val gap = current.startMs - prev.endMs
            if (gap >= TRAILING_PAUSE_BOUNDARY_MS) {
                break
            }
            if (current.endMs - ctaEndMs > MAX_TRAILING_AFTER_CTA_MS ||
                current.endMs - sponsorStartMs > MAX_AD_DURATION_MS
            ) {
                break
            }
            endMs = current.endMs
            index++
        }
        return endMs
    }

    private fun mergeOverlapping(intervals: List<AdSkipInterval>): List<AdSkipInterval> {
        if (intervals.size <= 1) return intervals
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

    private fun buildTranscriptChunks(segments: List<AdSpeechSegment>): List<List<AdSpeechSegment>> {
        val chunks = mutableListOf<MutableList<AdSpeechSegment>>()
        for (segment in segments) {
            val current = chunks.lastOrNull()
            if (current == null || segment.startMs - current.last().endMs > MAX_WORD_GAP_MS) {
                chunks += mutableListOf(segment)
            } else {
                current += segment
            }
        }
        return chunks
    }

    private fun segmentAt(ranges: List<IntRange>, characterIndex: Int): Int = ranges.indexOfFirst { characterIndex in it }.coerceAtLeast(0)
}
