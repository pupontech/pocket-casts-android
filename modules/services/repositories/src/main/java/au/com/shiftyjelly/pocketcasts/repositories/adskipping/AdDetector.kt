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
) {
    internal fun union(other: AdSkipInterval): AdSkipInterval {
        val end = maxOf(endMs, other.endMs)
        return AdSkipInterval(
            startMs = minOf(startMs, other.startMs),
            endMs = end,
            hasReturnCue = (endMs == end && hasReturnCue) || (other.endMs == end && other.hasReturnCue),
        )
    }
}

/** Live player-facing status for on-device ad skipping on the active episode. */
sealed interface AdSkipUiStatus {
    data object Hidden : AdSkipUiStatus
    data class DownloadingModel(val progressPercent: Int) : AdSkipUiStatus
    data object ExtractingModel : AdSkipUiStatus
    data class Scanning(val progressPercent: Int, val detectedSoFar: Int = 0) : AdSkipUiStatus
    data class AdDetected(val interval: AdSkipInterval) : AdSkipUiStatus
    data class AutoSkipped(
        val skippedFromMs: Long,
        val interval: AdSkipInterval,
        val label: String? = null,
    ) : AdSkipUiStatus
    data class AutoSkippedChapter(
        val skippedFromMs: Long,
        val chapterTitle: String,
        val chapterIndex: Int,
    ) : AdSkipUiStatus
    data class SkippingSponsorChapters(val count: Int) : AdSkipUiStatus
    data class Ready(val adCount: Int, val nextAdStartMs: Long?) : AdSkipUiStatus
    data class Failed(val message: String) : AdSkipUiStatus
}

/** Hybrid offline sponsor-read detector combining phrase matching and weighted multi-signal scoring. */
object AdDetector {
    private const val MAX_AD_DURATION_MS = 3 * 60 * 1000L
    private const val MAX_SPONSOR_TO_CTA_MS = 120 * 1000L
    private const val MAX_WORD_GAP_MS = 8_000L
    private const val TRAILING_PAUSE_BOUNDARY_MS = 1_000L
    private const val MAX_TRAILING_AFTER_CTA_MS = 4_000L
    private const val MULTI_CTA_WINDOW_MS = 45_000L
    private const val MULTI_CTA_LOOKBACK_MS = 35_000L
    private const val LEADING_PAUSE_BOUNDARY_MS = 1_800L
    private const val MERGE_GAP_MS = 8_000L
    private const val WINDOW_SCORE_THRESHOLD = 6

    private const val TIGHT_LOOKBACK_MS = 12_000L
    private const val END_SILENCE_SNAP_MS = 15_000L
    private const val MIN_SILENCE_GAP_MS = 700L

    private enum class SignalCategory {
        SPONSOR_INTRO,
        DOMAIN_URL,
        PROMO_OFFER,
        CTA_ACTION,
    }

    private data class SignalHit(
        val category: SignalCategory,
        val weight: Int,
        val startSeg: Int,
        val endSeg: Int,
        val startMs: Long,
        val endMs: Long,
    )

    private val sponsorPattern = Regex(
        "\\b(sponsored by|thanks to (our )?sponsors?|" +
            "thanks to [a-z0-9' -]{1,40} for (sponsoring|supporting|making)|" +
            "brought to you (today |in part )?by|" +
            "(a |quick )?word from (our|today'?s) sponsors?|" +
            "this (episode|show|podcast|message) is (sponsored|brought to you|supported|made possible|presented) by|" +
            "(today'?s|our) (episode|show|podcast) is (sponsored|brought to you|supported|made possible|presented) by|" +
            "(we'?re|we are) (sponsored|supported|partnering|teaming up) (by|with)|" +
            "support for ([a-z0-9' -]{1,45} )?(comes?|is) from|" +
            "(the following|this) message (comes?|is brought to you) from|" +
            "(the following|this) message is brought to you by|" +
            "messages? from our sponsors?|" +
            "our (partners|friends) (at|over at)|" +
            "take a (quick )?break (to|for)|" +
            "more coming after (the|a quick|this) break|" +
            "right after (the|a quick|this) break|" +
            "(we'?ll|we will) be right back|" +
            "quick (ad|commercial) break|" +
            "supported by|made possible by|today'?s sponsors?)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val domainPattern = Regex(
        "\\b([a-z0-9-]+ dot (com|calm|net|org|io|co|fm|ai|gov|edu|app|tv)\\b|" +
            "dot (com|calm|net|org|io|co|fm|ai|app|tv) slash\\b|" +
            "(https?://)?(www\\.)?[a-z0-9-]+\\.(com|calm|net|org|io|co|fm|ai|gov|edu|app|tv)(/[a-z0-9_-]+)?\\b)",
        RegexOption.IGNORE_CASE,
    )
    private val promoOfferPattern = Regex(
        "\\b((use|enter|mention|with|using) (the )?(promo |offer |discount |coupon |referral )?(code|cold)\\b|" +
            "(promo|offer|discount|coupon|referral) (code|cold)\\b|" +
            "get (\\d+%|\\$?\\d+ off)\\b|" +
            "(percent|dollars|bucks) off\\b|" +
            "free (trial|shipping|delivery|month|sample)\\b|" +
            "(days|weeks|months) free\\b|" +
            "first (month|order|box|purchase) (free|off)\\b|" +
            "money back guarantee\\b|risk free\\b|cancel anytime\\b|" +
            "(special|exclusive|limited time) offer\\b|save up to\\b)",
        RegexOption.IGNORE_CASE,
    )
    private val ctaPattern = Regex(
        "\\b((use|enter|mention|with|using) (the )?(promo |offer |discount |coupon |referral )?(code|cold)\\b|" +
            "(promo|offer|discount|coupon|referral) (code|cold)\\b|" +
            "(visit|go to|head to|head over to|check out|learn more at|find out more at|sign up at|get started at|more at|available at) " +
            "([a-z0-9-]+ ){1,4}dot (com|calm|net|org|io|co|fm|ai|gov|edu|app|tv)\\b|" +
            "(visit|go to|head to|check out|learn more at) (https?://)?(www\\.)?[a-z0-9-]+\\.(com|calm|net|org|io|co|fm|ai|gov|edu|app|tv)\\b|" +
            "dot (com|calm|net|org|io|co|fm|ai|app|tv) slash\\b|" +
            "get (\\d+%|\\$?\\d+ off)\\b|" +
            "(percent|dollars|bucks) off\\b|" +
            "download (the )?([a-z0-9-]+ )?app\\b|" +
            "on the [a-z0-9-]+ app\\b|" +
            "(app store|google play)\\b|" +
            "wherever you (get|listen to) (your )?podcasts?\\b|" +
            "free (trial|shipping)\\b|terms (and conditions )?apply\\b|" +
            "link in the (show )?notes\\b|episode description\\b|at checkout\\b|" +
            "money back guarantee\\b|risk free\\b|cancel anytime\\b|" +
            "sign up today\\b|get started today\\b|learn more (at|today)\\b|" +
            "find out more\\b)",
        RegexOption.IGNORE_CASE,
    )
    private val actionCtaOnlyPattern = Regex(
        "\\b(download (the )?([a-z0-9-]+ )?app\\b|" +
            "on the [a-z0-9-]+ app\\b|" +
            "(app store|google play)\\b|" +
            "wherever you (get|listen to) (your )?podcasts?\\b|" +
            "terms (and conditions )?apply\\b|" +
            "link in the (show )?notes\\b|episode description\\b|at checkout\\b|" +
            "sign up today\\b|get started today\\b|learn more (at|today)\\b|" +
            "find out more\\b)",
        RegexOption.IGNORE_CASE,
    )
    private val returnPattern = Regex(
        "\\b(back to (the )?(show|episode|conversation|story|interview)|back with (the )?(show|episode)|" +
            "let('s| us) get back to|where were we|back to our discussion|" +
            "now,? back to|welcome back)\\b",
        RegexOption.IGNORE_CASE,
    )

    /**
     * Returns likely sponsor reads, retaining candidates without a clear ending for review.
     * When [silenceRangesMs] is supplied, real acoustic pauses are used to snap ad boundaries
     * instead of walking purely on speech-gap heuristics.
     */
    fun detect(
        segments: List<AdSpeechSegment>,
        silenceRangesMs: List<LongRange> = emptyList(),
    ): List<AdSkipInterval> {
        val ordered = segments
            .filter { it.startMs >= 0 && it.endMs > it.startMs && it.text.isNotBlank() }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        val silence = silenceRangesMs
            .filter { it.last > it.first }
            .sortedBy { it.first }
        val raw = buildTranscriptChunks(ordered).flatMap { detectInChunk(it, silence) }
            .sortedBy(AdSkipInterval::startMs)
        return mergeOverlapping(raw)
    }

    private fun detectInChunk(
        segments: List<AdSpeechSegment>,
        silenceRangesMs: List<LongRange>,
    ): List<AdSkipInterval> {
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
                        extendToNaturalPause(segments, lastCtaEndSegment, sponsorTime, silenceRangesMs)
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

        // Weighted multi-signal pass: catches ads without a formal "sponsored by" intro
        // when at least 2 distinct commercial signal categories cluster in a 45s window (score >= 6),
        // without bridging across a return-to-show cue.
        val returnBoundariesMs = returnPattern.findAll(text)
            .map { segments[segmentAt(segmentRanges, it.range.first)].startMs }
            .toList()
        val hits = collectSignalHits(text, segments, segmentRanges)
        var i = 0
        while (i < hits.size) {
            val anchor = hits[i]
            val categories = mutableSetOf(anchor.category)
            var score = anchor.weight
            var lastIdx = i
            var j = i + 1
            while (j < hits.size) {
                val cand = hits[j]
                val crossedReturn = returnBoundariesMs.any { it > anchor.startMs && it <= cand.startMs }
                if (!crossedReturn && cand.endMs - anchor.startMs <= MULTI_CTA_WINDOW_MS) {
                    // Only count each category at most twice so a repeated phrase cannot self-trigger.
                    val catCount = (i..lastIdx).count { hits[it].category == cand.category }
                    if (catCount < 2) {
                        score += cand.weight
                    }
                    categories += cand.category
                    lastIdx = j
                    j++
                } else {
                    break
                }
            }
            if (score >= WINDOW_SCORE_THRESHOLD && categories.size >= 2) {
                val lastHit = hits[lastIdx]
                val returnAnchor = returnPattern.find(text, lastHit.startSeg.let { segmentRanges[it].first })
                val returnTime = returnAnchor?.let { segments[segmentAt(segmentRanges, it.range.first)].startMs }
                    ?.takeIf { it >= lastHit.endMs && it - anchor.startMs <= MAX_AD_DURATION_MS }
                val startTime = if (anchor.category == SignalCategory.SPONSOR_INTRO) {
                    anchor.startMs
                } else {
                    lookbackToNaturalPause(segments, anchor.startSeg, silenceRangesMs)
                }
                val endTime = returnTime ?: extendToNaturalPause(segments, lastHit.endSeg, startTime, silenceRangesMs)
                val alreadyCovered = results.any { anchor.startMs in it.startMs..it.endMs || endTime in it.startMs..it.endMs }
                if (!alreadyCovered && endTime > startTime && endTime - startTime <= MAX_AD_DURATION_MS) {
                    results += AdSkipInterval(startTime, endTime, hasReturnCue = returnTime != null)
                }
                i = lastIdx + 1
            } else {
                i++
            }
        }
        return results
    }

    private fun collectSignalHits(
        text: String,
        segments: List<AdSpeechSegment>,
        segmentRanges: List<IntRange>,
    ): List<SignalHit> {
        val hits = mutableListOf<SignalHit>()
        fun addMatches(regex: Regex, category: SignalCategory, weight: Int) {
            for (match in regex.findAll(text)) {
                val startSeg = segmentAt(segmentRanges, match.range.first)
                val endSeg = segmentAt(segmentRanges, match.range.last)
                hits += SignalHit(
                    category = category,
                    weight = weight,
                    startSeg = startSeg,
                    endSeg = endSeg,
                    startMs = segments[startSeg].startMs,
                    endMs = segments[endSeg].endMs,
                )
            }
        }
        addMatches(sponsorPattern, SignalCategory.SPONSOR_INTRO, weight = 3)
        addMatches(domainPattern, SignalCategory.DOMAIN_URL, weight = 3)
        addMatches(promoOfferPattern, SignalCategory.PROMO_OFFER, weight = 3)
        addMatches(actionCtaOnlyPattern, SignalCategory.CTA_ACTION, weight = 2)
        return hits.sortedBy(SignalHit::startMs)
    }

    private fun lookbackToNaturalPause(
        segments: List<AdSpeechSegment>,
        ctaStartIndex: Int,
        silenceRangesMs: List<LongRange>,
    ): Long {
        val ctaStartMs = segments[ctaStartIndex].startMs
        if (silenceRangesMs.isNotEmpty()) {
            val silenceEnd = silenceRangesMs
                .asSequence()
                .map { it.last }
                .filter { it in (ctaStartMs - MULTI_CTA_LOOKBACK_MS)..ctaStartMs }
                .maxOrNull()
            if (silenceEnd != null) {
                return silenceEnd.coerceAtLeast(0L)
            }
        }
        val lookbackLimit = if (silenceRangesMs.isNotEmpty()) TIGHT_LOOKBACK_MS else MULTI_CTA_LOOKBACK_MS
        var startMs = ctaStartMs
        var index = ctaStartIndex - 1
        while (index >= 0) {
            val current = segments[index]
            val next = segments[index + 1]
            val gap = next.startMs - current.endMs
            if (gap >= LEADING_PAUSE_BOUNDARY_MS) {
                break
            }
            if (ctaStartMs - current.startMs > lookbackLimit) {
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
        silenceRangesMs: List<LongRange>,
    ): Long {
        val ctaEndMs = segments[ctaEndIndex].endMs
        if (silenceRangesMs.isNotEmpty()) {
            val silenceStart = silenceRangesMs
                .asSequence()
                .filter { it.last - it.first >= MIN_SILENCE_GAP_MS }
                .map { it.first }
                .filter { it in ctaEndMs..(ctaEndMs + END_SILENCE_SNAP_MS) }
                .minOrNull()
            if (silenceStart != null && !hasReturnOrSponsorBetween(segments, ctaEndMs, silenceStart)) {
                return silenceStart
            }
        }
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

    private fun hasReturnOrSponsorBetween(
        segments: List<AdSpeechSegment>,
        startMs: Long,
        endMs: Long,
    ): Boolean = segments.any { segment ->
        segment.endMs > startMs && segment.startMs < endMs &&
            (returnPattern.containsMatchIn(segment.text) || sponsorPattern.containsMatchIn(segment.text))
    }

    private fun mergeOverlapping(intervals: List<AdSkipInterval>): List<AdSkipInterval> {
        if (intervals.size <= 1) return intervals
        val merged = mutableListOf<AdSkipInterval>()
        for (interval in intervals) {
            val previous = merged.lastOrNull()
            if (previous != null &&
                interval.startMs <= previous.endMs + MERGE_GAP_MS &&
                maxOf(previous.endMs, interval.endMs) - previous.startMs <= MAX_AD_DURATION_MS
            ) {
                merged[merged.lastIndex] = previous.union(interval)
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

    private fun segmentAt(ranges: List<IntRange>, characterIndex: Int): Int {
        var low = 0
        var high = ranges.lastIndex
        while (low <= high) {
            val mid = (low + high) ushr 1
            val range = ranges[mid]
            when {
                characterIndex < range.first -> high = mid - 1
                characterIndex > range.last -> low = mid + 1
                else -> return mid
            }
        }
        return 0
    }
}
