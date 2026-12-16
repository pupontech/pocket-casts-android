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
    val playbackAction: AdPlaybackAction = AdPlaybackAction.AUTO_ELIGIBLE,
) {
    internal fun union(other: AdSkipInterval): AdSkipInterval {
        val end = maxOf(endMs, other.endMs)
        return AdSkipInterval(
            startMs = minOf(startMs, other.startMs),
            endMs = end,
            hasReturnCue = playbackAction == AdPlaybackAction.AUTO_ELIGIBLE &&
                other.playbackAction == AdPlaybackAction.AUTO_ELIGIBLE &&
                ((endMs == end && hasReturnCue) || (other.endMs == end && other.hasReturnCue)),
            playbackAction = if (playbackAction == AdPlaybackAction.AUTO_ELIGIBLE &&
                other.playbackAction == AdPlaybackAction.AUTO_ELIGIBLE
            ) {
                AdPlaybackAction.AUTO_ELIGIBLE
            } else {
                AdPlaybackAction.SUGGEST_ONLY
            },
        )
    }
}

/** Indicates which analysis backend produced the current [AdSkipUiStatus.Ready] result. */
enum class AdSkipScanSource {
    NONE,
    TRANSCRIPT,
    PARAKEET,
    ZIPFORMER,
    SPONSOR_SKIPPER,
    SPONSOR_SIEVE,
    STREAM,
    MINUS_POD,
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
    data class Ready(
        val adCount: Int,
        val nextAdStartMs: Long?,
        val scanSource: AdSkipScanSource = AdSkipScanSource.NONE,
    ) : AdSkipUiStatus
    data class Failed(val message: String) : AdSkipUiStatus
}

/** Hybrid offline sponsor-read detector combining phrase matching and weighted multi-signal scoring. */
object AdDetector {
    private const val MAX_AD_DURATION_MS = 3 * 60 * 1000L
    private const val MAX_MULTI_SPOT_AD_DURATION_MS = 5 * 60 * 1000L
    private const val MAX_SPONSOR_TO_CTA_MS = 120 * 1000L
    private const val MAX_WORD_GAP_MS = 25_000L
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
    private const val LLM_SILENCE_SNAP_WINDOW_MS = 3_000L

    private const val SPOKEN_NUMBERS = "(ten|fifteen|twenty|twenty[- ]five|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|two|three|four|five|six|seven|fourteen)"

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

    private data class IndexedMatch(
        val range: IntRange,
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
            "(we'?re|we are) (sponsored|supported|teaming up) (by|with)|" +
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
            "paid advertisement|made possible by|today'?s sponsors?)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val domainPattern = Regex(
        "\\b([a-z0-9-]+ dot (com|calm|come|net|org|io|co|fm|ai|gov|edu|app|tv)\\b|" +
            "dot (com|calm|come|net|org|io|co|fm|ai|gov|edu|app|tv) (slash|flash)\\b|" +
            "(https?://)?(www\\.)?[a-z0-9-]+\\.(com|calm|net|org|io|co|fm|ai|gov|edu|app|tv)(/[a-z0-9_-]+)?\\b)",
        RegexOption.IGNORE_CASE,
    )
    private val promoOfferPattern = Regex(
        "\\b((use|enter|mention|with|using) (the )?(promo |offer |discount |coupon |referral )?(code|cold|quote)\\b|" +
            "(promo|offer|discount|coupon|referral) (code|cold|quote)\\b|" +
            "get (\\d+%|\\$?\\d+ off|$SPOKEN_NUMBERS (percent|dollars|bucks) off)\\b|" +
            "(percent|dollars|bucks) off\\b|" +
            "save (up to|(\\d+|$SPOKEN_NUMBERS) (percent|dollars|bucks))\\b|" +
            "free (trial|shipping|delivery|month|sample)\\b|" +
            "($SPOKEN_NUMBERS|\\d+) (days?|weeks?|months?) free\\b|" +
            "(days|weeks|months) free\\b|" +
            "first (month|order|box|purchase|thirty days) (free|off)\\b|" +
            "money back guarantee\\b|risk free\\b|cancel anytime\\b|" +
            "(special|exclusive|limited time) offer\\b)",
        RegexOption.IGNORE_CASE,
    )
    private val ctaPattern = Regex(
        "\\b((use|enter|mention|with|using) (the )?(promo |offer |discount |coupon |referral )?(code|cold|quote)\\b|" +
            "(promo|offer|discount|coupon|referral) (code|cold|quote)\\b|" +
            "(visit|go to|head to|head over to|check out|learn more at|find out more at|sign up at|get started at|more at|available at) " +
            "([a-z0-9-]+ ){1,4}dot (com|calm|come|net|org|io|co|fm|ai|gov|edu|app|tv)\\b|" +
            "(visit|go to|head to|check out|learn more at) (https?://)?(www\\.)?[a-z0-9-]+\\.(com|calm|net|org|io|co|fm|ai|gov|edu|app|tv)\\b|" +
            "dot (com|calm|come|net|org|io|co|fm|ai|gov|edu|app|tv) (slash|flash)\\b|" +
            "get (\\d+%|\\$?\\d+ off|$SPOKEN_NUMBERS (percent|dollars|bucks) off)\\b|" +
            "(percent|dollars|bucks) off\\b|" +
            "save (up to|(\\d+|$SPOKEN_NUMBERS) (percent|dollars|bucks))\\b|" +
            "download (the )?([a-z0-9-]+ )?app\\b|" +
            "on the [a-z0-9-]+ app\\b|" +
            "(app store|google play)\\b|" +
            "wherever you (get|listen to) (your )?podcasts?\\b|" +
            "free (trial|shipping)\\b|terms (and conditions )?apply\\b|" +
            "link in the (show notes|notes|description)\\b|episode description\\b|at checkout\\b|" +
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
            "link in the (show notes|notes|description)\\b|episode description\\b|at checkout\\b|" +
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
     * When [silenceRangesMs] is supplied, real acoustic/VAD pauses are used to snap ad boundaries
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

    /**
     * Refines coarse (e.g. LLM utterance) interval boundaries by snapping start/end to nearby
     * acoustic/VAD silence edges within ±3 seconds without inverting or overlapping neighbors.
     */
    internal fun snapIntervalsToSilence(
        intervals: List<AdSkipInterval>,
        silenceRangesMs: List<LongRange>,
    ): List<AdSkipInterval> {
        if (intervals.isEmpty() || silenceRangesMs.isEmpty()) return intervals
        val validSilences = silenceRangesMs
            .filter { it.last - it.first >= MIN_SILENCE_GAP_MS }
            .sortedBy { it.first }
        if (validSilences.isEmpty()) return intervals

        val sorted = intervals.sortedBy(AdSkipInterval::startMs)
        return sorted.mapIndexed { index, interval ->
            val prevEnd = sorted.getOrNull(index - 1)?.endMs ?: 0L
            val nextStart = sorted.getOrNull(index + 1)?.startMs ?: Long.MAX_VALUE

            val snappedStart = validSilences
                .asSequence()
                .map { it.last }
                .filter { it in maxOf(prevEnd, interval.startMs - LLM_SILENCE_SNAP_WINDOW_MS)..minOf(interval.endMs - 1L, interval.startMs + LLM_SILENCE_SNAP_WINDOW_MS) }
                .minByOrNull { kotlin.math.abs(it - interval.startMs) }
                ?: interval.startMs

            val snappedEnd = validSilences
                .asSequence()
                .map { it.first }
                .filter { it in maxOf(snappedStart + 1L, interval.endMs - LLM_SILENCE_SNAP_WINDOW_MS)..minOf(nextStart, interval.endMs + LLM_SILENCE_SNAP_WINDOW_MS) }
                .minByOrNull { kotlin.math.abs(it - interval.endMs) }
                ?: interval.endMs

            if (snappedEnd > snappedStart) {
                interval.copy(startMs = snappedStart, endMs = snappedEnd)
            } else {
                interval
            }
        }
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

        // Pre-index all pattern matches once per chunk instead of re-scanning inside nested loops.
        val sponsorMatches = indexMatches(sponsorPattern, text, segments, segmentRanges)
        val ctaMatches = indexMatches(ctaPattern, text, segments, segmentRanges)
        val returnMatches = indexMatches(returnPattern, text, segments, segmentRanges)
        val returnTimesMs = returnMatches.map(IndexedMatch::startMs)
        val boundaryTimesMs = (returnMatches.map(IndexedMatch::startMs) + sponsorMatches.map(IndexedMatch::startMs)).sorted()

        val results = mutableListOf<AdSkipInterval>()
        for (sponsorIdx in sponsorMatches.indices) {
            val sponsor = sponsorMatches[sponsorIdx]
            val sponsorTime = sponsor.startMs
            val firstCtaIdx = firstMatchAfterChar(ctaMatches, sponsor.range.last)
            if (firstCtaIdx < 0) continue
            val firstCta = ctaMatches[firstCtaIdx]
            val firstCtaStartTime = firstCta.startMs

            val returnIdx = firstMatchAfterChar(returnMatches, sponsor.range.last)
            val returnAnchor = if (returnIdx >= 0) returnMatches[returnIdx] else null
            val returnPrecedesCta = returnAnchor != null && returnAnchor.range.first < firstCta.range.first

            val nextSponsor = sponsorMatches.getOrNull(sponsorIdx + 1)
            val searchEndChar = listOfNotNull(returnAnchor?.range?.first, nextSponsor?.range?.first).minOrNull() ?: text.length

            var lastCta = firstCta
            var ctaCount = 1
            var probeIdx = firstCtaIdx + 1
            while (probeIdx < ctaMatches.size) {
                val probe = ctaMatches[probeIdx]
                if (probe.range.last >= searchEndChar) break
                val durationCap = if (ctaCount >= 1) MAX_MULTI_SPOT_AD_DURATION_MS else MAX_AD_DURATION_MS
                if (probe.endMs - sponsorTime <= durationCap) {
                    lastCta = probe
                    ctaCount++
                    probeIdx++
                } else {
                    break
                }
            }
            val ctaTime = lastCta.endMs
            val allowedDurationMs = if (ctaCount > 1) MAX_MULTI_SPOT_AD_DURATION_MS else MAX_AD_DURATION_MS

            // Only treat a return cue as closing this ad if it falls within the bounded ad duration.
            // A distant "welcome back" minutes later in the episode must not invalidate this ad.
            val validReturnTime = returnAnchor?.startMs?.takeIf {
                it >= ctaTime && it - sponsorTime <= allowedDurationMs
            }

            val bounded = firstCtaStartTime >= sponsorTime &&
                firstCtaStartTime - sponsorTime <= MAX_SPONSOR_TO_CTA_MS &&
                ctaTime - sponsorTime <= allowedDurationMs &&
                !returnPrecedesCta
            if (bounded && ctaTime > sponsorTime) {
                val hasReturn = validReturnTime != null
                val end = validReturnTime ?: extendToNaturalPause(
                    segments = segments,
                    ctaEndIndex = lastCta.endSeg,
                    sponsorStartMs = sponsorTime,
                    maxDurationMs = allowedDurationMs,
                    silenceRangesMs = silenceRangesMs,
                    boundaryTimesMs = boundaryTimesMs,
                )
                if (end > sponsorTime) {
                    results += AdSkipInterval(
                        startMs = sponsorTime,
                        endMs = end,
                        hasReturnCue = hasReturn,
                    )
                }
            }
        }

        // Weighted multi-signal pass: catches ads without a formal "sponsored by" intro
        // when at least 2 distinct commercial signal categories cluster in a 45s window (score >= 6),
        // without bridging across a return-to-show cue.
        val hits = collectSignalHits(text, segments, segmentRanges, sponsorMatches)
        var i = 0
        while (i < hits.size) {
            val anchor = hits[i]
            val categories = mutableSetOf(anchor.category)
            var score = anchor.weight
            var lastIdx = i
            var j = i + 1
            while (j < hits.size) {
                val cand = hits[j]
                val crossedReturn = hasTimeInOpenClosed(returnTimesMs, anchor.startMs, cand.startMs)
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
                val returnIdx = firstMatchAtOrAfterChar(returnMatches, segmentRanges[lastHit.startSeg].first)
                val returnTime = if (returnIdx >= 0) {
                    returnMatches[returnIdx].startMs.takeIf {
                        it >= lastHit.endMs && it - anchor.startMs <= MAX_AD_DURATION_MS
                    }
                } else {
                    null
                }
                val startTime = if (anchor.category == SignalCategory.SPONSOR_INTRO) {
                    anchor.startMs
                } else {
                    lookbackToNaturalPause(segments, anchor.startSeg, silenceRangesMs, boundaryTimesMs)
                }
                val endTime = returnTime ?: extendToNaturalPause(
                    segments = segments,
                    ctaEndIndex = lastHit.endSeg,
                    sponsorStartMs = startTime,
                    maxDurationMs = MAX_AD_DURATION_MS,
                    silenceRangesMs = silenceRangesMs,
                    boundaryTimesMs = boundaryTimesMs,
                )
                val alreadyCovered = results.any { startTime <= it.endMs && endTime >= it.startMs }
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

    private fun indexMatches(
        regex: Regex,
        text: String,
        segments: List<AdSpeechSegment>,
        segmentRanges: List<IntRange>,
    ): List<IndexedMatch> = regex.findAll(text).map { match ->
        val startSeg = segmentAt(segmentRanges, match.range.first)
        val endSeg = segmentAt(segmentRanges, match.range.last)
        IndexedMatch(
            range = match.range,
            startSeg = startSeg,
            endSeg = endSeg,
            startMs = segments[startSeg].startMs,
            endMs = segments[endSeg].endMs,
        )
    }.toList()

    private fun firstMatchAfterChar(matches: List<IndexedMatch>, charIndex: Int): Int {
        var low = 0
        var high = matches.size
        while (low < high) {
            val mid = (low + high) ushr 1
            if (matches[mid].range.first <= charIndex) low = mid + 1 else high = mid
        }
        return if (low < matches.size) low else -1
    }

    private fun firstMatchAtOrAfterChar(matches: List<IndexedMatch>, charIndex: Int): Int {
        var low = 0
        var high = matches.size
        while (low < high) {
            val mid = (low + high) ushr 1
            if (matches[mid].range.first < charIndex) low = mid + 1 else high = mid
        }
        return if (low < matches.size) low else -1
    }

    private fun hasTimeInOpenClosed(sortedTimes: List<Long>, afterMs: Long, upToMs: Long): Boolean {
        if (sortedTimes.isEmpty() || upToMs <= afterMs) return false
        var low = 0
        var high = sortedTimes.size
        while (low < high) {
            val mid = (low + high) ushr 1
            if (sortedTimes[mid] <= afterMs) low = mid + 1 else high = mid
        }
        return low < sortedTimes.size && sortedTimes[low] <= upToMs
    }

    private fun hasBoundaryStrictlyBetween(sortedBoundaries: List<Long>, startMs: Long, endMs: Long): Boolean {
        if (sortedBoundaries.isEmpty() || endMs <= startMs) return false
        var low = 0
        var high = sortedBoundaries.size
        while (low < high) {
            val mid = (low + high) ushr 1
            if (sortedBoundaries[mid] <= startMs) low = mid + 1 else high = mid
        }
        return low < sortedBoundaries.size && sortedBoundaries[low] < endMs
    }

    private fun collectSignalHits(
        text: String,
        segments: List<AdSpeechSegment>,
        segmentRanges: List<IntRange>,
        sponsorMatches: List<IndexedMatch>,
    ): List<SignalHit> {
        val hits = mutableListOf<SignalHit>()
        for (match in sponsorMatches) {
            hits += SignalHit(
                category = SignalCategory.SPONSOR_INTRO,
                weight = 3,
                startSeg = match.startSeg,
                endSeg = match.endSeg,
                startMs = match.startMs,
                endMs = match.endMs,
            )
        }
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
        addMatches(domainPattern, SignalCategory.DOMAIN_URL, weight = 3)
        addMatches(promoOfferPattern, SignalCategory.PROMO_OFFER, weight = 3)
        addMatches(actionCtaOnlyPattern, SignalCategory.CTA_ACTION, weight = 2)
        return hits.sortedBy(SignalHit::startMs)
    }

    private fun lookbackToNaturalPause(
        segments: List<AdSpeechSegment>,
        ctaStartIndex: Int,
        silenceRangesMs: List<LongRange>,
        boundaryTimesMs: List<Long>,
    ): Long {
        val ctaStartMs = segments[ctaStartIndex].startMs
        if (silenceRangesMs.isNotEmpty()) {
            val silenceEnd = silenceRangesMs
                .asSequence()
                .filter { it.last - it.first >= MIN_SILENCE_GAP_MS }
                .map { it.last }
                .filter { it in (ctaStartMs - MULTI_CTA_LOOKBACK_MS)..ctaStartMs }
                .filter { !hasBoundaryStrictlyBetween(boundaryTimesMs, it, ctaStartMs) }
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
            if (hasBoundaryStrictlyBetween(boundaryTimesMs, current.startMs, ctaStartMs)) {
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
        maxDurationMs: Long,
        silenceRangesMs: List<LongRange>,
        boundaryTimesMs: List<Long>,
    ): Long {
        val ctaEndMs = segments[ctaEndIndex].endMs
        if (silenceRangesMs.isNotEmpty()) {
            val silenceStart = silenceRangesMs
                .asSequence()
                .filter { it.last - it.first >= MIN_SILENCE_GAP_MS }
                .map { it.first }
                .filter { it in ctaEndMs..minOf(ctaEndMs + END_SILENCE_SNAP_MS, sponsorStartMs + maxDurationMs) }
                .minOrNull()
            if (silenceStart != null && !hasBoundaryStrictlyBetween(boundaryTimesMs, ctaEndMs, silenceStart)) {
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
                current.endMs - sponsorStartMs > maxDurationMs
            ) {
                break
            }
            if (hasBoundaryStrictlyBetween(boundaryTimesMs, ctaEndMs, current.endMs)) {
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
            if (previous != null &&
                interval.startMs <= previous.endMs + MERGE_GAP_MS &&
                maxOf(previous.endMs, interval.endMs) - previous.startMs <= MAX_MULTI_SPOT_AD_DURATION_MS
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
