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

/** Conservative, offline sponsor-read detector. It uses transcript wording only; it does not skip audio. */
object AdDetector {
    private const val MAX_AD_DURATION_MS = 3 * 60 * 1000L
    private const val MAX_SPONSOR_TO_CTA_MS = 90 * 1000L
    private const val MAX_WORD_GAP_MS = 4_000L

    private val sponsorPattern = Regex(
        "\\b(sponsored by|thanks to (our )?sponsor|brought to you by|" +
            "a word from our sponsor|this episode is sponsored by)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val ctaPattern = Regex(
        "\\b(use (the )?(code|promo code)\\b|" +
            "(visit|go to) [a-z0-9-]+ dot (com|net|org|io|co|fm)\\b|" +
            "(visit|go to) (https?://)?(www\\.)?[a-z0-9-]+\\.(com|net|org|io|co|fm)\\b|" +
            "get (\\d+%|\\$?\\d+ off)\\b|download (the )?app\\b)",
        RegexOption.IGNORE_CASE,
    )
    private val returnPattern = Regex(
        "\\b(back to (the )?(show|episode|conversation)|back with (the )?(show|episode)|" +
            "let('s| us) get back to|where were we|back to our discussion|" +
            "now,? back to)\\b",
        RegexOption.IGNORE_CASE,
    )

    /** Returns likely sponsor reads, retaining candidates without a clear ending for review. */
    fun detect(segments: List<AdSpeechSegment>): List<AdSkipInterval> {
        val ordered = segments
            .filter { it.startMs >= 0 && it.endMs > it.startMs && it.text.isNotBlank() }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        return buildTranscriptChunks(ordered).flatMap(::detectInChunk)
            .sortedBy(AdSkipInterval::startMs)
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
            val cta = ctaPattern.find(text, sponsor.range.last + 1)
            if (cta != null) {
                val ctaSegment = segmentAt(segmentRanges, cta.range.first)
                val ctaTime = segments[segmentAt(segmentRanges, cta.range.last)].endMs
                val ctaStartTime = segments[ctaSegment].startMs
                val returnAnchor = returnPattern.find(text, sponsor.range.last + 1)
                val returnSegment = returnAnchor?.let { segmentAt(segmentRanges, it.range.first) }
                val returnTime = returnSegment?.let { segments[it].startMs }
                val returnPrecedesCta = returnAnchor != null && returnAnchor.range.first < cta.range.first
                val bounded = ctaStartTime >= sponsorTime &&
                    ctaStartTime - sponsorTime <= MAX_SPONSOR_TO_CTA_MS &&
                    ctaTime - sponsorTime <= MAX_AD_DURATION_MS &&
                    !returnPrecedesCta &&
                    (
                        returnTime == null ||
                            (returnTime > sponsorTime && returnTime - sponsorTime <= MAX_AD_DURATION_MS)
                        )
                if (bounded && ctaTime > sponsorTime) {
                    val end = if (returnTime != null && returnTime >= ctaTime) returnTime else ctaTime
                    if (end > sponsorTime) {
                        results += AdSkipInterval(
                            sponsorTime,
                            end,
                            hasReturnCue = returnTime != null && returnTime >= ctaTime,
                        )
                    }
                }
            }
            sponsor = sponsorPattern.find(text, sponsor.range.last + 1)
        }
        return results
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
