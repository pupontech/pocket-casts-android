package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import au.com.shiftyjelly.pocketcasts.models.to.Chapter
import au.com.shiftyjelly.pocketcasts.models.to.Chapters

/** Identifies chapters and show-notes timestamps labeled as sponsors or ads so playback can skip them. */
object SponsorChapterDetector {
    private val labeledChapterPattern = Regex(
        "^\\s*(?:[\\[\\(]\\s*(sponsors?|sponsored|ads?|adverts?|advertisements?|commercials?|promos?|paid\\s+promo(tion)?|mid-?roll|pre-?roll|post-?roll)\\s*[\\]\\)](\\s+.*|\\s*[:\\-–—|].*)?|" +
            "(sponsors?|sponsored|ads?|adverts?|advertisements?|commercials?|promos?|paid\\s+promo(tion)?|mid-?roll|pre-?roll|post-?roll)(\\s*#?\\d+)?\\s*([:\\-–—|].*)?)$",
        RegexOption.IGNORE_CASE,
    )

    private val phrasePattern = Regex(
        "\\b(sponsors?\\s+(break|read|segment|message|spot|mention|roll|block|thanks?|thank[-\\s]?you|shout[-\\s]?out|plug|time|corner|note|spotlight|acknowledg(e)?ment|pitch|interlude|bump(er)?)s?|" +
            "sponsored\\s+(by|segment|content|read|message|break)|" +
            "(our|today'?s|show|episode)\\s+sponsors?|" +
            "thank(s|\\s+you)\\s+to\\s+(our\\s+)?sponsors?|" +
            "(word|message)\\s+from\\s+our\\s+sponsors?|" +
            "ads?\\s+(break|read|segment|spot|roll|block|time|plug|interlude|mention|message|shout[-\\s]?out)s?|" +
            "commercial\\s+breaks?|" +
            "(pre|mid|post)[-\\s]?roll\\s+(ads?|sponsors?)?|" +
            "brought\\s+to\\s+you\\s+by|" +
            "paid\\s+promo(tion)?)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val htmlBreakPattern = Regex("<(br|p|div|li|tr|h[1-6])\\b[^>]*>", RegexOption.IGNORE_CASE)
    private val htmlTagPattern = Regex("<[^>]+>")
    private val timestampLinePattern = Regex(
        "^\\s*(?:[-•*]\\s*)?[\\[\\(]?(\\d{1,2}:\\d{2}(?::\\d{2})?)[\\]\\)]?\\s*[-–—:|]?\\s*(.+?)\\s*$",
    )
    private val trailingTimestampLinePattern = Regex(
        "^\\s*(?:[-•*]\\s*)?(.+?)\\s*[-–—:|]?\\s*[\\[\\(]?(\\d{1,2}:\\d{2}(?::\\d{2})?)[\\]\\)]?\\s*$",
    )

    fun isSponsorChapter(title: String): Boolean {
        val trimmed = title.trim()
        if (trimmed.isEmpty()) return false
        return labeledChapterPattern.matches(trimmed) || phrasePattern.containsMatchIn(trimmed)
    }

    fun isSkippableSponsorChapter(chapter: Chapter): Boolean = chapter.endTime > chapter.startTime && isSponsorChapter(chapter.title)

    /**
     * Marks sponsor chapters as deselected so Pocket Casts' chapter skipping jumps past them.
     * Never deselects every chapter in an episode.
     */
    fun deselectSponsorChapters(chapters: Chapters, suppressed: Set<Int> = emptySet()): Pair<Chapters, Int> {
        val sponsors = sponsorChapters(chapters).filter { it.index !in suppressed }
        if (sponsors.isEmpty()) return chapters to 0
        val indices = sponsors.map { it.index }.toSet()
        return Chapters(
            items = chapters.map { if (it.index in indices) it.copy(selected = false) else it },
            hasHiddenGeneratedChapters = chapters.hasHiddenGeneratedChapters,
        ) to sponsors.size
    }

    internal fun sponsorChapters(chapters: Chapters): List<Chapter> {
        if (chapters.none { it.selected && !isSkippableSponsorChapter(it) }) return emptyList()
        return chapters.filter { it.selected && isSkippableSponsorChapter(it) }
    }

    /**
     * Parses show-notes timestamps (like Podcast Addict's timestamp chapters) and extracts sponsor intervals.
     * Never returns intervals covering the entire episode.
     */
    fun extractSponsorIntervalsFromShowNotes(
        showNotesHtml: String,
        episodeDurationMs: Long,
    ): List<AdSkipInterval> {
        if (showNotesHtml.isBlank()) return emptyList()
        val plain = showNotesHtml
            .replace(htmlBreakPattern, "\n")
            .replace(htmlTagPattern, " ")
            .replace("&nbsp;", " ")
            .replace("&amp;", "&")
            .replace("&#39;", "'")
            .replace("&#x27;", "'")
            .replace("&#8217;", "'")
            .replace("&#8216;", "'")
            .replace("&rsquo;", "'")
            .replace("&lsquo;", "'")
            .replace("&quot;", "\"")
            .replace("&ldquo;", "\"")
            .replace("&rdquo;", "\"")
            .replace("&ndash;", "-")
            .replace("&mdash;", "-")
            .replace("&#8211;", "-")
            .replace("&#8212;", "-")

        val entries = mutableListOf<Pair<Long, String>>()
        for (rawLine in plain.lineSequence()) {
            val line = rawLine.trim()
            if (line.length < 5) continue
            val match = timestampLinePattern.matchEntire(line)
            if (match != null) {
                val timeMs = parseTimestampMs(match.groupValues[1]) ?: continue
                val title = match.groupValues[2].trim()
                if (title.isNotEmpty()) entries += timeMs to title
                continue
            }
            val trailing = trailingTimestampLinePattern.matchEntire(line)
            if (trailing != null) {
                val timeMs = parseTimestampMs(trailing.groupValues[2]) ?: continue
                val title = trailing.groupValues[1].trim()
                if (title.isNotEmpty() && (title.length >= 4 || !title.any(Char::isDigit))) {
                    entries += timeMs to title
                }
            }
        }
        val ordered = entries
            .distinctBy { it.first }
            .sortedBy { it.first }
        if (ordered.size < 2) return emptyList()

        val sponsorIntervals = mutableListOf<AdSkipInterval>()
        for (index in ordered.indices) {
            val (startMs, title) = ordered[index]
            if (!isSponsorChapter(title)) continue
            val nextEntryStartMs = ordered.getOrNull(index + 1)?.first
            val endMs = (nextEntryStartMs ?: episodeDurationMs).takeIf { it > startMs } ?: continue
            val maxDurationMs = if (nextEntryStartMs != null) 10 * 60 * 1000L else 3 * 60 * 1000L
            if (endMs - startMs <= maxDurationMs) {
                sponsorIntervals += AdSkipInterval(startMs, endMs, hasReturnCue = true)
            }
        }
        if (sponsorIntervals.size == ordered.size) return emptyList()
        return sponsorIntervals
    }

    private fun parseTimestampMs(text: String): Long? {
        val parts = text.split(':').map { it.toLongOrNull() ?: return null }
        val seconds = when (parts.size) {
            2 -> {
                val (m, s) = parts
                if (s >= 60) return null
                m * 60 + s
            }

            3 -> {
                val (h, m, s) = parts
                if (m >= 60 || s >= 60) return null
                h * 3600 + m * 60 + s
            }

            else -> return null
        }
        return seconds * 1000L
    }
}
