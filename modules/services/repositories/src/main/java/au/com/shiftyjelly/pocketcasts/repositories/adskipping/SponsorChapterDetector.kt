package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import au.com.shiftyjelly.pocketcasts.models.to.Chapter
import au.com.shiftyjelly.pocketcasts.models.to.Chapters

/** Identifies chapters explicitly labeled as sponsors or ads so playback can skip them via chapters. */
object SponsorChapterDetector {
    private val labeledChapterPattern = Regex(
        "^\\s*(?:[\\[\\(]\\s*(sponsors?|sponsored|ads?|adverts?|advertisements?|commercials?|paid\\s+promo(tion)?)\\s*[\\]\\)](\\s+.*|\\s*[:\\-–—|].*)?|" +
            "(sponsors?|sponsored|ads?|adverts?|advertisements?|commercials?|paid\\s+promo(tion)?)\\s*([:\\-–—|].*)?)$",
        RegexOption.IGNORE_CASE,
    )

    private val phrasePattern = Regex(
        "\\b(sponsor\\s+(break|read|segment|message|spot|mention|roll|block)s?|" +
            "sponsored\\s+(by|segment|content|read|message|break)|" +
            "(our|today'?s|show|episode)\\s+sponsors?|" +
            "ad\\s+(break|read|segment|spot|roll|block)s?|" +
            "commercial\\s+breaks?|" +
            "(pre|mid|post)[-\\s]?roll\\s+(ads?|sponsors?)|" +
            "brought\\s+to\\s+you\\s+by|" +
            "paid\\s+promo(tion)?)\\b",
        RegexOption.IGNORE_CASE,
    )

    fun isSponsorChapter(title: String): Boolean {
        val trimmed = title.trim()
        if (trimmed.isEmpty()) return false
        return labeledChapterPattern.matches(trimmed) || phrasePattern.containsMatchIn(trimmed)
    }

    fun isSkippableSponsorChapter(chapter: Chapter): Boolean =
        chapter.endTime > chapter.startTime && isSponsorChapter(chapter.title)

    /**
     * Marks sponsor chapters as deselected so Pocket Casts' chapter skipping jumps past them.
     * Never deselects every chapter in an episode.
     */
    fun deselectSponsorChapters(chapters: Chapters): Pair<Chapters, Int> {
        if (chapters.isEmpty()) return chapters to 0
        val sponsorIndices = chapters.mapIndexedNotNull { index, chapter ->
            index.takeIf { isSkippableSponsorChapter(chapter) }
        }.toSet()
        if (sponsorIndices.isEmpty() || sponsorIndices.size == chapters.size) {
            return chapters to 0
        }
        val updated = chapters.mapIndexed { index, chapter ->
            if (index in sponsorIndices) chapter.copy(selected = false) else chapter
        }
        return Chapters(
            items = updated,
            hasHiddenGeneratedChapters = chapters.hasHiddenGeneratedChapters,
        ) to sponsorIndices.size
    }
}
