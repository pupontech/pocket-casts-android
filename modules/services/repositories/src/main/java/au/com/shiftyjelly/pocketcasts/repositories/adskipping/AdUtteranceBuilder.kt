package au.com.shiftyjelly.pocketcasts.repositories.adskipping

/** Builds stable timestamped utterances shared by transcript classifiers. */
internal object AdUtteranceBuilder {
    private const val TARGET_UTTERANCE_MS = 8_000L
    private const val MIN_PAUSE_SPLIT_UTTERANCE_MS = 2_000L
    private const val PAUSE_SPLIT_GAP_MS = 700L
    private const val SENTENCE_SPLIT_UTTERANCE_MS = 5_000L
    private const val MAX_UTTERANCE_WORDS = 40

    fun build(
        segments: List<AdSpeechSegment>,
        silenceRangesMs: List<LongRange> = emptyList(),
    ): List<NumberedUtterance> {
        val ordered = segments.filter { it.startMs >= 0 && it.endMs > it.startMs && it.text.isNotBlank() }
            .sortedWith(compareBy<AdSpeechSegment> { it.startMs }.thenBy { it.endMs })
        if (ordered.isEmpty()) return emptyList()
        val silences = silenceRangesMs.filter { it.last - it.first >= PAUSE_SPLIT_GAP_MS }.sortedBy { it.first }
        val utterances = mutableListOf<NumberedUtterance>()
        var startMs = ordered.first().startMs
        var endMs = ordered.first().endMs
        val words = mutableListOf<String>()
        var index = 0
        for (segment in ordered) {
            val text = segment.text.trim()
            if (text.isEmpty()) continue
            if (words.isNotEmpty()) {
                val elapsedMs = segment.startMs - startMs
                val gapMs = segment.startMs - endMs
                val hasSilenceGap = gapMs >= PAUSE_SPLIT_GAP_MS || hasSilenceBetween(silences, endMs, segment.startMs)
                val endsSentence = words.last().let { it.endsWith('.') || it.endsWith('?') || it.endsWith('!') }
                if (elapsedMs >= TARGET_UTTERANCE_MS || words.size >= MAX_UTTERANCE_WORDS ||
                    (hasSilenceGap && elapsedMs >= MIN_PAUSE_SPLIT_UTTERANCE_MS) ||
                    (endsSentence && elapsedMs >= SENTENCE_SPLIT_UTTERANCE_MS)
                ) {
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
        if (words.isNotEmpty()) utterances += NumberedUtterance(index, startMs, endMs, words.joinToString(" "))
        return utterances
    }

    private fun hasSilenceBetween(silences: List<LongRange>, previousEndMs: Long, nextStartMs: Long): Boolean {
        var low = 0
        var high = silences.size
        while (low < high) {
            val mid = (low + high) ushr 1
            if (silences[mid].last < previousEndMs) low = mid + 1 else high = mid
        }
        return low < silences.size && silences[low].first <= nextStartMs
    }
}
