package au.com.shiftyjelly.pocketcasts.repositories.adskipping

interface AdTranscriptClassifier {
    fun classify(
        segments: List<AdSpeechSegment>,
        silenceRangesMs: List<LongRange>,
        episodeContext: EpisodeAdContext? = null,
    ): List<ClassifiedAdInterval>
}
