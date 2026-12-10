package au.com.shiftyjelly.pocketcasts.repositories.transcript

import au.com.shiftyjelly.pocketcasts.models.to.Transcript
import kotlinx.coroutines.flow.Flow

interface TranscriptManager {
    /** MinusPod is preferred for display; publisher-audio analysis must opt out of its cut timeline. */
    fun observeIsTranscriptAvailable(episodeUuid: String, preferMinusPod: Boolean = true): Flow<Boolean>

    fun observeIsGeneratedTranscriptAvailable(episodeUuid: String): Flow<Boolean>

    suspend fun loadTranscript(
        episodeUuid: String,
        preferMinusPod: Boolean = true,
    ): Transcript?

    suspend fun loadGeneratedTranscript(
        episodeUuid: String,
    ): Transcript.Text?

    suspend fun loadGeneratedChapters(
        episodeUuid: String,
    ): GeneratedChaptersResult

    fun resetInvalidTranscripts(
        episodeUuid: String,
    )
}
