package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

/**
 * Thread-safe playhead hint shared between an active scan owner and foreground callers that attach
 * mid-scan. Calling [promote] updates the latest hint and immediately notifies an attached
 * [ChunkScheduler] without cancelling in-flight chunks.
 */
internal class PlayheadHint(initialHintMs: Long = 0L) {
    private val lock = Any()
    private var hintMs: Long = initialHintMs.coerceAtLeast(0L)
    private var onPromote: ((Long) -> Unit)? = null

    fun currentHintMs(): Long = synchronized(lock) { hintMs }

    fun promote(startHintMs: Long) {
        val normalized = startHintMs.coerceAtLeast(0L)
        val callback = synchronized(lock) {
            hintMs = normalized
            onPromote
        }
        callback?.invoke(normalized)
    }

    fun attach(listener: (Long) -> Unit): Long = synchronized(lock) {
        onPromote = listener
        hintMs
    }
}

/**
 * Dynamic playhead-first chunk scheduler that allows reordering unclaimed chunks mid-scan while
 * guaranteeing every chunk is claimed at most once and completed/in-flight chunks are preserved.
 */
internal class ChunkScheduler(
    private val chunks: List<DownloadedAudioTranscriber.ChunkSpec>,
    initialStartHintMs: Long,
    preCompletedIndices: Set<Int> = emptySet(),
) {
    private val lock = Any()
    private val claimed = BooleanArray(chunks.size) { index -> index in preCompletedIndices }
    private var priorityOrder: List<Int> = DownloadedAudioTranscriber.playheadFirstOrder(chunks, initialStartHintMs)

    fun promote(startHintMs: Long) {
        synchronized(lock) {
            priorityOrder = DownloadedAudioTranscriber.playheadFirstOrder(chunks, startHintMs)
        }
    }

    fun claimNext(): DownloadedAudioTranscriber.ChunkSpec? = synchronized(lock) {
        for (index in priorityOrder) {
            if (!claimed[index]) {
                claimed[index] = true
                return chunks[index]
            }
        }
        null
    }
}
