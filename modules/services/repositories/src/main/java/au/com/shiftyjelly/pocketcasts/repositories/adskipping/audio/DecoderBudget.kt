package au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update

/** Active decoders finish their chunk. Queued playback chunks get the next available slots. */
internal class DecoderBudget(capacity: Int) {
    private data class State(val available: Int, val waitingForPlayback: Int = 0)

    private val state = MutableStateFlow(State(capacity))

    suspend fun <T> withDecoder(background: Boolean, decode: suspend () -> T): T {
        if (!background) state.update { it.copy(waitingForPlayback = it.waitingForPlayback + 1) }
        try {
            while (true) {
                val ready = state.first { it.available > 0 && (!background || it.waitingForPlayback == 0) }
                if (state.compareAndSet(ready, ready.copy(available = ready.available - 1))) break
            }
        } finally {
            if (!background) state.update { it.copy(waitingForPlayback = it.waitingForPlayback - 1) }
        }
        return try {
            decode()
        } finally {
            state.update { it.copy(available = it.available + 1) }
        }
    }
}
