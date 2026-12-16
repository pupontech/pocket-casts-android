package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import android.content.Context
import android.content.SharedPreferences
import androidx.core.content.edit
import dagger.hilt.android.qualifiers.ApplicationContext
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull

/** Configuration for optional transparent MinusPod ad-free audio proxying. */
data class MinusPodConfig(
    val enabled: Boolean,
    val baseUrl: String,
    val feedKey: String,
) {
    val normalizedBaseUrl: String
        get() = baseUrl.trim().trimEnd('/')

    val isConfigured: Boolean
        get() = enabled &&
            isValidBaseUrl(normalizedBaseUrl) &&
            feedKey.trim().isNotEmpty()

    val maskedFeedKey: String
        get() {
            val trimmed = feedKey.trim()
            return when {
                trimmed.isEmpty() -> ""
                trimmed.length <= 6 -> "••••"
                else -> "${trimmed.take(3)}…${trimmed.takeLast(3)}"
            }
        }

    companion object {
        /**
         * Allows HTTPS for any server, and cleartext HTTP only for private/LAN/Tailscale hosts
         * so feed keys are not sent over cleartext on the public internet.
         */
        fun isValidBaseUrl(value: String): Boolean {
            val url = value.trim().toHttpUrlOrNull() ?: return false
            if (url.username.isNotEmpty() || url.password.isNotEmpty() || url.fragment != null || url.query != null) return false
            if (url.scheme == "https") return true
            if (url.scheme == "http") return isLocalOrPrivateHost(url.host)
            return false
        }

        private fun isLocalOrPrivateHost(rawHost: String): Boolean {
            val host = rawHost.lowercase().trim('[', ']')
            if (host == "localhost" || host == "::1" || host.endsWith(".local") || host.endsWith(".lan")) {
                return true
            }
            val parts = host.split('.')
            if (parts.size != 4) return false
            val octets = parts.mapNotNull { it.toIntOrNull() }
            if (octets.size == 4 && octets.all { it in 0..255 }) {
                val (a, b) = octets[0] to octets[1]
                return a == 127 ||
                    a == 10 ||
                    (a == 192 && b == 168) ||
                    (a == 172 && b in 16..31) ||
                    (a == 100 && b in 64..127)
            }
            return false
        }
    }
}

/** Stores the optional transparent MinusPod ad-free audio configuration and per-episode chapter skips. */
@Singleton
class MinusPodPreferences(
    private val preferences: SharedPreferences,
) {
    @Inject
    constructor(@ApplicationContext context: Context) : this(
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE),
    ) {
        MinusPodLegacyPrefsMigration.migrate(
            target = preferences,
            legacy = context.getSharedPreferences(MinusPodLegacyPrefsMigration.LEGACY_PREFS_NAME, Context.MODE_PRIVATE),
        )
    }

    private val _changes = MutableStateFlow(0L)

    /** Monotonically incremented whenever any preference changes so UI and playback can observe reactively. */
    val changes: StateFlow<Long> = _changes.asStateFlow()

    @Synchronized
    fun getMinusPodConfig(): MinusPodConfig {
        return MinusPodConfig(
            enabled = preferences.getBoolean(KEY_MINUS_POD_ENABLED, false),
            baseUrl = preferences.getString(KEY_MINUS_POD_BASE_URL, null).orEmpty(),
            feedKey = preferences.getString(KEY_MINUS_POD_FEED_KEY, null).orEmpty(),
        )
    }

    @Synchronized
    fun setMinusPodConfig(config: MinusPodConfig) {
        preferences.edit {
            putBoolean(KEY_MINUS_POD_ENABLED, config.enabled)
            putString(KEY_MINUS_POD_BASE_URL, config.normalizedBaseUrl)
            putString(KEY_MINUS_POD_FEED_KEY, config.feedKey.trim())
        }
        bumpChanges()
    }

    internal fun skippedMinusPodChapters(episodeUuid: String): Set<Int> {
        val stored = preferences.getStringSet("$SKIPPED_CHAPTERS_KEY_PREFIX$episodeUuid", null)
        return stored.orEmpty().mapNotNullTo(mutableSetOf()) { it.toIntOrNull() }
    }

    internal fun setSkippedMinusPodChapters(episodeUuid: String, skippedIndices: Set<Int>) {
        val key = "$SKIPPED_CHAPTERS_KEY_PREFIX$episodeUuid"
        preferences.edit {
            if (skippedIndices.isEmpty()) remove(key) else putStringSet(key, skippedIndices.mapTo(mutableSetOf()) { it.toString() })
        }
    }

    private fun bumpChanges() {
        _changes.update { it + 1L }
    }

    private companion object {
        const val PREFS_NAME = "minuspod_prefs"
        const val KEY_MINUS_POD_ENABLED = "minuspod_enabled"
        const val KEY_MINUS_POD_BASE_URL = "minuspod_base_url"
        const val KEY_MINUS_POD_FEED_KEY = "minuspod_feed_key"
        const val SKIPPED_CHAPTERS_KEY_PREFIX = "minuspod_skipped_"
    }
}
