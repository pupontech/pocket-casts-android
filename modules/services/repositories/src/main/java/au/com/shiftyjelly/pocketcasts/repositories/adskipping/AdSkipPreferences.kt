package au.com.shiftyjelly.pocketcasts.repositories.adskipping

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

/** Per-podcast ad-skip behavior applied when the episode-level setting inherits from the podcast. */
enum class PodcastAdSkipMode {
    INHERIT,
    OFF,
    SUGGEST,
    AUTO,
}

/** Selectable on-device Sherpa-ONNX English speech recognition models. */
enum class AsrModelPreset(
    val versionId: String,
    val directoryName: String,
    val displayName: String,
    val sizeSummary: String,
) {
    ZIPFORMER_SMALL(
        versionId = "sherpa-zipformer-small-en-int8-v2",
        directoryName = "sherpa-onnx-zipformer-small-en-int8-v2",
        displayName = "Fast (Zipformer Small · 31 MB)",
        sizeSummary = "31 MB Zipformer + VAD",
    ),
    PARAKEET_CTC_110M(
        versionId = "sherpa-nemo-parakeet-ctc-110m-en-int8-v1",
        directoryName = "sherpa-onnx-nemo-parakeet-ctc-110m-en-int8-v1",
        displayName = "Podcast-tuned (Parakeet CTC 110M · 134 MB)",
        sizeSummary = "134 MB Parakeet CTC + VAD",
    ),
}

/** Supported OpenAI-compatible chat-completions providers for the optional transcript classifier. */
enum class LlmProvider(
    val displayName: String,
    val defaultBaseUrl: String,
    val defaultModel: String,
) {
    DEEPSEEK("DeepSeek", "https://api.deepseek.com/v1/chat/completions", "deepseek-chat"),
    GEMINI(
        "Gemini (OpenAI-compatible)",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "gemini-2.5-flash-lite",
    ),
    OPENAI("OpenAI", "https://api.openai.com/v1/chat/completions", "gpt-4.1-nano"),
    GROQ("Groq (Fast)", "https://api.groq.com/openai/v1/chat/completions", "llama-3.3-70b-versatile"),
    CUSTOM("Custom OpenAI-compatible", "", ""),
}

/** Configuration for the optional LLM transcript classifier. */
data class LlmConfig(
    val enabled: Boolean,
    val provider: LlmProvider,
    val apiKey: String,
    val baseUrl: String,
    val model: String,
) {
    val resolvedBaseUrl: String
        get() = if (provider == LlmProvider.CUSTOM) baseUrl else provider.defaultBaseUrl

    val resolvedModel: String
        get() = model.ifBlank { provider.defaultModel }

    val isConfigured: Boolean
        get() = enabled &&
            apiKey.isNotBlank() &&
            isValidEndpoint(resolvedBaseUrl) &&
            resolvedModel.isNotBlank()

    companion object {
        fun isValidEndpoint(value: String): Boolean {
            val url = value.toHttpUrlOrNull() ?: return false
            return url.isHttps && url.username.isEmpty() && url.password.isEmpty() && url.fragment == null
        }
    }
}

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

/** Stores per-podcast ad-skip modes and the optional LLM classifier configuration. */
@Singleton
class AdSkipPreferences(
    private val preferences: SharedPreferences,
) {
    @Inject
    constructor(@ApplicationContext context: Context) : this(
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE),
    )

    private val _changes = MutableStateFlow(0L)

    /** Monotonically incremented whenever any preference changes so UI and playback can observe reactively. */
    val changes: StateFlow<Long> = _changes.asStateFlow()

    fun getPodcastMode(podcastUuid: String): PodcastAdSkipMode {
        val raw = preferences.getString(podcastModeKey(podcastUuid), null) ?: return PodcastAdSkipMode.INHERIT
        val mode = PodcastAdSkipMode.entries.firstOrNull { it.name == raw } ?: PodcastAdSkipMode.INHERIT
        return if (mode == PodcastAdSkipMode.SUGGEST) PodcastAdSkipMode.AUTO else mode
    }

    fun setPodcastMode(podcastUuid: String, mode: PodcastAdSkipMode) {
        preferences.edit {
            if (mode == PodcastAdSkipMode.INHERIT) {
                remove(podcastModeKey(podcastUuid))
            } else {
                putString(podcastModeKey(podcastUuid), mode.name)
            }
        }
        bumpChanges()
    }

    init {
        if (preferences.contains(KEY_LLM_API_KEY) || preferences.contains(KEY_LLM_BASE_URL) || preferences.contains(KEY_LLM_MODEL)) {
            val provider = activeProvider()
            val url = preferences.getString(KEY_LLM_BASE_URL, null).orEmpty()
            val model = preferences.getString(KEY_LLM_MODEL, null)
            // The old UI carried credentials across provider switches. Their owner cannot be inferred.
            preferences.edit {
                if (provider == LlmProvider.CUSTOM && LlmConfig.isValidEndpoint(url)) putString(CUSTOM_ENDPOINT, url)
                putString(profileKey(provider, url, "model"), model)
                remove(KEY_LLM_API_KEY)
                remove(KEY_LLM_BASE_URL)
                remove(KEY_LLM_MODEL)
            }
        }
    }

    private fun activeProvider(): LlmProvider = LlmProvider.entries.firstOrNull { it.name == preferences.getString(KEY_LLM_PROVIDER, null) } ?: LlmProvider.DEEPSEEK

    private fun profileKey(provider: LlmProvider, url: String, field: String): String = if (provider == LlmProvider.CUSTOM) "custom_${field}_$url" else "${provider.name}_$field"

    @Synchronized
    fun getLlmConfig(): LlmConfig {
        val provider = activeProvider()
        val url = if (provider == LlmProvider.CUSTOM) preferences.getString(CUSTOM_ENDPOINT, null).orEmpty() else ""
        return LlmConfig(
            enabled = preferences.getBoolean(KEY_LLM_ENABLED, false),
            provider = provider,
            apiKey = preferences.getString(profileKey(provider, url, "key"), null).orEmpty(),
            baseUrl = url,
            model = preferences.getString(profileKey(provider, url, "model"), null).orEmpty(),
        )
    }

    @Synchronized
    fun selectProvider(provider: LlmProvider) {
        preferences.edit { putString(KEY_LLM_PROVIDER, provider.name) }
        bumpChanges()
    }

    @Synchronized
    fun selectCustomEndpoint(url: String) {
        require(url.isEmpty() || LlmConfig.isValidEndpoint(url))
        preferences.edit { putString(CUSTOM_ENDPOINT, url) }
        bumpChanges()
    }

    @Synchronized
    fun setLlmConfig(config: LlmConfig) {
        val active = getLlmConfig()
        if (active.provider != config.provider || active.baseUrl != config.baseUrl) return
        preferences.edit {
            putBoolean(KEY_LLM_ENABLED, config.enabled)
            putString(profileKey(config.provider, config.baseUrl, "key"), config.apiKey)
            putString(profileKey(config.provider, config.baseUrl, "model"), config.model)
        }
        bumpChanges()
    }

    @Synchronized
    fun getAsrModelPreset(): AsrModelPreset {
        val raw = preferences.getString(KEY_ASR_MODEL_PRESET, null) ?: return AsrModelPreset.ZIPFORMER_SMALL
        return AsrModelPreset.entries.firstOrNull { it.name == raw } ?: AsrModelPreset.ZIPFORMER_SMALL
    }

    @Synchronized
    fun setAsrModelPreset(preset: AsrModelPreset) {
        if (getAsrModelPreset() == preset) return
        preferences.edit { putString(KEY_ASR_MODEL_PRESET, preset.name) }
        bumpChanges()
    }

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

    internal fun skippedMinusPodChapters(uuid: String): Set<Int> {
        val stored = preferences.getStringSet("minuspod_skipped_$uuid", null)
        return stored.orEmpty().mapNotNullTo(mutableSetOf()) { it.toIntOrNull() }
    }

    internal fun setSkippedMinusPodChapters(uuid: String, skipped: Set<Int>) {
        val key = "minuspod_skipped_$uuid"
        preferences.edit {
            if (skipped.isEmpty()) remove(key) else putStringSet(key, skipped.mapTo(mutableSetOf()) { it.toString() })
        }
    }

    private fun bumpChanges() {
        _changes.update { it + 1L }
    }

    private fun podcastModeKey(podcastUuid: String): String = "$PODCAST_MODE_KEY_PREFIX$podcastUuid"

    private companion object {
        const val CUSTOM_ENDPOINT = "llm_custom_endpoint"
        const val PREFS_NAME = "ad_skip_prefs"
        const val PODCAST_MODE_KEY_PREFIX = "podcast_mode_"
        const val KEY_ASR_MODEL_PRESET = "asr_model_preset"
        const val KEY_LLM_ENABLED = "llm_enabled"
        const val KEY_LLM_PROVIDER = "llm_provider"
        const val KEY_LLM_API_KEY = "llm_api_key"
        const val KEY_LLM_BASE_URL = "llm_base_url"
        const val KEY_LLM_MODEL = "llm_model"
        const val KEY_MINUS_POD_ENABLED = "minuspod_enabled"
        const val KEY_MINUS_POD_BASE_URL = "minuspod_base_url"
        const val KEY_MINUS_POD_FEED_KEY = "minuspod_feed_key"
    }
}
