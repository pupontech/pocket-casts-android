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

/** Per-podcast ad-skip behavior applied when the episode-level setting inherits from the podcast. */
enum class PodcastAdSkipMode {
    INHERIT,
    OFF,
    SUGGEST,
    AUTO,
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
        "gemini-2.5-flash",
    ),
    OPENAI("OpenAI", "https://api.openai.com/v1/chat/completions", "gpt-4o-mini"),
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
        get() = baseUrl.ifBlank { provider.defaultBaseUrl }

    val resolvedModel: String
        get() = model.ifBlank { provider.defaultModel }

    val isConfigured: Boolean
        get() = enabled &&
            apiKey.isNotBlank() &&
            resolvedBaseUrl.startsWith("https://") &&
            resolvedModel.isNotBlank()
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
        return PodcastAdSkipMode.entries.firstOrNull { it.name == raw } ?: PodcastAdSkipMode.INHERIT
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

    fun getLlmConfig(): LlmConfig {
        val providerName = preferences.getString(KEY_LLM_PROVIDER, null)
        val provider = LlmProvider.entries.firstOrNull { it.name == providerName } ?: LlmProvider.DEEPSEEK
        return LlmConfig(
            enabled = preferences.getBoolean(KEY_LLM_ENABLED, false),
            provider = provider,
            apiKey = preferences.getString(KEY_LLM_API_KEY, null).orEmpty(),
            baseUrl = preferences.getString(KEY_LLM_BASE_URL, null).orEmpty(),
            model = preferences.getString(KEY_LLM_MODEL, null).orEmpty(),
        )
    }

    fun setLlmConfig(config: LlmConfig) {
        preferences.edit {
            putBoolean(KEY_LLM_ENABLED, config.enabled)
            putString(KEY_LLM_PROVIDER, config.provider.name)
            putString(KEY_LLM_API_KEY, config.apiKey)
            putString(KEY_LLM_BASE_URL, config.baseUrl)
            putString(KEY_LLM_MODEL, config.model)
        }
        bumpChanges()
    }

    private fun bumpChanges() {
        _changes.update { it + 1L }
    }

    private fun podcastModeKey(podcastUuid: String): String = "$PODCAST_MODE_KEY_PREFIX$podcastUuid"

    private companion object {
        const val PREFS_NAME = "ad_skip_prefs"
        const val PODCAST_MODE_KEY_PREFIX = "podcast_mode_"
        const val KEY_LLM_ENABLED = "llm_enabled"
        const val KEY_LLM_PROVIDER = "llm_provider"
        const val KEY_LLM_API_KEY = "llm_api_key"
        const val KEY_LLM_BASE_URL = "llm_base_url"
        const val KEY_LLM_MODEL = "llm_model"
    }
}
