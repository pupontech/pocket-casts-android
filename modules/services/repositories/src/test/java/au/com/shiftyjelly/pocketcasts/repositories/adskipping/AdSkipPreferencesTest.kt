package au.com.shiftyjelly.pocketcasts.repositories.adskipping

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AdSkipPreferencesTest {
    private val backing = FakeSharedPreferences()
    private val preferences = AdSkipPreferences(backing)

    @Test
    fun `MinusPod chapter skips are local to one episode and survive a restart`() {
        preferences.setSkippedMinusPodChapters("one", setOf(-1, -3))
        val restored = AdSkipPreferences(backing)
        assertEquals(setOf(-1, -3), restored.skippedMinusPodChapters("one"))
        assertTrue(restored.skippedMinusPodChapters("two").isEmpty())
        restored.setSkippedMinusPodChapters("one", emptySet())
        assertTrue(preferences.skippedMinusPodChapters("one").isEmpty())
    }

    @Test
    fun `podcast mode defaults to inherit and persists across instances`() {
        assertEquals(PodcastAdSkipMode.INHERIT, preferences.getPodcastMode("podcast-1"))

        preferences.setPodcastMode("podcast-1", PodcastAdSkipMode.AUTO)

        assertEquals(PodcastAdSkipMode.AUTO, preferences.getPodcastMode("podcast-1"))
        assertEquals(PodcastAdSkipMode.AUTO, AdSkipPreferences(backing).getPodcastMode("podcast-1"))
    }

    @Test
    fun `legacy suggest mode resolves to auto and off is preserved`() {
        backing.edit().putString("podcast_mode_podcast-1", "SUGGEST").apply()
        assertEquals(PodcastAdSkipMode.AUTO, preferences.getPodcastMode("podcast-1"))
        assertEquals(PodcastAdSkipMode.AUTO, AdSkipPreferences(backing).getPodcastMode("podcast-1"))

        preferences.setPodcastMode("podcast-1", PodcastAdSkipMode.OFF)
        assertEquals(PodcastAdSkipMode.OFF, preferences.getPodcastMode("podcast-1"))
    }

    @Test
    fun `setting inherit removes the per podcast override`() {
        preferences.setPodcastMode("podcast-1", PodcastAdSkipMode.SUGGEST)
        preferences.setPodcastMode("podcast-1", PodcastAdSkipMode.INHERIT)

        assertEquals(PodcastAdSkipMode.INHERIT, preferences.getPodcastMode("podcast-1"))
    }

    @Test
    fun `unknown stored mode falls back to inherit`() {
        backing.edit().putString("podcast_mode_podcast-1", "NOT_A_MODE").apply()

        assertEquals(PodcastAdSkipMode.INHERIT, preferences.getPodcastMode("podcast-1"))
    }

    @Test
    fun `asr model preset defaults to zipformer small persists parakeet and bumps changes`() {
        assertEquals(AsrModelPreset.ZIPFORMER_SMALL, preferences.getAsrModelPreset())
        val initialVersion = preferences.changes.value

        preferences.setAsrModelPreset(AsrModelPreset.PARAKEET_CTC_110M)

        assertEquals(AsrModelPreset.PARAKEET_CTC_110M, preferences.getAsrModelPreset())
        assertEquals(AsrModelPreset.PARAKEET_CTC_110M, AdSkipPreferences(backing).getAsrModelPreset())
        assertEquals(initialVersion + 1L, preferences.changes.value)

        // Setting the same preset is a no-op and does not bump changes.
        preferences.setAsrModelPreset(AsrModelPreset.PARAKEET_CTC_110M)
        assertEquals(initialVersion + 1L, preferences.changes.value)

        // Unknown stored value falls back safely.
        backing.edit().putString("asr_model_preset", "UNKNOWN").apply()
        assertEquals(AsrModelPreset.ZIPFORMER_SMALL, preferences.getAsrModelPreset())
    }

    @Test
    fun `changes flow increments for every mutation`() {
        assertEquals(0L, preferences.changes.value)

        preferences.setPodcastMode("podcast-1", PodcastAdSkipMode.OFF)
        assertEquals(1L, preferences.changes.value)

        preferences.setLlmConfig(LlmConfig(true, LlmProvider.DEEPSEEK, "sk-test", "", ""))
        assertEquals(2L, preferences.changes.value)
    }

    @Test
    fun `llm config defaults to disabled and unconfigured`() {
        val config = preferences.getLlmConfig()

        assertFalse(config.enabled)
        assertFalse(config.isConfigured)
    }

    @Test
    fun `llm config resolves provider defaults and computes isConfigured`() {
        preferences.setLlmConfig(LlmConfig(true, LlmProvider.DEEPSEEK, "sk-test", "", ""))

        val config = preferences.getLlmConfig()

        assertTrue(config.isConfigured)
        assertEquals("https://api.deepseek.com/v1/chat/completions", config.resolvedBaseUrl)
        assertEquals("deepseek-chat", config.resolvedModel)
    }

    @Test
    fun `llm config rejects http urls and blank api keys`() {
        assertFalse(LlmConfig(true, LlmProvider.CUSTOM, "key", "http://example.com/chat", "m").isConfigured)
        assertFalse(LlmConfig(true, LlmProvider.OPENAI, "", "", "").isConfigured)
        assertFalse(LlmConfig(true, LlmProvider.CUSTOM, "key", "", "").isConfigured)
        assertFalse(LlmConfig(false, LlmProvider.OPENAI, "key", "", "").isConfigured)
    }

    @Test
    fun `provider and custom endpoint profiles survive switches without sharing credentials`() {
        val initial = preferences.getLlmConfig().copy(apiKey = "one", model = "a", enabled = true)
        preferences.setLlmConfig(initial)
        preferences.selectProvider(LlmProvider.CUSTOM)
        preferences.selectCustomEndpoint("https://a.example/chat")
        assertEquals("", preferences.getLlmConfig().apiKey)
        val custom = preferences.getLlmConfig().copy(apiKey = "two", model = "b")
        preferences.setLlmConfig(custom)
        preferences.selectCustomEndpoint("https://a.example/other")
        preferences.setLlmConfig(custom) // Stale settings dialog from the first endpoint
        assertFalse(preferences.getLlmConfig().isConfigured)
        assertEquals("", preferences.getLlmConfig().model)
        preferences.selectCustomEndpoint(custom.baseUrl)
        assertEquals(custom, AdSkipPreferences(backing).getLlmConfig())
        preferences.selectProvider(LlmProvider.DEEPSEEK)
        assertEquals(initial, preferences.getLlmConfig())
    }

    @Test
    fun `legacy credentials with ambiguous ownership require reentry`() {
        backing.edit().putString("llm_provider", "OPENAI")
            .putString("llm_api_key", "old").putString("llm_base_url", "https://elsewhere.example")
            .putString("llm_model", "my-model").putBoolean("llm_enabled", true).apply()
        val migrated = AdSkipPreferences(backing).getLlmConfig()
        assertEquals(LlmProvider.OPENAI.defaultBaseUrl, migrated.resolvedBaseUrl)
        assertEquals("my-model", migrated.model)
        assertFalse(migrated.isConfigured)
        assertFalse(backing.contains("llm_api_key"))
    }
}

private class FakeSharedPreferences : SharedPreferences {
    private val values = mutableMapOf<String, Any?>()

    override fun getAll(): MutableMap<String, *> = values.toMutableMap()

    override fun getString(key: String?, defValue: String?): String? = if (key == null) defValue else values[key] as? String ?: defValue

    @Suppress("UNCHECKED_CAST")
    override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? = if (key == null) defValues else values[key] as? MutableSet<String> ?: defValues

    override fun getInt(key: String?, defValue: Int): Int = if (key == null) defValue else values[key] as? Int ?: defValue

    override fun getLong(key: String?, defValue: Long): Long = if (key == null) defValue else values[key] as? Long ?: defValue

    override fun getFloat(key: String?, defValue: Float): Float = if (key == null) defValue else values[key] as? Float ?: defValue

    override fun getBoolean(key: String?, defValue: Boolean): Boolean = if (key == null) defValue else values[key] as? Boolean ?: defValue

    override fun contains(key: String?): Boolean = key != null && values.containsKey(key)

    override fun edit(): SharedPreferences.Editor = FakeEditor(values)

    override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener) = Unit

    override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener) = Unit
}

private class FakeEditor(
    private val backing: MutableMap<String, Any?>,
) : SharedPreferences.Editor {
    private val pending = mutableMapOf<String, Any?>()
    private val removed = mutableSetOf<String>()
    private var cleared = false

    override fun putString(key: String?, value: String?): SharedPreferences.Editor = apply { put(key, value) }
    override fun putStringSet(key: String?, values: MutableSet<String>?): SharedPreferences.Editor = apply { put(key, values) }
    override fun putInt(key: String?, value: Int): SharedPreferences.Editor = apply { put(key, value) }
    override fun putLong(key: String?, value: Long): SharedPreferences.Editor = apply { put(key, value) }
    override fun putFloat(key: String?, value: Float): SharedPreferences.Editor = apply { put(key, value) }
    override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor = apply { put(key, value) }
    override fun remove(key: String?): SharedPreferences.Editor = apply {
        if (key != null) {
            removed += key
            pending.remove(key)
        }
    }
    override fun clear(): SharedPreferences.Editor = apply {
        cleared = true
        pending.clear()
        removed.clear()
    }

    override fun commit(): Boolean {
        applyChanges()
        return true
    }

    override fun apply() {
        applyChanges()
    }

    private fun put(key: String?, value: Any?) {
        if (key != null) {
            pending[key] = value
            removed.remove(key)
        }
    }

    private fun applyChanges() {
        if (cleared) backing.clear()
        removed.forEach { backing.remove(it) }
        backing.putAll(pending)
    }
}
