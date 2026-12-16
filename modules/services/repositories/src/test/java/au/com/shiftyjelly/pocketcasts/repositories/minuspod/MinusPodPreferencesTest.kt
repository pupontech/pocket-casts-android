package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MinusPodPreferencesTest {
    private val backing = FakeSharedPreferences()
    private val preferences = MinusPodPreferences(backing)

    @Test
    fun `config persists across instances and computes isConfigured`() {
        assertFalse(preferences.getMinusPodConfig().isConfigured)

        preferences.setMinusPodConfig(
            MinusPodConfig(enabled = true, baseUrl = "https://minuspod.example.com/", feedKey = " secret "),
        )

        val restored = MinusPodPreferences(backing).getMinusPodConfig()
        assertTrue(restored.enabled)
        assertEquals("https://minuspod.example.com", restored.normalizedBaseUrl)
        assertEquals("secret", restored.feedKey)
        assertTrue(restored.isConfigured)
    }

    @Test
    fun `MinusPod chapter skips are local to one episode and survive a restart`() {
        preferences.setSkippedMinusPodChapters("one", setOf(-1, -3))
        val restored = MinusPodPreferences(backing)
        assertEquals(setOf(-1, -3), restored.skippedMinusPodChapters("one"))
        assertTrue(restored.skippedMinusPodChapters("two").isEmpty())
        restored.setSkippedMinusPodChapters("one", emptySet())
        assertTrue(preferences.skippedMinusPodChapters("one").isEmpty())
    }

    @Test
    fun `legacy ad_skip_prefs MinusPod keys migrate once into minuspod_prefs`() {
        val legacy = FakeSharedPreferences().apply {
            edit()
                .putBoolean("minuspod_enabled", true)
                .putString("minuspod_base_url", "https://old.example.com")
                .putString("minuspod_feed_key", "oldkey")
                .putStringSet("minuspod_skipped_ep1", mutableSetOf("0", "1"))
                .commit()
        }
        val target = FakeSharedPreferences()

        MinusPodLegacyPrefsMigration.migrate(target, legacy)

        assertTrue(target.getBoolean("minuspod_enabled", false))
        assertEquals("https://old.example.com", target.getString("minuspod_base_url", null))
        assertEquals("oldkey", target.getString("minuspod_feed_key", null))
        assertEquals(setOf("0", "1"), target.getStringSet("minuspod_skipped_ep1", null))
        assertTrue(target.getBoolean(MinusPodLegacyPrefsMigration.MIGRATED_KEY, false))

        // A second run must not re-copy legacy values that changed afterwards.
        legacy.edit().putString("minuspod_feed_key", "changed").commit()
        MinusPodLegacyPrefsMigration.migrate(target, legacy)
        assertEquals("oldkey", target.getString("minuspod_feed_key", null))
    }

    @Test
    fun `legacy migration never overwrites user-updated minuspod_prefs values`() {
        val legacy = FakeSharedPreferences().apply {
            edit()
                .putBoolean("minuspod_enabled", true)
                .putString("minuspod_base_url", "https://old.example.com")
                .putString("minuspod_feed_key", "oldkey")
                .commit()
        }
        val target = FakeSharedPreferences().apply {
            edit()
                .putBoolean("minuspod_enabled", false)
                .putString("minuspod_base_url", "https://new.example.com")
                .commit()
        }

        MinusPodLegacyPrefsMigration.migrate(target, legacy)

        assertFalse(target.getBoolean("minuspod_enabled", true))
        assertEquals("https://new.example.com", target.getString("minuspod_base_url", null))
        assertNull(target.getString("minuspod_feed_key", null))
        assertTrue(target.getBoolean(MinusPodLegacyPrefsMigration.MIGRATED_KEY, false))
    }

    @Test
    fun `legacy migration records completion when no legacy MinusPod keys exist`() {
        val legacy = FakeSharedPreferences().apply {
            edit().putString("llm_api_key", "unrelated").commit()
        }
        val target = FakeSharedPreferences()

        MinusPodLegacyPrefsMigration.migrate(target, legacy)

        assertTrue(target.getBoolean(MinusPodLegacyPrefsMigration.MIGRATED_KEY, false))
        assertFalse(target.contains("minuspod_enabled"))
        assertFalse(target.contains("minuspod_base_url"))
    }

    @Test
    fun `changes flow increments for every mutation`() {
        assertEquals(0L, preferences.changes.value)

        preferences.setMinusPodConfig(MinusPodConfig(enabled = true, baseUrl = "https://minuspod.example.com", feedKey = "key"))
        assertEquals(1L, preferences.changes.value)

        preferences.setMinusPodConfig(MinusPodConfig(enabled = false, baseUrl = "", feedKey = ""))
        assertEquals(2L, preferences.changes.value)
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
