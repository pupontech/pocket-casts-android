package au.com.shiftyjelly.pocketcasts.repositories.minuspod

import android.content.SharedPreferences
import androidx.core.content.edit

/**
 * One-time migration of MinusPod configuration that previously lived in the shared `"ad_skip_prefs"`
 * file (coupled to local ad-skipping) into the standalone `"minuspod_prefs"` file.
 *
 * Runs at most once, guarded by [MIGRATED_KEY], and never overwrites values the user has already set
 * in `"minuspod_prefs"`: if a base URL already exists, or no legacy MinusPod keys are present, the
 * migration only records completion.
 */
internal object MinusPodLegacyPrefsMigration {
    const val MIGRATED_KEY = "migrated_from_ad_skip_prefs"
    const val LEGACY_PREFS_NAME = "ad_skip_prefs"

    fun migrate(target: SharedPreferences, legacy: SharedPreferences) {
        if (target.getBoolean(MIGRATED_KEY, false)) return
        val legacyMinusPodKeys = legacy.all.keys.filter { it.startsWith(MINUSPOD_KEY_PREFIX) }
        if (target.contains(KEY_MINUS_POD_BASE_URL) || legacyMinusPodKeys.isEmpty()) {
            target.edit { putBoolean(MIGRATED_KEY, true) }
            return
        }
        target.edit {
            legacyMinusPodKeys.forEach { key ->
                if (!target.contains(key)) {
                    when (val value = legacy.all[key]) {
                        is Boolean -> putBoolean(key, value)
                        is String -> putString(key, value)
                        is Set<*> -> putStringSet(key, value.filterIsInstance<String>().toSet())
                        is Int -> putInt(key, value)
                        is Long -> putLong(key, value)
                        is Float -> putFloat(key, value)
                        else -> Unit
                    }
                }
            }
            putBoolean(MIGRATED_KEY, true)
        }
    }

    private const val MINUSPOD_KEY_PREFIX = "minuspod_"
    private const val KEY_MINUS_POD_BASE_URL = "minuspod_base_url"
}
