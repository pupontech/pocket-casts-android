package au.com.shiftyjelly.pocketcasts.settings

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.selection.toggleable
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.input.KeyboardType
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import au.com.shiftyjelly.pocketcasts.compose.components.FormFieldDialog
import au.com.shiftyjelly.pocketcasts.compose.components.SettingRow
import au.com.shiftyjelly.pocketcasts.compose.components.SettingRowToggle
import au.com.shiftyjelly.pocketcasts.compose.components.SettingSectionHeader
import au.com.shiftyjelly.pocketcasts.compose.components.SettingsSection
import au.com.shiftyjelly.pocketcasts.repositories.minuspod.MinusPodAudioResolver
import au.com.shiftyjelly.pocketcasts.repositories.minuspod.MinusPodConfig
import au.com.shiftyjelly.pocketcasts.repositories.minuspod.MinusPodPreferences
import kotlinx.coroutines.launch
import au.com.shiftyjelly.pocketcasts.localization.R as LR

@Composable
internal fun MinusPodSettingsSection(
    minusPodPreferences: MinusPodPreferences,
    minusPodAudioResolver: MinusPodAudioResolver,
    modifier: Modifier = Modifier,
) {
    val prefsVersion by minusPodPreferences.changes.collectAsStateWithLifecycle()
    val config = remember(prefsVersion) { minusPodPreferences.getMinusPodConfig() }

    Column(modifier = modifier) {
        Spacer(modifier = Modifier.height(SettingsSection.verticalPadding))
        SettingSectionHeader(
            text = stringResource(LR.string.settings_minuspod_header),
            indent = false,
        )
        MinusPodSettingsRows(
            config = config,
            minusPodAudioResolver = minusPodAudioResolver,
            onSave = { updated ->
                minusPodPreferences.setMinusPodConfig(updated)
                minusPodAudioResolver.clearCache()
            },
        )
    }
}

@Composable
private fun MinusPodSettingsRows(
    config: MinusPodConfig,
    minusPodAudioResolver: MinusPodAudioResolver,
    onSave: (MinusPodConfig) -> Unit,
) {
    var showUrlDialog by remember { mutableStateOf(false) }
    var showKeyDialog by remember { mutableStateOf(false) }
    var testStatus by remember(config.baseUrl, config.feedKey) { mutableStateOf<MinusPodAudioResolver.TestResult?>(null) }
    var isTesting by remember { mutableStateOf(false) }
    val runningText = stringResource(LR.string.settings_minuspod_test_running)
    val idleText = stringResource(LR.string.settings_minuspod_test_idle)
    val scope = rememberCoroutineScope()

    Column {
        SettingRow(
            primaryText = stringResource(LR.string.settings_minuspod_title),
            secondaryText = stringResource(LR.string.settings_minuspod_summary),
            toggle = SettingRowToggle.Switch(checked = config.enabled),
            modifier = Modifier.toggleable(value = config.enabled, role = Role.Switch) {
                onSave(config.copy(enabled = !config.enabled))
            },
            indent = false,
        )

        if (!config.enabled) return@Column

        SettingRow(
            primaryText = stringResource(LR.string.settings_minuspod_base_url_title),
            secondaryText = config.normalizedBaseUrl.ifBlank {
                stringResource(LR.string.settings_minuspod_base_url_not_set)
            },
            modifier = Modifier.clickable { showUrlDialog = true },
            indent = false,
        ) {
            if (showUrlDialog) {
                FormFieldDialog(
                    title = stringResource(LR.string.settings_minuspod_base_url_title),
                    placeholder = stringResource(LR.string.settings_minuspod_base_url_hint),
                    initialValue = config.baseUrl,
                    keyboardType = KeyboardType.Uri,
                    onConfirm = { value -> onSave(config.copy(baseUrl = value.trim())) },
                    onDismissRequest = { showUrlDialog = false },
                    isSaveEnabled = { it.isBlank() || MinusPodConfig.isValidBaseUrl(it.trim()) },
                )
            }
        }

        SettingRow(
            primaryText = stringResource(LR.string.settings_minuspod_feed_key_title),
            secondaryText = if (config.maskedFeedKey.isNotEmpty()) {
                stringResource(LR.string.settings_minuspod_feed_key_configured, config.maskedFeedKey)
            } else {
                stringResource(LR.string.settings_minuspod_feed_key_not_set)
            },
            modifier = Modifier.clickable { showKeyDialog = true },
            indent = false,
        ) {
            if (showKeyDialog) {
                FormFieldDialog(
                    title = stringResource(LR.string.settings_minuspod_feed_key_title),
                    placeholder = stringResource(LR.string.settings_minuspod_feed_key_hint),
                    initialValue = config.feedKey,
                    keyboardType = KeyboardType.Text,
                    onConfirm = { value -> onSave(config.copy(feedKey = value.trim())) },
                    onDismissRequest = { showKeyDialog = false },
                    isSaveEnabled = { true },
                )
            }
        }

        SettingRow(
            primaryText = stringResource(LR.string.settings_minuspod_test_title),
            secondaryText = when (val status = testStatus) {
                is MinusPodAudioResolver.TestResult.Success -> stringResource(LR.string.settings_minuspod_test_success, status.feedCount)
                MinusPodAudioResolver.TestResult.Failure -> stringResource(LR.string.settings_minuspod_test_failure)
                null -> if (isTesting) runningText else idleText
            },
            modifier = Modifier.clickable(enabled = !isTesting) {
                isTesting = true
                testStatus = null
                scope.launch {
                    try {
                        testStatus = minusPodAudioResolver.testConnection(config)
                    } finally {
                        isTesting = false
                    }
                }
            },
            indent = false,
        )

        SettingRow(
            primaryText = stringResource(LR.string.settings_minuspod_privacy_hint),
            indent = false,
        )
    }
}
