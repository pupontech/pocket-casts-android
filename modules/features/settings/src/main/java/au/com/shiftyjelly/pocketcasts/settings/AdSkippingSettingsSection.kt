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
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.input.KeyboardType
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import au.com.shiftyjelly.pocketcasts.compose.components.FormFieldDialog
import au.com.shiftyjelly.pocketcasts.compose.components.SettingRadioDialogRow
import au.com.shiftyjelly.pocketcasts.compose.components.SettingRow
import au.com.shiftyjelly.pocketcasts.compose.components.SettingRowToggle
import au.com.shiftyjelly.pocketcasts.compose.components.SettingSectionHeader
import au.com.shiftyjelly.pocketcasts.compose.components.SettingsSection
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipPreferences
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.AsrModelPreset
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.EnglishAdSpeechModel
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.LlmConfig
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.LlmProvider
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.MinusPodConfig
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.audio.DownloadedAudioTranscriber
import au.com.shiftyjelly.pocketcasts.repositories.adskipping.minuspod.MinusPodAudioResolver
import au.com.shiftyjelly.pocketcasts.repositories.playback.PlaybackManager
import au.com.shiftyjelly.pocketcasts.utils.featureflag.Feature
import au.com.shiftyjelly.pocketcasts.utils.featureflag.FeatureFlag
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch
import au.com.shiftyjelly.pocketcasts.localization.R as LR

@Composable
internal fun AdSkippingSettingsSection(
    englishAdSpeechModel: EnglishAdSpeechModel,
    adSkipPreferences: AdSkipPreferences,
    minusPodAudioResolver: MinusPodAudioResolver,
    playbackManager: PlaybackManager,
    applicationScope: CoroutineScope,
    modifier: Modifier = Modifier,
) {
    val isAdSkipEnabled by FeatureFlag.isEnabledFlow(Feature.LOCAL_DOWNLOAD_AD_SKIP)
        .collectAsStateWithLifecycle(initialValue = FeatureFlag.isEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP))
    val isAutoSkipEnabled by FeatureFlag.isEnabledFlow(Feature.LOCAL_AD_AUTO_SKIP)
        .collectAsStateWithLifecycle(initialValue = FeatureFlag.isEnabled(Feature.LOCAL_AD_AUTO_SKIP))
    val modelState by englishAdSpeechModel.state.collectAsStateWithLifecycle()
    val adSkipPrefsVersion by adSkipPreferences.changes.collectAsStateWithLifecycle()
    val llmConfig = remember(adSkipPrefsVersion) { adSkipPreferences.getLlmConfig() }
    val minusPodConfig = remember(adSkipPrefsVersion) { adSkipPreferences.getMinusPodConfig() }
    val asrModelPreset = remember(adSkipPrefsVersion) { adSkipPreferences.getAsrModelPreset() }

    Column(modifier = modifier) {
        Spacer(modifier = Modifier.height(SettingsSection.verticalPadding))
        SettingSectionHeader(
            text = stringResource(LR.string.settings_ad_skipping_header),
            indent = false,
        )
        LocalAdSkippingRow(
            saved = isAdSkipEnabled,
            onSave = { enabled ->
                FeatureFlag.setEnabled(Feature.LOCAL_DOWNLOAD_AD_SKIP, enabled)
                if (enabled) {
                    applicationScope.launch {
                        englishAdSpeechModel.ensureInstalled()
                        playbackManager.refreshAdSkipAnalysis()
                    }
                } else {
                    DownloadedAudioTranscriber.releaseCachedModelAsync()
                    playbackManager.refreshAdSkipAnalysis()
                }
            },
        )
        LocalAdAutoSkipRow(
            saved = isAutoSkipEnabled,
            enabled = isAdSkipEnabled,
            onSave = { enabled ->
                FeatureFlag.setEnabled(Feature.LOCAL_AD_AUTO_SKIP, enabled)
                playbackManager.refreshAdSkipAnalysis()
            },
        )
        SettingRadioDialogRow(
            primaryText = stringResource(LR.string.settings_local_ad_skip_model_preset_title),
            secondaryText = asrModelPreset.displayName,
            options = AsrModelPreset.entries,
            savedOption = asrModelPreset,
            optionToLocalisedString = { it.displayName },
            onSave = { selected ->
                adSkipPreferences.setAsrModelPreset(selected)
                DownloadedAudioTranscriber.releaseCachedModelAsync()
                if (isAdSkipEnabled) {
                    applicationScope.launch {
                        englishAdSpeechModel.ensureInstalled()
                        playbackManager.refreshAdSkipAnalysis()
                    }
                }
            },
            indent = false,
        )
        LocalAdSkippingModelStatusRow(
            state = modelState,
            preset = asrModelPreset,
            onDownloadClick = {
                applicationScope.launch {
                    englishAdSpeechModel.ensureInstalled()
                }
            },
        )
        if (isAdSkipEnabled) {
            LlmEnabledRow(
                saved = llmConfig.enabled,
                onSave = { enabled ->
                    adSkipPreferences.setLlmConfig(llmConfig.copy(enabled = enabled))
                },
            )
            if (llmConfig.enabled) {
                LlmConfigRows(
                    llmConfig = llmConfig,
                    onSelectProvider = adSkipPreferences::selectProvider,
                    onSelectEndpoint = adSkipPreferences::selectCustomEndpoint,
                    onSave = { config ->
                        adSkipPreferences.setLlmConfig(config)
                    },
                )
            }
        }
        MinusPodSettingsRows(
            config = minusPodConfig,
            minusPodAudioResolver = minusPodAudioResolver,
            applicationScope = applicationScope,
            onSave = { updated ->
                adSkipPreferences.setMinusPodConfig(updated)
                minusPodAudioResolver.clearCache()
            },
        )
    }
}

@Composable
private fun LocalAdSkippingRow(
    saved: Boolean,
    onSave: (Boolean) -> Unit,
) = SettingRow(
    primaryText = stringResource(LR.string.settings_local_ad_skip_title),
    secondaryText = stringResource(LR.string.settings_local_ad_skip_summary),
    toggle = SettingRowToggle.Switch(checked = saved),
    modifier = Modifier.toggleable(value = saved, role = Role.Switch) { onSave(!saved) },
    indent = false,
)

@Composable
private fun LocalAdAutoSkipRow(
    saved: Boolean,
    enabled: Boolean,
    onSave: (Boolean) -> Unit,
) = SettingRow(
    primaryText = stringResource(LR.string.settings_local_ad_auto_skip_title),
    secondaryText = stringResource(LR.string.settings_local_ad_auto_skip_summary),
    toggle = SettingRowToggle.Switch(checked = saved, enabled = enabled),
    modifier = Modifier
        .toggleable(value = saved, enabled = enabled, role = Role.Switch) { onSave(!saved) }
        .alpha(if (enabled) 1f else 0.5f),
    indent = false,
)

@Composable
private fun LocalAdSkippingModelStatusRow(
    state: EnglishAdSpeechModel.State,
    preset: AsrModelPreset,
    onDownloadClick: () -> Unit,
) {
    val secondaryText = when (state) {
        EnglishAdSpeechModel.State.NotDownloaded -> stringResource(
            LR.string.settings_local_ad_skip_model_not_downloaded_sized,
            preset.sizeSummary,
        )

        is EnglishAdSpeechModel.State.Downloading -> stringResource(
            LR.string.settings_local_ad_skip_model_downloading,
            state.progressPercent,
        )

        EnglishAdSpeechModel.State.Extracting -> stringResource(LR.string.settings_local_ad_skip_model_extracting)

        EnglishAdSpeechModel.State.Installed -> stringResource(
            LR.string.settings_local_ad_skip_model_installed_sized,
            preset.sizeSummary,
        )

        is EnglishAdSpeechModel.State.Failed -> stringResource(
            LR.string.settings_local_ad_skip_model_failed,
            state.message,
        )
    }
    val canDownload = state is EnglishAdSpeechModel.State.NotDownloaded || state is EnglishAdSpeechModel.State.Failed
    SettingRow(
        primaryText = stringResource(LR.string.settings_local_ad_skip_model_title),
        secondaryText = secondaryText,
        modifier = if (canDownload) Modifier.clickable(onClick = onDownloadClick) else Modifier,
        indent = false,
    )
}

@Composable
private fun LlmEnabledRow(
    saved: Boolean,
    onSave: (Boolean) -> Unit,
) = SettingRow(
    primaryText = stringResource(LR.string.settings_ad_skip_llm_title),
    secondaryText = stringResource(LR.string.settings_ad_skip_llm_summary),
    toggle = SettingRowToggle.Switch(checked = saved),
    modifier = Modifier.toggleable(value = saved, role = Role.Switch) { onSave(!saved) },
    indent = false,
)

@Composable
private fun LlmConfigRows(
    llmConfig: LlmConfig,
    onSelectProvider: (LlmProvider) -> Unit,
    onSelectEndpoint: (String) -> Unit,
    onSave: (LlmConfig) -> Unit,
) {
    Column {
        LlmProviderRow(
            provider = llmConfig.provider,
            onSave = onSelectProvider,
        )
        if (llmConfig.provider == LlmProvider.CUSTOM) {
            LlmBaseUrlRow(baseUrl = llmConfig.baseUrl, onSave = onSelectEndpoint)
        }
        if (llmConfig.resolvedBaseUrl.isNotEmpty()) {
            LlmApiKeyRow(
                apiKey = llmConfig.apiKey,
                onSave = { apiKey -> onSave(llmConfig.copy(apiKey = apiKey)) },
            )
            LlmModelRow(
                llmConfig = llmConfig,
                onSave = { model -> onSave(llmConfig.copy(model = model)) },
            )
        }
    }
}

@Composable
private fun LlmProviderRow(
    provider: LlmProvider,
    onSave: (LlmProvider) -> Unit,
) {
    SettingRadioDialogRow(
        primaryText = stringResource(LR.string.settings_ad_skip_llm_provider_title),
        secondaryText = provider.displayName,
        options = LlmProvider.entries,
        savedOption = provider,
        optionToLocalisedString = { it.displayName },
        onSave = onSave,
        indent = false,
    )
}

@Composable
private fun LlmApiKeyRow(
    apiKey: String,
    onSave: (String) -> Unit,
) {
    var showDialog by remember { mutableStateOf(false) }
    val secondaryText = if (apiKey.isBlank()) {
        stringResource(LR.string.settings_ad_skip_llm_api_key_not_set)
    } else {
        val masked = if (apiKey.length > 4) "••••${apiKey.takeLast(4)}" else "••••"
        stringResource(LR.string.settings_ad_skip_llm_api_key_configured, masked)
    }
    SettingRow(
        primaryText = stringResource(LR.string.settings_ad_skip_llm_api_key_title),
        secondaryText = secondaryText,
        modifier = Modifier.clickable { showDialog = true },
        indent = false,
    ) {
        if (showDialog) {
            FormFieldDialog(
                title = stringResource(LR.string.settings_ad_skip_llm_api_key_title),
                placeholder = stringResource(LR.string.settings_ad_skip_llm_api_key_hint),
                initialValue = apiKey,
                keyboardType = KeyboardType.Text,
                onConfirm = { value -> onSave(value.trim()) },
                onDismissRequest = { showDialog = false },
                isSaveEnabled = { true },
            )
        }
    }
}

@Composable
private fun LlmModelRow(
    llmConfig: LlmConfig,
    onSave: (String) -> Unit,
) {
    var showDialog by remember { mutableStateOf(false) }
    val secondaryText = if (llmConfig.model.isNotBlank()) {
        llmConfig.model
    } else {
        stringResource(
            LR.string.settings_ad_skip_llm_model_default,
            llmConfig.provider.defaultModel.ifBlank { "—" },
        )
    }
    SettingRow(
        primaryText = stringResource(LR.string.settings_ad_skip_llm_model_title),
        secondaryText = secondaryText,
        modifier = Modifier.clickable { showDialog = true },
        indent = false,
    ) {
        if (showDialog) {
            FormFieldDialog(
                title = stringResource(LR.string.settings_ad_skip_llm_model_title),
                placeholder = stringResource(LR.string.settings_ad_skip_llm_model_hint),
                initialValue = llmConfig.model,
                keyboardType = KeyboardType.Text,
                onConfirm = { value -> onSave(value.trim()) },
                onDismissRequest = { showDialog = false },
                isSaveEnabled = { true },
            )
        }
    }
}

@Composable
private fun LlmBaseUrlRow(
    baseUrl: String,
    onSave: (String) -> Unit,
) {
    var showDialog by remember { mutableStateOf(false) }
    val secondaryText = if (baseUrl.isNotBlank()) {
        baseUrl
    } else {
        stringResource(LR.string.settings_ad_skip_llm_base_url_not_set)
    }
    SettingRow(
        primaryText = stringResource(LR.string.settings_ad_skip_llm_base_url_title),
        secondaryText = secondaryText,
        modifier = Modifier.clickable { showDialog = true },
        indent = false,
    ) {
        if (showDialog) {
            FormFieldDialog(
                title = stringResource(LR.string.settings_ad_skip_llm_base_url_title),
                placeholder = stringResource(LR.string.settings_ad_skip_llm_base_url_hint),
                initialValue = baseUrl,
                keyboardType = KeyboardType.Uri,
                onConfirm = { value -> onSave(value.trim()) },
                onDismissRequest = { showDialog = false },
                isSaveEnabled = { it.isBlank() || LlmConfig.isValidEndpoint(it.trim()) },
            )
        }
    }
}

@Composable
private fun MinusPodSettingsRows(
    config: MinusPodConfig,
    minusPodAudioResolver: MinusPodAudioResolver,
    applicationScope: CoroutineScope,
    onSave: (MinusPodConfig) -> Unit,
) {
    var showUrlDialog by remember { mutableStateOf(false) }
    var showKeyDialog by remember { mutableStateOf(false) }
    var testStatus by remember(config.baseUrl, config.feedKey) { mutableStateOf<String?>(null) }
    var isTesting by remember { mutableStateOf(false) }
    val runningText = stringResource(LR.string.settings_minuspod_test_running)
    val idleText = stringResource(LR.string.settings_minuspod_test_idle)
    val successTemplate = stringResource(LR.string.settings_minuspod_test_success, 0)

    SettingRow(
        primaryText = stringResource(LR.string.settings_minuspod_title),
        secondaryText = stringResource(LR.string.settings_minuspod_summary),
        toggle = SettingRowToggle.Switch(checked = config.enabled),
        modifier = Modifier.toggleable(value = config.enabled, role = Role.Switch) {
            onSave(config.copy(enabled = !config.enabled))
        },
        indent = false,
    )

    if (!config.enabled) return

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

    val keySummary = if (config.feedKey.isBlank()) {
        stringResource(LR.string.settings_minuspod_feed_key_not_set)
    } else {
        val masked = if (config.feedKey.length > 4) "••••${config.feedKey.takeLast(4)}" else "••••"
        stringResource(LR.string.settings_minuspod_feed_key_configured, masked)
    }
    SettingRow(
        primaryText = stringResource(LR.string.settings_minuspod_feed_key_title),
        secondaryText = keySummary,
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
        primaryText = stringResource(LR.string.settings_minuspod_only_processed_title),
        secondaryText = stringResource(LR.string.settings_minuspod_only_processed_summary),
        toggle = SettingRowToggle.Switch(checked = config.onlyProcessed),
        modifier = Modifier.toggleable(value = config.onlyProcessed, role = Role.Switch) {
            onSave(config.copy(onlyProcessed = !config.onlyProcessed))
        },
        indent = false,
    )

    SettingRow(
        primaryText = stringResource(LR.string.settings_minuspod_test_title),
        secondaryText = when {
            isTesting -> runningText
            testStatus != null -> testStatus
            else -> idleText
        },
        modifier = Modifier.clickable(enabled = !isTesting) {
            isTesting = true
            testStatus = null
            applicationScope.launch {
                val result = minusPodAudioResolver.testConnection(config)
                testStatus = when (result) {
                    is MinusPodAudioResolver.TestResult.Success ->
                        successTemplate.replace("0", result.feedCount.toString())
                    is MinusPodAudioResolver.TestResult.Failure ->
                        result.message
                }
                isTesting = false
            }
        },
        indent = false,
    )
}
