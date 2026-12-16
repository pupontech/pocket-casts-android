# Pocket Casts Android — E-Ink, Ad-Skipping & MinusPod Fork

A personal fork of [Automattic/pocket-casts-android](https://github.com/Automattic/pocket-casts-android) (currently based on v8.26) combining a dedicated **high-contrast E-Ink theme**, a **local on-device + optional LLM ad-skipping engine**, and an optional **MinusPod ad-free audio proxy**, architected into clean, independent branches for low-conflict upstream syncing.

> **Production Account Sync**: Releases and `:app:assembleDebugProd` builds target production Pocket Casts servers (`*.pocketcasts.com`), so you can sign in and sync normally with your existing Pocket Casts account.

---

## Features

### 1. High-Contrast E-Ink Theme (`feature/e-ink-theme`)
Designed specifically for E-Ink phones and tablets (e.g., Boox, Hisense, Bigme, Minimal Phone) with zero extra Gradle dependencies:
- **Pure monochrome palette**: `#FFFFFF` surfaces and `#000000` primary ink across Compose and XML screens, including the full-screen player (disables dynamic podcast-art color tinting).
- **Zero ghosting clutter**: Removes drop shadows, translucent overlays, gradients, Compose tap ripples, and play/pause/skip Lottie animations when `theme.isEInk` is active.
- **Accessible by default**: Available in **Profile → Settings → Appearance** without requiring Plus.
- **Upstream-ready**: Isolated into zero-conflict owned files (`themes_eink.xml`, `ColorsEInk.kt`, `strings_eink.xml`, `ic_theme_eink.xml`) plus an idempotent generator script ([`scripts/themes/apply_eink_theme_colors.py`](scripts/themes/apply_eink_theme_colors.py)) for `ThemeColor.kt`, verified compiling across `:app`, `:automotive`, `:wear`, and `:tv`.

### 2. Local + Optional AI Ad Skipping (`feature/local-ad-skipping`)
A 4-layer ad-detection and skipping pipeline for downloaded and streamed episodes (see [`docs/ai-ad-skipping.md`](docs/ai-ad-skipping.md) for architecture details):
- **Sponsor Chapter Detection + Undo**: Automatically skips sponsor-titled chapters with a 10-second **Undo** banner that restores playback and suppresses re-skipping for that chapter during the session, while still scanning for unlabeled mid-roll and DAI ads.
- **Transcript-First & Fingerprint DAI Sync**: Checks Pocket Casts' timestamped transcripts first (falling back to generated transcripts if a publisher transcript is untimed, and guarding against DAI duration drift). Live-realigns transcript intervals using Pocket Casts' on-device `FingerprintTimingManager` and runs targeted window-only ASR on detected DAI insertion gaps (>= 15 s).
- **Parallel On-Device Sherpa-ONNX Zipformer INT8 + Silero VAD v5**: When local ASR is needed, downloads are decoded with anti-aliased 16 kHz resampling into 4-minute overlapping chunks prioritized **playhead-first** (CPU-aware concurrency in foreground, single low-priority worker in background, 60 s idle unload). Silero VAD v5 filters out silence/music before GigaSpeech Zipformer INT8 transcription (~78 MB total, SHA-256 verified with HTTP Range resume).
- **Neural VAD + Adaptive Silence Boundary Snapping**: Combines Silero VAD speech pauses with zero-allocation adaptive RMS silence detection to snap ad start/end markers cleanly without cutting mid-sentence.
- **Heuristic CTA & Promo Detector**: Detects sponsor intros, promo codes (including spoken numbers), and URLs across music jingles with pre-indexed `O(log N)` lookups and multi-spot pod handling.
- **Optional BYOK LLM Transcript Classifier**: Plug in DeepSeek, Gemini (`gemini-2.5-flash-lite` with thinking disabled), OpenAI (`gpt-4.1-nano` + `gpt-5` reasoning-model support), Groq, or a custom HTTPS endpoint in **Settings → Playback** with large parallel chunks (~60 min/call), episode title context, retries, and silence boundary snapping.
- **Two-Tier Caching & Thermal-Aware Background Pre-Scanning**: WorkManager (`AdSkipScanWorker`) pre-scans downloads under battery/thermal checks, persisting both skip maps and a small gzipped ASR transcript LRU (`ad-skip-v6`) so switching LLM settings re-classifies in ~1 s without re-transcribing audio.
- **Per-Podcast Controls & E-Ink Seekbar Markers**: Override ad-skipping per podcast (`Global default`, `Auto-skip`, `Suggest only`, `Off`), suppress auto-skip cleanly when seeking manually into an ad, and view detected intervals directly under the seekbar with minimal E-Ink redraws.

### 3. MinusPod Ad-Free Audio (`feature/minuspod`)
An optional, transparent proxy that serves MinusPod-processed (ad-free) audio for matching streams and downloads, fully decoupled from local ad-skipping:
- **Streaming & downloads**: Resolves cut audio for streamed and downloaded episodes, marking MinusPod downloads with a `.minuspod` suffix.
- **Transcripts, chapters & offline caching**: MinusPod transcripts and chapters are used for playback and cached offline without mutating the publisher's Room data.
- **Independent settings**: Configuration and per-episode chapter skips live in `"minuspod_prefs"` (separate from ad-skipping prefs), with a dedicated `MinusPodSettingsSection` in **Settings → Playback**.
- **Local ad-skipping coordination**: When MinusPod is serving cut audio, local ad-skip scanning is suppressed and the player banner reports "MinusPod active", avoiding wasted ASR/classifier work on already-cut audio.

---

## Branch Architecture

```text
origin/main (upstream Automattic/pocket-casts-android)
├── feature/e-ink-theme         # Standalone, zero-dependency, upstreamable E-Ink theme
├── feature/local-ad-skipping   # Local Vosk + LLM ad-skipping engine & UI (thin upstream hooks)
├── feature/minuspod            # Standalone decoupled MinusPod ad-free audio proxy
└── personal/daily-driver       # Default branch: main + all three feature branches + glue & docs
```

### Upstream Conflict-Isolation Strategy
To keep rebasing onto new Pocket Casts releases fast and predictable, fork code is isolated into owned files with minimal touchpoints in upstream files:

| Upstream File | Fork Diff | Extracted Owned File(s) |
|---|---|---|
| `strings.xml` | **0 lines** | `strings_eink.xml`, `strings_ad_skipping.xml`, `strings_minuspod.xml`, `strings_fork_integration.xml` |
| `themes.xml` | **0 lines** | `themes_eink.xml` |
| `Colors.kt` | **0 lines** | `ColorsEInk.kt` |
| `PlaybackManager.kt` | ~52 lines | `AdSkipPlaybackController.kt` |
| `PlaybackSettingsFragment.kt` | ~19 lines | `AdSkippingSettingsSection.kt` |
| `PlayerControls.kt` | ~29 lines | `AdSkipStatusBanner.kt` |
| `ThemeColor.kt` | Auto-generated | [`scripts/themes/apply_eink_theme_colors.py`](scripts/themes/apply_eink_theme_colors.py) |

See **[`docs/fork-maintenance.md`](docs/fork-maintenance.md)** for the full step-by-step upstream sync, rebase, and upstream PR runbook.

---

## Quick Upstream Sync

```bash
# 1. Sync main with upstream
git fetch origin && git checkout main && git merge --ff-only origin/main && git push fork main

# 2. Rebase E-Ink theme (if ThemeColor.kt conflicts, regenerate with the script)
git checkout feature/e-ink-theme && git rebase main
# On ThemeColor.kt conflict:
#   git checkout --theirs modules/services/ui/src/main/java/au/com/shiftyjelly/pocketcasts/ui/theme/ThemeColor.kt
#   python scripts/themes/apply_eink_theme_colors.py
#   git add modules/services/ui/src/main/java/au/com/shiftyjelly/pocketcasts/ui/theme/ThemeColor.kt && git rebase --continue

# 3. Rebase ad-skipping
git checkout feature/local-ad-skipping && git rebase main

# 3a. Rebase MinusPod
git checkout feature/minuspod && git rebase main

# 4. Update personal/daily-driver
git checkout personal/daily-driver && git merge main feature/e-ink-theme feature/local-ad-skipping feature/minuspod
```

---

## Install & Build

### Prebuilt APKs
This repository is **source-only** (no public APKs are distributed here to respect Pocket Casts' trademark and service terms). Build from source below, or run `.github/workflows/fork-release.yml` to publish private personal builds to a private releases repository.

### Build & Test from Source
```bash
# Build R8-minified, resource-shrunk debugProd APK (recommended for daily use on E-Ink)
./gradlew :app:assembleDebugProd -PforkMinify=true

# Build fast unminified debugProd APK (connects to production Pocket Casts servers)
./gradlew :app:assembleDebugProd

# Install directly onto a connected Android device
./gradlew :app:installDebugProd

# Run all ad-skipping and MinusPod unit tests
./gradlew :modules:services:repositories:testDebugUnitTest --tests "*adskipping*" --tests "*minuspod*" --tests "*MinusPod*"

# Check Kotlin formatting
./gradlew spotlessKotlinCheck
```

---

## Documentation & License

- [AI & Local Ad-Skipping Architecture](docs/ai-ad-skipping.md)
- [Fork Maintenance & Upstream Sync Guide](docs/fork-maintenance.md)
- [Upstream Coding Style](docs/coding-style.md)
- [License (MPL-2.0)](LICENSE.md) — derived from [Automattic/pocket-casts-android](https://github.com/Automattic/pocket-casts-android).
