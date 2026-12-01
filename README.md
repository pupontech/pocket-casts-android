# Pocket Casts Android — E-Ink & Local/AI Ad-Skipping Fork

A personal fork of [Automattic/pocket-casts-android](https://github.com/Automattic/pocket-casts-android) (currently based on v8.26) combining a dedicated **high-contrast E-Ink theme** with a **local on-device + optional LLM ad-skipping engine**, architected into clean, independent branches for low-conflict upstream syncing.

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
- **Sponsor Chapter Detection + Undo**: Automatically skips sponsor-titled chapters with a 10-second **Undo** banner that restores playback and suppresses re-skipping for that chapter during the session.
- **Transcript-First Detection (Skips Vosk when Covered)**: Checks Pocket Casts' own timestamped transcripts first (with bounded timeouts so episodes without transcripts never stall). When a full generated transcript—or ad-bearing publisher transcript—covers the episode, local Vosk transcription is skipped entirely for instant results and zero extra battery drain.
- **Parallel On-Device Vosk Fallback**: When no full transcript is available (or a static publisher transcript has zero ads, to catch dynamically inserted ads), long downloads (≥ 5 min) are split into 10-minute overlapping chunks decoded concurrently (`Semaphore(3)`), prioritized **playhead-first**. Native models auto-unload after 60 s idle.
- **Acoustic Boundary Snapping**: Low-energy pause detection (`SilenceDetector`) snaps ad start/end markers to real silence boundaries instead of cutting mid-sentence.
- **Heuristic CTA & Promo Detector**: Detects sponsor intros, promo codes, and URLs with small-Vosk ASR tolerance and `O(log N)` interval lookup.
- **Optional BYOK LLM Transcript Classifier**: Plug in your own OpenAI, Anthropic, Gemini, or custom HTTPS endpoint in **Settings → Playback** to refine transcript ad boundaries.
- **Background Pre-Scanning & Cache**: WorkManager (`AdSkipScanWorker`) pre-scans new downloads (skipping Vosk when a full transcript already exists) with foreground-priority gating and a persistent LRU cache (`ad-skip-v5`).
- **Per-Podcast Controls & Seekbar Markers**: Override ad-skipping per podcast (`Global default`, `Auto-skip`, `Suggest only`, `Off`) and view detected ad intervals directly on the player seekbar (tinted dark gray in E-Ink mode).

---

## Branch Architecture

```text
origin/main (upstream Automattic/pocket-casts-android)
├── feature/e-ink-theme         # Standalone, zero-dependency, upstreamable E-Ink theme
├── feature/local-ad-skipping   # Local Vosk + LLM ad-skipping engine & UI (thin upstream hooks)
└── personal/daily-driver       # Default branch: main + both feature branches + glue & docs
```

### Upstream Conflict-Isolation Strategy
To keep rebasing onto new Pocket Casts releases fast and predictable, fork code is isolated into owned files with minimal touchpoints in upstream files:

| Upstream File | Fork Diff | Extracted Owned File(s) |
|---|---|---|
| `strings.xml` | **0 lines** | `strings_eink.xml`, `strings_ad_skipping.xml` |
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

# 4. Update personal/daily-driver
git checkout personal/daily-driver && git merge main feature/e-ink-theme feature/local-ad-skipping
```

---

## Install & Build

### Prebuilt APK & Automatic Updates (Obtainium)
Download the latest R8-minified `debugProd` APK from **[GitHub Releases](https://github.com/pupontech/pocket-casts-android/releases)**, or add `https://github.com/pupontech/pocket-casts-android` to **[Obtainium](https://github.com/ImranR98/Obtainium)** to receive automatic update notifications whenever a new release is built by GitHub Actions (`.github/workflows/fork-release.yml`).

### Build & Test from Source
```bash
# Build R8-minified, resource-shrunk debugProd APK (recommended for daily use on E-Ink)
./gradlew :app:assembleDebugProd -PforkMinify=true

# Build fast unminified debugProd APK (connects to production Pocket Casts servers)
./gradlew :app:assembleDebugProd

# Install directly onto a connected Android device
./gradlew :app:installDebugProd

# Run all ad-skipping unit tests
./gradlew :modules:services:repositories:testDebugUnitTest --tests "*adskipping*"

# Check Kotlin formatting
./gradlew spotlessKotlinCheck
```

---

## Documentation & License

- [AI & Local Ad-Skipping Architecture](docs/ai-ad-skipping.md)
- [Fork Maintenance & Upstream Sync Guide](docs/fork-maintenance.md)
- [Upstream Coding Style](docs/coding-style.md)
- [License (MPL-2.0)](LICENSE.md) — derived from [Automattic/pocket-casts-android](https://github.com/Automattic/pocket-casts-android).
