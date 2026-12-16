# Fork Architecture & Upstreamability Rules

Every change in this fork **must** be designed so it can be cleanly rebased/patched whenever upstream `Automattic/pocket-casts-android` releases updates, and so standalone features (especially `feature/e-ink-theme`) can be upstreamed directly as PRs.

## 1. Strict Branch Separation
Never develop feature work directly on `personal/daily-driver` alone:
- **`main`**: Fast-forward mirror of `origin/main` (`Automattic/pocket-casts-android`). Never commit fork changes here.
- **`feature/e-ink-theme`**: Standalone, zero-dependency, upstream-PR-ready E-Ink theme.
  - Must compile across `:app`, `:automotive`, `:wear`, and `:tv`.
  - Must contain **zero** ad-skipping code, **zero** MinusPod code, **zero** extra Gradle dependencies, and **zero** fork-only CI/build/signing files.
- **`feature/local-ad-skipping`**: Standalone local Sherpa-ONNX + optional LLM ad-skipping engine and UI.
  - Must contain **zero** E-Ink theme code, **zero** MinusPod code, and **zero** fork-only CI/build/signing files.
- **`feature/minuspod`**: Standalone, decoupled MinusPod ad-free audio proxy (streaming & downloads, transcripts, chapters & offline caching).
  - Lives in its own `repositories.minuspod` package with `"minuspod_prefs"` settings, `MinusPodPlaybackController`, `MinusPodSettingsSection`, and `strings_minuspod.xml`.
  - Must contain **zero** E-Ink theme code, **zero** local ad-skipping code, and **zero** fork-only CI/build/signing files.
- **`personal/daily-driver`**: Integration branch merging `main` + `feature/e-ink-theme` + `feature/local-ad-skipping` + `feature/minuspod`, plus minimal fork-only glue (`PlayerSeekBar.kt` E-Ink marker tint, MinusPod ↔ ad-skipping coordination, `MinusPodLegacyPrefsMigration.kt`, `strings_fork_integration.xml`, `fork-build.gradle`, `proguard-rules-fork.pro`, `.github/workflows/fork-release.yml`, `.github/workflows/upstream-sync-check.yml`, `README.md`, `docs/fork-*.md`, and the fork section of `AGENTS.md`).

**Workflow rule:** Always commit feature fixes to their owning feature branch (`feature/e-ink-theme`, `feature/local-ad-skipping`, or `feature/minuspod`) first, then merge into `personal/daily-driver`.

## 2. Zero-Line Rule for High-Churn Upstream Resources
Never edit these upstream files for fork additions—always use dedicated fork-owned files (AGP merges them automatically):
- `strings.xml` → put fork strings in `strings_eink.xml`, `strings_ad_skipping.xml`, `strings_minuspod.xml`, or `strings_fork_integration.xml` (**0 lines** in `strings.xml`).
- `themes.xml` → put E-Ink XML styles in `themes_eink.xml` (**0 lines** in `themes.xml`).
- `Colors.kt` → put E-Ink Compose colors in `ColorsEInk.kt` (**0 lines** in `Colors.kt`).

## 3. Thin-Hook Rule for Upstream Kotlin & Gradle Files
When touching an upstream file, put all business logic, state management, and Compose UI in a fork-owned file and leave only a minimal delegation call in the upstream file:
- `PlaybackManager.kt` → delegate to `AdSkipPlaybackController.kt`.
- `PlaybackSettingsFragment.kt` → delegate to `AdSkippingSettingsSection.kt`.
- `PlayerControls.kt` → delegate to `AdSkipBannerHost` in `AdSkipStatusBanner.kt`.
- `build.gradle.kts` → keep fork build/R8/signing logic in `fork-build.gradle` + `proguard-rules-fork.pro` with only a single `apply(from = "fork-build.gradle")` line (on `personal/daily-driver` only).
- `ThemeColor.kt` → keep `scripts/themes/apply_eink_theme_colors.py` idempotent so any upstream `ThemeColor.kt` conflict is resolved in one command (`git checkout --theirs ... && python scripts/themes/apply_eink_theme_colors.py`).

## 4. Private Distribution Boundary

Stable update automation (`scripts/fork/`, `.github/fork-upstream.json`, and `docs/fork-updates.md`) belongs only to `personal/daily-driver`. Weekly updates merge stable upstream tags into each feature branch separately, then integrate and validate before an atomic, non-forced push. Keep these automation files out of the feature branches.
- Keep `pupontech/pocket-casts-android` **source-only** (no public APK releases or public workflow APK artifacts).
- Publish personal APKs only to the private `pupontech/pocket-casts-releases` repo (or send directly via Blip).

## 5. Pre-Commit Verification Checklist
Before committing any change:
1. Check `git diff --stat` to confirm no large code blocks leaked into upstream files.
2. Confirm changes are on the right branch (`feature/e-ink-theme`, `feature/local-ad-skipping`, or fork-only `personal/daily-driver`).
3. Run Spotless (`spotlessKotlin` / `spotlessKotlinGradle` on touched files) and relevant unit tests (`*adskipping*`, `*AdSkipStatusBannerTest*`).
4. For `feature/e-ink-theme` changes, verify compilation across `:app`, `:automotive`, `:wear`, and `:tv` before upstreaming.
