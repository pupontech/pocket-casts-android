# Stable updates and personal APKs

The `Fork Build & Release` workflow checks for a new stable Pocket Casts release every Monday at 09:00 UTC. That is 11:00 in Israel during winter and 12:00 during summer. It also supports manual runs from GitHub Actions. Development snapshots from upstream `main` are excluded from scheduled updates.

The workflow merges the stable tag separately into `feature/e-ink-theme`, `feature/local-ad-skipping`, and `feature/minuspod`, then combines those branches into `personal/daily-driver`. Merge commits preserve existing work without rewriting published branch history. `main` remains an independent upstream mirror. A generated `ThemeColor.kt` conflict can be repaired with the existing theme generator; other conflicts stop the run for review. Upstream changes to GitHub workflow files also require a manual merge because the standard workflow token cannot modify workflows.

Formatting, ad-skipping, MinusPod, player, and transcript tests, all four platform Kotlin compilations, app lint, and the minified APK build must succeed before the workflow pushes the four branches together. The push is atomic and never forced. Concurrent edits that conflict with the prepared branch updates stop publication. A push made with GitHub's workflow token does not trigger a second push build.

Hosted CI runs each platform compilation and lint in separate steps. The default profile limits Gradle to a 4 GiB heap, Kotlin to 2 GiB, and two workers, with project parallelism disabled. Lint uses one worker; APK packaging uses one worker and a 6 GiB Gradle heap. Each Gradle invocation uses a fresh single-use daemon. These settings apply only through `scripts/fork/gradle_ci.sh`; local developer settings remain separate.

## Private publication

APKs go only to the private `pupontech/pocket-casts-releases` repository. No APKs are uploaded as public workflow artifacts. The workflow checks destination visibility before building and again before publishing.

Configure `PRIVATE_RELEASES_TOKEN` as an Actions secret on `pupontech/pocket-casts-android`. Use a fine-grained GitHub token restricted to `pupontech/pocket-casts-releases`, with **Contents: Read and write**. The normal workflow token handles source-branch updates; the private token does not need access to the public source repository. Renew it before its expiry date.

Each stable version gets a release tag such as `upstream-8.26.3`. A complete existing release is skipped. Failed builds and failed publication can be retried: a successful source push alone does not mark an APK as published. An existing release with missing assets stops the run for review.

The APK version code is `upstreamVersionCode * 10000 + workflowRunNumber`, and its version name is `<upstreamVersion>-fork.<workflowRunNumber>`. The upstream `version.properties` change exists only during the build and is restored before pushing. This permits successive fork builds to upgrade normally. The workflow fails if the run number reaches 10000 or the code exceeds Android's limit; revise the numbering scheme before then.

Both arm64 and universal APKs retain `au.com.shiftyjelly.pocketcasts.debug`. Verification checks the Android package and version code, signing certificate, ZIP integrity, and native library architectures. The private release includes SHA-256 checksums.

The default signing key remains the repository's existing `debug.keystore`, preserving compatibility with current personal installs. Optional `FORK_KEYSTORE_BASE64`, `FORK_KEYSTORE_PASSWORD`, `FORK_KEY_ALIAS`, and `FORK_KEY_PASSWORD` secrets must describe the same key as the installed app. The existing certificate fingerprint is pinned in the workflow. Changing the signing key requires a separate migration and an explicit pin update; do not rotate it as part of a routine update.

## Obtainium

Add `https://github.com/pupontech/pocket-casts-releases` in Obtainium. Configure a separate fine-grained token restricted to this repository with **Contents: Read-only**. Keep tokens in Obtainium's authentication settings, outside the URL.

Select the arm64 APK for a modern 64-bit ARM phone. If Obtainium asks for an asset filter, use `.*-arm64-v8a\.apk$`; use `.*-universal\.apk$` for the universal build. The increasing Android version code controls installation upgrades. Enable latest-release selection if older release tags are sorted unexpectedly.

Obtainium can check for and download updates; Android may still ask for installation approval depending on the device. Blip remains an alternative for directly transferring a downloaded private APK.

## Manual runs and failures

Run `Fork Build & Release` on `personal/daily-driver` with `sync_upstream` and `publish_release` enabled for an immediate stable update. To rebuild a stable version already published, provide a new unique `release_tag`. To release just the current fork tweaks, disable `sync_upstream` and provide a unique tag.

Push-triggered runs validate and build without publishing. `Upstream Sync Check` is a dry-run diagnostic against upstream `main`, run manually or weekly (Monday 08:00 UTC); it does not update branches.

For a conflict, resolve the upstream merge on the affected feature branch, verify it, and push it before rerunning. For failed tests or lint, fix the issue on its owning branch. For a token error, repair the Actions secret and rerun. Failed runs leave the previously published APK available in Obtainium.
