# AI ad skipping

**Design for Android phone playback.** Detect sponsor reads across chapters, transcripts, and on-device audio analysis, then seek past them during playback. Keep the original media timeline so chapters, bookmarks, transcripts, resume positions and sync still refer to the same audio. A listener can always return to a skipped passage.

## First implementation on the fork

In a phone `debugProd` build, open **Settings → Beta Features**, enable **Experimental English ad skipping**, then play any episode. Detection is layered, from cheapest to most expensive:

1. **Sponsor-labeled chapters.** Native chapters tagged as sponsors are skipped directly — with a 10-second Undo and per-session suppression — while still allowing transcript/ASR detection to catch unlabeled mid-rolls and DAI ads.
2. **Instant transcript, fingerprint, and show-notes pre-pass.** Show-notes timestamps plus a Pocket Casts transcript are matched in under a second and merged; this works for both streams and downloads. When `FingerprintTimingManager` anchors update, transcript intervals live-realign to the listener's copy and detected DAI insertion gaps (>= 15 s) trigger targeted window-only ASR instead of a full-episode decode.
3. **Parallel on-device Sherpa-ONNX ASR + Silero VAD v5.** A playhead-first GigaSpeech Zipformer INT8 pass (with Silero VAD v5 speech segmentation and anti-aliased 16 kHz resampling) transcribes downloaded audio in 4-minute overlapping chunks (15-second overlap, 60-second idle model unload, single low-priority worker in background) with VAD + adaptive silence boundary snapping. A `WorkManager` queue analyzes downloads under power/thermal checks, and a two-tier persistent `noBackupFilesDir/ad-skip-v6` cache stores both skip maps and compressed ASR transcripts.
4. **Optional BYO-key LLM classifier.** `LlmAdClassifier` classifies large (~480 utterance) silence-aligned transcript chunks in parallel — never audio — for DeepSeek, Gemini (`gemini-2.5-flash-lite` with `reasoning_effort="none"`), OpenAI (`gpt-4.1-nano` + reasoning-model compatibility), Groq, or a custom OpenAI-compatible HTTPS endpoint, snapping returned boundaries to acoustic silences and falling back to local `AdDetector` on failure without poisoning the LLM cache.

On top of these layers sit per-podcast `Inherit / Off / Suggest / Auto` overrides, seekbar ad markers, manual-seek suppression, and hands-free auto-skip with a 10-second Undo. The recognizer receives the episode audio locally. The pinned INT8 Zipformer and Silero VAD files download directly over HTTPS from Hugging Face (`csukuangfj/sherpa-onnx-zipformer-gigaspeech-2023-12-12`) and GitHub Releases (`k2-fsa/sherpa-onnx`) with Range resume and per-file SHA-256 verification.

Accuracy, battery cost and device playback are pending measurement.

## Why the audio copy matters

Two listeners can download the same episode UUID and hear different ads. Podsnap describes checking whether a transcript matches the listener's copy. Its Android listing also describes automatic skips for confident detections and a button for uncertain ones. These are documented product behaviors. The model and thresholds below are design choices for this fork. [Podsnap for iOS](https://apps.apple.com/tr/app/podsnap-podcast-player/id6813247970) · [Podsnap for Android](https://play.google.com/store/apps/details?id=com.maxschwaber.podskip)

Podcast Addict documents using extra duration to adjust the intro, outro or both. A 60-second duration difference alone cannot locate a mid-roll, and swapping two equal-length spots produces no difference at all. Keep Pocket Casts' existing user-configured intro and outro rules. Require evidence from the actual audio before proposing a new interval. [Podcast Addict release notes](https://podcastaddict.com/changelog/2024_12)

## Findings from other players and public implementations

| Reference | Documented behavior or inspected code | Decision for Pocket Casts |
| --- | --- | --- |
| [STFUAI on Google Play](https://play.google.com/store/apps/details?id=app.tw.stfuai_podcasts) | The listing describes playback-time skipping and a list of detected segments with their type and time range. | In the pilot, expose proposed intervals in the episode view. Let listeners jump to the start and hear what was marked, including after an automatic skip. |
| [Voy on Google Play](https://play.google.com/store/apps/details?id=com.voyagersoftware.voy) | The listing groups sponsor reads, other-show promos and station IDs under its skipping feature. | Give promos and station IDs separate labels in the evaluation set. Counting them as correct sponsor detections would overstate precision for the proposed default. |
| [Podcast Ad Cutter detector source](https://github.com/otonm/podcast-ad-cutter/blob/ef2ae74baea9ef63dc0feb67d3b2bba22a4f0cfa/components/ad_detector.py) | The detector gives the model numbered transcript segments and episode context. It maps selected indices back to measured times. | Give every ASR segment a stable index within one analysis run. Have the classifier return segment indices and scores. Validate indices before converting them to media offsets. Evaluate the effect of episode title and description on false positives in product reviews. |
| [MinusPod boundary refinement source](https://github.com/ttlequals0/MinusPod/blob/88aadf7666bd26a7e14b43e5c0d9beb42cc46d4c/src/ad_detector/silence_boundary_snap.py) | A separate function considers nearby pauses for an already detected edge. Stronger cue-based edges take precedence. | Compare speech boundaries alone with bounded pause refinement on the same labeled breaks. Reject refinements that cross retained speech. Include seamless host reads and ordinary pauses as controls. |

The Play entries describe user-facing behavior. The GitHub links pin the inspected Python implementations. Their Android latency, battery cost and accuracy on Pocket Casts episodes still require measurement.

## From download to skip map

1. After `DownloadEpisodeWorker` successfully finalizes a file, enqueue unique WorkManager analysis for an opted-in podcast. Enabling the feature also schedules the selected existing download. Give each completed download a local generation ID and invalidate it on replacement or deletion. Capture the ID when opening the playback source. A stream, Cast receiver, or independent Wear player has no matching local generation and gets ordinary playback.
2. Implement the worker and detector interface in `modules/services/repositories`. Decode the file to mono PCM in bounded chunks. An on-device speech recognizer supplies word or utterance timestamps in original media milliseconds. Classify overlapping passages with their neighboring sentences so a host reading a sponsor message can be distinguished from a host discussing that brand. Train or evaluate with editorial reviews, credits and sponsor mentions as hard negatives. Start with English sponsor reads and inserted commercials. Defer cross-promotions until their handling can be evaluated separately.
3. Map classified passages back to speech boundaries, merge overlapping evidence for the same break and discard invalid or out-of-duration intervals. Score classification and boundary certainty separately. A high ad score with an uncertain end cannot trigger an automatic skip. Use exact-copy ASR for the first version. The existing `TranscriptManager.loadTranscript(episodeUuid)` contract alone cannot establish that timestamps match the download.
4. Persist a parent analysis record (episode UUID, download generation, detector version, language and status) and child intervals (start inclusive, end exclusive, scores and category) in `modules/services/model`. Publish a complete result in one Room transaction conditional on the same generation still being active. Distinguish a successful empty map from pending or failed work. Add an exported schema and migration, cascade deletion, and give each generation/version one unique analysis record. A cancelled or stale worker cannot publish a partial map. Retain intervals locally and discard intermediate speech text.
5. Keep inference off the playback thread. Serialize inference jobs, checkpoint chunk progress against the generation/version, and yield under thermal or battery pressure. Offer model download with its size before enabling analysis. A missing model, unsupported language or failed analysis leaves playback available. Model selection and minimum device requirements depend on the measurements below.

## Playback contract

### Pocket Casts accounts and sync

Use the existing phone `debugProd` variant for personal use with a production account. The root Gradle configuration gives it the production API base URL (`https://api.pocketcasts.com`) and a `.debug` application ID suffix, so it can coexist with the Play Store app. The fork has its own app storage and asks the listener to sign in on first use. Plain `debug` targets staging and shares the fork's debug package ID.

Use the upstream email/password account screen, mobile login request, token refresh and sync services. Google sign-in has an additional configuration dependency: the phone UI checks the Google server client ID, which defaults to empty in the public build configuration. Treat email/password as the initial acceptance path for an account with those credentials.

Keep the detector independent of account state. Store audio analysis and skip markers locally. After a skip, let ordinary playback sync publish the position on the original episode timeline so another Pocket Casts client resumes at the same passage.

For device acceptance, sign in with an existing production account, verify a known subscription appears, play past a marked break, sync and confirm the position in another signed-in Pocket Casts client. Restart the fork and check session persistence. These are pending runtime checks.

### Automatic playback decisions

`PlaybackManager.onChaptersAvailable` currently observes position and issues chapter skips. Move its automatic chapter decision and the new ad decision behind one serialized playback decision point. Feed it the active source generation, playing state, position, seek origin, selected chapters, sleep boundary and cached intervals. Observe Room once per source change and keep ordered intervals in memory. On each tick:

- Let existing explicit chapter, end-of-episode and sleep actions take precedence. Defer an ad seek crossing an active sleep boundary. Re-evaluate after an existing action settles.
- For normal forward playback inside an eligible interval, seek once to its exclusive end using the manager's seek path. Immediately before dispatch, check the active source generation again. Hold a pending-seek token until completion, source change or failure. Suppress repeat attempts for that interval after a failure.
- An intentional seek into a marked interval allows listening through it. Undo returns to the actual pre-skip position and suppresses that interval for the rest of the playback session. Apply the suppression before seeking back. A late detection while playback is already inside a passage offers a button for that pass.
- Let the normal player completion path handle an interval ending at the media duration. Keep ad skips separately attributable from chapter skips and manual seeks. Resume and bookmark positions always use the source timeline.

## Controls and release sequence

Gate the feature with the existing `FeatureFlag` system. Provide Off, Suggest and Auto modes with a per-podcast override. Start with Off. The phone player exposes “Skip ad” in Suggest mode and for medium-confidence intervals in Auto mode. High-confidence automatic seeks expose “Undo skip.” Low-confidence passages play through. Use existing player state flows and localized strings. Model downloads and analysis status belong in settings so playback never waits for setup.

1. **Offline evaluation.** Compare timestamped on-device ASR plus a compact sequence classifier against a transcript keyword baseline on licensed, human-labeled audio. Hold out entire shows and ad creatives. Include same-GUID downloads with different ads, host-read transitions, music beds, uninterrupted editorial speech and ad-free episodes. Measure editorial seconds skipped per listening hour, automatic-skip precision, missed ad seconds and start/end errors. Measure model size, peak memory, battery and processing minutes per audio hour on a lower-end supported phone. Select the model and freeze thresholds on validation data before testing the holdout.
2. **Suggest-only pilot.** Ship download identity, cache, worker and manual skip behind the flag. Test upgrade from an existing database, deletion during inference, replacement with equal-length audio, process death and duplicate jobs. Verify timestamps on variable-bitrate files and across playback speeds. Use voluntary feedback to investigate inaccurate boundaries.
3. **Automatic skips.** Enable Auto only for validated languages and device profiles once an explicit editorial-loss budget and precision target are met on the holdout. Agree those numerical targets before the pilot. Regression-test Undo, manual rewind, chapter overlap, outro completion, sleep timers, queue advancement, Bluetooth controls, route switches and stale callbacks. Turning the flag off must disable decisions immediately.

Streaming needs a way to bind detections to the exact bytes the player buffered. Remote playback needs agreement on source identity and which device owns the seek. Treat both as subsequent designs.
