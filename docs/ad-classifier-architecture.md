# Offline Podcast Ad Classifier Architecture & Execution Plan

> **Status note:** This document captures the initial Tier-1/Tier-2 classifier design proposal. For the **current implemented models, 2-stage Hybrid Fast cascade (`Tiny → MiniLM-6L` + `SponsorSkipperNet v1.1`), MinusPod proxy, build flags, and verified benchmark results**, see [Ad-Skipping Models, Benchmarks & Build Options](ad-skipping-models.md).

Proposed design for adding a small, trained offline English ad classifier to `feature/local-ad-skipping`. The goal is to recover more paid-ad seconds than the current Kotlin rule engine (`AdDetector`) at the same editorial-loss budget, with lower latency and full offline privacy compared to the optional cloud `LlmAdClassifier`.

> **Fork & branch rules (`docs/fork-architecture-rules.md`):** Develop and commit all ad-classifier docs, scripts, and Android code on `feature/local-ad-skipping` first, then merge into `personal/daily-driver`. Keep private audio, corpora, and trained model artifacts outside the public `pupontech/pocket-casts-android` source fork.

---

## 1. Where the Classifier Fits

```mermaid
flowchart LR
    A[Downloaded audio] --> B[Zipformer or Parakeet + Silero VAD]
    B --> C[AdSpeechSegment + silenceRangesMs]
    T[Publisher transcript] --> C
    C --> U[Shared utterance builder]
    U --> S{AdTranscriptClassifier selector}
    S -->|Rules| R[AdDetector]
    S -->|Local ML| M[Linear Kotlin or ONNX scorer]
    S -->|Cloud opt-in| L[LlmAdClassifier]
    M --> D[Hysteresis decoder + silence snap]
    R --> E[Provenance-preserving merge]
    D --> E
    L --> E
    E --> F[Fingerprint timeline remap]
    F --> G[Suggest skip or Auto-eligible skip]
```

`AdSkipAnalysis` currently classifies completed transcripts in three places:
1. **Publisher transcripts** (`detectTranscriptAds` → `TranscriptClassificationCache`)
2. **Full downloaded audio ASR** (`performScan` → `AsrTranscriptCache` + `AdSkipCache`)
3. **Targeted DAI windows** (`scanDaiWindows` — currently uncached)

Route all three through one fork-owned `AdTranscriptClassifier` selector while preserving:
- Chapter and show-notes sponsor detection
- Fast partial-chunk `AdDetector` previews during live ASR (`onPartialSegments`)
- User-selected cloud `LlmAdClassifier` mode

**Rollout order:** Pilot on completed downloaded ASR transcripts first (shadow logging → `Suggest` UI), then enable publisher transcripts and DAI windows after validating reference-to-playback time mapping.

---

## 2. Dataset Schema, Labeling & Leak-Free Splits

Maintain a private, versioned corpus cleared for training and evaluation. Assistants (Codex/Antigravity) maintain the versioned Python scripts; Google Colab runs training/export against the private corpus and persists checkpoints to Drive/storage. The notebook must run standalone without any assistant account or cloud LLM key.

Store one JSONL record per audio copy (all timestamps are half-open `[start_ms, end_ms)` on that exact recording):

```json
{"schema":1,"show_id":"show-a","episode_id":"ep-7","audio_sha256":"<digest>","duration_ms":900000,"language":"en","audio_ref":"private/ep-7-audio","rights_ref":"corpus/permissions/7","transcript_source":"zipformer-small-v2","segments":[{"start_ms":10000,"end_ms":10600,"text":"Welcome"}],"silence_ranges_ms":[[29200,30000]],"reviewed_ranges":[[10000,70000]],"annotations":[{"start_ms":30000,"end_ms":60000,"label":"paid_ad","campaign_group":"campaign-2","review":"human"}]}
```

**Data integrity rules:**
- Reject out-of-range, reversed, or malformed intervals during manifest validation.
- An unmarked span counts as `editorial` **only** inside a `reviewed_ranges` interval.
- Label taxonomy: `paid_ad`, `house_promo`, `editorial`, `uncertain`. Only `paid_ad` qualifies for skipping; exclude `uncertain` from training loss.
- Include hard negatives: ad-free episodes, product reviews, casual brand mentions, sponsor thank-yous, music beds, and seamless host reads. Check ambiguous boundaries against audio.
- Multiple ASR outputs (e.g., Zipformer vs. Parakeet) for the same recording share annotations and split assignment. Note that `audio_sha256` identifies corpus integrity offline, whereas Android's `fastAdSkipFingerprint` hashes file size + first/mid/last 64 KB.

**Pilot sizing & leak-free splitting:**
- Start with **~30 full episodes across ≥10 shows** to surface alignment and labeling bugs, then expand holdout to reach target precision confidence intervals.
- Group connected components by `show_id`, duplicate audio, and shared `campaign_group` (including cross-show ad networks) **before** splitting into train / validation / test.
- If a ubiquitous ad creative connects most shows, exclude its overlapping examples from the holdout and log lost coverage rather than leaking shows across splits.
- Freeze the split manifest before window generation. Optional LLM teacher proposals may assist **training only** (tagged with source and audited for systematic bias); validation and test holdouts must be human-labeled independently of any detector.

---

## 3. Model Ladder & Colab Training Pipeline

Compare candidates on identical frozen transcripts and utterance boundaries:

| Tier | Candidate | Approx. Size | Android Runtime | Why Test It |
| --- | --- | --- | --- | --- |
| 0 (Baseline) | Current `AdDetector` rules & optional `LlmAdClassifier` | 0 MB | Existing Kotlin / HTTPS | Offline quality & speed floor; cloud ceiling |
| 1 (Linear) | Sparse word + n-gram + pause-cue logistic regression | ~0.5–2 MB | **Pure Kotlin (0 native delta)** | Tests whether a zero-dependency model beats rules without APK bloat |
| 2 (Tiny Neural) | Fine-tuned [`google/bert_uncased_L-2_H-128_A-2`](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) (3-class head) | ~4.5 MB INT8 | Separate ONNX Runtime (see §4) | Captures host-read phrasing and context under the 10 MB budget |
| 3 (Fallback) | Compact MiniLM (e.g., L6/L12) | ~15–33 MB INT8 | Separate ONNX Runtime | Only if Tiers 1 & 2 miss useful ads at matched editorial loss |

**Utterance framing & context window:**
- Reuse/extract the utterance grouping logic already in `LlmAdClassifier.kt` (`NumberedUtterance`: ~5–8 s target utterances split on ≥700 ms silences and sentence boundaries, capped at 40 words) so Python training and Kotlin inference use identical boundaries.
- Because the middle of a 60–90 s host-read ad often lacks sponsor keywords, make the surrounding context width a **tunable hyperparameter** (start at **±15–20 s** of adjacent text within the same contiguous transcript window, rather than hardcoding ±5 s).
- Encode `[target_utterance]` as sequence A and `[left_context] [SEP] [right_context]` as sequence B, capped at 128 tokens (testing 256 if needed), trimming outer context first. Optionally inject a lightweight `[PAUSE]` marker when `silence_ranges_ms` shows a ≥700 ms gap at an utterance boundary.
- Split overlong publisher cues at timed segment boundaries; flag single overlong spans as coarse decisions ineligible for Auto.

**Reproducible Colab workflow:**
- Keep all logic in versioned Python CLI scripts (`validate_manifest`, `replay_rules`, `train`, `select_thresholds`, `export_package`, `evaluate`) called from one thin Colab notebook.
- Log git SHA, corpus digest, base checkpoint revision, package versions, split manifest hash, seed, GPU (`nvidia-smi`), and wall-clock time. Checkpoint to Drive so preempted runs resume cleanly.
- Export neural winners as FP32 ONNX, quantize to INT8 ([ONNX quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)), and evaluate the **actual quantized INT8 artifact**.
- Emit one versioned inference package (same contract for linear or ONNX): model weights, tokenizer/vocabulary, normalization & truncation config, label order, tensor names/dtypes, validation-selected thresholds, decoder parameters, SHA-256 hashes, license notices, and **golden parity test vectors** (inputs → token IDs → probabilities → decoded intervals) verified in both Python and Kotlin unit tests.

---

## 4. Android Integration & Plumbing

### Runtime & APK size constraint
`modules/services/repositories/build.gradle.kts` currently uses `com.k2fsa.sherpa:sherpa-onnx-static-link-onnxruntime:2.0.3`. That AAR statically links ONNX Runtime *privately* inside Sherpa's JNI library and **does not expose `ai.onnxruntime.OrtSession` to Kotlin**.
- **Decision gate:** Ship Tier 1 (pure-Kotlin linear model, **0 native bytes**) if it meets listening-quality targets.
- Only if a neural model (Tier 2/3) delivers a clear, measured win over Tier 1 should we pay the native runtime cost—either adding `com.microsoft.onnxruntime:onnxruntime-android` (measuring per-ABI APK delta) or switching Sherpa-ONNX to a dynamic-linked ORT build so both share one `libonnxruntime.so`.

### Decoding & boundary refinement
- Scorer accepts chronological `AdSpeechSegment` + `silenceRangesMs` and returns per-utterance probabilities with source segment indices.
- A separate hysteresis decoder opens a candidate above a validation-selected `start_threshold`, extends across contiguous utterances above a lower `continue_threshold`, and flushes on transcript/window gaps.
- Reconcile overlapping windows by original timestamps, clamp to episode duration, and snap boundaries only to nearby `silenceRangesMs` or observed transitions. Publisher-transcript spans must pass through `AdSkipAnalysis.remapReferenceIntervals`; uncertain mappings never auto-skip.

### Auto-skip safety & interval provenance
- `AdSkipInterval(startMs, endMs, hasReturnCue)` currently drives Auto-skip in `AdSkipPlaybackController.onPositionUpdated` whenever `hasReturnCue == true` and podcast mode allows Auto.
- **Critical invariant:** A local classifier score must **never** set `hasReturnCue = true` during the Suggest pilot. Furthermore, `AdSkipInterval.union()` / `mergeAdSkipIntervals()` must not widen an Auto-eligible rules interval to cover an overlapping Suggest-only model span.
- Represent detections in a fork-owned result type carrying `provenance`, `confidence`, `timingConfidence`, and `playbackAction` (`SUGGEST_ONLY` vs `AUTO_ELIGIBLE`), preserving narrower Auto-eligible sub-bounds when merging with Suggest-only spans. Add unit tests covering overlap merges before exposing model output in the player.

### Caching, invalidation & lifecycle
- **Cache format bump:** `AdSkipCache` (`AdSkipAnalysis.kt`, `ad-skip-v6`) currently serializes fixed 17-byte records (`startMs`, `endMs`, `hasReturnCue`). Bump to a versioned binary format (`ad-skip-v7`, similar to `AsrTranscriptCache`) to persist provenance and `playbackAction`, including empty results.
- **Cache keys & ASR reuse:** Key classifications by media/transcript identity + ASR preset version + classifier package digest + decoder version. Retain `AsrTranscriptCache` across classifier changes so re-scoring skips ASR (consider raising `MAX_ASR_CACHE_ENTRIES` above 12 during on-device benchmarking).
- **Active-episode invalidation:** Generalize `AdSkipState.llmSignature` in `AdSkipPlaybackController.kt` to `classifierSignature` (mirroring `classifierIdentity()` in `TranscriptClassificationCache.kt`) so switching offline classifier versions immediately re-evaluates the loaded episode.
- **DAI windows:** `scanDaiWindows()` currently has no disk cache; add keyed caching once DAI windows are enabled for the new classifier.
- **Execution & delivery:** Load the classifier once per bounded scan on a worker thread, honoring cancellation and `AdSkipScanWorker`'s power-saver/thermal checks. Download packages to staging, verify pinned SHA-256 hashes, load and run the bundled golden vector before atomically swapping active versions, and keep the previous working version for rollback. Store fallback rule results under their true producer; never silently fall back to cloud when offline mode is selected.

---

## 5. Evaluation & Ship Gates

Evaluate every candidate on identical frozen transcripts, then benchmark end-to-end on the target Android phone across three modes: **supplied publisher transcripts**, **cached ASR**, and **cold ASR**.

| Dimension | Ship / Promotion Gate |
| --- | --- |
| **Listening quality (Suggest)** | At matched editorial seconds lost per listening hour, recover more paid-ad seconds than `AdDetector` rules on the show-grouped holdout. Report false skips on ad-free shows, break precision, ad-second recall, and median/p95 boundary error, paired by show. |
| **Auto-skip promotion** | Pilot stays in **Suggest**. Proposed Auto gate: ≥99% break precision and ≤1 editorial second lost per listening hour on an independent human-labeled holdout, with show-clustered uncertainty bounds. Insufficient holdout evidence keeps it in Suggest. |
| **Speed & battery** | Repeat cold and warm phone runs. Report time to first suggestion, median/p95 classifier latency, total scan minutes per audio hour, peak RSS memory, and energy per audio hour (include network latency for cloud baseline). |
| **Footprint** | Classifier download **≤10 MB** post-quantization. Report exact download size, per-ABI APK native delta (arm64-v8a + universal), and combined size with the active ASR preset. |

---

## 6. Phased Execution Plan

1. **Phase 0 — Branch & Contract Setup (`feature/local-ad-skipping`)**
   - Commit this plan on `feature/local-ad-skipping` and merge into `personal/daily-driver`.
   - Extract shared utterance builder (`NumberedUtterance` + pause-aware grouping) for parity between Kotlin and Python.
2. **Phase 1 — Corpus Manifest & Baseline Replay**
   - Build Python manifest validator + show/campaign-grouped splitter + evaluation harness.
   - Label the ~30-episode / ≥10-show pilot corpus (human-reviewed holdout).
   - Replay `AdDetector` rules (and optional cloud LLM) on frozen transcripts to establish exact baseline metrics.
3. **Phase 2 — Colab Training & Parity**
   - Train Tier 1 (linear n-gram + pause-cue) and Tier 2 (INT8 BERT-Tiny with tuned context window) on validation; freeze thresholds before touching the test holdout.
   - Export winning package with golden vectors and verify Python ↔ Kotlin numerical parity in JVM unit tests.
4. **Phase 3 — Android Integration & Suggest Pilot**
   - Add `AdTranscriptClassifier` selector, `ad-skip-v7` cache, `classifierSignature` invalidation, provenance-safe interval merging, and staged package verification/rollback.
   - Benchmark cold ASR, cached ASR, memory, battery, and APK delta on-device; run private Suggest pilot.
5. **Phase 4 — Decision Point**
   - Ship Tier 1 or Tier 2 in Suggest if it beats rules at acceptable footprint.
   - If cold ASR accounts for >85% of total wait and smaller/faster end-to-end scanning is still needed, use these benchmarks to scope a separate ASR distillation/student experiment (which requires paired audio + reference transcripts and joint WER + ad-boundary evaluation).
