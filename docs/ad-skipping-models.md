# Ad-Skipping Models, Benchmarks & Build Options

Hybrid Fast is the daily-driver build. This guide records the models it uses, the alternatives tested, and the Gradle flags for reproducing each build.

> **Privacy & upstreamability boundary:** Private training corpora, audio recordings, and `.onnx` model weights are kept outside the public `pupontech/pocket-casts-android` source fork. Build flags default to `false` so upstream and default CI builds require no external model downloads.

---

## 1. Hybrid Fast and optional MinusPod audio

The current recommended daily-driver build combines:

1. **Optional MinusPod Transparent Audio Proxy (Settings → Playback → Ad skipping):**
   - When configured with a self-hosted MinusPod server (`https://` anywhere, or `http://` on a LAN hostname or a private address, including a Tailscale IP) and feed key, Pocket Casts transparently resolves matched episodes to MinusPod's pre-cut ad-free audio for phone streams and downloads. Audio selection keeps the Pocket Casts episode identity. Resume points and bookmarks use the active audio timeline and can shift when switching between a cut stream and the publisher's audio.
   - Preserves the RSS enclosure MIME type and suppresses local ad detection while playing MinusPod audio.
   - On a phone, the player and Chapters tab use MinusPod's same-origin `<podcast:chapters>` JSON for an active MinusPod stream or a downloaded `.minuspod` file. Leave MinusPod's chapter mode on Auto to preserve usable publisher chapters and generate missing ones on the server. Only processed episodes with available chapter data show chapters.
   - Downloads cache chapter data alongside a file size and modification time check for offline use. Embedded ID3 chapters are a fallback during playback. If neither source is available, the cut recording has an empty chapter list.
   - Before streaming, undownloaded episodes show the publisher's chapters. Casting or falling back to publisher audio restores that list. Skips you select on MinusPod audio stay on this device, separate from synced publisher chapter selections.
   - Always fails open to original Pocket Casts audio on timeout, network failure, or unprocessed episodes (when "Only use processed episodes" is enabled).
2. **Hybrid Fast Local Pipeline (`-PsponsorHybridFast=true`, `61.36 MiB` total generated assets):**
   - **Episodes with transcripts (RSS / Pocket Casts transcripts, streamed or downloaded):** 2-stage distilled WordPiece INT8 cascade — `Fast-BERT-Tiny` (`4.26 MiB` scout) → `Fast-MiniLM-6L` (`21.83 MiB` verifier) with shared WordPiece tokenizer (`0.68 MiB`). Skips `~78%` of Stage-2 windows on typical podcasts, running **`~12×` faster on CPU** than standalone 7-layer ModernBERT while keeping `0/2` ad-free false positives.
   - **Downloaded episodes without transcripts:** `SponsorSkipperNet v1.1` (`34.59 MiB` — SenseVoice-Small INT8 encoder `28.85 MiB` + sponsor head `5.69 MiB`) runs directly on decoded audio with cooperative playback yielding. No Sherpa ASR download or API key required.
   - **Chapters & show-notes fast path:** Runs immediately (`< 0.5 s`) before any neural inference.

---

## 2. Build Flags & Bundled Asset Matrix

At most **one** of the four bundled neural model properties in [ad-skipping-models.gradle](../modules/services/repositories/ad-skipping-models.gradle) may be enabled per build. Add `-Parm64Only=true` (and `-PforkMinify=true` on `personal/daily-driver`) for a lean `arm64-v8a` phone APK.

| Build Property | Engine & Role | Generated Assets | When It Runs |
| :--- | :--- | ---: | :--- |
| **`-PsponsorHybridFast=true`** *(recommended)* | **Hybrid Fast:** `Fast-BERT-Tiny` → `Fast-MiniLM-6L` (text) + `SponsorSkipperNet v1.1` (audio) | `61.36 MiB` (`26.77` text + `34.59` audio) | Transcripts & streams use the 2-stage BERT/MiniLM cascade; downloaded episodes without a full transcript fall back directly to `SponsorSkipperNet v1.1`. |
| `-PsponsorSkipperV11=true` | **SponsorSkipperNet v1.1** (audio-only: SenseVoice-Small INT8 + sponsor head) | `34.59 MiB` | Downloaded audio only; bypasses transcript and ASR classification. |
| `-PsponsorSieveD1080=true` | **SponsorSieve D1080 v4** (7-layer ModernBERT INT8, H768) | `75.74 MiB` (`72.32 MiB` ONNX) | Classifies publisher transcripts and completed Sherpa ASR transcripts (requires on-device ASR download for no-transcript audio). |
| `-PsponsorSieveInt8=true` | **SponsorSieve Base INT8** (upstream 22-layer ModernBERT INT8, H768) | `147.08 MiB` (`143.66 MiB` ONNX) | Same transcript-classifier slot as D1080 using the full 22-layer teacher model. |
| *(none — default)* | **Sherpa-ONNX ASR** (`Zipformer Small` `29.26 MiB` or `Parakeet CTC 110M` `127.77 MiB` + Silero VAD v5) + **Rules (`AdDetector`)** or optional **BYO-key LLM (`LlmAdClassifier`)** | `0 MiB` bundled (ASR downloaded on demand over HTTPS with SHA-256 verification) | Works out of the box with zero external build assets; default used by upstream/CI validation. |

### Pinned Hybrid Fast Asset SHA-256 Digests

The preparation scripts verify these hashes before Gradle packages the assets.

| Asset Path in APK | Size (MiB) | SHA-256 |
| :--- | ---: | :--- |
| `assets/sponsorsieve-hybrid-fast/tiny/model_int8.onnx` | `4.26` | `04367aa47be3499b60b73133bc8b5dc5cfa086fc5cef92aa601ca80181cb3e15` |
| `assets/sponsorsieve-hybrid-fast/tiny/config.json` | `<0.01` | `a1d61994951da3c3b83ceb48187b0afc8b7cd42b5cc0ce1218d48c0ef8c966db` |
| `assets/sponsorsieve-hybrid-fast/minilm6l/model_int8.onnx` | `21.83` | `7406ec05876d588e624d2c2a4f17f22f1241ff66542eed3c85f5741d0a6bdba0` |
| `assets/sponsorsieve-hybrid-fast/minilm6l/config.json` | `<0.01` | `4b0357fb7beb59cd6df61b753838cebad44c9a7ed0e7f8b5525807c5fcca73b5` |
| `assets/sponsorsieve-hybrid-fast/tokenizer.json` | `0.68` | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |
| `assets/sponsorskipper-v1.1/sensevoice_encoder.onnx` | `28.85` | `c9e6e4eee9361bc2c1c03cd583c47e1380f4a17307ff7cb59f68a2c2f802b339` |
| `assets/sponsorskipper-v1.1/sponsor_head.onnx` | `5.69` | `84e585a8db24ff0dd588b953c66d3312619a9d9f54b1c6307ba0505854aa924f` |
| `assets/sponsorskipper-v1.1/sensevoice_cmvn.json` | `0.03` | `206ceba4aea86c3be877cb970350007146bc0e7b034fc6bdd77b7815e746e6ab` |
| `assets/sponsorskipper-v1.1/sponsor_head_meta.json` | `0.01` | `a4b90fd277534b158f1e0a41f570e3d7ad9ffdd6e9d7a4e5d7ace190cb2548b9` |

---

## 3. Text Classifier & 2-Stage Cascade Benchmark Results

### Evaluation Methodology & Measurement Limits

- **Independent comparison cohort:** `benchmark_comparison_20261208.json` records 15 episodes across 14 shows (20.42 audio hours, 58 labeled sponsor breaks, and two ad-free controls). The fast-model export does not include its episode manifest. Its figures describe that run, with cohort identity unverified from the export.
- **Timing hardware:** Desktop CPU (`12th Gen Intel Core i7-12700K`, `2` ONNX Runtime intra-op threads, measured in CPU seconds per audio hour).
- **On-device timing note:** Direct on-device timings for Dimensity 1080 and Snapdragon 7+ Gen 2 have **not yet been instrumented** in the benchmark JSONs; mobile wall-clock times scale roughly `~3–5×` slower than i7-12700K 2-thread CPU for Dimensity 1080 and `~1.5–3×` for Snapdragon 7+ Gen 2.
- **Metric note:** The SponsorSieve comparison suite (`benchmark_comparison_20261208.json`) records both Break P/R and IoU P/R (`cpu2_s_per_audio_hr`). The fast WordPiece distillation suite (`fast_bert_benchmark_20261208.json`) records Break P/R, Ad-sec Recall, Editorial loss (`s/hr`), Token F1, Ad-free FP, and Stage-2 window skip rate (`cpu_s_hr` / `total_cpu_s_hr`).

### Standalone Text Models (Desktop i7-12700K, 2 CPU threads)

| Model / Configuration | Architecture | ONNX (MiB) | CPU s/hr | Ad-sec Recall | Break P / R | IoU P / R | Editorial Loss (s/hr) | Ad-free FP | Token F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SponsorSieve Base INT8** (teacher) | ModernBERT 22L, H768 | `143.66` | `62.24` | `79.4%` | `67.2 / 77.6%` | `73.1 / 84.5%` | `26.94` | `0/2` | `0.866` |
| **SponsorSieve D1080 7L v4** (`512/coarse/.60/snap`) | ModernBERT 7L, H768 | `72.32` | `16.12` | `82.1%` | `72.7 / 82.8%` | `75.8 / 86.2%` | `23.48` | `0/2` | `0.885` |
| **SponsorSieve D1080 6L v3** (`512/coarse/.60/snap`) | ModernBERT 6L, H768 | `67.48` | `14.40` | `83.6%` | `72.7 / 82.8%` | `75.8 / 86.2%` | `31.20` | `0/2` | `0.888` |
| **SponsorSieve D1080 7L v5-r128** (`512/coarse/.60/snap`) | ModernBERT 7L, H768, rank-128 emb | `41.67` | `16.08` | `74.4%` | `76.3 / 77.6%` | `83.1 / 84.5%` | `13.56` | `0/2` | `0.852` |
| **Fast-MiniLM-6L v1** (`stride 448, th 0.35`) | MiniLM 6L, H384 (WordPiece) | `21.83` | `3.76` | `80.0%` | `68.6 / 82.8%` | — | `27.57` | `0/2` | `0.854` |
| **Fast-MiniLM-4L v1** (`stride 448, th 0.35`) | MiniLM 4L, H384 (WordPiece) | `18.35` | `2.37` | `74.7%` | `66.2 / 77.6%` | — | `24.82` | `0/2` | `0.828` |
| **Fast-BERT-Mini v1** (`stride 448, th 0.35`) | BERT 4L, H256 (WordPiece) | `10.78` | `1.41` | `68.1%` | `66.7 / 75.9%` | — | `27.13` | `0/2` | `0.776` |
| **Fast-BERT-Tiny v1** (`stride 448, th 0.35`) | BERT 2L, H128 (WordPiece) | `4.26` | `0.08` | `43.3%` | `76.2 / 55.2%` | — | `7.23` | `0/2` | `0.615` |
| **Tier 2 BERT-Tiny v2** *(earlier baseline)* | BERT 2L, H128 | `4.29` | `0.63` | `67.1%` | `21.4 / 67.2%` | `26.9 / 84.5%` | `233.61` | `2/2` | — |
| **Tier 1 Linear v1** *(earlier baseline)* | Sparse linear JSON (`0.39 MiB`) | `0.39` | `0.43` | `0.0%` | `N/A / 0.0%` | — | `0.00` | `0/2` | — |

### 2-Stage `Scout → Verifier` Cascades (Desktop i7-12700K, 2 CPU threads)

Stage 1 (`Fast-BERT-Tiny`, `Fast-BERT-Mini`, or `Fast-MiniLM-4L`) scans every window cheaply and only dispatches windows exceeding the scout probability threshold to Stage 2 (`Fast-MiniLM-6L` or `SponsorSieve 7L v4`):

| Cascade Configuration | Combined ONNX (MiB) | CPU s/hr | Stage-2 Skipped | Ad-sec Recall | Break P / R | Editorial Loss (s/hr) | Ad-free FP | Token F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Tiny → MiniLM-6L` (`pad 0s, sth 0.05, stride 448, th 0.40`)** *(shipped in Hybrid Fast)* | `26.09` | `0.91` | `78.1%` | `75.0%` | `73.0 / 79.3%` *(IoU)* | `21.10` | `0/2` | `0.843` |
| `Tiny → 7L v4` (`sth 0.05`, padded) | `76.58` | `4.93` | `55.9%` | `79.3%` | `74.2 / 79.3%` | `19.84` | `0/2` | `0.876` |
| `Tiny → 7L v4` (`sth 0.15`, padded) | `76.58` | `4.37` | `61.0%` | `78.9%` | `73.8 / 77.6%` | `19.84` | `0/2` | `0.874` |
| `Tiny → 7L v4` (`sth 0.25`, padded) | `76.58` | `3.65` | `67.6%` | `77.4%` | `73.8 / 77.6%` | `19.58` | `0/2` | `0.863` |
| `Mini → 7L v4` (`sth 0.05`, padded) | `83.10` | `6.60` | `54.7%` | `81.7%` | `73.4 / 81.0%` | `19.42` | `0/2` | `0.891` |
| `Mini → 7L v4` (`sth 0.25`, padded) | `83.10` | `5.71` | `62.8%` | `79.3%` | `74.2 / 79.3%` | `19.84` | `0/2` | `0.876` |
| `MiniLM-4L → 7L v4` (`sth 0.05`, padded) | `90.67` | `7.68` | `55.0%` | `81.7%` | `73.4 / 81.0%` | `19.42` | `0/2` | `0.892` |
| `MiniLM-4L → 7L v4` (`sth 0.25`, padded) | `90.67` | `6.76` | `63.4%` | `81.7%` | `73.4 / 81.0%` | `19.84` | `0/2` | `0.890` |

The 10-layer D1080 candidate has an 85.78 MiB INT8 graph. The earlier Tier 2 BERT-Tiny v1 graph is 4.29 MiB. The comparison report has no evaluation row for either candidate.

### Quantization Parity Notes

- **`Fast-BERT-Tiny / Mini / MiniLM-4L / MiniLM-6L` (QAT + INT8 ONNX):** Token threshold-`0.60` classification agreement between FP32 and INT8 is `99.76%–100.00%` with paid-probability MAE of `0.00159–0.00511`. Note that raw pre-sigmoid max-logit deltas on extreme negative tokens reach `1.53–3.96` (so strict raw-logit equivalence gates mark `passed: false` even though calibrated probability error is `< 0.006`).
- **`SponsorSieve D1080 7L v5-r128`:** Validated on 30 windows / 17,076 tokens — INT8 logit MAE `0.0995`, argmax agreement `99.78%`, threshold-`0.60` agreement `99.87%`, paid-probability MAE `0.0038`, p95 probability error `0.0245`.

### Why `Hybrid Fast` (`Tiny → MiniLM-6L` + `SponsorSkipperNet v1.1`) Won

- **Speed:** `0.91` desktop CPU s/hr (`~12×` faster than 7L v4 and `~68×` faster than 22L SponsorSieve INT8) — scans a 1-hour transcript in seconds on mid-range ARM phones.
- **Size:** Only `26.77 MiB` for the entire 2-stage text pipeline (`4.26 + 21.83 + 0.68 MiB`), leaving room to bundle `SponsorSkipperNet v1.1` (`34.59 MiB`) in a single `~127 MiB` R8-minified `arm64-v8a` APK with zero runtime ASR model downloads needed.
- **Accuracy & safety:** `0/2` ad-free false positives, `75.0%` ad-second recall, `79.3%` IoU break recall, and `73.0%` IoU precision, with live WordPiece + ONNX parity verified in [FastBertHybridParityTest.kt](../modules/services/repositories/src/test/java/au/com/shiftyjelly/pocketcasts/repositories/adskipping/sponsorsieve/FastBertHybridParityTest.kt).

---

## 4. Runtime Routing & Fallback Order

1. **MinusPod Transparent Proxy (if configured & matched):**
   - **Streaming:** `PlaybackManager.applyStreamOverride` delegates to `AdSkipPlaybackController.applyMinusPodStreamOverride`, swapping `overrideStreamUrl` + preserved RSS MIME type and suppressing original-timeline ad-skipping (`AdSkipScanSource.MINUS_POD`).
   - The resolver uses a ranged GET to check that audio is available. A missing match, rejected redirect, or unsuccessful transfer selects the publisher audio and its normal Hybrid Fast path. A MinusPod stream that fails with a media I/O error retries once on the publisher stream. A saved MinusPod file carries its source in the filename so offline playback skips publisher chapter and ad timestamps.
2. **Metadata Fast Path (non-MinusPod episodes):** Sponsor chapters + show-notes timestamps.
3. **Transcript Path (non-MinusPod streams & downloads with transcripts):**
   - `Hybrid Fast`: `FastBertHybridClassifier` (`Tiny → MiniLM-6L`).
   - `SponsorSieve D1080 / INT8`: `SponsorSieveClassifier` (ModernBERT).
   - Default build: `LlmAdClassifier` (if BYO-key enabled) or `AdDetector` (rules).
4. **No-Transcript Downloaded Audio Path:**
   - `Hybrid Fast` / `SponsorSkipperNet v1.1`: `SponsorSkipperAudio` (`SenseVoice-Small INT8` + sponsor head, 2 threads, cooperative yielding).
   - `SponsorSieve D1080 / INT8` / Default build: Sherpa-ONNX ASR (`Zipformer Small` or `Parakeet CTC 110M`) + Silero VAD v5 → active transcript classifier.

---

## 5. Setting up MinusPod on a phone

In **Settings ? Playback ? Ad skipping**, turn on **MinusPod ad-free audio**.
Enter the MinusPod feed server URL and its feed key, then tap **Test MinusPod connection**.
Use the same public URL that the server advertises in its modified OPML so the RSS and audio URLs stay on the configured origin.

Stream a matching episode that MinusPod has processed. The player status shows **MinusPod ? Ad-free audio**.
Turning on **Only expose processed episodes** on the MinusPod server keeps unfinished items out of its feeds. The app also checks the enclosure before using it.
This setting applies when opening a local phone stream or starting a new phone download. Existing downloaded files keep their source until you remove and download them again.

## 6. Building locally

For a clean Hybrid Fast build, point `--source-dir` to the model store containing
`fast-bert-tiny-v1/` and `fast-minilm-6l-v1/`. The Tiny and MiniLM directories each
supply `model_int8.onnx` and `config.json`. The MiniLM directory also supplies the shared
`tokenizer.json`. The SponsorSkipper preparation script fetches its pinned assets on
first use, or accepts a separate source directory with those four files.

```bash
# 1. Stage verified Hybrid Fast + SponsorSkipperNet v1.1 assets from local model store
python scripts/sponsorsieve/prepare_models.py --variant hybrid-fast --source-dir /path/to/model-store
python scripts/sponsorskipper/prepare_models.py

# 2. Run unit & live ONNX parity tests
./gradlew :modules:services:repositories:testDebugUnitTest \
  -PsponsorHybridFast=true \
  --tests "au.com.shiftyjelly.pocketcasts.repositories.adskipping.*"

# 3. Build R8-minified arm64-v8a Hybrid Fast APK (on personal/daily-driver)
./gradlew :app:assembleDebugProd \
  -PsponsorHybridFast=true \
  -PforkMinify=true \
  -PforkSplitArm64=false \
  -Parm64Only=true
```
