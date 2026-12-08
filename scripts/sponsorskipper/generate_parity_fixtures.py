"""Generate reference fixtures using a checkout of pinned SponsorSkipperNet v1.3.0 (model v1.1)."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("reference", args.upstream / "inference/predict.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    root = Path(__file__).resolve().parents[2]
    target = root / "modules/services/repositories/src/test/resources/sponsorskipper"
    target.mkdir(parents=True, exist_ok=True)
    state = 7
    samples = []
    for _ in range(12345):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        samples.append(np.float32(np.float32((state >> 8) - 8388608) / np.float32(8388608)) * np.float32(0.1))
    samples = np.asarray(samples, dtype=np.float32)
    fb = ref.compute_kaldi_fbank_np(samples)
    means, scales = ref.load_cmvn_json(args.upstream / "weights/sensevoice_cmvn.json")
    lfr = ref.apply_cmvn_np(ref.apply_lfr_np(fb), means, scales)
    ac = np.zeros((4, 8), dtype=np.float32)
    ref.compute_acoustic_boundary_features_slice_np(samples, fb, 0, 0, len(samples) / 16000, ac, np.zeros(4))
    for name, values in {"samples": samples, "fbank": fb, "lfr": lfr, "acoustic": ac[:3], "means": means, "scales": scales}.items():
        values.astype("<f4").tofile(target / f"{name}.f32")

    rng = np.random.default_rng(713)
    cases = []
    for case in range(24):
        steps = 360
        frames = np.full((steps, 5), 0.01, dtype=np.float32)
        boundary = np.zeros((steps, 5, 2), dtype=np.float32)
        offsets = np.zeros_like(boundary)
        video = np.array([0.95, 0.01, 0.01, 0.01, 0.01], dtype=np.float32)
        spans = [(16, 130), (138, 220)] if case % 3 else [(2, 3), (230, 359)]
        for s, e in spans:
            frames[s:e, 0] = rng.uniform(0.86, 0.99, e - s)
            for i in range(s, e):
                offsets[i, 0] = [(i + 0.5 - s) * 0.25, (e - i - 0.5) * 0.25]
            if case % 4:
                boundary[s, 0, 0] = 0.35 if case % 4 == 1 else 0.9
                boundary[e - 1, 0, 1] = 0.35 if case % 4 == 1 else 0.9
        if case == 0:
            video[0] = 0.1
        expected = [s for s in ref.decode_segments_np(frames, boundary, video, offsets, sponsor_threshold=0.85) if s["category"] == "sponsor"]
        cases.append({"frames": frames.reshape(-1).tolist(), "boundaries": boundary.reshape(-1).tolist(), "offsets": offsets.reshape(-1).tolist(), "video": video.tolist(), "duration": steps * 0.25, "expected": expected})
    (target / "decoder.json").write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
    print(f"Generated feature vectors and {len(cases)} decoder cases from upstream at {target}")


if __name__ == "__main__":
    main()
