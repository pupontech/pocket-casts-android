"""Check the exported rank-128 INT8 graph against its saved PyTorch student."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from tokenizers import Tokenizer
from transformers import ModernBertConfig, ModernBertForTokenClassification

from compare_engines import (
    STUDENTS, ad_probs, file_info, load_corpora, or_session, prepare_tokens, read_json, window_feed, write_json,
)
from distill_dimensity1080 import FactorizedEmbedding, FastModernBertWrapper


def verification_feeds(model_path, config, corpus, scratch):
    episodes, cohorts, _, _ = load_corpora(corpus, scratch)
    tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    for index, (ident, labels) in enumerate(cohorts["independent-minusPod"].items()):
        ids, times, *_ = prepare_tokens(episodes[ident], tokenizer)
        length = (85, 512, 777, 1024)[index % 4] - 2
        assert len(ids) >= length
        pivot = int(np.argmin(np.abs(times - sum(labels.ads[0]) // 2))) if labels.ads else len(ids) // 2
        starts = (max(0, min(pivot - length // 2, len(ids) - length)), len(ids) // 3)
        for start in starts:
            if start + length > len(ids):
                continue
            yield window_feed(ids[start:start + length], config["cls_token_id"], config["sep_token_id"], False)


def verify(corpus, scratch, model_path):
    torch.set_num_threads(2)
    saved_config = read_json(model_path / "config.json")
    cfg = ModernBertConfig.from_pretrained(model_path / "hf_config", local_files_only=True)
    cfg._attn_implementation = "eager"
    student = ModernBertForTokenClassification(cfg)
    student.model.embeddings.tok_embeddings = FactorizedEmbedding(
        cfg.vocab_size, saved_config["emb_rank"], cfg.hidden_size, cfg.pad_token_id,
    )
    state = torch.load(model_path / "student_state.pt", weights_only=True, map_location="cpu")
    student.load_state_dict(state)
    student.eval()
    fast = FastModernBertWrapper(student, max_len=1024).eval()
    actual = model_path / "model_int8.onnx"
    onnx.checker.check_model(str(actual))
    int8 = or_session(actual, 2)
    if len(int8.get_inputs()) != 1 or int8.get_inputs()[0].name != "input_ids":
        raise AssertionError("Candidate does not match the app's single-input dynamic sequence contract")
    fp32_max = 0.0
    absolute = []
    probability_delta = []
    correct = correct_at_threshold = tokens = windows = 0
    with tempfile.TemporaryDirectory(dir=model_path) as temp:
        fp32_path = Path(temp) / "model_fp32.onnx"
        with torch.no_grad():
            torch.onnx.export(
                fast, (torch.full((1, 517), 100, dtype=torch.long),), str(fp32_path),
                input_names=["input_ids"], output_names=["logits"],
                dynamic_axes={"input_ids": {1: "sequence"}, "logits": {1: "sequence"}},
                opset_version=17, dynamo=False,
            )
        fp32 = or_session(fp32_path, 2)
        for feed in verification_feeds(model_path, saved_config, corpus, scratch):
            ids = torch.from_numpy(feed["input_ids"])
            with torch.no_grad():
                reference = student(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.numpy()
            float_logits = fp32.run(None, feed)[0]
            int8_logits = int8.run(None, feed)[0]
            assert reference.shape == float_logits.shape == int8_logits.shape and reference.shape[-1] == 3
            assert np.isfinite(int8_logits).all(), "INT8 output contains NaN or Inf"
            fp32_max = max(fp32_max, float(np.abs(reference - float_logits).max()))
            float_body, int8_body = float_logits[:, 1:-1], int8_logits[:, 1:-1]
            absolute.append(np.abs(float_body - int8_body).ravel())
            p_float, p_int8 = ad_probs(float_body), ad_probs(int8_body)
            probability_delta.append(np.abs(p_float - p_int8).ravel())
            correct += int(np.count_nonzero(np.argmax(float_body, axis=-1) == np.argmax(int8_body, axis=-1)))
            correct_at_threshold += int(np.count_nonzero((p_float >= .6) == (p_int8 >= .6)))
            tokens += p_float.size
            windows += 1
        del fp32
    probs = np.concatenate(probability_delta)
    result = {
        "windows": windows,
        "text_tokens": tokens,
        "fp32_max_logit_delta": fp32_max,
        "int8_logit_mae": float(np.concatenate(absolute).mean()),
        "int8_argmax_agreement": correct / tokens,
        "int8_threshold_0_6_agreement": correct_at_threshold / tokens,
        "int8_paid_probability_mae": float(probs.mean()),
        "int8_paid_probability_p95_abs_error": float(np.percentile(probs, 95)),
        "files": {name: file_info(model_path / name) for name in ("model_int8.onnx", "tokenizer.json", "config.json")},
    }
    result["passed"] = (
        fp32_max < 1e-4
        and result["int8_argmax_agreement"] >= .97
        and result["int8_threshold_0_6_agreement"] >= .97
        and result["int8_paid_probability_mae"] <= .025
    )
    metadata = read_json(model_path / "distill_metadata.json")
    for name, key in (
        ("model_int8.onnx", "int8_sha256"), ("tokenizer.json", "tokenizer_sha256"), ("config.json", "config_sha256"),
    ):
        assert result["files"][name]["sha256"] == metadata[key], f"Export hash mismatch for {name}"
    write_json(model_path / "onnx_equivalence.json", result)
    if not result["passed"]:
        raise AssertionError(f"Rank-128 export exceeded the equivalence tolerances: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path.home() / "pocket-casts-ad-corpus")
    parser.add_argument("--scratch", type=Path, default=Path.home() / ".t3" / "scratch")
    args = parser.parse_args()
    print(verify(args.corpus, args.scratch, args.corpus / "models" / STUDENTS[1]), flush=True)


if __name__ == "__main__":
    main()
