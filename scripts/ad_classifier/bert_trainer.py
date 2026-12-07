"""Optional Colab training and ONNX export for Tier 2; heavy imports are lazy."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

MODEL_NAME = "google/bert_uncased_L-2_H-128_A-2"
LABELS = ("editorial", "house_promo", "paid_ad")


def build_context_text(segments: list[dict[str, Any]], start_ms: int, end_ms: int, *,
                       context_window_ms: int = 15000, silence_ranges_ms=(), max_tokens: int = 128,
                       use_pause: bool = True) -> str:
    """Build dependency-free target/context text, trimming the farthest context first.

    Token budgeting is deliberately whitespace based so this helper remains testable without a
    tokenizer; model tokenization still applies its own hard 128-token truncation at train time.
    """
    if context_window_ms < 0 or max_tokens < 1 or end_ms <= start_ms:
        raise ValueError("invalid context bounds or token budget")
    target = [s for s in segments if s["start_ms"] < end_ms and s["end_ms"] > start_ms]
    left = [s for s in segments if s["end_ms"] <= start_ms and start_ms - s["end_ms"] <= context_window_ms]
    right = [s for s in segments if s["start_ms"] >= end_ms and s["start_ms"] - end_ms <= context_window_ms]
    left_words = " ".join(s["text"] for s in left).split()
    target_words = " ".join(s["text"] for s in target).split()
    right_words = " ".join(s["text"] for s in right).split()
    left_pause = use_pause and any(b-a >= 700 and a <= start_ms <= b for a,b in silence_ranges_ms)
    right_pause = use_pause and any(b-a >= 700 and a <= end_ms <= b for a,b in silence_ranges_ms)
    # Reserve marker positions. Remove the farthest word from either outer edge first.
    while len(left_words) + len(target_words) + len(right_words) + 2 + left_pause + right_pause > max_tokens:
        if left_words and (not right_words or len(left_words) >= len(right_words)):
            left_words.pop(0)
        elif right_words:
            right_words.pop()
        else:
            target_words.pop()
    return f"{' '.join(left_words)}{' [PAUSE]' if left_pause else ''} [SEP] {' '.join(target_words)} [SEP] {'[PAUSE] ' if right_pause else ''}{' '.join(right_words)}".strip()


def _source_metadata(records, out, seed, resume_from, base_checkpoint, started, gpu_name):
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_sha = "unknown"
    corpus = "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in records)
    return {"git_sha": git_sha, "corpus_sha256": hashlib.sha256(corpus.encode()).hexdigest(),
            "base_checkpoint": base_checkpoint, "seed": seed, "gpu_name": gpu_name,
            "resume_from": str(resume_from) if resume_from else None, "elapsed_seconds": time.time()-started}


def _utterance_examples(records, *, context_window_ms=15000, use_pause=True, max_neg_ratio=6, seed=17):
    import random
    from .utterances import group_utterances

    positives = []
    negatives = []
    for rec in records:
        utterances = group_utterances(rec["segments"], rec.get("silence_ranges_ms", []))
        anns = rec["annotations"]
        reviewed = rec.get("reviewed_ranges", [])
        silences = rec.get("silence_ranges_ms", [])
        for u in utterances:
            overlapping = [a for a in anns if a["start_ms"] < u.end_ms and a["end_ms"] > u.start_ms]
            if any(a["label"] == "uncertain" for a in overlapping):
                continue
            labels = [a["label"] for a in overlapping if a["label"] in LABELS]
            if not labels:
                if not any(a <= u.start_ms and b >= u.end_ms for a, b in reviewed):
                    continue
                label_idx = 0
            else:
                label_name = max(set(labels), key=labels.count)
                label_idx = LABELS.index(label_name)
            text = build_context_text(
                rec["segments"],
                u.start_ms,
                u.end_ms,
                context_window_ms=context_window_ms,
                silence_ranges_ms=silences,
                use_pause=use_pause,
            )
            row = {"text": text, "label": label_idx, "episode_id": rec["episode_id"], "start_ms": u.start_ms, "end_ms": u.end_ms}
            if label_idx == 0:
                negatives.append(row)
            else:
                positives.append(row)
    if max_neg_ratio and positives and len(negatives) > len(positives) * max_neg_ratio:
        rng = random.Random(seed)
        negatives = rng.sample(negatives, len(positives) * max_neg_ratio)
    combined = positives + negatives
    random.Random(seed).shuffle(combined)
    return combined


def train_bert(train_records, val_records, output_dir, *, context_window_ms=15000, use_pause=True,
               resume_from=None, base_checkpoint=MODEL_NAME, epochs=4, batch_size=64,
               learning_rate=5e-5, seed=17):
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("BERT training requires optional packages: torch and transformers") from exc
    started = time.time(); out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        gpu_name = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    except Exception:
        gpu_name = str(device)

    tokenizer = AutoTokenizer.from_pretrained(base_checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(base_checkpoint, num_labels=len(LABELS))
    model.to(device)

    train_rows = _utterance_examples(train_records, context_window_ms=context_window_ms, use_pause=use_pause, max_neg_ratio=6, seed=seed)
    val_rows = _utterance_examples(val_records, context_window_ms=context_window_ms, use_pause=use_pause, max_neg_ratio=0, seed=seed)
    if not train_rows:
        raise ValueError("no labeled training utterances found")

    def make_loader(rows, shuffle):
        enc = tokenizer([r["text"] for r in rows], truncation=True, padding=True, max_length=128, return_tensors="pt")
        labels = torch.tensor([r["label"] for r in rows], dtype=torch.long)
        return DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"], labels), batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_rows, shuffle=True)
    val_loader = make_loader(val_rows, shuffle=False) if val_rows else None

    counts = [sum(1 for r in train_rows if r["label"] == c) for c in range(len(LABELS))]
    total_n = len(train_rows)
    active = sum(1 for c in counts if c > 0)
    class_weights = torch.tensor(
        [total_n / (active * c) if c > 0 else 0.0 for c in counts],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for input_ids, attention_mask, labels in train_loader:
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
        print(f"Epoch {epoch + 1}/{epochs} train_loss={total_loss / max(len(train_loader), 1):.4f}", flush=True)

    fp = out / "bert_fp32"
    model.cpu().eval()
    model.save_pretrained(fp)
    tokenizer.save_pretrained(fp)

    try:
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise RuntimeError("BERT ONNX export requires onnxruntime with quantization support") from exc

    sample = tokenizer("example podcast utterance", return_tensors="pt")
    torch.onnx.export(
        model,
        (sample["input_ids"], sample["attention_mask"]),
        str(out / "model_fp32.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "sequence"}, "attention_mask": {0: "batch", 1: "sequence"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(out / "model_fp32.onnx"), str(out / "model_int8.onnx"), weight_type=QuantType.QInt8)
    session = ort.InferenceSession(str(out / "model_int8.onnx"), providers=["CPUExecutionProvider"])
    correct = total = tp = fp_cnt = fn = 0
    for row in val_rows:
        encoded = tokenizer(row["text"], return_tensors="np", truncation=True, max_length=128)
        inputs = {name: encoded[name].astype("int64") for name in ("input_ids", "attention_mask") if name in {i.name for i in session.get_inputs()}}
        logits = session.run(None, inputs)[0][0]
        pred = int(logits.argmax())
        correct += int(pred == row["label"]); total += 1
        if pred == 2 and row["label"] == 2: tp += 1
        elif pred == 2 and row["label"] != 2: fp_cnt += 1
        elif pred != 2 and row["label"] == 2: fn += 1
    metadata = {
        "model_name": base_checkpoint,
        "context_window_ms": context_window_ms,
        "use_pause": use_pause,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "gpu_name": gpu_name,
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "python": platform.python_version(),
        "train_examples": len(train_rows),
        "train_class_counts": counts,
        "quantized_validation_accuracy": correct / total if total else None,
        "quantized_validation_examples": total,
        "quantized_val_paid_ad_precision": tp / (tp + fp_cnt) if (tp + fp_cnt) else None,
        "quantized_val_paid_ad_recall": tp / (tp + fn) if (tp + fn) else None,
        "int8_size_bytes": (out / "model_int8.onnx").stat().st_size,
        "fp32_size_bytes": (out / "model_fp32.onnx").stat().st_size,
    }
    metadata.update(_source_metadata(train_records + val_records, out, seed, resume_from, base_checkpoint, started, gpu_name))
    (out / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out
