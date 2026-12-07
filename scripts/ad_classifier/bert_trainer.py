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


def train_bert(train_records, val_records, output_dir, *, context_window_ms=15000, use_pause=True,
               resume_from=None, base_checkpoint=MODEL_NAME, epochs=3, batch_size=16,
               learning_rate=2e-5, seed=17):
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
        from datasets import Dataset
    except ImportError as exc:
        raise RuntimeError("BERT training requires optional packages: torch, transformers, and datasets") from exc
    started = time.time(); out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    try:
        gpu_name = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    except Exception:
        gpu_name = "unavailable"
    tokenizer = AutoTokenizer.from_pretrained(base_checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(base_checkpoint, num_labels=len(LABELS))
    def examples(records):
        rows=[]
        for rec in records:
            for ann in rec["annotations"]:
                if ann["label"] not in LABELS: continue
                text = build_context_text(rec["segments"], ann["start_ms"], ann["end_ms"],
                    context_window_ms=context_window_ms, silence_ranges_ms=rec.get("silence_ranges_ms", []), use_pause=use_pause)
                rows.append({"text":text,"label":LABELS.index(ann["label"])})
        return rows
    def dataset(records):
        data=Dataset.from_list(examples(records))
        return data.map(lambda x: tokenizer(x["text"],truncation=True,max_length=128),batched=True)
    checkpoint_dir = out / "checkpoints"
    actual_resume = resume_from or (str(max(checkpoint_dir.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit('-',1)[-1])) if checkpoint_dir.exists() and list(checkpoint_dir.glob("checkpoint-*")) else "") or None)
    args=TrainingArguments(output_dir=str(checkpoint_dir),num_train_epochs=epochs,per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,learning_rate=learning_rate,seed=seed,save_strategy="epoch",eval_strategy="epoch",
        load_best_model_at_end=True,logging_steps=25,report_to=[])
    trainer=Trainer(model=model,args=args,train_dataset=dataset(train_records),eval_dataset=dataset(val_records),tokenizer=tokenizer)
    trainer.train(resume_from_checkpoint=actual_resume)
    fp=out/"bert_fp32"; trainer.save_model(fp); tokenizer.save_pretrained(fp)
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError as exc:
        raise RuntimeError("BERT ONNX export requires onnxruntime with quantization support") from exc
    sample=tokenizer("example podcast utterance",return_tensors="pt")
    torch.onnx.export(model,(sample["input_ids"],sample["attention_mask"]),str(out/"model_fp32.onnx"),input_names=["input_ids","attention_mask"],output_names=["logits"],dynamic_axes={"input_ids":{0:"batch",1:"sequence"},"attention_mask":{0:"batch",1:"sequence"}},opset_version=17)
    quantize_dynamic(str(out/"model_fp32.onnx"),str(out/"model_int8.onnx"),weight_type=QuantType.QInt8)
    session=ort.InferenceSession(str(out/"model_int8.onnx"),providers=["CPUExecutionProvider"])
    correct=total=0
    for row in examples(val_records):
        encoded=tokenizer(row["text"],return_tensors="np",truncation=True,max_length=128)
        inputs={name:encoded[name] for name in ("input_ids","attention_mask") if name in {i.name for i in session.get_inputs()}}
        logits=session.run(None,inputs)[0][0]; correct += int(int(logits.argmax()) == row["label"]); total += 1
    metadata={"model_name":base_checkpoint,"context_window_ms":context_window_ms,"use_pause":use_pause,"seed":seed,"epochs":epochs,
        "batch_size":batch_size,"learning_rate":learning_rate,"gpu_name":gpu_name,"torch":torch.__version__,"onnxruntime":ort.__version__,
        "python":platform.python_version(),"quantized_validation_accuracy":correct/total if total else None,"quantized_validation_examples":total}
    metadata.update(_source_metadata(train_records+val_records,out,seed,actual_resume,base_checkpoint,started,gpu_name))
    (out/"training_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return out
