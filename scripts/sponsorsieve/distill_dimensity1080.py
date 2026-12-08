"""Distill & optimize SponsorSieve into a compact Dimensity 1080 student on RTX 5060 Ti.

Pipeline (v3 — Dimensity 1080 Ultra-Compact):
1. Load Boazcohen/sponsorsieve (22-layer ModernBERT FP32 teacher) on CUDA (bf16).
2. Load/extract teacher windows across the user's 167 podcast episodes (171.8 hrs), strictly
   split by show_id (zero overlap with MinusPod's 15 human-verified test episodes), blended
   with human-reviewed labels from holdout_review.json.
3. Initialize a layer-pruned ModernBERT student (6L / 7L / 8L / 10L) copying exact matching
   full-attention (RoPE theta=160k) and sliding-attention (RoPE theta=10k) layers from the
   teacher, optionally compressing the 38.7M-param token embedding table via truncated SVD
   factorization (50368 x rank -> rank x 768).
4. Train with:
   - Online bf16 teacher supervision: token-level KL distillation + +/-25-token boundary
     transition weighting + embedding output alignment + intermediate hidden-state cosine
     alignment at every full-attention layer.
   - Multi-scale window training (512-token + 1024-token + random short crops) so inference
     stays crisp at both W=512 and W=1024.
   - Mid-training hard-negative mining strictly on the training shows to suppress false skips.
   - Human-review cross-entropy anchor.
5. Export via FastModernBertWrapper:
   - Exact block-sliding local attention (block=64, 3B=192 keys -> 5.3x less local attention
     compute & memory bandwidth, mathematically identical to eager sliding attention).
   - Mask-free single-batch full attention (eliminates redundant [1,12,L,L] zero-mask Adds).
   - Shared precomputed RoPE cos/sin tables (eliminates per-layer trig ops).
   - Dynamic QInt8 quantization (including factorized embeddings) + ONNX equivalence check.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import ModernBertForTokenClassification

LAYER_MAPS = {
    6: [0, 2, 5, 9, 14, 21],                 # full: 0,3,5 | sliding: 1,2,4
    7: [0, 2, 5, 9, 13, 17, 21],             # full: 0,3,6 | sliding: 1,2,4,5
    8: [0, 2, 4, 9, 11, 14, 17, 21],         # full: 0,3,7 | sliding: 1,2,4,5,6
    10: [0, 2, 4, 6, 8, 11, 12, 16, 19, 21], # full: 0,3,6,9 | sliding: 1,2,4,5,7,8
}


class FactorizedEmbedding(nn.Module):
    """ALBERT-style SVD-factorized token embedding: [V, R] -> [R, H]."""

    def __init__(self, num_embeddings: int, rank: int, embedding_dim: int, padding_idx: int | None = None):
        super().__init__()
        self.embed = nn.Embedding(num_embeddings, rank, padding_idx=padding_idx)
        self.proj = nn.Linear(rank, embedding_dim, bias=False)

    @classmethod
    def from_embedding(cls, src: nn.Embedding, rank: int) -> "FactorizedEmbedding":
        w = src.weight.detach().float()  # [V, H]
        # Economy SVD: W = U @ diag(S) @ Vh
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        sqrt_s = torch.sqrt(s[:rank].clamp_min(1e-8))
        e_w = u[:, :rank] * sqrt_s.unsqueeze(0)          # [V, R]
        p_w = (sqrt_s.unsqueeze(1) * vh[:rank, :]).T     # [H, R] for nn.Linear(R, H)
        mod = cls(src.num_embeddings, rank, src.embedding_dim, padding_idx=src.padding_idx)
        with torch.no_grad():
            mod.embed.weight.copy_(e_w.to(src.weight.dtype))
            mod.proj.weight.copy_(p_w.to(src.weight.dtype))
            if src.padding_idx is not None:
                mod.embed.weight[src.padding_idx].zero_()
        return mod

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.proj(self.embed(input_ids))


class FastModernBertWrapper(nn.Module):
    """Exact single-batch ONNX export wrapper with block-sliding local attention and shared RoPE."""

    def __init__(self, hf_model: ModernBertForTokenClassification, max_len: int = 1024):
        super().__init__()
        self.cfg = hf_model.config
        self.embeddings = hf_model.model.embeddings
        self.layers = hf_model.model.layers
        self.final_norm = hf_model.model.final_norm
        self.head = hf_model.head
        self.classifier = hf_model.classifier
        self.num_heads = self.cfg.num_attention_heads
        self.head_dim = self.cfg.hidden_size // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.block_size = self.cfg.local_attention // 2  # 64

        pos = torch.arange(max_len, dtype=torch.long).unsqueeze(0)
        dummy = torch.zeros(1, max_len, self.cfg.hidden_size)
        with torch.no_grad():
            cos_full, sin_full = hf_model.model.rotary_emb(dummy, pos, layer_type="full_attention")
            cos_local, sin_local = hf_model.model.rotary_emb(dummy, pos, layer_type="sliding_attention")
        self.register_buffer("cos_full", cos_full.squeeze(0).unsqueeze(0).unsqueeze(0))
        self.register_buffer("sin_full", sin_full.squeeze(0).unsqueeze(0).unsqueeze(0))
        self.register_buffer("cos_local", cos_local.squeeze(0).unsqueeze(0).unsqueeze(0))
        self.register_buffer("sin_local", sin_local.squeeze(0).unsqueeze(0).unsqueeze(0))

        b = self.block_size
        q_idx = torch.arange(b).unsqueeze(1) + b
        k_idx = torch.arange(3 * b).unsqueeze(0)
        band_invalid = (k_idx - q_idx).abs() > b
        band_mask = torch.where(band_invalid, torch.tensor(-1e4), torch.tensor(0.0))
        self.register_buffer("band_mask", band_mask.view(1, 1, 1, b, 3 * b))

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def apply_rope(self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        return (q * cos) + (self.rotate_half(q) * sin), (k * cos) + (self.rotate_half(k) * sin)

    def local_block_attn(self, q, k, v, seq_len, l_pad, n_blocks, pad_r, key_mask):
        h, d, b = self.num_heads, self.head_dim, self.block_size
        q_p = F.pad(q, (0, 0, 0, pad_r))
        k_ext = F.pad(k, (0, 0, b, pad_r + b))
        v_ext = F.pad(v, (0, 0, b, pad_r + b))

        k_prev = k_ext[:, :, 0:l_pad, :].view(1, h, n_blocks, b, d)
        k_curr = k_ext[:, :, b : b + l_pad, :].view(1, h, n_blocks, b, d)
        k_next = k_ext[:, :, 2 * b : 2 * b + l_pad, :].view(1, h, n_blocks, b, d)
        k_win = torch.cat([k_prev, k_curr, k_next], dim=3)

        v_prev = v_ext[:, :, 0:l_pad, :].view(1, h, n_blocks, b, d)
        v_curr = v_ext[:, :, b : b + l_pad, :].view(1, h, n_blocks, b, d)
        v_next = v_ext[:, :, 2 * b : 2 * b + l_pad, :].view(1, h, n_blocks, b, d)
        v_win = torch.cat([v_prev, v_curr, v_next], dim=3)

        q_blk = q_p.view(1, h, n_blocks, b, d)
        scores = torch.matmul(q_blk, k_win.transpose(-1, -2)) * self.scale
        scores = scores + key_mask
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v_win)
        return out.view(1, h, l_pad, d)[:, :, :seq_len, :]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        b = self.block_size
        pad_r = (b - (seq_len % b)) % b
        l_pad = seq_len + pad_r
        n_blocks = l_pad // b

        pos = torch.arange(l_pad, device=input_ids.device)
        valid_tok = (pos < seq_len).to(torch.float32)
        valid_ext = F.pad(valid_tok, (b, b), value=0.0)
        m_prev = valid_ext[0:l_pad].view(1, 1, n_blocks, 1, b)
        m_curr = valid_ext[b : b + l_pad].view(1, 1, n_blocks, 1, b)
        m_next = valid_ext[2 * b : 2 * b + l_pad].view(1, 1, n_blocks, 1, b)
        valid_win = torch.cat([m_prev, m_curr, m_next], dim=4)
        key_mask = self.band_mask + (1.0 - valid_win) * (-1e4)

        h = self.embeddings(input_ids)
        cos_f = self.cos_full[:, :, :seq_len, :]
        sin_f = self.sin_full[:, :, :seq_len, :]
        cos_l = self.cos_local[:, :, :seq_len, :]
        sin_l = self.sin_local[:, :, :seq_len, :]

        for idx, layer in enumerate(self.layers):
            residual = h
            x = layer.attn_norm(h)
            qkv = layer.attn.Wqkv(x).view(1, seq_len, 3, self.num_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            if self.cfg.layer_types[idx] == "full_attention":
                q, k = self.apply_rope(q, k, cos_f, sin_f)
                scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
                probs = F.softmax(scores, dim=-1)
                attn_out = torch.matmul(probs, v)
            else:
                q, k = self.apply_rope(q, k, cos_l, sin_l)
                attn_out = self.local_block_attn(q, k, v, seq_len, l_pad, n_blocks, pad_r, key_mask)
            attn_out = attn_out.transpose(1, 2).reshape(1, seq_len, self.cfg.hidden_size)
            h = residual + layer.attn.Wo(attn_out)
            h = h + layer.mlp(layer.mlp_norm(h))

        h = self.final_norm(h)
        h = self.head(h)
        return self.classifier(h)


def build_utterances(segments: list[dict], silences: list[list[int]]) -> list[dict]:
    """Exact port of Kotlin AdUtteranceBuilder.build."""
    ordered = sorted(
        [s for s in segments if s["start_ms"] >= 0 and s["end_ms"] > s["start_ms"] and s["text"].strip()],
        key=lambda s: (s["start_ms"], s["end_ms"]),
    )
    if not ordered:
        return []
    sils = sorted([r for r in silences if r[1] - r[0] >= 700], key=lambda r: r[0])

    def has_silence_between(prev_end: int, next_start: int) -> bool:
        lo, hi = 0, len(sils)
        while lo < hi:
            mid = (lo + hi) // 2
            if sils[mid][1] < prev_end:
                lo = mid + 1
            else:
                hi = mid
        return lo < len(sils) and sils[lo][0] <= next_start

    utts = []
    start_ms = ordered[0]["start_ms"]
    end_ms = ordered[0]["end_ms"]
    words = []
    for seg in ordered:
        t = seg["text"].strip()
        if not t:
            continue
        if words:
            elapsed = seg["start_ms"] - start_ms
            gap = seg["start_ms"] - end_ms
            has_sil = gap >= 700 or has_silence_between(end_ms, seg["start_ms"])
            ends_sent = words[-1].endswith((".", "?", "!"))
            if elapsed >= 8000 or len(words) >= 40 or (has_sil and elapsed >= 2000) or (ends_sent and elapsed >= 5000):
                utts.append({"start_ms": start_ms, "end_ms": end_ms, "text": " ".join(words)})
                start_ms = seg["start_ms"]
                end_ms = seg["end_ms"]
                words = []
        else:
            start_ms = seg["start_ms"]
            end_ms = seg["end_ms"]
        words.append(t)
        end_ms = max(end_ms, seg["end_ms"])
    if words:
        utts.append({"start_ms": start_ms, "end_ms": end_ms, "text": " ".join(words)})
    return utts


def window_starts(n: int, body: int, stride: int) -> list[int]:
    if n <= body:
        return [0]
    starts = list(range(0, n - body, stride))
    starts.append(n - body)
    return starts


def build_asr_noise_maps(tokenizer_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Precompute fast token-ID maps for ASR-style lowercase + punctuation stripping."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    vocab = tok.get_vocab()
    vocab_size = max(vocab.values()) + 1
    punct_mask = np.zeros(vocab_size, dtype=bool)
    lower_map = np.arange(vocab_size, dtype=np.int32)
    punct_chars = set(".,!?;:\"'()-–—…[]")
    for token_str, tid in vocab.items():
        stripped = token_str.replace("Ġ", "").replace("Ċ", "").strip()
        if stripped and all(ch in punct_chars for ch in stripped):
            punct_mask[tid] = True
        low_str = token_str.lower()
        if low_str != token_str and low_str in vocab:
            lower_map[tid] = vocab[low_str]
    return punct_mask, lower_map


class QatLinearWrapper(nn.Module):
    """Temporary STE symmetric per-tensor INT8 fake-quantization wrapper matching ORT QInt8."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.linear.weight
        scale = w.detach().abs().amax().clamp_min(1e-8) / 127.0
        w_q = torch.clamp(torch.round(w / scale), -128.0, 127.0) * scale
        w_ste = w + (w_q - w).detach()
        return F.linear(x, w_ste, self.linear.bias)


def enable_linear_qat(module: nn.Module) -> None:
    """Wrap all nn.Linear submodules with STE symmetric QInt8 weight fake quantization."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, QatLinearWrapper(child))
        elif not isinstance(child, QatLinearWrapper):
            enable_linear_qat(child)


def disable_linear_qat(module: nn.Module) -> None:
    """Unwrap QatLinearWrapper back to plain nn.Linear before ONNX export."""
    for name, child in list(module.named_children()):
        if isinstance(child, QatLinearWrapper):
            setattr(module, name, child.linear)
        else:
            disable_linear_qat(child)


def prepare_teacher_dataset(
    teacher_dir: Path,
    corpus_jsonl: Path,
    holdout_review_path: Path,
    cache_path: Path,
    extra_corpora: list[Path] | None = None,
    window_size: int = 1024,
    stride: int = 512,
    batch_size: int = 16,
) -> dict:
    if cache_path.is_file():
        print(f"Loading cached teacher windows from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(teacher_dir / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    cfg = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    cls_id = int(cfg["cls_token_id"])
    sep_id = int(cfg["sep_token_id"])
    pad_id = int(cfg["pad_token_id"])

    review_by_ep: dict[str, list[dict]] = {}
    if holdout_review_path.is_file():
        for item in json.loads(holdout_review_path.read_text(encoding="utf-8")):
            if item.get("human_label") in ("paid_ad", "editorial", "house_promo"):
                review_by_ep.setdefault(item["episode_id"], []).append(item)

    label_to_id = {"editorial": 0, "paid_ad": 1, "house_promo": 2}
    corpus_paths = [corpus_jsonl] + [p for p in (extra_corpora or []) if p.is_file()]
    raw_windows = []
    seen_eps = set()
    primary_shows = set()
    chapter_gt_tokens = 0
    body = window_size - 2
    for c_idx, c_path in enumerate(corpus_paths):
        for line in c_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            ep_id = rec["episode_id"]
            if ep_id in seen_eps:
                continue
            seen_eps.add(ep_id)
            show_id = rec.get("show_id", ep_id)
            if c_idx == 0:
                primary_shows.add(show_id)
            utts = build_utterances(rec.get("segments", []), rec.get("silence_ranges_ms", []))
            if not utts:
                continue
            ep_reviews = review_by_ep.get(ep_id, [])
            sponsor_chaps = rec.get("sponsor_chapters_ms", [])
            ids, hard_labels = [], []
            for u in utts:
                t_ids = tok.encode(" " + u["text"].strip(), add_special_tokens=False).ids
                if not t_ids:
                    continue
                ov_label = -1
                for rev in ep_reviews:
                    if rev["start_ms"] < u["end_ms"] and rev["end_ms"] > u["start_ms"]:
                        ov_label = label_to_id[rev["human_label"]]
                        break
                if ov_label < 0 and sponsor_chaps:
                    # Only anchor utterances mostly inside a publisher-labeled sponsor chapter
                    u_mid = (u["start_ms"] + u["end_ms"]) // 2
                    for ch_s, ch_e in sponsor_chaps:
                        if ch_s <= u_mid <= ch_e:
                            ov_label = 1
                            chapter_gt_tokens += len(t_ids)
                            break
                ids.extend(t_ids)
                hard_labels.extend([ov_label] * len(t_ids))
            if len(ids) < 16:
                continue
            for s in window_starts(len(ids), body, stride):
                raw_windows.append(
                    (show_id, ep_id, [cls_id] + ids[s : s + body] + [sep_id], [-1] + hard_labels[s : s + body] + [-1])
                )

    print(
        f"Prepared {len(raw_windows)} windows across {len(seen_eps)} episodes "
        f"({chapter_gt_tokens} chapter-GT tokens) in {time.perf_counter() - t0:.1f}s. Running 22L SDPA teacher...",
        flush=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = ModernBertForTokenClassification.from_pretrained(
        str(teacher_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()

    order = sorted(range(len(raw_windows)), key=lambda i: len(raw_windows[i][2]))
    teacher_logits_list: list[np.ndarray | None] = [None] * len(raw_windows)
    ad_token_counts = [0] * len(raw_windows)

    t1 = time.perf_counter()
    with torch.no_grad():
        for b0 in range(0, len(order), batch_size):
            batch_idx = order[b0 : b0 + batch_size]
            max_len = max(len(raw_windows[i][2]) for i in batch_idx)
            inp = torch.full((len(batch_idx), max_len), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch_idx), max_len), dtype=torch.long, device=device)
            for row_i, idx in enumerate(batch_idx):
                seq = raw_windows[idx][2]
                inp[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask[row_i, : len(seq)] = 1
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = teacher(input_ids=inp, attention_mask=mask).logits
            logits_fp16 = logits.to(torch.float16).cpu().numpy()
            probs_ad = torch.softmax(logits.float(), dim=-1)[:, :, 1].cpu().numpy()
            for row_i, idx in enumerate(batch_idx):
                seq_len = len(raw_windows[idx][2])
                teacher_logits_list[idx] = logits_fp16[row_i, :seq_len].copy()
                ad_token_counts[idx] = int((probs_ad[row_i, 1 : seq_len - 1] >= 0.30).sum())
            if (b0 // batch_size) % 100 == 0:
                print(f"  teacher {b0 + len(batch_idx)}/{len(order)} windows ({time.perf_counter() - t1:.1f}s)", flush=True)

    del teacher
    torch.cuda.empty_cache()

    # Keep the exact same 3 validation shows from primary corpus so val metrics stay comparable
    val_shows = set(sorted(primary_shows)[::6][:3])
    data = {
        "pad_id": pad_id,
        "cls_id": cls_id,
        "sep_id": sep_id,
        "val_shows": sorted(val_shows),
        "windows": [
            {
                "show_id": raw_windows[i][0],
                "episode_id": raw_windows[i][1],
                "input_ids": np.array(raw_windows[i][2], dtype=np.int32),
                "hard_labels": np.array(raw_windows[i][3], dtype=np.int8),
                "teacher_logits": teacher_logits_list[i],
                "ad_tokens": ad_token_counts[i],
            }
            for i in range(len(raw_windows))
        ],
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_path)
    ad_wins = sum(1 for c in ad_token_counts if c > 0)
    print(f"Saved {len(raw_windows)} windows ({ad_wins} ad-bearing) in {time.perf_counter() - t1:.1f}s -> {cache_path}", flush=True)
    return data


def init_pruned_student(
    teacher: ModernBertForTokenClassification,
    num_layers: int,
    emb_rank: int = 0,
) -> tuple[ModernBertForTokenClassification, list[int]]:
    layer_indices = LAYER_MAPS[num_layers]
    t_cfg = teacher.config
    s_cfg = copy.deepcopy(t_cfg)
    s_cfg.num_hidden_layers = num_layers
    s_cfg.layer_types = [t_cfg.layer_types[i] for i in layer_indices]
    s_cfg._attn_implementation = "sdpa"

    student = ModernBertForTokenClassification(s_cfg)
    student.model.embeddings.load_state_dict(teacher.model.embeddings.state_dict())
    student.model.final_norm.load_state_dict(teacher.model.final_norm.state_dict())
    student.head.load_state_dict(teacher.head.state_dict())
    student.classifier.load_state_dict(teacher.classifier.state_dict())
    for s_i, t_i in enumerate(layer_indices):
        student.model.layers[s_i].load_state_dict(teacher.model.layers[t_i].state_dict())

    if emb_rank > 0:
        print(f"Factorizing token embeddings via truncated SVD (rank={emb_rank})...", flush=True)
        student.model.embeddings.tok_embeddings = FactorizedEmbedding.from_embedding(
            student.model.embeddings.tok_embeddings, rank=emb_rank
        )
    return student, layer_indices


def train_student(
    teacher_dir: Path,
    dataset: dict,
    num_layers: int,
    out_dir: Path,
    emb_rank: int = 0,
    epochs: int = 8,
    qat_epochs: int = 2,
    asr_aug_prob: float = 0.25,
    batch_size: int = 12,
    grad_accum: int = 2,
    lr: float = 5e-5,
    temperature: float = 2.0,
    neg_ratio: float = 2.0,
    hard_neg_count: int = 800,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pad_id = int(dataset["pad_id"])
    val_shows = set(dataset["val_shows"])
    punct_mask, lower_map = build_asr_noise_maps(teacher_dir / "tokenizer.json")

    all_train = [w for w in dataset["windows"] if w["show_id"] not in val_shows]
    pos_train = [w for w in all_train if w["ad_tokens"] > 0 or (w["hard_labels"] >= 0).any()]
    neg_train = [w for w in all_train if w["ad_tokens"] == 0 and not (w["hard_labels"] >= 0).any()]
    neg_per_epoch = min(len(neg_train), int(round(len(pos_train) * neg_ratio)))
    epoch_size = len(pos_train) + neg_per_epoch

    val_wins = [w for w in dataset["windows"] if w["show_id"] in val_shows]
    print(
        f"\n=== Training {num_layers}L ModernBERT (emb_rank={emb_rank}, asr_aug={asr_aug_prob}, qat={qat_epochs}): "
        f"{len(pos_train)} pos + {neg_per_epoch}/{len(neg_train)} neg ({epoch_size}/epoch), {len(val_wins)} val windows ===",
        flush=True,
    )

    teacher_fp32 = ModernBertForTokenClassification.from_pretrained(str(teacher_dir), attn_implementation="sdpa")
    student, layer_indices = init_pruned_student(teacher_fp32, num_layers, emb_rank=emb_rank)
    student = student.to(device)
    # Keep teacher on GPU in bf16 (SDPA) for fast online intermediate hidden-state + logit supervision
    teacher = teacher_fp32.to(device=device, dtype=torch.bfloat16).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Align hidden states at every student full-attention layer output (s_i + 1 -> t_i + 1)
    align_pairs = [(0, 0)] if emb_rank > 0 else []
    for s_i, t_i in enumerate(layer_indices):
        if student.config.layer_types[s_i] == "full_attention":
            align_pairs.append((s_i + 1, t_i + 1))
    print(f"Hidden-state alignment pairs (student_hs -> teacher_hs): {align_pairs}", flush=True)

    total_params = sum(p.numel() for p in student.parameters())
    print(f"Student params: {total_params / 1e6:.2f}M", flush=True)

    # Slightly higher LR for freshly SVD-factorized embedding layers
    emb_params = list(student.model.embeddings.parameters()) if emb_rank > 0 else []
    emb_ids = {id(p) for p in emb_params}
    other_params = [p for p in student.parameters() if id(p) not in emb_ids]
    param_groups = [{"params": other_params, "lr": lr}]
    if emb_params:
        param_groups.append({"params": emb_params, "lr": lr * 2.5})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    total_steps = math.ceil(epoch_size / (batch_size * grad_accum)) * epochs
    warmup_steps = max(10, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def collate(batch: list[dict], augment_multiscale: bool = False):
        items = []
        for w in batch:
            ids = w["input_ids"]
            hl = w["hard_labels"]
            L = len(ids)
            if augment_multiscale and L > 220:
                r = rng.random()
                if r < 0.30:
                    crop_len = min(510, L - 2)
                    start = int(rng.integers(1, max(2, L - 1 - crop_len)))
                    ids = np.concatenate(([dataset["cls_id"]], ids[start : start + crop_len], [dataset["sep_id"]]))
                    hl = np.concatenate(([-1], hl[start : start + crop_len], [-1]))
                elif r < 0.45:
                    crop_len = int(rng.integers(160, min(766, L - 2)))
                    start = int(rng.integers(1, max(2, L - 1 - crop_len)))
                    ids = np.concatenate(([dataset["cls_id"]], ids[start : start + crop_len], [dataset["sep_id"]]))
                    hl = np.concatenate(([-1], hl[start : start + crop_len], [-1]))

            clean_ids = ids
            s_ids = ids
            s_hl = hl
            keep_idx = np.arange(len(ids), dtype=np.int64)
            # ASR-noise augmentation: student sees lowercase + punctuation-dropped text while teacher sees clean text!
            if augment_multiscale and asr_aug_prob > 0.0 and len(ids) > 20 and rng.random() < asr_aug_prob:
                body_ids = ids[1:-1]
                valid_vocab = body_ids < len(punct_mask)
                is_punct = np.zeros(len(body_ids), dtype=bool)
                is_punct[valid_vocab] = punct_mask[body_ids[valid_vocab]]
                drop = is_punct & (rng.random(len(body_ids)) < 0.65)
                body_keep = np.nonzero(~drop)[0]
                if len(body_keep) >= 16:
                    kept_body = body_ids[body_keep].copy()
                    kv = kept_body < len(lower_map)
                    kept_body[kv] = lower_map[kept_body[kv]]
                    s_ids = np.concatenate(([ids[0]], kept_body, [ids[-1]]))
                    s_hl = np.concatenate(([-1], hl[1:-1][body_keep], [-1]))
                    keep_idx = np.concatenate(([0], body_keep + 1, [len(ids) - 1])).astype(np.int64)
            items.append((clean_ids, s_ids, s_hl, keep_idx))

        max_t = max(len(x[0]) for x in items)
        max_s = max(len(x[1]) for x in items)
        b = len(items)
        t_inp = torch.full((b, max_t), pad_id, dtype=torch.long)
        t_mask = torch.zeros((b, max_t), dtype=torch.long)
        s_inp = torch.full((b, max_s), pad_id, dtype=torch.long)
        s_mask = torch.zeros((b, max_s), dtype=torch.long)
        s_hard = torch.full((b, max_s), -1, dtype=torch.long)
        s_valid = torch.zeros((b, max_s), dtype=torch.bool)
        gather_idx = torch.zeros((b, max_s), dtype=torch.long)
        for i, (c_ids, st_ids, st_hl, k_idx) in enumerate(items):
            lt, ls = len(c_ids), len(st_ids)
            t_inp[i, :lt] = torch.from_numpy(c_ids.astype(np.int64))
            t_mask[i, :lt] = 1
            s_inp[i, :ls] = torch.from_numpy(st_ids.astype(np.int64))
            s_mask[i, :ls] = 1
            s_hard[i, :ls] = torch.from_numpy(st_hl.astype(np.int64))
            gather_idx[i, :ls] = torch.from_numpy(k_idx)
            if ls > 2:
                s_valid[i, 1 : ls - 1] = True
        return (
            t_inp.to(device),
            t_mask.to(device),
            s_inp.to(device),
            s_mask.to(device),
            s_hard.to(device),
            s_valid.to(device),
            gather_idx.to(device),
        )

    def compute_loss(s_out, t_out, hard, valid, gather_idx, hidden_weight: float):
        s_logits = s_out.logits.float()
        t_logits_full = t_out.logits.float()
        t_logits = torch.gather(t_logits_full, 1, gather_idx.unsqueeze(-1).expand(-1, -1, t_logits_full.shape[-1]))

        s_log_p = F.log_softmax(s_logits / temperature, dim=-1)
        t_p = F.softmax(t_logits / temperature, dim=-1)
        kl = F.kl_div(s_log_p, t_p, reduction="none").sum(dim=-1) * (temperature * temperature)

        t_probs_1 = F.softmax(t_logits, dim=-1)
        non_content = (t_probs_1[:, :, 1] + t_probs_1[:, :, 2]).clamp(0.0, 1.0)
        is_ad = (t_probs_1[:, :, 1] >= 0.5).float()
        transitions = torch.zeros_like(is_ad)
        if is_ad.shape[1] > 1:
            transitions[:, 1:] = (is_ad[:, 1:] != is_ad[:, :-1]).float()
            transitions[:, :-1] = torch.maximum(transitions[:, :-1], transitions[:, 1:])
        near_boundary = F.max_pool1d(transitions.unsqueeze(1), kernel_size=51, stride=1, padding=25).squeeze(1)
        weights = (1.0 + 2.5 * non_content + 3.0 * near_boundary) * valid.float()
        kl_loss = (kl * weights).sum() / weights.sum().clamp_min(1.0)

        hid_loss = torch.tensor(0.0, device=s_logits.device)
        if hidden_weight > 0.0:
            vf = valid.float()
            vsum = vf.sum().clamp_min(1.0)
            for s_idx, t_idx in align_pairs:
                sh = s_out.hidden_states[s_idx].float()
                th_full = t_out.hidden_states[t_idx].float()
                th = torch.gather(th_full, 1, gather_idx.unsqueeze(-1).expand(-1, -1, th_full.shape[-1]))
                cos_dist = 1.0 - F.cosine_similarity(sh, th, dim=-1)
                hid_loss = hid_loss + (cos_dist * vf).sum() / vsum
            hid_loss = hid_loss / len(align_pairs)

        loss = kl_loss + hidden_weight * hid_loss

        hard_mask = valid & (hard >= 0)
        if hard_mask.any():
            ce_loss = F.cross_entropy(s_logits[hard_mask], hard[hard_mask])
            loss = loss + 0.5 * ce_loss
        return loss

    @torch.no_grad()
    def mine_hard_negatives(top_k: int) -> list[int]:
        student.eval()
        scores = np.zeros(len(neg_train), dtype=np.float32)
        t_m = time.perf_counter()
        for b0 in range(0, len(neg_train), batch_size * 2):
            batch = neg_train[b0 : b0 + batch_size * 2]
            _, _, s_inp, s_mask, _, valid, _ = collate(batch, augment_multiscale=False)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = student(input_ids=s_inp, attention_mask=s_mask).logits
            p_ad = torch.softmax(logits.float(), dim=-1)[:, :, 1] * valid.float()
            k_tok = min(15, p_ad.shape[1])
            top_vals = torch.topk(p_ad, k=k_tok, dim=1).values.mean(dim=1).cpu().numpy()
            scores[b0 : b0 + len(batch)] = top_vals
        hard_idx = np.argsort(-scores)[:top_k].tolist()
        print(
            f"  Mined {len(hard_idx)} hard negatives in {time.perf_counter() - t_m:.1f}s "
            f"(max top15 P(ad)={scores[hard_idx[0]]:.3f}, cutoff={scores[hard_idx[-1]]:.3f})",
            flush=True,
        )
        return hard_idx

    @torch.no_grad()
    def evaluate_val():
        student.eval()
        val_loss = 0.0
        n_batches = 0
        tp = fp = fn = 0
        for i in range(0, len(val_wins), batch_size * 2):
            t_inp, t_mask, s_inp, s_mask, hard, valid, gather_idx = collate(
                val_wins[i : i + batch_size * 2], augment_multiscale=False
            )
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                t_out = teacher(input_ids=t_inp, attention_mask=t_mask, output_hidden_states=True)
                s_out = student(input_ids=s_inp, attention_mask=s_mask, output_hidden_states=True)
            val_loss += float(compute_loss(s_out, t_out, hard, valid, gather_idx, hidden_weight=0.5).item())
            n_batches += 1
            s_ad = (torch.softmax(s_out.logits.float(), dim=-1)[:, :, 1] >= 0.5) & valid
            t_ad = (torch.softmax(t_out.logits.float(), dim=-1)[:, :, 1] >= 0.5) & valid
            tp += int((s_ad & t_ad).sum().item())
            fp += int((s_ad & ~t_ad).sum().item())
            fn += int((~s_ad & t_ad).sum().item())
        p = tp / (tp + fp) if (tp + fp) else 1.0
        r = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return val_loss / max(1, n_batches), p, r, f1

    best_f1 = -1.0
    best_state = None
    hard_neg_indices: list[int] = []
    t_start = time.perf_counter()
    mine_epochs = {max(2, epochs // 2), max(3, epochs - 1)}

    for epoch in range(1, epochs + 1):
        if epoch in mine_epochs and hard_neg_count > 0:
            hard_neg_indices = mine_hard_negatives(min(hard_neg_count, neg_per_epoch // 2))

        student.train()
        if hard_neg_indices:
            hard_set = set(hard_neg_indices)
            rem_pool = [i for i in range(len(neg_train)) if i not in hard_set]
            rand_cnt = max(0, neg_per_epoch - len(hard_neg_indices))
            rand_idx = rng.choice(rem_pool, size=min(rand_cnt, len(rem_pool)), replace=False).tolist()
            chosen_neg = [neg_train[i] for i in hard_neg_indices] + [neg_train[i] for i in rand_idx]
        else:
            neg_idx = rng.choice(len(neg_train), size=neg_per_epoch, replace=False)
            chosen_neg = [neg_train[int(i)] for i in neg_idx]

        epoch_wins = pos_train + chosen_neg
        perm = rng.permutation(len(epoch_wins))
        hidden_weight = 1.5 if epoch <= 2 else (0.75 if epoch <= epochs - 2 else 0.25)

        running = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for step_i, b0 in enumerate(range(0, len(perm), batch_size)):
            batch = [epoch_wins[int(idx)] for idx in perm[b0 : b0 + batch_size]]
            t_inp, t_mask, s_inp, s_mask, hard, valid, gather_idx = collate(batch, augment_multiscale=True)
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                t_out = teacher(input_ids=t_inp, attention_mask=t_mask, output_hidden_states=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                s_out = student(input_ids=s_inp, attention_mask=s_mask, output_hidden_states=True)
                loss = compute_loss(s_out, t_out, hard, valid, gather_idx, hidden_weight=hidden_weight) / grad_accum
            loss.backward()
            running += float(loss.item()) * grad_accum
            steps += 1
            if (step_i + 1) % grad_accum == 0 or (b0 + batch_size) >= len(perm):
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_loss, vp, vr, vf1 = evaluate_val()
        elapsed = time.perf_counter() - t_start
        print(
            f"  Epoch {epoch:2d}/{epochs} ({elapsed:5.1f}s) | train_loss={running/max(1,steps):.4f} "
            f"| val_loss={val_loss:.4f} | val_tok_P={vp:.3f} R={vr:.3f} F1={vf1:.3f}",
            flush=True,
        )
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    if best_state is not None:
        student.load_state_dict(best_state)

    # Optional STE QInt8 Quantization-Aware Training polish epochs
    if qat_epochs > 0:
        print(f"\n=== Running {qat_epochs} INT8 QAT polish epoch(s) (lr={lr * 0.25:.1e}) ===", flush=True)
        enable_linear_qat(student)
        qat_opt = torch.optim.AdamW(student.parameters(), lr=lr * 0.25, weight_decay=0.01)
        qat_steps = math.ceil(epoch_size / (batch_size * grad_accum)) * qat_epochs
        qat_sched = torch.optim.lr_scheduler.CosineAnnealingLR(qat_opt, T_max=max(1, qat_steps))
        best_qat_f1 = -1.0
        best_qat_state = None
        for q_ep in range(1, qat_epochs + 1):
            student.train()
            if hard_neg_indices:
                hard_set = set(hard_neg_indices)
                rem_pool = [i for i in range(len(neg_train)) if i not in hard_set]
                rand_cnt = max(0, neg_per_epoch - len(hard_neg_indices))
                rand_idx = rng.choice(rem_pool, size=min(rand_cnt, len(rem_pool)), replace=False).tolist()
                chosen_neg = [neg_train[i] for i in hard_neg_indices] + [neg_train[i] for i in rand_idx]
            else:
                neg_idx = rng.choice(len(neg_train), size=neg_per_epoch, replace=False)
                chosen_neg = [neg_train[int(i)] for i in neg_idx]
            epoch_wins = pos_train + chosen_neg
            perm = rng.permutation(len(epoch_wins))
            running = 0.0
            steps = 0
            qat_opt.zero_grad(set_to_none=True)
            for step_i, b0 in enumerate(range(0, len(perm), batch_size)):
                batch = [epoch_wins[int(idx)] for idx in perm[b0 : b0 + batch_size]]
                t_inp, t_mask, s_inp, s_mask, hard, valid, gather_idx = collate(batch, augment_multiscale=True)
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    t_out = teacher(input_ids=t_inp, attention_mask=t_mask, output_hidden_states=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    s_out = student(input_ids=s_inp, attention_mask=s_mask, output_hidden_states=True)
                    loss = compute_loss(s_out, t_out, hard, valid, gather_idx, hidden_weight=0.15) / grad_accum
                loss.backward()
                running += float(loss.item()) * grad_accum
                steps += 1
                if (step_i + 1) % grad_accum == 0 or (b0 + batch_size) >= len(perm):
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    qat_opt.step()
                    qat_sched.step()
                    qat_opt.zero_grad(set_to_none=True)
            val_loss, vp, vr, vf1 = evaluate_val()
            elapsed = time.perf_counter() - t_start
            print(
                f"  QAT {q_ep:2d}/{qat_epochs} ({elapsed:5.1f}s) | train_loss={running/max(1,steps):.4f} "
                f"| val_loss={val_loss:.4f} | val_tok_P={vp:.3f} R={vr:.3f} F1={vf1:.3f}",
                flush=True,
            )
            if vf1 >= best_qat_f1:
                best_qat_f1 = vf1
                best_qat_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        if best_qat_state is not None:
            student.load_state_dict(best_qat_state)
        disable_linear_qat(student)
        best_f1 = max(best_f1, best_qat_f1)

    del teacher
    torch.cuda.empty_cache()
    student.cpu().eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    # Save PyTorch state + config for reproducibility
    torch.save(student.state_dict(), out_dir / "student_state.pt")
    student.config.save_pretrained(str(out_dir / "hf_config"))
    (out_dir / "tokenizer.json").write_bytes((teacher_dir / "tokenizer.json").read_bytes())

    cfg_dict = student.config.to_dict()
    cfg_dict["emb_rank"] = emb_rank
    cfg_dict["fast_block_attention"] = True
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    # Export via FastModernBertWrapper (block-sliding local attention + mask-free full attention + shared RoPE)
    fast = FastModernBertWrapper(student, max_len=1024).eval()
    fp32_onnx = out_dir / "model_fp32.onnx"
    int8_onnx = out_dir / "model_int8.onnx"
    print(f"Exporting FastModernBertWrapper FP32 ONNX -> {fp32_onnx}...", flush=True)
    # Trace with L=517 (non-multiple of 64) so dynamic padding graph is preserved!
    sample_ids = torch.ones((1, 517), dtype=torch.long) * 100
    with torch.no_grad():
        torch.onnx.export(
            fast,
            (sample_ids,),
            str(fp32_onnx),
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "sequence"}, "logits": {0: "batch", 1: "sequence"}},
            opset_version=17,
            dynamo=False,
        )

    # Verify ONNX FP32 numerical equivalence against PyTorch student (eager mode on CPU)
    student.config._attn_implementation = "eager"
    sess_fp32 = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for test_l in (85, 512, 777, 1024):
        test_ids = torch.randint(10, 40000, (1, test_l), dtype=torch.long)
        test_mask = torch.ones((1, test_l), dtype=torch.long)
        with torch.no_grad():
            ref = student(input_ids=test_ids, attention_mask=test_mask).logits.numpy()
        got = sess_fp32.run(None, {"input_ids": test_ids.numpy()})[0]
        max_diff = max(max_diff, float(np.abs(ref - got).max()))
    print(f"Verified FastModernBertWrapper FP32 equivalence: max_abs_diff = {max_diff:.2e}", flush=True)
    assert max_diff < 1e-4, f"ONNX export mismatch: {max_diff}"

    print(f"Quantizing dynamic QInt8 ONNX -> {int8_onnx}...", flush=True)
    quantize_dynamic(str(fp32_onnx), str(int8_onnx), weight_type=QuantType.QInt8)
    fp32_onnx.unlink(missing_ok=True)

    meta = {
        "num_layers": num_layers,
        "layer_indices": layer_indices,
        "emb_rank": emb_rank,
        "fast_block_attention": True,
        "params": int(total_params),
        "best_val_tok_f1": round(best_f1, 4),
        "int8_size_bytes": int8_onnx.stat().st_size,
        "int8_sha256": hashlib.sha256(int8_onnx.read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256((out_dir / "tokenizer.json").read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256((out_dir / "config.json").read_bytes()).hexdigest(),
    }
    (out_dir / "distill_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"Done {num_layers}L (emb_rank={emb_rank}): {meta['int8_size_bytes'] / (1024 * 1024):.2f} MiB "
        f"| sha256={meta['int8_sha256'][:16]}...",
        flush=True,
    )
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-dir", default=r"C:\Users\Ay\.t3\scratch\sponsorsieve-weights")
    ap.add_argument("--corpus", default=r"C:\Users\Ay\pocket-casts-ad-corpus\corpus_transcripts.jsonl")
    ap.add_argument("--extra-corpus", action="append", default=[])
    ap.add_argument("--holdout-review", default=r"C:\Users\Ay\pocket-casts-ad-corpus\holdout_review.json")
    ap.add_argument("--cache", default=r"C:\Users\Ay\.t3\scratch\sponsorsieve_teacher_cache.pt")
    ap.add_argument("--layers", type=int, choices=[6, 7, 8, 10], required=True)
    ap.add_argument("--emb-rank", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--qat-epochs", type=int, default=2)
    ap.add_argument("--asr-aug-prob", type=float, default=0.25)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--neg-ratio", type=float, default=2.0)
    ap.add_argument("--hard-neg", type=int, default=800)
    args = ap.parse_args()

    dataset = prepare_teacher_dataset(
        teacher_dir=Path(args.teacher_dir),
        corpus_jsonl=Path(args.corpus),
        holdout_review_path=Path(args.holdout_review),
        cache_path=Path(args.cache),
        extra_corpora=[Path(p) for p in args.extra_corpus],
    )
    train_student(
        teacher_dir=Path(args.teacher_dir),
        dataset=dataset,
        num_layers=args.layers,
        out_dir=Path(args.out_dir),
        emb_rank=args.emb_rank,
        epochs=args.epochs,
        qat_epochs=args.qat_epochs,
        asr_aug_prob=args.asr_aug_prob,
        batch_size=args.batch_size,
        lr=args.lr,
        neg_ratio=args.neg_ratio,
        hard_neg_count=args.hard_neg,
    )


if __name__ == "__main__":
    main()
