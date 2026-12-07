"""Dependency-free TF-IDF softmax model matching the Kotlin linear inference contract."""
from __future__ import annotations
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any
from .utterances import group_utterances

LABELS = ["editorial", "house_promo", "paid_ad"]
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

def tokenize(text: str) -> list[str]: return TOKEN_RE.findall(text.lower())
def _text_features(text: str) -> Counter[str]:
    words = tokenize(text); features = Counter(words)
    features.update(f"{a} {b}" for a,b in zip(words, words[1:]))
    return features

def _contiguous(utterances, left, right):
    return (all(utterances[i+1].start_ms - utterances[i].end_ms < 30_000 for i in range(left, right))
            if right > left else True)

def vectorize_utterance(utterances, index, silences, vocabulary, idf, context_window_ms=15000, pause_gap_ms=700):
    target = utterances[index]
    counts = _text_features(target.text)
    for j, other in enumerate(utterances):
        if j == index or abs((other.start_ms + other.end_ms)//2 - (target.start_ms + target.end_ms)//2) > context_window_ms:
            continue
        lo, hi = sorted((index, j))
        if not _contiguous(utterances, lo, hi): continue
        counts.update({f"ctx:{w}": n for w,n in Counter(tokenize(other.text)).items()})
    vec = [0.0] * len(vocabulary)
    for token, count in counts.items():
        idx = vocabulary.get(token)
        if idx is not None: vec[idx] = (1.0 + math.log(count)) * idf[idx]
    norm = math.sqrt(sum(x*x for x in vec))
    if norm: vec = [x/norm for x in vec]
    def paused_left():
        if index and target.start_ms - utterances[index-1].end_ms >= pause_gap_ms: return True
        return any(b-a >= pause_gap_ms and a < target.start_ms and b > target.start_ms-pause_gap_ms for a,b in silences)
    def paused_right():
        if index+1 < len(utterances) and utterances[index+1].start_ms - target.end_ms >= pause_gap_ms: return True
        return any(b-a >= pause_gap_ms and a < target.end_ms+pause_gap_ms and b > target.end_ms for a,b in silences)
    return vec + [float(paused_left()), float(paused_right())]

def softmax(weights, bias, x):
    scores = [b + sum(wi*xi for wi,xi in zip(w,x)) for w,b in zip(weights,bias)]
    peak = max(scores); exps = [math.exp(z-peak) for z in scores]; total = sum(exps)
    return [v/total for v in exps]

def decode(utterances, probabilities, decoder):
    spans=[]; start=None; end=None
    for utterance, probs in zip(utterances, probabilities):
        score=probs[2]
        if start is None and score >= decoder["start_threshold"]: start,end=utterance.start_ms,utterance.end_ms
        elif (start is not None and score >= decoder["continue_threshold"] and utterance.start_ms-end <= decoder["max_gap_ms"]
              and utterance.end_ms-start <= decoder["max_duration_ms"]):
            end=utterance.end_ms
        elif start is not None:
            if end-start >= decoder["min_duration_ms"]: spans.append((start,end))
            start=end=None
            if score >= decoder["start_threshold"]: start,end=utterance.start_ms,utterance.end_ms
    if start is not None and end-start >= decoder["min_duration_ms"]: spans.append((start,end))
    snapped=[]
    silences=decoder.get("_silences", [])
    snap_window=decoder["silence_snap_window_ms"]
    for orig_start,orig_end in spans:
        start_edges=[v for a,b in silences for v in (a,b) if abs(v-orig_start) <= snap_window]
        end_edges=[v for a,b in silences for v in (a,b) if abs(v-orig_end) <= snap_window]
        start=min(start_edges, key=lambda v:abs(v-orig_start)) if start_edges else orig_start
        end=min(end_edges, key=lambda v:abs(v-orig_end)) if end_edges else orig_end
        if decoder["min_duration_ms"] <= end-start <= decoder["max_duration_ms"]:
            snapped.append({"start_ms":start,"end_ms":end})
    return snapped

class LinearAdModel:
    def __init__(self, package): self.package=package
    def probabilities(self, record):
        utterances=group_utterances(record["segments"], record.get("silence_ranges_ms", []))
        p=[softmax(self.package["weights"],self.package["bias"], vectorize_utterance(
            utterances,i,record.get("silence_ranges_ms",[]),self.package["vocabulary"],self.package["idf"],
            self.package["context_window_ms"],self.package["pause_gap_ms"])) for i in range(len(utterances))]
        return utterances,p
    def predict(self,record):
        utt,probs=self.probabilities(record); decoder=dict(self.package["decoder"],_silences=record.get("silence_ranges_ms",[]))
        return decode(utt,probs,decoder)

def _vectorize_sparse(utterances, index, silences, vocabulary, idf, context_window_ms=15000, pause_gap_ms=700):
    target = utterances[index]
    counts = _text_features(target.text)
    for j, other in enumerate(utterances):
        if j == index or abs((other.start_ms + other.end_ms)//2 - (target.start_ms + target.end_ms)//2) > context_window_ms:
            continue
        lo, hi = sorted((index, j))
        if not _contiguous(utterances, lo, hi): continue
        counts.update({f"ctx:{w}": n for w,n in Counter(tokenize(other.text)).items()})
    pairs = []
    sq_sum = 0.0
    for token, count in counts.items():
        idx = vocabulary.get(token)
        if idx is not None:
            val = (1.0 + math.log(count)) * idf[idx]
            pairs.append((idx, val))
            sq_sum += val * val
    if sq_sum > 0.0:
        inv_norm = 1.0 / math.sqrt(sq_sum)
        pairs = [(idx, val * inv_norm) for idx, val in pairs]
    def paused_left():
        if index and target.start_ms - utterances[index-1].end_ms >= pause_gap_ms: return True
        return any(b-a >= pause_gap_ms and a < target.start_ms and b > target.start_ms-pause_gap_ms for a,b in silences)
    def paused_right():
        if index+1 < len(utterances) and utterances[index+1].start_ms - target.end_ms >= pause_gap_ms: return True
        return any(b-a >= pause_gap_ms and a < target.end_ms+pause_gap_ms and b > target.end_ms for a,b in silences)
    n_vocab = len(vocabulary)
    if paused_left(): pairs.append((n_vocab, 1.0))
    if paused_right(): pairs.append((n_vocab + 1, 1.0))
    return pairs

def _softmax_sparse(weights, bias, sparse_x):
    scores = [b + sum(w[k] * val for k, val in sparse_x) for w, b in zip(weights, bias)]
    peak = max(scores); exps = [math.exp(z - peak) for z in scores]; total = sum(exps)
    return [v / total for v in exps]

def train(records, model_version="1", epochs=250, learning_rate=.2, seed=13, max_features=3000):
    utterances_by_record=[]; samples=[]
    for rec in records:
        utt=group_utterances(rec["segments"],rec.get("silence_ranges_ms",[])); utterances_by_record.append(utt)
        anns=rec["annotations"]
        for i,u in enumerate(utt):
            overlapping=[a for a in anns if a["start_ms"] < u.end_ms and a["end_ms"] > u.start_ms]
            if any(a["label"] == "uncertain" for a in overlapping): continue
            labels=[a["label"] for a in overlapping if a["label"] in LABELS]
            if not labels:
                # Unmarked audio is editorial only when covered by a reviewed range.
                reviewed=any(a <= u.start_ms and b >= u.end_ms for a,b in rec.get("reviewed_ranges",[]))
                if not reviewed: continue
                labels=["editorial"]
            label=max(set(labels),key=labels.count)
            if label not in LABELS: continue
            samples.append((rec,utt,i,LABELS.index(label)))
    if not samples: raise ValueError("no labeled utterances available for training")
    df=Counter(); pos_df=Counter()
    for rec,utt,i,y in samples:
        counts=_text_features(utt[i].text)
        for j,other in enumerate(utt):
            if j != i and abs((other.start_ms+other.end_ms-utt[i].start_ms-utt[i].end_ms)//2)<=15000:
                if _contiguous(utt,min(i,j),max(i,j)): counts.update(f"ctx:{w}" for w in set(tokenize(other.text)))
        keys=counts.keys()
        df.update(keys)
        if y == 2: pos_df.update(keys)
    min_df = 2 if len(samples) >= 200 else 1
    candidates = [t for t, n in df.items() if n >= min_df]
    if max_features and len(candidates) > max_features:
        # Prioritize tokens that appear in paid_ad utterances plus highest-frequency general terms.
        candidates.sort(key=lambda t: (pos_df[t] * 10 + df[t], t), reverse=True)
        candidates = candidates[:max_features]
    selected = sorted(candidates)
    vocab={t:i for i,t in enumerate(selected)}; idf=[math.log((1+len(samples))/(1+df[t]))+1 for t in selected]
    xs=[_vectorize_sparse(utt,i,rec.get("silence_ranges_ms",[]),vocab,idf) for rec,utt,i,_ in samples]
    ys=[s[3] for s in samples]; dims=len(vocab)+2; weights=[[0.0]*dims for _ in LABELS]; bias=[0.0]*3
    class_counts=Counter(ys); active_classes=len(class_counts)
    sample_weights=[len(ys)/(active_classes*class_counts[y]) for y in ys]
    total_weight=sum(sample_weights)
    # Deterministic sparse full-batch gradient descent with class-balanced L2 regularization.
    for epoch in range(epochs):
        gw=[[.002*w for w in row] for row in weights]; gb=[0.0]*3
        for sparse_x,y,sw in zip(xs,ys,sample_weights):
            p=_softmax_sparse(weights,bias,sparse_x)
            scale=sw/total_weight
            for c in range(3):
                error=(p[c]-float(c==y))*scale; gb[c]+=error
                row_g=gw[c]
                for k,val in sparse_x: row_g[k]+=error*val
        rate=learning_rate*(1.0-epoch/(epochs*1.5))
        for c in range(3):
            bias[c]-=rate*gb[c]
            row_w=weights[c]; row_g=gw[c]
            for k in range(dims): row_w[k]-=rate*row_g[k]
    decoder={"start_threshold":.72,"continue_threshold":.48,"max_gap_ms":15_000,"min_duration_ms":5_000,
             "max_duration_ms":300_000,"silence_snap_window_ms":1_500}
    package={"schema":1,"model_type":"linear_tfidf_v1","model_version":str(model_version),"labels":LABELS,
             "paid_ad_index":2,"lowercase":True,"ngram_range":[1,2],"context_window_ms":15_000,
             "use_pause_features":True,"pause_gap_ms":700,"vocabulary":vocab,"idf":idf,"l2_normalize":True,
             "extra_features":["has_leading_pause","has_trailing_pause"],"weights":weights,"bias":bias,"decoder":decoder}
    package["sha256"]=_package_hash(package)
    return package

def _package_hash(package):
    data={k:v for k,v in package.items() if k!="sha256"}
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()

def export_package(records, package, output_dir):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    package=dict(package); package["sha256"]=_package_hash(package)
    (out/"linear_model.json").write_text(json.dumps(package,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    model=LinearAdModel(package); cases=[]
    for rec in records[:3]:
        utt,probs=model.probabilities(rec)
        cases.append({"id":rec["episode_id"],"segments":rec["segments"],"silence_ranges_ms":rec.get("silence_ranges_ms",[]),
                      "expected_utterance_probs":probs,"expected_intervals":model.predict(rec),"tolerance":1e-4})
    (out/"golden_vectors.json").write_text(json.dumps({"schema":1,"model_version":package["model_version"],"cases":cases},indent=2)+"\n",encoding="utf-8")
    return out
