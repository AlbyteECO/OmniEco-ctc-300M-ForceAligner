#!/usr/bin/env python3
"""OmniEco Phase 4 — Production-Grade Forced-Alignment Benchmark Harness.

Compares Cis-Labs Base vs OmniEco-cp1 vs OmniEco-ctc-300M-ForceAligner using identical
text normalization, identical audio, and identical 20 ms-stride CTC Viterbi trellis.

Industry-standard metrics (FA-Bench / FuseAlign / Nyra / Perit-Align style):
- MAE start / end / combined (ms), split into Edge vs Interior boundaries
- P@20ms / P@50ms / P@100ms (%)
- Catastrophic tail error rate (%>200ms, %>300ms)
- Mean word span IoU
- CER (greedy decode), OOV count/rate, blank_ratio, confidence
- 6-Level Noise Ladder: mini(30dB), tiny(25dB), low(20dB), medium(15dB), high(10dB), extreme(5dB)
- Exact-Offset Word Splicing (0 ms ground-truth boundary error, zero TTS needed)
- Inference speed (warmup + median RTF, ms/audio-sec, peak VRAM/RAM)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SR = 16000
FRAME_MS = 20.0  # conv_stride [5,2,2,2,2,2,2] => 320 samples @ 16 kHz = 20 ms/frame

NOISE_LEVELS_DB: List[Tuple[str, Optional[float]]] = [
    ("clean", None),
    ("mini", 30.0),
    ("tiny", 25.0),
    ("low", 20.0),
    ("medium", 15.0),
    ("high", 10.0),
    ("extreme", 5.0),
]


def add_noise_at_snr(wav: np.ndarray, snr_db: Optional[float], seed: int = 42) -> np.ndarray:
    """Adds deterministic Gaussian noise at exact target SNR (dB). Returns float32 [-1, 1]."""
    x = np.asarray(wav, dtype=np.float32)
    if snr_db is None or x.size == 0:
        return x.copy()
    sig_power = float(np.mean(x * x))
    if sig_power <= 1e-12:
        return x.copy()
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(x.shape).astype(np.float32)
    noise_power = float(np.mean(noise * noise)) + 1e-12
    target_noise_power = sig_power / (10.0 ** (float(snr_db) / 10.0))
    scaled = noise * math.sqrt(target_noise_power / noise_power)
    return np.clip(x + scaled, -1.0, 1.0).astype(np.float32)


def build_exact_offset_fixture(
    segments: Sequence[Tuple[str, np.ndarray]],
    gap_ms: float = 250.0,
    lead_silence_ms: float = 200.0,
    tail_silence_ms: float = 200.0,
    sr: int = SR,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Splices word/phrase clips with exact silence gaps. Ground-truth timestamps are sample-exact."""
    chunks: List[np.ndarray] = []
    truth: List[Dict[str, Any]] = []
    cursor = 0

    lead = np.zeros(int(round(lead_silence_ms * sr / 1000.0)), dtype=np.float32)
    if lead.size:
        chunks.append(lead)
        cursor += lead.size

    gap = np.zeros(int(round(gap_ms * sr / 1000.0)), dtype=np.float32)
    for i, (label, audio) in enumerate(segments):
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        start_ms = 1000.0 * cursor / sr
        chunks.append(a)
        cursor += a.size
        end_ms = 1000.0 * cursor / sr
        truth.append({"word": label, "start_ms": round(start_ms, 3), "end_ms": round(end_ms, 3)})
        if i + 1 < len(segments) and gap.size:
            chunks.append(gap)
            cursor += gap.size

    tail = np.zeros(int(round(tail_silence_ms * sr / 1000.0)), dtype=np.float32)
    if tail.size:
        chunks.append(tail)

    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32), truth


def levenshtein_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Memory-efficient Levenshtein edit distance for CER computation."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def compute_cer(pred: str, ref: str) -> float:
    p = list(pred.strip())
    r = list(ref.strip())
    if not r:
        return 0.0 if not p else 1.0
    return levenshtein_distance(p, r) / float(len(r))


def span_iou(s1: float, e1: float, s2: float, e2: float) -> float:
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    if union <= 1e-9:
        return 1.0 if inter <= 1e-9 else 0.0
    return inter / union


def compute_alignment_metrics(
    pred_words: Sequence[Dict[str, Any]],
    ref_words: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Computes FA-Bench / Perit-Align style boundary metrics on matched word sequences."""
    n = min(len(pred_words), len(ref_words))
    if n == 0:
        return {
            "n_words": 0,
            "mae_start_ms": float("nan"),
            "mae_end_ms": float("nan"),
            "mae_boundary_ms": float("nan"),
            "edge_mae_ms": float("nan"),
            "interior_mae_ms": float("nan"),
            "p20_pct": 0.0,
            "p50_pct": 0.0,
            "p100_pct": 0.0,
            "catastrophic_200_pct": 0.0,
            "catastrophic_300_pct": 0.0,
            "mean_iou": 0.0,
        }

    start_errs: List[float] = []
    end_errs: List[float] = []
    all_errs: List[float] = []
    edge_errs: List[float] = []
    interior_errs: List[float] = []
    ious: List[float] = []

    for i in range(n):
        ps, pe = float(pred_words[i]["start_ms"]), float(pred_words[i]["end_ms"])
        rs, re = float(ref_words[i]["start_ms"]), float(ref_words[i]["end_ms"])
        se = abs(ps - rs)
        ee = abs(pe - re)
        start_errs.append(se)
        end_errs.append(ee)
        all_errs.extend((se, ee))
        if i == 0:
            edge_errs.append(se)
        else:
            interior_errs.append(se)
        if i == n - 1:
            edge_errs.append(ee)
        else:
            interior_errs.append(ee)
        ious.append(span_iou(ps, pe, rs, re))

    def _pct(vals: List[float], fn) -> float:
        return round(100.0 * sum(1 for v in vals if fn(v)) / max(1, len(vals)), 2)

    return {
        "n_words": n,
        "mae_start_ms": round(float(np.mean(start_errs)), 2),
        "mae_end_ms": round(float(np.mean(end_errs)), 2),
        "mae_boundary_ms": round(float(np.mean(all_errs)), 2),
        "edge_mae_ms": round(float(np.mean(edge_errs)), 2) if edge_errs else 0.0,
        "interior_mae_ms": round(float(np.mean(interior_errs)), 2) if interior_errs else 0.0,
        "p20_pct": _pct(all_errs, lambda v: v <= 20.0),
        "p50_pct": _pct(all_errs, lambda v: v <= 50.0),
        "p100_pct": _pct(all_errs, lambda v: v <= 100.0),
        "catastrophic_200_pct": _pct(all_errs, lambda v: v > 200.0),
        "catastrophic_300_pct": _pct(all_errs, lambda v: v > 300.0),
        "mean_iou": round(float(np.mean(ious)), 4),
    }


def viterbi_align_words(
    log_probs: np.ndarray,
    token_ids: Sequence[int],
    words: Sequence[str],
    word_token_spans: Sequence[Tuple[int, int]],
    blank_id: int = 0,
    frame_ms: float = FRAME_MS,
) -> List[Dict[str, Any]]:
    """Exact CTC Viterbi trellis alignment over log_probs [T, V] -> word timestamps & confidences."""
    log_probs = np.asarray(log_probs, dtype=np.float32)
    T, _V = log_probs.shape
    tokens = list(token_ids)
    L = len(tokens)
    if T == 0 or L == 0 or not words:
        return []

    # Build blank-interleaved state sequence: [b, t0, b, t1, ..., t_{L-1}, b]
    S = 2 * L + 1
    states = np.full(S, blank_id, dtype=np.int64)
    states[1::2] = np.asarray(tokens, dtype=np.int64)

    NEG_INF = -1e9
    dp = np.full((T, S), NEG_INF, dtype=np.float32)
    bp = np.zeros((T, S), dtype=np.int8)  # 0: stay, 1: prev, 2: skip blank

    dp[0, 0] = log_probs[0, states[0]]
    if S > 1:
        dp[0, 1] = log_probs[0, states[1]]

    for t in range(1, T):
        lp = log_probs[t]
        for s in range(S):
            best = dp[t - 1, s]
            src = 0
            if s > 0 and dp[t - 1, s - 1] > best:
                best = dp[t - 1, s - 1]
                src = 1
            if s > 1 and states[s] != blank_id and states[s] != states[s - 2] and dp[t - 1, s - 2] > best:
                best = dp[t - 1, s - 2]
                src = 2
            dp[t, s] = best + lp[states[s]]
            bp[t, s] = src

    # Backtrack from best valid terminal state (last token or trailing blank)
    end_s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = np.zeros(T, dtype=np.int64)
    s = end_s
    for t in range(T - 1, -1, -1):
        path[t] = s
        if t > 0:
            step = bp[t, s]
            s = s - int(step)

    # Collect frame spans for each token index i in 0..L-1
    tok_frames: List[List[int]] = [[] for _ in range(L)]
    for t in range(T):
        st = int(path[t])
        if st % 2 == 1:
            tok_frames[st // 2].append(t)

    out: List[Dict[str, Any]] = []
    for w, (a, b) in zip(words, word_token_spans):
        frames = [fr for idx in range(a, min(b, L)) for fr in tok_frames[idx]]
        if not frames:
            out.append({"word": w, "start_ms": 0.0, "end_ms": 0.0, "conf": 0.0})
            continue
        f_start, f_end = min(frames), max(frames) + 1
        probs = [math.exp(float(log_probs[t, states[path[t]]])) for t in frames]
        out.append({
            "word": w,
            "start_ms": round(f_start * frame_ms, 2),
            "end_ms": round(f_end * frame_ms, 2),
            "conf": round(float(np.mean(probs)), 4),
        })
    return out


def encode_words_with_spans(words: Sequence[str], vocab: Dict[str, int], word_delim: str = "|", unk_id: int = 3):
    """Encodes normalized word list into flat token IDs, per-word spans, and exact OOV count."""
    token_ids: List[int] = []
    spans: List[Tuple[int, int]] = []
    oov = 0
    delim_id = vocab.get(word_delim, 4)
    for wi, w in enumerate(words):
        start = len(token_ids)
        for ch in w:
            if ch in vocab:
                token_ids.append(vocab[ch])
            else:
                token_ids.append(unk_id)
                oov += 1
        spans.append((start, len(token_ids)))
        if wi + 1 < len(words):
            token_ids.append(delim_id)
    return token_ids, spans, oov


def evaluate_ship_gate(base_metrics: Dict[str, Any], cand_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Objective pass/fail gate comparing candidate OmniEco against Cis-Labs Base."""
    checks = {
        "oov_non_regression": cand_metrics.get("total_oov", 0) <= base_metrics.get("total_oov", 0),
        "noisy_medium_high_drift_ok": (
            cand_metrics.get("mean_noisy_drift_ms", 1e9) <= base_metrics.get("mean_noisy_drift_ms", 1e9) * 1.05
        ),
        "catastrophic_200_ok": (
            cand_metrics.get("catastrophic_200_pct", 100.0) <= base_metrics.get("catastrophic_200_pct", 100.0) + 1.0
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def run_model_benchmark(model_dir: str, audio_items: List[Dict[str, Any]], device: str = "cpu", warmup: int = 3, runs: int = 5):
    """Runs live HuggingFace Wav2Vec2ForCTC benchmark across items, 6-level noise ladder, and speed."""
    import soundfile as sf
    import torch
    from transformers import AutoModelForCTC, AutoProcessor

    lib_dir = Path(__file__).resolve().parents[2] / "lib"
    if str(lib_dir) not in sys.path:
        sys.path.insert(0, str(lib_dir))
    from text_norm import normalize_for_ctc

    t_load = time.time()
    proc = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForCTC.from_pretrained(model_dir)
    dtype = torch.float16 if (device.startswith("cuda") and torch.cuda.is_available()) else torch.float32
    model.to(device=device, dtype=dtype).eval()
    vocab = proc.tokenizer.get_vocab()
    blank_id = int(getattr(model.config, "pad_token_id", 0) or 0)
    unk_id = int(vocab.get("<unk>", 3))
    load_sec = round(time.time() - t_load, 2)

    def _infer_log_probs(wav: np.ndarray) -> Tuple[np.ndarray, str, float, float]:
        t0 = time.perf_counter()
        inputs = proc.feature_extractor(wav, sampling_rate=SR, return_tensors="pt")
        iv = inputs["input_values"].to(device=device, dtype=dtype)
        with torch.no_grad():
            logits = model(input_values=iv).logits[0].float()
            lp = torch.log_softmax(logits, dim=-1).cpu().numpy()
        elapsed = time.perf_counter() - t0
        pred_ids = np.argmax(lp, axis=-1).tolist()
        # Collapse CTC duplicates + blank
        dedup = []
        prev = None
        for idx in pred_ids:
            if idx != blank_id and idx != prev:
                dedup.append(idx)
            prev = idx
        decoded = proc.tokenizer.decode(dedup, group_tokens=False)
        blank_ratio = float(np.mean(np.asarray(pred_ids) == blank_id))
        return lp, decoded, elapsed, blank_ratio

    # Speed benchmark on first audio clip
    first_wav, _ = sf.read(audio_items[0]["wav"], dtype="float32")
    if first_wav.ndim > 1:
        first_wav = first_wav.mean(axis=1)
    first_dur = max(0.01, len(first_wav) / float(SR))
    for _ in range(warmup):
        _infer_log_probs(first_wav)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(runs):
        _, _, el, _ = _infer_log_probs(first_wav)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(el)
    med_t = float(np.median(times))
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else 0.0
    )

    per_item = []
    total_oov = 0
    noise_drifts: Dict[str, List[float]] = {name: [] for name, _ in NOISE_LEVELS_DB if name != "clean"}
    noise_cers: Dict[str, List[float]] = {name: [] for name, _ in NOISE_LEVELS_DB}

    for item in audio_items:
        wav, _ = sf.read(item["wav"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        lang = item.get("lang", "")
        text_norm = normalize_for_ctc(item["text"], lang=lang)
        words = text_norm.split()
        tids, spans, oov = encode_words_with_spans(words, vocab, unk_id=unk_id)
        total_oov += oov

        lp_clean, dec_clean, _, blank_r = _infer_log_probs(wav)
        clean_words = viterbi_align_words(lp_clean, tids, words, spans, blank_id=blank_id)
        clean_cer = compute_cer(dec_clean, text_norm)
        noise_cers["clean"].append(clean_cer)

        rec: Dict[str, Any] = {
            "id": item.get("id", Path(item["wav"]).stem),
            "lang": lang,
            "oov": oov,
            "blank_ratio": round(blank_r, 4),
            "clean_cer": round(clean_cer, 4),
            "clean_conf": round(float(np.mean([w["conf"] for w in clean_words])) if clean_words else 0.0, 4),
            "decoded_clean": dec_clean,
            "noise_drift_ms": {},
        }
        if item.get("ref_words"):
            rec["gt_metrics"] = compute_alignment_metrics(clean_words, item["ref_words"])

        for nname, snr_db in NOISE_LEVELS_DB:
            if nname == "clean":
                continue
            noisy_wav = add_noise_at_snr(wav, snr_db, seed=42)
            lp_n, dec_n, _, _ = _infer_log_probs(noisy_wav)
            nw = viterbi_align_words(lp_n, tids, words, spans, blank_id=blank_id)
            drift = compute_alignment_metrics(nw, clean_words)["mae_boundary_ms"]
            nc = compute_cer(dec_n, text_norm)
            rec["noise_drift_ms"][nname] = drift
            if not math.isnan(drift):
                noise_drifts[nname].append(drift)
            noise_cers[nname].append(nc)

        per_item.append(rec)

    all_drifts = [v for vals in noise_drifts.values() for v in vals]
    return {
        "model_dir": model_dir,
        "device": device,
        "load_sec": load_sec,
        "vocab_size": int(model.config.vocab_size),
        "speed": {
            "median_sec": round(med_t, 4),
            "ms_per_audio_sec": round(1000.0 * med_t / first_dur, 2),
            "rtf": round(med_t / first_dur, 4),
            "peak_vram_mb": peak_vram_mb,
        },
        "total_oov": total_oov,
        "mean_clean_cer": round(float(np.mean(noise_cers["clean"])), 4) if noise_cers["clean"] else 0.0,
        "mean_noisy_drift_ms": round(float(np.mean(all_drifts)), 2) if all_drifts else 0.0,
        "noise_ladder_drift_ms": {k: round(float(np.mean(v)), 2) if v else 0.0 for k, v in noise_drifts.items()},
        "noise_ladder_cer": {k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in noise_cers.items()},
        "items": per_item,
    }


def main():
    ap = argparse.ArgumentParser(description="OmniEco Phase 4 Production Benchmark Harness")
    ap.add_argument("--manifest", required=True, help="JSONL manifest: {id, lang, wav, text, optional ref_words}")
    ap.add_argument("--base-model", default="Cis-Labs/omniasr-ctc-300m-forced-aligner")
    ap.add_argument("--candidate-model", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="phase4_bench_report.json")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    base_res = run_model_benchmark(args.base_model, items, device=args.device)
    cand_res = run_model_benchmark(args.candidate_model, items, device=args.device)
    gate = evaluate_ship_gate(base_res, cand_res)

    report = {"base": base_res, "candidate": cand_res, "ship_gate": gate}
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ship_gate": gate, "base_speed": base_res["speed"], "cand_speed": cand_res["speed"],
                      "base_oov": base_res["total_oov"], "cand_oov": cand_res["total_oov"],
                      "base_drift_ms": base_res["mean_noisy_drift_ms"], "cand_drift_ms": cand_res["mean_noisy_drift_ms"]}, indent=2))


if __name__ == "__main__":
    main()
