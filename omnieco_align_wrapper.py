#!/usr/bin/env python3
"""OmniEco Subset-Column Alignment Wrapper (reduces *stored output* emission size from ~7 GB to 13 MB; peak RAM still holds full [T, V] logits during log-softmax)."""
import numpy as np


def extract_subset_emissions(logits: np.ndarray, token_ids, blank_id: int = 0) -> tuple:
    """Projects full [T, V] CTC logits onto only [blank_id] + unique transcript token_ids.

    Returns:
        sub_log_probs: float32 [T, K] log-softmax computed over full vocab FIRST (exact!), then sliced.
        id_to_col: dict mapping original token_id -> column index in sub_log_probs.
    """
    logits = np.asarray(logits, dtype=np.float32)
    m = np.max(logits, axis=-1, keepdims=True)
    log_z = m + np.log(np.sum(np.exp(logits - m), axis=-1, keepdims=True) + 1e-12)

    unique_ids = [int(blank_id)]
    seen = {int(blank_id)}
    for tid in token_ids:
        t = int(tid)
        if t not in seen:
            unique_ids.append(t)
            seen.add(t)

    cols = np.asarray(unique_ids, dtype=np.int64)
    sub_lp = (logits[:, cols] - log_z).astype(np.float32)
    id_to_col = {tid: col for col, tid in enumerate(unique_ids)}
    return sub_lp, id_to_col
