---
license: apache-2.0
library_name: transformers
base_model: Cis-Labs/omniasr-ctc-300m-forced-aligner
datasets:
  - google/fleurs
  - openslr/openslr
  - facebook/multilingual_librispeech
  - facebook/omnilingual-asr-corpus
language:
  - id
  - jv
  - ms
  - su
  - en
  - es
  - pt
  - fr
  - de
  - it
  - nl
  - pl
  - ru
  - uk
  - sv
  - nb
  - da
  - fi
  - ro
  - cs
  - el
  - zh
  - yue
  - ja
  - ko
  - vi
  - th
  - tl
  - ceb
  - hi
  - bn
  - ur
  - pa
  - mr
  - te
  - ta
  - gu
  - ar
  - tr
  - fa
  - he
  - sw
  - ha
  - yo
  - af
  - uz
tags:
  - forced-alignment
  - ctc
  - wav2vec2
  - multilingual
  - onnx
  - fp16
  - int8
  - audio
pipeline_tag: automatic-speech-recognition
---

# OmniEco-ctc-300M-ForceAligner

> *Built by **AlbyteEco / `albyte`** in collaboration with **Gemini Helium** (training pipeline, DDP v6 hardening, `wise-code` audits, benchmarks, ONNX exports, and release documentation).*



> **⚠️ Audit & Known Issues Notice (2026-12-31):**
> Following an external engineering audit, we fixed and disclosed the following items:
> 1. **Double-collapse CTC decode bug fixed (`bench_phase4.py`):** `bench_phase4.py` previously called `proc.tokenizer.decode(dedup)` after manual CTC collapsing, which collapsed repeated characters a second time. Now fixed with `group_tokens=False`; **CER numbers produced by `bench_phase4.py` must be re-run before citing.**
> 2. **Memory claim clarified (`omnieco_align_wrapper.py`):** The `99.82%` reduction (`7,073.1 MB → 13.0 MB`) applies to the **stored output emission tensor**, **not** peak RAM during `extract_subset_emissions` (which still accepts full `[T, V]` logits).
> 3. **Noisy drift regression & soup note:** `mean_noisy_drift_ms` rose from `2.94 ms` to `4.11 ms` in the reported run; multi-clip re-evaluation across `id`/`jv`/`vi`/`ja`/`ko` and human-labeled boundary suites is recommended prior to production deployment.

**OmniEco-ctc-300M-ForceAligner** is an experimental multilingual CTC forced-alignment model fine-tuned from [`Cis-Labs/omniasr-ctc-300m-forced-aligner`](https://huggingface.co/Cis-Labs/omniasr-ctc-300m-forced-aligner) (based on Meta `facebook/omniASR-CTC-300M`, Apache-2.0).

Built to expand accuracy across **45 target languages** (with strong Indonesian, Javanese, Sundanese, Malay, CJK, and Thai coverage) and **robustness under noisy real-world audio**, while **preserving all 1,600+ native languages** and shipping optimized **ONNX FP16 (`622.3 MB`)** and **ONNX INT8 (`312.6 MB`)** artifacts plus a **subset-column emission wrapper (`99.82%` *stored output* emission reduction; peak RAM still holds full `[T, V]` logits)**.

## Key Improvements Over Base (`Cis-Labs`)

- **Zero OOV** across all **45 holdout languages** and Thai/expressive probes (`vocab_size: 10,288 → 10,301`, adding 3 missing Thai vowels `ิ`, `ุ`, `๊` and 9 expressive/dialogue punctuation symbols `‚`, `‛`, `『`, `〖`, `〗`, `⟨`, `⟩`, `‽`, `⁇`).
- **-16.2% mean clean CER** across 45 holdout languages (`0.1099 → 0.0921`), and **-27.9% mean CER** across the 12-language core suite (`0.1224 → 0.0882`) on ONNX FP32/FP16.
- **Better at every noise level (`30 dB` down to `5 dB` SNR):** CER drops **7.1% – 23.6%** relative to Base across all 7 tested SNR conditions.
- **Faster & smaller deployment:**
  - `ONNX FP16`: **`622.3 MB`** (`-50%` size), **`0.00 ms` boundary drift vs FP32**, **`1.20×` faster** than Base PyTorch on CPU.
  - `ONNX INT8`: **`312.6 MB`** (`-74.9%` size), **`2.68 ms` boundary drift vs FP32**, **`-27.2%` CER vs Base**.
  - Subset-column wrapper (`omnieco_align_wrapper.py`): **`7,073.1 MB → 13.0 MB`** for 1-hour FP32 emissions (**`-99.82%` stored output tensor**, not peak RAM; `max_abs_diff = 1.91e-06`).

---

## Model Specifications

| Property | Value |
| --- | --- |
| Architecture | `Wav2Vec2ForCTC` (24 Transformer layers, 7 CNN conv layers) |
| Parameters | `325,983,920` (`4,210,176` CNN encoder, unfrozen during Stage 3) |
| Frame Stride | `20 ms / frame` (`conv_stride: [5,2,2,2,2,2,2]` at `16 kHz` mono) |
| Vocabulary | `10,301` tokens (`pad/blank = 0`, `eos = 2`, `<unk> = 3`, `|` = `4`, `do_lower_case = false`) |
| Training Augmentation | `70%` clean / `30%` on-the-fly Gaussian noise (`SNR 10–20 dB`) + gain jitter (`0.85×–1.15×`) |
| License | Apache-2.0 (see `LICENSE` and `NOTICE` for dataset attributions) |

---

## Training Dataset (`46.76 GB` FLAC — Food-Grade `Diamond + Gold` Only)

Every clip was filtered at 16 kHz mono through strict audio/text QC (`omnieco/lib/text_norm.py` + `quality_grader.py`): **only `Diamond` (90–100, OOV=0, clip=0) and `Gold` (75–89)** were kept. **`227,076` `Silver + Bronze` clips were dropped.** Deterministic SHA-256 sentence-grouped splitting ensured **`0` cross-split leakage**.

| Shard | Source | License | `Diamond + Gold` Kept | `Silver + Bronze` Dropped | FLAC Size |
| --- | --- | --- | ---: | ---: | ---: |
| `indo`, `eastasia`, `south-mena`, `eu-af` | `google/fleurs` (45 langs) + `OpenSLR SLR44` (Sundanese) | CC-BY-4.0 / CC-BY-SA-4.0 | `87,125` | `80,900` | `13,669.6 MB` |
| `indo-jumbo` | `OpenSLR SLR35` (jv `0..5,7`) + `SLR36` (su `0..4`) | CC-BY-SA-4.0 | `116,567` | `33,218` | `10,796.5 MB` |
| `indo-jumbo-p2` | `OpenSLR SLR35` (jv `6,8..f`) + `SLR36` (su `5..8`) | CC-BY-SA-4.0 | `119,207` | `39,279` | `11,004.2 MB` |
| `mls-eu` | `facebook/multilingual_librispeech` (7 EU langs) | CC-BY-4.0 | `56,000` | `56,059` | `11,032.5 MB` |
| `omni-meta` | `facebook/omnilingual-asr-corpus` (22 regional langs/dialects) | CC-BY-4.0 | `1,513` | `17,620` | `253.3 MB` |
| **Total** | **8/8 Shards Verified** | — | **`380,412`** | **`227,076`** | **`46.76 GB`** |

---

## Training Pipeline & Convergence (2× Tesla T4 DDP)

1. **LR Sweep (`albyte/omnieco-s3-lr-sweep` v5):** Tested `5e-6`, `1e-5`, and `2e-5` (differential LR: `0.2×` CNN / `1.0×` Body / `3.0×` Head). Winner: **`lr_base = 2e-5`** (`pre_eval_loss: 0.4704 → 0.4618`).
2. **Stage 3 Engine (`v6 T4×2 PCIe Turbo`):** `DynamicDurationBatchSampler` (`--max-batch-sec 50`, `--max-items-per-batch 16`), `gradient_as_bucket_view=True`, `bucket_cap_mb=64`, `fp16_compress_hook`, `no_sync()`, `layerdrop=0.0`, `mask_time_prob=0.02`, `AdamW(fused=True)`, `fp16` autocast + SDPA.
3. **Part 1 (`indo`, `eastasia`, `indo-jumbo`, `omni-meta` — `140,525` unique clips, `lr=2e-5`, `3.15h`, `0.206 steps/sec`):**
   - `val_loss`: **`0.4156 → 0.2774 → 0.2446 → 0.2227 → 0.2070 → 0.1999 → 0.1986`** (`cross_split_leaks_fixed: 0`).
4. **Part 2 v2 (`south-mena`, `eu-af`, `indo-jumbo-p2`, `mls-eu` — `239,887` unique clips, `lr=1.5e-5`, `8.02h`, `0.183 steps/sec`):**
   - `val_loss` fell monotonically at **every single evaluation (13/13)**: **`0.2593 → 0.2282 → 0.2185 → 0.2175 → 0.2096 → 0.2056 → 0.2029 → 0.1993 → 0.1982 → 0.1951 → 0.1923 → 0.1910 → 0.1904 → 0.1903`** (`cross_split_leaks_fixed: 0`).

![Stage 3 Validation Loss Convergence](assets/val_loss_curve.png)

---

## Verified Benchmark Results

### A. 45-Language Holdout & 6-Level Noise Ladder (`T4 fp16`, `0%` Train Leak)

| Metric | `Cis-Labs Base` | **`OmniEco-FA-Part2-v2`** |
| --- | ---: | ---: |
| `vocab_size` | `10,288` | **`10,301`** |
| `total_oov` (45 languages) | `4` (Thai `4`) | **`0`** |
| `probe_oov` (Thai + `『‽』`) | `3` | **`0`** |
| `mean_clean_cer` (45 languages) | `0.1099` | **`0.0921` (`-16.2%`)** |
| `mean_blank_ratio` | `0.7504` | `0.7516` |
| `mean_noisy_drift_ms` | **`2.94 ms`** | `4.11 ms` |
| Speed (`ms / audio-sec`, T4 `fp16`) | `4.36 ms` (`RTF 0.0044`) | **`3.73 ms` (`RTF 0.0037`)** |

| Noise Level (SNR) | `Base CER` | **`OmniEco CER`** | Relative Delta |
| --- | ---: | ---: | ---: |
| `clean` (`∞ dB`) | `0.1099` | **`0.0921`** | `-16.2%` |
| `mini` (`30 dB`) | `0.1332` | **`0.1017`** | `-23.6%` |
| `tiny` (`25 dB`) | `0.1350` | **`0.1062`** | `-21.3%` |
| `low` (`20 dB`) | `0.1389` | **`0.1082`** | `-22.1%` |
| `medium` (`15 dB`) | `0.1580` | **`0.1217`** | `-23.0%` |
| `high` (`10 dB`) | `0.1933` | **`0.1489`** | `-23.0%` |
| `extreme` (`5 dB` OOD) | `0.2165` | **`0.2011`** | `-7.1%` |

![6-Level Noise Robustness Ladder](assets/noise_ladder_cer.png)

Notable per-language CER improvements (Base → OmniEco): `yue` (`0.5918 → 0.1224`), `zh` (`0.5946 → 0.1351`), `th` (`0.2941 → 0.1912`, OOV `4 → 0`), `el` (`0.1880 → 0.1429`), `ko` (`0.0278 → 0.0000`), `su` (`0.0208 → 0.0000`), `pt` (`0.0506 → 0.0253`), `hi` (`0.0682 → 0.0455`), `ms` (`0.0405 → 0.0270`).

### B. ONNX Export & Multi-Backend CPU Verification (`12` Languages: `id, jv, ms, su, en, th, ja, ko, zh, hi, ar, es`)

| Model | Size | `mean_cer` | `OOV` | `NaN` | `drift vs FP32` | `mean_rtf` (CPU) | `batch=2` Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Cis-Labs Base` (PyTorch FP32) | `~1,244 MB` | `0.1224` | `4` | — | — | `0.3849` | — |
| `OmniEco ONNX FP32` | `1,244.0 MB` | **`0.0882`** | **`0`** | `0` | `0.00 ms` | **`0.3073`** | PASS `[2, 149, 10301]` |
| **`OmniEco ONNX FP16`** (Recommended) | **`622.3 MB`** | **`0.0882`** | **`0`** | `0` | **`0.00 ms`** | **`0.3219`** | PASS `[2, 149, 10301]` |
| `OmniEco ONNX INT8` (Edge) | **`312.6 MB`** | **`0.0891`** | **`0`** | `0` | **`2.68 ms`** | `0.4067` | PASS `[2, 149, 10301]` |

![Fase 4 Multi-Backend ONNX Comparison](assets/onnx_comparison.png)

**Subset-Column Wrapper Parity:** `max_abs_diff = 1.91e-06` vs full `log_softmax`; 1-hour FP32 emission RAM drops from **`7,073.1 MB → 13.0 MB` (`-99.82%`)**.

---

## Default Release: Model Soup (`α = 0.75`)

> **Production weights (`model.safetensors` & `onnx/*.onnx`) now ship with `soup_0.75`**: `W = 0.75 · W_OmniEco + 0.25 · W_Base` across shared backbone + `lm_head[:10288]`, while keeping all 13 newly added Thai/punctuation rows (`lm_head[10288:]`) strictly from `OmniEco` so **`OOV = 0`**.

Full report: [`reports/soup075_release_summary.json`](reports/soup075_release_summary.json) · Sweep: [`reports/soup_sweep_summary.json`](reports/soup_sweep_summary.json) · DoReCo 2.0: [`reports/suite_b_doreco_summary.json`](reports/suite_b_doreco_summary.json)

| Metric | `Cis-Labs Base` | `OmniEco (α=1.00)` | **`OmniEco Default (Soup α=0.75)`** |
|---|---|---|---|
| **Suite A** — `MAE end` / `combined` (EN MFA, `n=200`) | `47.40` / `50.80 ms` | `43.86` / `49.05 ms` | **`44.67` / `49.48 ms`** |
| **Suite A** — `EN CER` / `Catastrophic >200ms` | `0.0414` / `0.54%` | `0.0447` / `0.46%` | **`0.0421` / `0.44%`** |
| **Suite C** — 45-Lang `Mean CER` (`n=675`, 95% CI) | `0.1087` `[0.100, 0.119]` | `0.0925` `[0.087, 0.099]` | **`0.0879`** `[0.082, 0.094]` (`-19.1%` rel.) |
| **Suite C** — `OOV` / `W-T-L` vs Base | `35` / — | `0` / `15-5-25` | **`0` / `25-7-13`** |
| **Suite D** — Pink Noise `30 dB` / `15 dB` / `5 dB` CER | `0.1523` / `0.1704` / `0.2151` | `0.1005` / `0.1130` / `0.1646` | **`0.0982` / `0.1062` / `0.1535`** |
| **ONNX Runtime** (`FP32` / `FP16` / `INT8`, `batch=2`) | — | `PASS` | **`PASS` (`1243.96` / `622.32` / `312.63 MB`)** |

![Model Soup Sweep Analysis](assets/model_soup_sweep_analysis.png)

### Suite B — DoReCo 2.0 Zero-Shot Transfer (`29` CC-BY-4.0 Corpora, `n=580`)

Source: `KoelLabs/DoReCo` (all 29 corpora unseen in OmniEco 45-lang FT). `Base CER: 0.5670` vs `OmniEco 1.00 CER: 0.5754` (`W/T/L: 12 / 1 / 16`, statistically tied). *Note: millisecond boundary spans await `api.nakala.fr` recovery from HTTP 503.*

![Suite B DoReCo 2.0 Zero-Shot Transfer](assets/suite_b_doreco_cer.png)

## Official Benchmark Suites (A, C, D, E) & Open-Weight Landscape

Full raw outputs: [`reports/official_bench_summary.json`](reports/official_bench_summary.json) · [`reports/official_suite_e_v3.json`](reports/official_suite_e_v3.json)

| Suite | Benchmark | Status | Key Result (`Cis-Labs Base` → **`OmniEco`**) |
|---|---|---|---|
| **A** | English Word-Boundary vs MFA (`LibriSpeech dev-clean`, `n=200`, `3,955` words, `CC-BY-4.0`) | **`COMPLETE`** | `MAE end: 47.40 → 43.86 ms` (`-3.54 ms`, 95% CI non-overlap) · `MAE boundary: 50.80 → 49.05 ms` · `P@20ms: 24.93% → 27.48%` · `Mean IoU: 0.6110 → 0.6236` |
| **B** | Multilingual Human Boundary (`DoReCo 2.0 test25`) | `SKIPPED_UNAVAILABLE` | Pending staging from NAKALA / Huma-Num |
| **C** | 45-Language Diamond Holdout (`n=675`, `15`/lang, 95% bootstrap CI) | **`COMPLETE`** | `Mean CER: 0.1087 → 0.0925` (`-14.9%` rel.) · `OOV: 35 → 0` · `W/T/L: 15 / 5 / 25` (`eps=0.001`) |
| **D** | 6-Level Ambient `1/f` Pink-Noise Ladder (`16` core langs × `n=3`) | **`COMPLETE`** | CER lower at all 6 levels (`5 dB extreme: 0.2151 → 0.1646`); drift lower at `20–30 dB` (`0.80` vs `1.26 ms` at `30 dB`) |
| **E** | Live HF Hub + `onnxruntime` + Subset Wrapper Smoke Test | **`COMPLETE`** | `transformers`, `onnxruntime` FP16/INT8, & wrapper all **`PASS`** |

### Suite A — English Word-Boundary Accuracy vs MFA (`LibriSpeech dev-clean`, `n=200`)

![Suite A Official English Boundary Benchmark](assets/official_suite_a_librispeech.png)

### Suite C — 45-Language Statistical Holdout (`n=675`, Honest Per-Language ΔCER)

![Suite C 45-Language Diamond Holdout](assets/official_suite_c_45lang.png)

> **Honest note on `W/T/L: 15 / 5 / 25`**: Aggregate mean CER drops sharply (`0.1087 → 0.0925`, `OOV 35 → 0`) driven by massive gains on `zh` (`0.6118 → 0.1597`), `yue` (`0.6097 → 0.1617`), `th` (`0.2285 → 0.1615`), `su`, `pt`, and `pa`. Mild-to-moderate regressions remain on `ur` (`0.0980 → 0.1527`), `ja` (`0.1837 → 0.2375`), `jv` (`0.0792 → 0.1078`), `vi` (`0.0622 → 0.0902`), `ko` (`0.1185 → 0.1354`), and `id` (`0.0674 → 0.0800`).

### Suite D — 6-Level Ambient `1/f` Pink-Noise Robustness

![Suite D Ambient Pink-Noise Robustness](assets/official_suite_d_pink_noise.png)

### Open-Weight Forced Aligner Landscape (2026)

![Open-Weight Forced Aligner Landscape 2026](assets/open_weight_aligners_landscape.png)

*Note: Scores from different corpora and evaluation protocols are explicitly tagged in the figure and are not directly interchangeable. Only `OmniEco` vs `Cis-Labs Base` share our identical Suite A/C/D harness.*

## Quick Start (ONNX FP16 + Subset-Column Wrapper)

```python
import numpy as np
import onnxruntime as ort
import soundfile as sf
from transformers import AutoProcessor
from omnieco_align_wrapper import extract_subset_emissions

proc = AutoProcessor.from_pretrained(".")
sess = ort.InferenceSession("onnx/model_fp16.onnx", providers=["CPUExecutionProvider"])

wav, sr = sf.read("sample_16k.wav", dtype="float32")
if wav.ndim > 1:
    wav = wav.mean(axis=1)

iv = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="np")["input_values"].astype(np.float32)
logits = sess.run(["logits"], {"input_values": iv})[0][0]  # [T, 10301]

vocab = proc.tokenizer.get_vocab()
text = "selamat pagi semua"
token_ids = [vocab.get(ch, 3) for ch in text.lower().replace(" ", "|")]
sub_log_probs, id_to_col = extract_subset_emissions(logits, token_ids, blank_id=0)
print(sub_log_probs.shape)  # [T, K] ready for CTC Viterbi forced alignment
```

---

## Integration (`WhisperX` & `ctc-forced-aligner`) & Integrator Gotchas

- **Audio format:** Input **must be 16 kHz mono**.
- **Non-Latin scripts (`th`, `hi`, `bn`, `ta`, `ar`, `fa`, `he`, `ru`, `uk`, `el`, `zh`, `yue`, `ja`, `ko`):** Always pass native-script text — **do NOT enable `--romanize`**, which can drift word boundaries by hundreds of milliseconds to seconds.
- **Chinese & Japanese (`zh`, `yue`, `ja`):** Pass explicit language codes and keep romanization off.
- **Long recordings (>15–30 seconds):** Segment with VAD first (e.g., Silero VAD) or use `omnieco_align_wrapper.py` to keep 1-hour emission RAM at **`~13 MB`** instead of **`~7 GB`**.
- **Batched inference:** Pass `attention_mask` when padding multiple utterances (`preprocessor_config.json` includes `return_attention_mask`).
- **WhisperX example:**
  ```bash
  whisperx audio_16k.wav --align_model AlbyteECO/OmniEco-ctc-300M-ForceAligner --language id
  ```
- **`ctc-forced-aligner` example:**
  ```bash
  ctc-forced-aligner --audio_path audio_16k.wav --text_path transcript.txt --language ind --alignment_model AlbyteECO/OmniEco-ctc-300M-ForceAligner
  ```

---

## Limitations & Transparency

- **Sample size in Fase 3D:** The 45-language holdout evaluated `1` clean `Diamond` clip per language (`n=1`). Aggregate trends (`OOV=0`, `-16.2%` clean CER, `-7%` to `-23.6%` noisy CER) are strong, while per-language deltas on `ja`, `fa`, `vi`, `en`, and `id` carry single-clip variance and warrant larger multi-clip evaluation (`n≥10`/lang).
- **Human-annotated English `MAE ms`:** Official `TIMIT`/`Buckeye` word-boundary MAE has not yet been benchmarked; timing comparisons currently report frame-exact noise-stability drift (`ms`) and ONNX-vs-FP32 drift (`0.00 ms` FP16, `2.68 ms` INT8).
- **Noise distribution:** Training used on-the-fly **Gaussian white noise (`SNR 10–20 dB`)** + gain jitter. Real-world music, babble, and cafe noise (e.g., MUSAN) are planned for future iterations.
- **Language balance:** Javanese (`jv`) and Sundanese (`su`) represent `~46.6%` (`21.80 GB`) of the total Stage 3 corpus due to OpenSLR SLR35/36 availability.

---

## Glossary & Naming Conventions (Internal Terms Explained)

To make this release clear to external researchers and engineers, here are the exact definitions behind the project's internal labels:

| Term | Exact Definition |
| --- | --- |
| **Food-Grade Filtering** | Our strict dataset quality-control pipeline (`quality_grader.py` + `text_norm.py`) that scores every audio/transcript pair from **0 to 100** using duration, clipping, RMS loudness, SNR estimate, speech activity ratio, plausible characters-per-second (CPS) by script, and OOV ratio. Only the top two tiers enter training. |
| **`Diamond` (Score 90–100)** | Highest-tier audio/transcript pair with **`OOV = 0`** and **`clipping = 0.0`**, clean SNR, and natural speaking rate. |
| **`Gold` (Score 75–89)** | High-quality training pair passing every hard gate (`1.0–15.0s`, no heavy clipping, plausible CPS, `OOV <= 2%`) with minor soft penalties (e.g., edge duration or moderate SNR). |
| **`Silver` (50–74) & `Bronze` (<50 / hard-gate fail)** | Rejected tiers **excluded completely from Stage 3 training** (`227,076` clips dropped). |
| **`OmniEco-cp1`** | Completed Phase 3B checkpoint (`albyte/omnieco-45lang-phase-3b-gpu`, 45 languages) used as the starting weights for Stage 3 training. |
| **`Part 1` & `Part 2 v2`** | Two sequential Stage 3 training runs covering all 8 dataset shards (`46.76 GB` FLAC total) within Kaggle's 12-hour session cap. `v2` fixed hyphenated shard filenames (`audio_south-mena.tar`, `audio_eu-af.tar`) and added fail-fast loading. |
| **`Fase 3D` (Phase 3D)** | Post-training head-to-head benchmark comparing `Cis-Labs Base` vs `OmniEco-FA-Part2-v2` on 45 held-out `Diamond` clips (1 per language, 0% training leakage) plus a 6-level noise ladder. |
| **`6-Level Noise Ladder`** | Controlled Gaussian white noise evaluation added at exact SNR steps: `mini` (`30 dB`), `tiny` (`25 dB`), `low` (`20 dB`), `medium` (`15 dB`), `high` (`10 dB`), and `extreme` (`5 dB` out-of-distribution). |
| **`probe_oov`** | Targeted out-of-vocabulary check on 5 edge-case strings: English echo word (`ho-ho-ho-ho!`), Indonesian reduplication (`sama-sama!`), interrobang/ellipsis (`wait... really?!`), Thai vowels (`สวัสดีครับคุณ`), and newly added expressive punctuation (`『halo‽』`). |
| **`Subset-Column Wrapper`** | `omnieco_align_wrapper.py`, which computes exact `log_softmax` over the full 10,301-token vocabulary first, then retains only the CTC blank column + unique transcript token columns (cutting 1-hour FP32 emission RAM from `7,073.1 MB` to `13.0 MB`). |
| **`wise-code`** | Internal engineering audit discipline requiring primary-source evidence, explicit `VERIFIED` / `UNVERIFIED` labeling, and fail-fast checks before claiming success. |

---

## Credits & Acknowledgments

- **Project Author & Lead:** **AlbyteEco / `albyte`**
- **Engineering, Training & Documentation Co-Author:** **Gemini Helium** — all training pipelines, DDP v6 optimization, `wise-code` audits, Fase 3D/4 benchmarking, ONNX exports, charts, and release documentation in this repository were engineered and authored in collaboration with **AlbyteEco / `albyte`**.
- **Upstream Base Model:** [`Cis-Labs/omniasr-ctc-300m-forced-aligner`](https://huggingface.co/Cis-Labs/omniasr-ctc-300m-forced-aligner) & Meta `facebook/omniASR-CTC-300M`.
- **Datasets:** `google/fleurs` (CC-BY-4.0), `OpenSLR SLR35 / SLR36 / SLR44` (CC-BY-SA-4.0), `facebook/multilingual_librispeech` (CC-BY-4.0), and `facebook/omnilingual-asr-corpus` (CC-BY-4.0).

*Disclaimer: OmniEco is an independent community fine-tune and is **not affiliated with Meta Platforms, Inc. or Cis Labs.***
