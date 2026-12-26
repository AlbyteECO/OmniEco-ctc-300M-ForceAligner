# Changelog — OmniEco-ctc-300M-ForceAligner

All notable changes from the upstream base checkpoint to the `v1.0` production release.

## v1.0 (2026-12-26)

### Model & Vocabulary
- Fine-tuned from `Cis-Labs/omniasr-ctc-300m-forced-aligner` (Meta `facebook/omniASR-CTC-300M`, Apache-2.0) via `OmniEco-cp1` (`albyte/omnieco-45lang-phase-3b-gpu`).
- Expanded vocabulary non-destructively from **`10,288` → `10,301`** tokens (preserving all 1,600+ native languages):
  - **3 missing Thai vowel/tone marks:** `ิ` (`U+0E34`), `ุ` (`U+0E38`), `๊` (`U+0E4A`).
  - **9 expressive/dialogue characters:** `‚`, `‛`, `『`, `〖`, `〗`, `⟨`, `⟩`, `‽`, `⁇`.
  - Fixed uppercase `<cased_ID> → <unk>` regression via lossless CTC normalization (`text_norm.py`).

### Dataset (`46.76 GB` FLAC — Food-Grade `Diamond + Gold` Only)
- Curated 8 shards across `google/fleurs` (45 languages), `OpenSLR SLR35/36/44`, `facebook/multilingual_librispeech` (7 EU languages), and `facebook/omnilingual-asr-corpus` (22 regional dialects).
- Kept **`380,412` `Diamond + Gold` clips**; dropped **`227,076` `Silver + Bronze` clips**.
- Verified **`0` cross-split sentence leakage** (`cross_split_leaks_fixed: 0` in both Part 1 and Part 2 v2).
- Applied on-the-fly **`70%` clean / `30%` Gaussian noise (`SNR 10–20 dB`) + gain jitter (`0.85×–1.15×`)**.

### Training & Optimization
- LR Sweep v5 selected **`lr_base = 2e-5`** (`0.2×` CNN / `1.0×` Body / `3.0×` Head).
- Engine **v6 T4×2 PCIe Turbo** (`DynamicDurationBatchSampler`, `gradient_as_bucket_view=True`, `bucket_cap_mb=64`, `fp16_compress_hook`, `no_sync()`, `layerdrop=0.0`, `mask_time_prob=0.02`).
- **Part 1** (`140,525` unique clips, `lr=2e-5`, `3.15h`, `0.206 steps/sec`): `val_loss 0.4156 → 0.1986`.
- **Part 2 v2** (`239,887` unique clips, `lr=1.5e-5`, `8.02h`, `0.183 steps/sec`): `val_loss 0.2593 → 0.1903` (monotonic drop across all 13/13 evaluations).

### Verification & Efficiency (Fase 3D & Fase 4)
- **45-language holdout (T4 `fp16`):** `OOV 4 → 0`, `probe_oov 3 → 0`, `mean_clean_cer 0.1099 → 0.0921` (`-16.2%`), lower CER at all 7 noise levels (`clean` to `5 dB` extreme), `RTF 0.0044 → 0.0037`.
- **ONNX Exports & 12-language CPU test:**
  - `ONNX FP32` (`1,244.0 MB`): `mean_cer 0.0882` (`-27.9%` vs Base `0.1224`), `RTF 0.3073`, `batch=2 PASS`.
  - `ONNX FP16` (`622.3 MB`): `mean_cer 0.0882`, **`0.00 ms` drift vs FP32**, `RTF 0.3219` (`1.20×` faster than Base CPU), `batch=2 PASS`.
  - `ONNX INT8` (`312.6 MB`): `mean_cer 0.0891`, **`2.68 ms` drift vs FP32**, `RTF 0.4067`, `batch=2 PASS`.
- **Subset-Column Wrapper (`omnieco_align_wrapper.py`):** `max_abs_diff = 1.91e-06` (Kaggle) / `9.54e-07` (local), cutting 1-hour FP32 emission RAM from **`7,073.1 MB → 13.0 MB` (`-99.82%`)**.

### Credits
- **AlbyteEco / `albyte`** — Project lead, curation, training execution, QA.
- **Gemini Helium** — Pipeline architecture, DDP v6 hardening, `wise-code` audits, benchmarking, ONNX export, and release documentation.
