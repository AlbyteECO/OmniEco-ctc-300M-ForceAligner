# ONNX Weights Directory (`onnx/`)

Place the exported ONNX weights from Kaggle kernel **`albyte/omnieco-fase-4-onnx-export`** here before pushing to Hugging Face Hub (keeps standard `transformers.js` / ONNX Runtime layout):

| Kaggle Output File | Recommended Repo Path | Size | Verified Notes |
| --- | --- | ---: | --- |
| `omnieco_fp32.onnx` | `onnx/model.onnx` | `1,244.0 MB` | Exact parity (`max_abs_diff=0.0026`), `batch=2 PASS` |
| `omnieco_fp16.onnx` | `onnx/model_fp16.onnx` | `622.3 MB` | **Recommended**: `0.00 ms` drift vs FP32, `1.20×` faster than Base CPU, `batch=2 PASS` |
| `omnieco_int8.onnx` | `onnx/model_quantized.onnx` | `312.6 MB` | Edge/storage variant: `2.68 ms` drift vs FP32, `mean_cer 0.0891`, `batch=2 PASS` |
