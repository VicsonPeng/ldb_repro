# data/

這個資料夾不進 git（資料不能公開再散布）。

## PIE-Bench（單次編輯）

```
data/PIE-Bench/
  mapping_file.json
  annotation_images/0_random_140/... 9_change_style_80/...
```

**取得方式（擇一）：**

1. **官方：** 填 PnPInversion README 的表單 https://forms.gle/hVMkTABb4uvZVjme9，等下載連結。
2. **我們實際用的鏡像**（官方表單沒有回覆時）：Hugging Face `yanlinli/image-editing-evaluation-handoff`
   ```bash
   python - <<'PY'
   from huggingface_hub import hf_hub_download
   R = "yanlinli/image-editing-evaluation-handoff"
   hf_hub_download(R, "evaluation/PIE-Bench_DirectInversion/data/PIE-Bench_v1/mapping_file.json", repo_type="dataset", local_dir="data/_dl")
   hf_hub_download(R, "archives/image_editing_piebench_inputs.zip", repo_type="dataset", local_dir="data/_dl")
   PY
   unzip -q data/_dl/archives/image_editing_piebench_inputs.zip -d data/_dl/ex
   mkdir -p data/PIE-Bench
   mv data/_dl/ex/PIE-Bench/annotation_images data/PIE-Bench/
   mv data/_dl/evaluation/PIE-Bench_DirectInversion/data/PIE-Bench_v1/mapping_file.json data/PIE-Bench/
   rm -rf data/_dl
   ```
   zip 的 SHA256 是 `7ad1c345c7abf0306251b7f3fcd16b57ac6d50548930c120a01937c1d82c1cd8`。

   這份鏡像的驗證結果（2026-12-11）：
   - 700 張 512×512 的圖。
   - 從 PIE-Bench++（`UB-CVML-Group/PIE_Bench_pp`，另一個獨立上傳）抽了 30 張比對，像素完全相同。
   - 遮罩是局部的，和編輯對象對得上。只有風格轉換（type 9）是整張圖，這是正常的。

**注意：** `UB-CVML-Group/PIE_Bench_pp`（PIE-Bench++）**不能**拿來當替代品。它的遮罩大多是整張圖，每個 prompt 平均有約 2 個編輯，題目和原版不同。

**確認：**
```bash
python -c "from ldb.pie_bench import PIEBench; d=PIEBench(); print(len(d), {k: len(v) for k, v in d.splits.items()})"
# 700 {'tune': 20, 'pilot': 60, 'final': 620}
```

## MagicBrush（多圖層編輯）

放在 `data/MagicBrush/`。
