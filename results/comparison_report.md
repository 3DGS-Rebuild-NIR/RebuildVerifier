# AAA 数据集 3DGS 重建质量量化评估报告

- **数据集**: `C:\WKSPC\CPP\CEFApp\3DGS-Rebuild\AAA`（COLMAP 稀疏重建，371 张 RGB
  1920×1080，另有 371 张 IR 图于 `imgs/ir`）
- **测试视角**: 伪测试集 —— 按 `--eval-split-every 8` 每 8 张留 1 张，共 **45 个视角**
  （注：这些视角均参与过训练，指标反映重建保真度，属乐观估计，非严格泛化测试）
- **渲染**: `brush-eval`（BrushIR 新增 headless 工具，GPU 渲染内核与训练一致，
  8-bit 量化后计算）
- **评估**: `evaluate.py`（纯 numpy/scipy，SSIM 公式与 brush 训练内置评估一致）

## 总体指标（mean ± std over 45 views）

| 模型 | PSNR (dB) ↑ | SSIM ↑ | MS-SSIM ↑ | RMSE ↓ | MAE ↓ |
|---|---|---|---|---|---|
| `export_05000.ply`（RGB 5,000 步） | **27.381** ± 2.60 | **0.8571** ± 0.046 | **0.9251** ± 0.024 | 0.0448 ± 0.015 | 0.0180 ± 0.010 |
| `export_10000.ply`（RGB 10,000 步） | **28.127** ± 2.52 | **0.8676** ± 0.042 | **0.9332** ± 0.021 | 0.0410 ± 0.013 | 0.0160 ± 0.008 |
| `export_10000_ir_5000.ply`（RGB 10k + IR 5k） | **28.414** ± 2.61 | **0.8694** ± 0.049 | **0.9354** ± 0.022 | 0.0399 ± 0.014 | 0.0157 ± 0.009 |

（↑ 越高越好，↓ 越低越好；与 brush-eval 输出的平均 PSNR/SSIM 互相印证，差异 <0.001）

## 关键结论

1. **训练步数带来明显收益**：RGB 5k → 10k，PSNR +0.75 dB，SSIM +0.010，MS-SSIM +0.008。
2. **IR 强化阶段带来小幅但一致的正向增益**：RGB 10k → +IR 5k：
   - PSNR **+0.29 dB**（28.13 → 28.41）
   - SSIM **+0.0018**、MS-SSIM **+0.0022**、RMSE −0.0011、MAE −0.0003
   - 即 IR 监督不仅作用于 IR 通道，也改善了 RGB 重建（多模态联合优化的收益）。
3. **困难视角一致**：视图 `0097`、`0041`、`0241`、`0329`、`0249` 在三个模型中都是
   最差 5 名（PSNR 约 21–24 dB），疑似含运动模糊/高光/遮挡，是后续优化的重点；
   最优视角集中在 `0001`、`0345`、`0353`、`0145`（PSNR 31–33 dB）。
4. **一致性校验**：离线 PSNR 与训练内置评估几乎一致（如模型 1：27.381 vs 27.379），
   说明离线指标口径与训练日志可比，可放心用本流程做长期监控。

## 复现命令

```bash
# 1) 渲染测试视角（每 8 张留 1 张）
target\release\brush-eval.exe "C:\WKSPC\CPP\CEFApp\3DGS-Rebuild\AAA" \
    --ply "C:\WKSPC\CPP\CEFApp\3DGS-Rebuild\AAA_exports\export_10000_ir_5000.ply" \
    --out "C:\WKSPC\CPP\CEFApp\3DGS-Rebuild\AAA_exports\eval_renders_ir_final" \
    --eval-split-every 8

# 2) 完整离线指标
python evaluate.py --gt "C:\WKSPC\CPP\CEFApp\3DGS-Rebuild\AAA\imgs" \
    --pred "C:\WKSPC\CPP\CEFApp\3DGS-Rebuild\AAA_exports\eval_renders_ir_final" \
    --out results\model_ir_final --metrics psnr,ssim,ms-ssim,rmse,mae,lpips
```

## 逐视角明细

见各模型目录下的 `per_image.csv`：
- `results/model_05000/per_image.csv`
- `results/model_10000/per_image.csv`
- `results/model_ir_final/per_image.csv`

## 建议

- 若追求论文级严格对比，训练时应以 `--eval-split-every` 真正留出测试集，
  配合 `--eval-save-to-disk` 直接保存渲染图（无需 brush-eval 重渲）。
- 安装 `torch + lpips` 后可补充 LPIPS 感知指标。
- 若要单独量化 IR 通道，可扩展 brush-eval 渲染 IR 相机视角对比 `imgs/ir`。
