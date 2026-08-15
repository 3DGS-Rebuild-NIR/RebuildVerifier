# 3DGS 重建质量量化评估工具

针对 **Brush IR**（融合红外与 RGB 双模态的 3D Gaussian Splatting 重建系统）等
3DGS 项目设计的**离线**量化评估工具：将重建（渲染）出的测试视图与 ground-truth
测试视图逐张对比，输出论文标准的新视角合成指标。

## 支持的指标

| 指标 | 说明 | 与 Brush IR 训练内置评估的关系 |
|---|---|---|
| **PSNR** (dB) | 全通道 MSE 换算，数据范围 [0,1]，8-bit 量化口径 | 与 `eval.rs` 中 `ln(1/mse)*10/ln(10)` 一致 |
| **SSIM** | 11-tap Gaussian (σ=1.5)，C1=0.01²，C2=0.03²，各通道平均 | 与 `brush-loss` 的 fused kernel 公式一致 |
| **MS-SSIM** | 5 尺度多尺度 SSIM（Wang et al. 2003） | 训练中未提供，本工具补充 |
| **RMSE / MAE** | 全通道均方根误差 / 平均绝对误差 | 训练中未提供，本工具补充 |
| **LPIPS**（可选） | AlexNet 感知距离（越小越好） | 需 `torch` + `lpips` 包 |

> 所有指标均在图像原始存储色空间（通常为 sRGB 8-bit）上计算；
> SSIM/PSNR 的公式与参数和 Brush IR 训练内置评估**逐项一致**，
> 因此离线结果可与训练日志中的 `avg_psnr / avg_ssim` 互相校验。
> 渲染图在保存为 PNG 时已完成 8-bit 量化，等价于 `eval.rs` 中的
> `(x*255).round()/255` 预处理。

## 安装

```bash
pip install numpy Pillow          # 必需
pip install scipy                 # 可选：加速 SSIM/MS-SSIM 卷积
pip install torch lpips           # 可选：启用 LPIPS 指标
```

## 快速验证（无需真实数据）

```bash
python evaluate.py --demo
```

会在 `eval_output/demo_data/` 生成 6 张合成 GT/渲染图并跑完全流程，
输出指标汇总表、`summary.json`、`per_image.csv`。

## 与 Brush IR 集成

### 0. 用 brush-eval 从已训练的 PLY 渲染测试视角（推荐）

BrushIR 仓库新增了 headless 评估工具 `apps/brush-eval`：加载已训练的 PLY +
数据集，用**与训练完全相同的 GPU 渲染内核**渲染测试视角并保存 PNG，
同时输出平均 PSNR/SSIM。这解决了「只有导出的 PLY、没有渲染图」时无法
离线评估的问题。

```bash
# 在 BrushIR 仓库根目录
cargo build --release -p brush-eval

# 渲染测试视角（每 8 张留 1 张作为伪测试集；--max-resolution 需与训练一致）
target\release\brush-eval.exe "C:\...\数据集目录" \
    --ply "C:\...\AAA_exports\export_10000_ir_5000.ply" \
    --out "C:\...\AAA_exports\eval_renders_ir_final" \
    --eval-split-every 8
```

输出：控制台逐视角 + 平均 PSNR/SSIM；渲染图保存在 `--out` 目录
（文件名与原图一致）。然后交给本工具做完整离线分析：

```bash
python evaluate.py --gt "C:\...\数据集\imgs" \
    --pred "C:\...\AAA_exports\eval_renders_ir_final" \
    --out results\ir_final --metrics psnr,ssim,ms-ssim,rmse,mae,lpips
```

> 注意：`brush-eval` 的 `--eval-split-every` 与训练时的一致才有意义；
> 若训练时没有留验证集（如 AAA 数据集全 371 张都用于训练），该伪测试集的
> 指标反映的是**重建保真度**而非泛化能力，属乐观估计，报告中请注明。

### 真实数据评估示例（AAA 数据集）

对 `AAA_exports` 的三个 PLY 模型（RGB 5k / RGB 10k / RGB 10k+IR 5k）在 45 个
伪测试视角上的完整指标与结论见
[`results/comparison_report.md`](results/comparison_report.md)：

| 模型 | PSNR (dB) | SSIM | MS-SSIM |
|---|---|---|---|
| RGB 5,000 步 | 27.381 | 0.8571 | 0.9251 |
| RGB 10,000 步 | 28.127 | 0.8676 | 0.9332 |
| RGB 10k + IR 5k | **28.414** | **0.8694** | **0.9354** |

结论：IR 强化阶段带来小幅但一致的 RGB 重建增益（PSNR +0.29 dB），
且离线指标与训练内置 PSNR/SSIM 高度一致（差异 <0.001），可放心用于长期监控。

### 1. 训练时保存 eval 渲染图（备选）

Brush IR 训练时对 eval 视图计算 PSNR/SSIM，但默认不落盘。开启落盘：

```bash
# 在 BrushIR 仓库根目录（或 brush-app/brush-cli 二进制）
cargo run --release -- \
  --source <数据集目录> \
  --ir-subdir ir \                  # 可选：启用 IR 强化
  --ir-translation-offset 0.05 0 0 \
  --eval-split-every 8 \            # 每 8 张抽 1 张做 eval（可选，默认全训练）
  --eval-save-to-disk \             # 关键：把渲染图保存到磁盘
  --eval-every 1000
```

训练完成后，渲染图位于（`--export-path` 默认 `./{dataset}_exports/`）：

```
<数据集名>_exports/eval_<iter>/          # 例如 eval_30000/
  frame_0012.png
  frame_0020.png
  ...
```

文件名与数据集中的原图文件名一致（`LoadImage::img_name()`）。

### 2. 准备 GT 目录

eval 视图是原 RGB 图片集中的每隔 `eval-split-every` 张。两种方式：

- **方式 A（推荐）**：把 eval 视图对应的原图拷到单独目录
  （依据 `--eval-split-every` 从 `images/` 中挑选），确保一一对应；
- **方式 B（快速）**：直接把整个 `images/` 目录作为 GT 目录。
  本工具按文件名主干配对，eval 中未出现的训练图会作为
  `unmatched_gt` 报告并跳过，不影响配对视图的指标。

### 3. 运行评估

```bash
python evaluate.py --gt <GT目录> --pred <数据集名>_exports/eval_<iter> \
    --out results --metrics psnr,ssim,ms-ssim,rmse,mae,lpips
```

输出：

- 控制台：指标汇总表（mean/std/min/max）+ PSNR 最好/最差视图排名
- `results/summary.json`：机器可读的完整汇总
- `results/per_image.csv`：逐视图指标（定位最差视图、诊断重建失败区域）
- `results/summary.txt`：与控制台一致的报告

### 4. 分阶段评估（RGB 阶段 vs IR 强化阶段）

Brush IR 先完成 RGB 训练（`total_iters_without_ir`），再进入 IR 强化阶段。
若两个阶段都开启了 `--eval-save-to-disk`，`eval_<iter>` 会覆盖两个阶段，
对比不同 `iter` 的目录即可量化 **IR 强化带来的增益**：

```bash
python evaluate.py --gt GT --pred exports/eval_15000 --out results/rgb_only
python evaluate.py --gt GT --pred exports/eval_30000 --out results/after_ir
# 对比两个 summary.json 中的 mean 即可
```

## 完整参数

```
--gt DIR          真值测试图片目录
--pred DIR        重建渲染图片目录
--out DIR         输出目录（默认 ./eval_output）
--ext LIST        图片扩展名（默认 png,jpg,jpeg,bmp,tif,tiff,webp）
--size WxH        统一重采样到 WxH（默认不缩放）
--metrics LIST    指标列表（默认 psnr,ssim,ms-ssim,rmse,mae）
--max-images N    最多评估 N 对（超出时按 --seed 随机抽样）
--seed INT        抽样种子（默认 0）
--lpips-device auto|cpu|cuda
--demo            合成数据自测
```

## 输出文件格式

`summary.json` 节选：

```json
{
  "metrics": {
    "psnr": {"mean": 27.34, "std": 1.21, "min": 24.10, "max": 29.88},
    "ssim": {"mean": 0.901, "std": 0.012, "min": 0.874, "max": 0.923}
  },
  "num_images": 24,
  "rankings": {
    "worst": [["frame_0042", 24.10], ["frame_0007", 24.55]],
    "best":  [["frame_0012", 29.88], ["frame_0031", 29.41]]
  },
  "unmatched_gt": ["frame_0001", "frame_0002"]
}
```

## 常见问题

- **没有匹配对？** 检查 GT/渲染图文件名主干是否一致；eval 图可能与
  `images/` 子目录结构不同，建议用方式 A 单独准备 GT 目录。
- **渲染图尺寸与 GT 不一致？** 默认自动把渲染图重采样到 GT 尺寸（有 warning）。
  为保证与训练日志口径一致，建议保持原分辨率或用 `--size` 统一。
- **16-bit 图？** 支持，按 16-bit 最大值归一化。
- **NIR 通道如何评估？** 本工具面向最终 RGB 输出。若需单独评估 NIR 通道，
  把 IR 子目录图与对应的 IR 渲染图（同样渲染 IR 相机视角）分别作为
  GT/pred 传入即可——灰度图会自动按三通道参与计算。
