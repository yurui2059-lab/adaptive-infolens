# Phase 18 验证记录

执行日期为 2026-12-07（Asia/Shanghai）。实际环境为 macOS ARM64、Python 3.12.16。包版本见 [environment.json](environment.json)。

## 核验结果

- Phase 15 清单中 54 个文件在运行前后均与既有 SHA-256 一致，包含原始数据、处理后数据、冻结划分和列出的模型、报告及代码。额外核对了 39 个分析输入，其中包括全部 34 个模型工件、划分、三个读用源码及 Parquet。两组记录部分重叠。 [运行前](frozen_before.txt) · [运行后](frozen_after.txt) · [输入哈希](analysis_inputs.sha256) · [输入复检](analysis_inputs_after.txt)
- InfoLens 工作树干净，HEAD 为 `b2fdca4c871c43dfdf48467bc81211fd8fb320cc`。本阶段使用冻结工件推理和重采样。没有调用拟合、重划分或调参入口。
- 复用原 `precision()` 与新逐试次聚合双重计算，并与旧 CSV 对照。共通过 65 个单元核验（57 个 Precision、8 个 MAE）。Precision 绝对容差 1e-14，MAE 为 1e-10。新区间的 MAE 用试次总绝对误差累积，浮点累加顺序有可能导致末位差异。 [复算](legacy_metric_checks.csv)
- 59 个排名区间、36 个架构区间和 81 行历史结果通过结构检查。已输出的 Bootstrap 区间均有 10,000 次有效重采样。两个 PNG 为 300 DPI，实际查看了栅格预览，标签、图例和坐标可读。历史两张排序子图的曲线几乎重合，与 CSV 一致。两份 PDF 均有合法 PDF 文件头，未含位图对象。 [检查输出](output_checks.txt)
- 文章留出只提供四篇文章的描述性区间和逐篇差值。文章 M4 工件缺失是原设计的限制。双维聚类限读者留出。历史分层与 Phase 10 架构对照均按探索性证据解释。

## 复现命令

从项目根目录运行。命令只重写 Phase 18 输出。归档解压后将 `phase18/` 放回 `paper_analysis/`。

```sh
shasum -a 256 -c paper_evidence/source_records/phase15_frozen.sha256
shasum -a 256 -c paper_analysis/phase18/analysis_inputs.sha256
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MPLCONFIGDIR=/tmp/adaptive-phase18-mpl .venv/bin/python paper_analysis/phase18/run.py
```

## AI 参与与研究者核验

Codex 读取证据和源代码，编写并运行冻结推理、配对重采样、同分审计、图表和输出完整性检查，按实际结果整理报告。脚本、日志与哈希供独立复核。尚未记录研究者对主结论和论文表述的人工签核。建议先核对主预算、B−A 的方向和计量单位。 [方法](phase18_methods.md) · [结果](phase18_findings.md)
