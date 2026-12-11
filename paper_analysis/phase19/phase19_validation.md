# Phase 19 核验与复现

执行日期为 2026-12-07（Asia/Shanghai）。运行版本见 [environment.json](environment.json)。使用原清单复检 54 个冻结文件，运行前后输出一致。Phase 18 目录全部文件逐一通过运行前 SHA-256 清单的复检。Phase 19 模型仅在内存拟合。已有工件和原划分未重写。

核对了 M2、M2_context、M4 的 9 个 Phase 18 指标单元。词级 MAE 的累加路径允许微小浮点差。原 54 位读者的 Precision@20% 完全一致。同一评估池各分层模型使用同一词区范围。对 156 个区间核对分母和有效 10,000 次抽样。双留出无 20+ 层，经历史支持表确认。使用只驻留内存的边界测试，修改某个留出读者某试次的观察时长。较早及当前试次的历史派生列逐值不变，之后的试次变化。该扰动只用于验证特征代码，无写入数据、无进入指标。检验了两份 PNG 的像素与 300 DPI，实际查看缩览。两份 PDF 确认未嵌入位图图像对象。

初始训练内试跑定位到历史标准化误切入支持量字段，修正为只取两列历史率/时长后完成三折验证。此错误发生在留出评估开始前。首次输出校验将所有协议假定为有五个历史层，检查样本后修正断言。该修正仅在验证脚本，不改预测或报告数据。

[冻结文件运行前](frozen_before.txt) · [冻结文件运行后](frozen_after.txt) · [Phase 18 文件哈希](phase18_inputs.sha256) · [Phase 18 哈希复检](phase18_inputs_after.txt) · [输出验证](output_validation.log)

## 复现命令

归档解压后将 `phase19/` 放回项目的 `paper_analysis/`，保留 Phase 18 与原冻结输入。从项目根目录执行，重写仅限 Phase 19 输出。

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/adaptive-phase19-mpl
shasum -a 256 -c paper_evidence/source_records/phase15_frozen.sha256
.venv/bin/python paper_analysis/phase19/run.py --stage select
.venv/bin/python paper_analysis/phase19/run.py --stage evaluate
.venv/bin/python paper_analysis/phase19/history_counterfactual.py
.venv/bin/python paper_analysis/phase19/validate.py
shasum -a 256 -c paper_evidence/source_records/phase15_frozen.sha256
shasum -a 256 -c paper_analysis/phase19/phase18_inputs.sha256
```

`run.py` 复用 `paper_analysis/phase18/run.py` 的排名和重采样函数、项目原预测 API。最终设置锁只依赖训练内折外结果。历史开关是机制诊断，未向模型训练或选择反馈。计时会随运行条件变化。完整归档未含原始数据、模型权重或虚拟环境。
