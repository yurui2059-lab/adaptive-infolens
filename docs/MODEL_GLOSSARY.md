# Model glossary / 模型说明

Model identifiers are internal labels; they are not performance rankings. Raw is the InfoLens-inspired GPT-2 comparator, not the Qwen3 implementation in the original InfoLens. Direct models estimate first-pass burden directly; two-stage models combine fixation probability and conditional first-pass dwell time.

| Code | Name / 中文 | Role |
|---|---|---|
| Raw Surprisal | GPT-2 surprisal / 惊讶度基线 | Direct ranking of archived surprisals |
| M0 | Training prior / 训练先验 | Reference prediction |
| M1 | Surprisal-only two-stage / 惊讶度双阶段 | Estimate first-pass fixation and conditional dwell using surprisal |
| Direct M2 | Multi-feature direct regression / 多特征直接回归 | Text features, direct expected burden |
| M2 | Multi-feature two-stage linear models / 多特征双阶段线性模型 | Same category of lexical inputs, two-stage prediction |
| Direct M3 | Direct random forest / 直接随机森林 | Direct random forest estimate |
| M3 | Two-stage random forest / 双阶段随机森林 | Separate fixation probability and conditional dwell models |
| M2_context | Reading-context model / 阅读情境模型 | M2 plus reading-goal and rereading conditions |
| M4 | Lagged reader-history model / 读者历史模型 | Context plus history from completed trials only |
| M5 | History interactions / 历史交互模型 | History-feature interactions |
| M6 | Regularized reader-specific slopes / 个体斜率模型 | Additional regularized estimated slopes from past trials |
| M7 | History-support gate / 历史支持量门控模型 | Context fallback followed by M6 when enough history is available |

The dashboard shows frozen M3 case predictions and aggregate Phase 18/19 tables. It does not run M5–M7 on newly supplied text. Precise methods and supplementary contrasts are in paper_analysis/.
