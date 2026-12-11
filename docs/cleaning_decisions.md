# Phase 3 清洗决策

全部决策均为 provisional / pending researcher review。原始 ZIP 的 SHA-256 在读取前验证，仅投影需要的列，使用 50,000 行分块写入 Zstandard Parquet。练习以官方 `practice_trial` 剔除。词长、词频、词位 `IA_ID`、GPT-2 surprisal、是否预览题目和是否重读均为发行字段。标点特征用含标点词长大于去标点词长得到。 [官方字段字典](https://lacclab.github.io/OneStop-Eye-Movements/variables.html)

主要时长回归的可观察目标为所有正值 `IA_FIRST_RUN_DWELL_TIME`。双阶段的时长子模型另限定 `IA_SKIP=0`，以确保条件与分类标签一致。整体目标对 `IA_SKIP=1` 赋首遍时长零，即使后来有注视。保留原始时长以便核验。官方厂商用 `IA_SKIP` 表示首遍跳读。正式数据中 `IA_SKIP=0` 且正值的样本全部满足首个注视顺向条件，敏感性子集与条件回归样本相同。 [SR Research 定义](https://sr-research.com/support/thread-336.html)

原始目标保留极值。1,000 和 2,000 ms 两个阈值只作为固定模型的留出子集诊断。未用留出数据拟合填补或缩放参数，未将缺失自动编码成跳读。缺乏能够逐词确定设备失效的字段，逐条极端记录的设备归因仍待核验。
