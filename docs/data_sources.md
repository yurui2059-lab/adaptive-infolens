# OneStop 官方来源

OneStop Eye Movements 由 Berzak 等发布。论文发表于 *Scientific Data*（2025），DOI 为 `10.1038/s41597-025-06272-2`。官方数据发布于 OSF，项目说明为 1.0 文档。论文与文档的规模是发布方统计，项目本地扫描结果见审计报告。 [官方仓库](https://github.com/lacclab/OneStop-Eye-Movements) · [官方文档](https://lacclab.github.io/OneStop-Eye-Movements/) · [数据论文](https://doi.org/10.1038/s41597-025-06272-2) · [OSF 数据](https://osf.io/2prdq/)

## 取数范围

| 官方资源 | 内容与本阶段用途 |
| --- | --- |
| [All Regimes 段落 IA，4ajc8](https://osf.io/4ajc8/) | 词级 interest area、附带语言标注、试次与答题信息。OSF 文件版本 1，下载前以 API 和 HTTP HEAD 核对为 397,501,066 字节。 |
| [会话汇总，yvu5w](https://osf.io/yvu5w/) | 包含参与者、会话层理解正确率和校准等字段。OSF 文件版本 2，下载前核对为 31,396 字节。 |
| [官方文件和变量表](https://lacclab.github.io/OneStop-Eye-Movements/variables.html) | 逐注视报告按 interest period 划分。EDF/ASC 为原始设备记录。问卷另有匿名 JSON。 |
| [OneStopQA](https://huggingface.co/datasets/malmaud/onestop_qa) | 文章版本、题目与人工标注的上游。词级表自带题目、回答和正确性，本阶段以发行表为准。 |

官方设计包含普通理解阅读与信息检索，两个目标各有首次与重复阅读。官方文档报告 360 位英语 L1 参与者、30 篇文章、162 个原始段落，以及约 260 万段落词观测。文章和段落的本地统计使用组合 ID，区分练习和难度版本。 [实验设计与统计](https://lacclab.github.io/OneStop-Eye-Movements/#experiment-structure)

词级表的 `gpt2_surprisal` 为 GPT-2 word surprisal，单位 bits。发布方预处理脚本第 72–77 行启用模型 ID `gpt2`，`gpt2-large` 与 `gpt2-xl` 出现在注释中。具体权重 revision 未锁定。使用该字段构建的比较模型称为 **InfoLens-inspired baseline**。 [变量说明](https://lacclab.github.io/OneStop-Eye-Movements/variables.html#experiment-trial-and-linguistic-annotation-variables) · [预处理脚本](https://github.com/lacclab/OneStop-Eye-Movements/blob/481a87a00b700ba5c775bb76d92910547aae28df/data_preprocessing/process_sr_report.py#L72-L77)

眼动、代码和匿名问卷的许可为 CC BY 4.0，转载需署名并标明修改。OneStopQA 底层文本及附加标注据官方说明为 CC BY-SA 4.0，公开改编内容时需注意相同方式共享。原始文件保存在 `data/raw/onestop/`，保留 OSF 元数据及哈希以供溯源。 [官方许可](https://lacclab.github.io/OneStop-Eye-Movements/#license)

可复现定位以 OSF 文件 GUID、文件版本和 SHA-256 为准。官方下载脚本的 `onestop_all_regimes.ia_Paragraph` 指向 `4ajc8`，而会话汇总来自官方变量页。 [下载脚本 commit 481a87a](https://github.com/lacclab/OneStop-Eye-Movements/blob/481a87a00b700ba5c775bb76d92910547aae28df/download_data_files.py) · [词级文件元数据](https://api.osf.io/v2/files/4ajc8/) · [会话文件元数据](https://api.osf.io/v2/files/yvu5w/)

两个文件已落地并与 OSF SHA-256 一致。词级 ZIP 成员为 `ia_Paragraph.csv`，解压逻辑大小 5,618,650,846 字节，审计直接从 ZIP 分块读取。

## 重新获取

在项目根目录创建 `data/raw/onestop/`，从以下 URL 取得两个文件。使用 OSF 元数据中的 SHA-256 核验后再执行 notebook。

| 文件 | 固定 SHA-256 |
| --- | --- |
| [ia_Paragraph.csv.zip](https://osf.io/download/4ajc8/) | `4a4f20f5e469476eb955045084024fc97c623b2dbd2732516a68a649518e3808` |
| [session_summary.csv](https://osf.io/download/yvu5w/) | `4cb5b66067bd55bd7d297a5092fc47a579e2058b30cb92f891accb2810b33dda` |
