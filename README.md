# LeiGong Agent 投稿数据：图谱 + Agent 代码 + 模型回答记录

生成日期：2026-12-25。本包是论文 **LeiGong Agent** 的三块核心素材，共 57 个数据文件 + 2 份说明（本文件与 `03_model_answers/README.md`）+ `MANIFEST.sha256`：

```
LeiGong_submission_minimal/
├─ README.md                             本文件
├─ MANIFEST.sha256                       本包全部文件的 SHA-256 清单
├─ 01_frozen_graphs/                     两份冻结图谱（34 个文件，约 60 MB）
├─ 02_agent_code/                        LeiGong Agent v4 作答代码 + 语料
│  ├─ leigong_agent_v4/                  13 个文件（检索与答案生成）
│  └─ datasets/all_text_event_pairs.jsonl   1,672 段语料（7.74 MB，代码默认读取的 CORPUS，1 个文件）
└─ 03_model_answers/                     模型回答记录：题目/输入 + 各模型原始回答（9 个数据文件，约 4.1 MB）
```

**不在本包内**（另行存放）：
- 评分标准（单独提交） → `../LeiGong_part2_scoring_standards/`（+ `.zip`）
- 更完整的原始实验记录 → `../submission_raw_data/`
- 原始语料与基座权重等 Release 备份 → `f:\AI+炮制\PaoZhiHeritage_Releases\`

---

## 01_frozen_graphs/ — 两份冻结图谱

### `full_pcmm_eventgraph/` — 全量 PCMM-EventGraph（17 个文件）
由 1,672 段语料确定性构建的冻结图谱：**59,877 节点 / 106,936 边 / 32 个社区**（4,329 个炮制事件、9,819 个操作步骤）。
- `corpus.json` — 文档、事件、图、社区（31 MB）
- `graph_nodes.json`（59,877 节点）、`graph_edges.json`（106,936 边）、`communities.json`
- `graph_counts.json`、`freeze.json`、`manifest.json`、`validation.json`、`verify_report.json`、`build_summary.txt`、`documents_1672.json`
- 构图/复检脚本：`build_frozen_graph_4329.py`、`verify_frozen_graph_4329.py`、`scripts/event_graph.py`、`scripts/graph_pipeline.py`
- `README.md` — 节点/边约定与规模统计

### `diagnostic_30docs/` — 30 篇诊断用冻结图谱（17 个文件）
30 篇文献、64 个单元，**1,904 节点 / 3,133 边 / 8 个社区**；与全量图同一套构图规则。
- `frozen_graph/`（16 个文件）：`corpus.json`、`graph_nodes_1904.json`、`graph_edges_3133.json`、`assets_communities_8.json`、`communities_from_corpus_8.json`、`assets_ordered.json`、`quotation_records_128.jsonl`、`documents_30.json`、`units_64.jsonl`、`excerpt_texts_30docs.json`、`corpus_manifest_21queries.json`、`graph_counts.json`、`freeze.json`、`main_oracle_39.json`、`classical_oracle_6.json`、`test_ids_25.json`
- `full_graph_counts_30docs.json` — 这 30 篇图的独立计数报告（尽管文件名带 full，描述的是 30 篇图）

> 图谱中的事件为模型抽取的候选事件，`expert_gold = 0`。

---

## 02_agent_code/ — 作答代码 + 语料

### `leigong_agent_v4/` — LeiGong Agent v4 作答代码（13 个文件）

**LeiGong Agent v4 作答代码**（检索 + 答案生成；表 5–6 中 `Agent v4` 列所用流程，13 个文件）：
`agent.py`、`retrieval.py`、`index.py`、`prompts.py`、`provider.py`、`common.py`、`__main__.py`、`plans.jsonl`、`requirements.txt`、`tests/test_pipeline.py`、`__init__.py`、`.gitignore`、`README.md`。

### `datasets/all_text_event_pairs.jsonl` — 代码默认读取的语料（1 个文件）
1,672 段原文 + 事件标注（`id, text, target["事件"], event_ids, sources, drugs, domain`），7,738,242 字节，
sha256 `30d4ea9feb8e9cd2291791dbe6c9c47655cae4d8eea0dfd283adb61e97d6c509`。
`leigong_agent_v4/common.py` 里 `CORPUS = <上一级>/datasets/all_text_event_pairs.jsonl` 指的就是它；`plans.jsonl` 的哈希也按这份语料计算。

- 单测（在 `02_agent_code/` 下执行）：`python -m unittest discover -s leigong_agent_v4/tests -v`（8 项测试，离线，已通过）
- 离线检索回放（在 `02_agent_code/` 下执行）：`python -m leigong_agent_v4 retrieve --model sol --id LG-00295DAB7`（已实测：seed 8 条 / packet 20 条，哈希与 `plans.jsonl` 一致；Windows 终端请用 `python -X utf8 -m ...` 或设 `PYTHONUTF8=1`，否则打印原文遇 `∙` 等字符会报 GBK 编码错误）
- 生成新答案：`python -m leigong_agent_v4 run --live ...`（详见该目录 README）
- 说明：本目录为作答子集，只保留检索与作答相关模块。

---

## 03_model_answers/ — 模型回答记录

**只含“题目/输入 + 模型原始回答”，不含任何判分、分数或判词。** 字段说明见 `03_model_answers/README.md`。

| 目录/文件 | 对应论文 | 记录数 | 模型 / 设置 |
|---|---|---:|---|
| `table1_extraction_eval/answers_paired167.jsonl.gz` | 表 1、图 2B–D | 167 段 × 10 run | Qwen3.5-2B / 9B 抽取模型（SFT 3 种子 + 基座 0-shot/2-shot） |
| `table3_fixed_evidence_reasoning/questions_T3_original.jsonl` + `answers_269x10.jsonl.gz` | 表 3 | 269 题 × 10 arms = 2,690 | GPT-6.1-sol / DeepSeek-V4.1-Flash / Claude Sonnet 5.5 / Qwen3.8-Max（修订提示）/ LeiGong Agent（GPT-6.1-sol）+ 5 个未入表 arm |
| `table4_ablation/final50_questions.jsonl` + `final50_answers_450.csv` | 表 4、表 S2 | 9 种配置 × 50 题 = 450 | GPT-6.1-sol 的闭卷/文本/完整智能体及 5 个 w/o 消融配置 |
| `table4_ablation/s25_h25_answers_900.jsonl.gz` | 表 4 附件 | S25 450 + H25 450 | 3 底座（gpt-6.1-sol / gpt-6-luna / qwen3.8-max）× 6 模式 |
| `table5_bench120_general_llm/questions_E2E120.jsonl` + `answers_35x120.jsonl.gz` | 表 5、S6、表 6 | 5 模型 × 7 设置 × 120 题 = 4,200 | 5 个通用大模型 × LLM / RAG+KG / Agent v1–v4 等 |
| `table_s7b_bench120_tcm_llm/answers_1146.jsonl.gz` | 表 S7B | 1,146 | 4 个中医药大模型（Lingdan / ShizhenGPT / Baize / TCMChat）× closed / rag + 重试 |

---

## 校验

- `MANIFEST.sha256` 覆盖本包全部文件（本 README 也在内）：在本目录运行 `sha256sum -c MANIFEST.sha256` 应全部 OK。
- 与本包配套的评分标准（第 2 份）位于 `f:\AI+炮制\任务一\LeiGong_part2_scoring_standards\`（+ `.zip`），未放进本目录。
