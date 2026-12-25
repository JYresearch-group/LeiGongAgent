# 03_model_answers — 模型回答记录

本目录只放 **题目/输入 + 各模型的原始回答**，**不含任何判分、分数或判词**。
评分标准（rubric、参考键、判分脚本、judge 提示词）另行提交：`LeiGong_part2_scoring_standards/`；
含逐题判分 / 判词 / 分数的完整记录见 `submission_raw_data/03_test_records/`。

所有 `.jsonl.gz` 为 gzip 压缩的 JSON Lines（每行一条 JSON）；`.csv` 为 UTF-8（带 BOM，Excel 可直接打开）。

| 目录 | 对应论文 | 记录数 | 模型/设置 |
|---|---|---:|---|
| `table1_extraction_eval/` | 表 1、图 2B–D | 167 段 × 10 run | Qwen3.5-2B / 9B 抽取模型（SFT 3 种子 + 基座 0-shot / 2-shot） |
| `table3_fixed_evidence_reasoning/` | 表 3 | 269 题 × 10 arms | GPT-6.1-sol / DeepSeek-V4.1-Flash / Claude Sonnet 5.5 / Qwen3.8-Max（修订提示）/ LeiGong Agent（GPT-6.1-sol）+ 5 个未入表 arm |
| `table4_ablation/` | 表 4、表 S2 | Final50 450；S25 450；H25 450 | GPT-6.1-sol（Final50 的 9 种配置）；3 底座 × 6 模式（S25/H25） |
| `table5_bench120_general_llm/` | 表 5、S6、表 6 | 4,200（35 组 × 120） | 5 个通用大模型 × LLM / RAG+KG / Agent v1–v4 等设置 |
| `table_s7b_bench120_tcm_llm/` | 表 S7B | 1,146 | 4 个中医药大模型 × closed / rag + 重试 |

---

## table1_extraction_eval/ — 事件抽取回答

- `answers_paired167.jsonl.gz` — **167 行**，每行一段测试原文：
  `id`、`source_group`、`text`（原文输入）、`has_registered_annotation_issue`、`runs`。
  `runs` 是 10 个 run 的字典，键就是 run 名，值是模型的 output 对象：
  `raw_output`（**模型原始输出字符串**，JSON 格式的“证据 + 事件”）、`input_tokens`、`output_tokens`、`seconds`、`output_limit_reached`、`few_shot_ids`。
  10 个 run：`sft-qwen9-source_group-full-s42/s43/s44`、`sft-qwen2-source_group-full-s42/s43/s44`、
  `inference-qwen9-source_group-full-s42`、`inference-qwen9-source_group-full-s42-2shot`、
  `inference-qwen2-source_group-full-s42`、`inference-qwen2-source_group-full-s42-2shot`（`inference-*` = 基座）。
- 每段的参考标注（535 条事件）不在本包内，见评分标准包 `table1_extraction_eval/reference/test.jsonl`。

## table3_fixed_evidence_reasoning/ — 固定证据图推理

- `questions_T3_original.jsonl` — **269 条冻结输入**（`id`、`sha256`、`text`）；21 个炮制问答 ×2、61 条路径探针 ×3、22 个关系问题 ×2。
- `answers_269x10.jsonl.gz` — **2,690 行 = 10 arms × 269**：`arm`、`input_id`、`prediction`。
  `prediction` = `{id, input_sha256, raw, missing}`，其中 `raw` 是模型原始输出（JSON 字符串）。
  arm：`gpt61` = GPT-6.1-sol 直接阅读；`T3-flash` = DeepSeek-V4.1-Flash；`T3-sonnet` = Claude Sonnet 5.5；
  `T3-qwen-instruction` = Qwen3.8-Max（修订路径提示）；`T3-dual` = **LeiGong Agent（GPT-6.1-sol）**；
  另有 5 个未入表 arm：`T3-qwen`、`T3-agent`、`T3-agent2`、`T3-sentences`、`T3-policy`。

## table4_ablation/ — 组件消融

- `final50_questions.jsonl` — 50 题面（`id`、`question`）。
- `final50_answers_450.csv` — **450 行 = 9 种配置 × 50 题**，列：`题号, ID, 配置, 答卷来源, 题面, 答卷`。
  9 种配置：`GPT-6.1-sol (closed book)`、`GPT-6.1-sol (fixed text)`、`GPT-6.1-sol (matched text)`、
  `w/o Planning`、`w/o Event Graph`、`w/o Citation Lineage`、`w/o Step-level Parameter Binding`、`w/o Verification`、`Full LeiGong Agent`。
  `答卷来源`：400 条为原冻结实验，50 条为新闭卷答卷。
- `s25_h25_answers_900.jsonl.gz` — **900 行 = S25 450 + H25 450**：`panel`（`S25`/`H25`）、`model`、`mode`、`id`、`q`、`response`。
  - 模型 `openai/gpt-6.1-sol`、`openai/gpt-6-luna`、`qwen/qwen3.8-max`；`mode` = `full` / `no_plan` / `text` / `no_owner` / `no_lineage` / `no_check`（各 25 题/模型/模式）。
  - `q`：S25 含题面与 `slots`（选项）；H25 含题面。
  - `response`：模型作答的完整记录（`answer` / `raw` / `packet`（检索到的证据包）/ `trace`（检索轨迹）等）。

## table5_bench120_general_llm/ — 通用大模型 120 题回答

- `questions_E2E120.jsonl` — 120 题面（`id, question`）。
- `answers_35x120.jsonl.gz` — **4,200 行 = 35 组（模型, 设置）× 120 题**：`panel`（恒为 `E2E120`）、`model`、`setting`、`qid`、`question`、`task`、`source`、`answer`（**模型回答原文**）。
  - 模型（5 个）：`openai/gpt-6-luna`、`openai/gpt-6.1-sol`、`anthropic/claude-sonnet-5-5`、`qwen/qwen3.8-max`、`deepseek/deepseek-flash-v4.1`。
  - 设置：`LLM`、`RAG+KG`、`Agent v1`、`Agent v2`、`Agent`、`Agent v3`、`Agent v4`、`First 8`。
    每个模型 7 组（6 个通用设置 + 1 个专属设置）：`Agent v3` 见于除 Claude Sonnet 5.5 外的 4 个模型，`First 8` 仅 Claude Sonnet 5.5；`Agent`（无版本号）为另一个归档实验臂，与 `Agent v1–v4` 并列保存。
    论文表 5/6 使用其中的 `LLM`、`RAG+KG`、`Agent v4`。

## table_s7b_bench120_tcm_llm/ — 中医药大模型 120 题回答

- `answers_1146.jsonl.gz` — **1,146 行 = 4 模型 ×（closed 120 + rag 120）+ 重试 186**：
  `model`（`lingdan` / `shizhen` / `baize` / `tcmchat`）、`name`（`Lingdan-8B-SFT`、`ShizhenGPT-7B`、`Baize-TCM-LLM-V3`、`TCMChat`）、
  `setting`（`closed` / `rag` / `retry`）、`id`、`question`、`status`（`scored` 836 / `missing` 310）、`finish`（`stop` 957 / `length` 189）、`answer`、`source`、`missing`、`docs_kept`、`proof_packet_sha`。
