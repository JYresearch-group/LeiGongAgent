# frozen_graph_4329 — 1,672 段 / 4,329 事件语料的规则冻结图谱

日期：2026-12-17。由 `LeiGong_E2E_Benchmark_Source_Package/corpus/corpus_1672_all_text_event_pairs.jsonl`
（SHA-256 `6cf5230efbe9ef2ac2e6457d1926a0046f70141fd3eea7480f7ace2868cf18a8`）按**与 30 文档冻结图谱完全相同的规则**
（`research/20261108/gpt_graph_holdouts/scripts/event_graph.py::build_graph(mode="ordered")`）确定性构图。
无模型调用、不改标签、不重切分区；全部输入来自只读源包。构建脚本见同目录 `build_frozen_graph_4329.py`。

> 说明：用户原话“1329 个炮制事件”按笔误理解为 **4,329 个投影事件**（全量，1,672 段均带事件）。
> 每个文档节点与事件节点保留 `partition`（train 1,338 / validation 167 / test 167）与
> `original_event_id`，可按分区筛选。若只需某分区（如 1,338 个训练样本、3,466 事件），按 `partition` 过滤即可。

## 1. 规模

| 节点 kind | 数量 | 30 文档冻结图谱（对照） |
|---|---:|---:|
| 文档（=1 个语料段落） | 1,672 | 30 |
| 资料见证（witness = (原文件哈希, 来源网址) 去重） | 530 | 16 |
| 来源组件（source component = URL host 聚合，独立性尚未裁决） | 22 | 3 |
| 炮制事件 | **4,329** | 84 |
| 事件范围 | 4,329 | 84 |
| 工序（步骤） | **9,819** | 194 |
| 论元（字段值出现） | **24,071** | 811 |
| 词面（role + 字面字符串共享节点） | 6,593 | 554 |
| 证据片段（带 `matching_spans` 字符区间） | 8,512 | 128 |
| **节点合计** | **59,877** | 1,904 |
| **边合计** | **106,936** | 3,133 |
| 社区（Louvain, seed 43, 共享 (role,值) 论元建文档图） | 32 | 8 |

边谓词（23 种）：`BELONGS_TO_WITNESS` 1,680、`BELONGS_TO_SOURCE_COMPONENT` 530、`HAS_EVENT` 4,329、
`HAS_BRANCH` 4,329、`HAS_STEP` 9,819、`NEXT_STEP` 5,490（= 9,819 − 4,329，每个事件一条线性步骤链）、
`ARGUMENT_*` 合计 24,071（操作 9,819、药物 4,329、辅料 2,813、终点 1,441、持续时间 1,400、火候或温度 1,076、
器具 855、去除对象 747、上下文 412、约束 352、用量或比例 303、重复次数或频次 246、时机 209、炮制目的记载 69）、
`LEXICAL_FORM` 24,071、`SUPPORTED_BY` 24,105、`LOCATED_IN` 8,512。
`ambiguous_quotes` = 1,410（同一引文串在段落内出现 >1 次，`matching_spans` 保留全部命中）。
无向弱连通分量 1 个（1,904 全部可达；通过共享 `词面` 与见证/来源组件连通）。

## 2. 节点 / 边 id 规则（与 30 文档冻结图谱一致）

| 节点 | id 规则 | 备注 |
|---|---|---|
| 文档 | `doc:<sample_id>`（如 `doc:PX27:51f96f4aa7a7fd1e`） | 属性：`source_url/source_sha256/source_family(host)/domain/partition/source_group_id/n_witnesses` |
| 资料见证 | `witness:<sha256(json([原文件哈希, 来源网址]))[:24]>` | `witness_time=None, asserted_practice_time=None, time_status="当前材料未核，不从文件名推定"`；1,672 段 → 530 见证（8 段有 2 个不同哈希/URL → 1,680 条边） |
| 来源组件 | `source:<sha256(host)[:24]>` | `label=host, label_kind="url_host", independence="尚未裁决"`；22 个 host |
| 炮制事件 | `event:<sample_id>:<ei>`（ei 0 起） | 属性 `document_id, event_index, original_event_id`（= 语料 `event_ids[ei]`，4,329 全部对齐） |
| 事件范围 | `event:<sample_id>:<ei>:branch` | scope 同 30 文档图 |
| 工序 | `event:<sample_id>:<ei>:step:<si>` | `ordinal=si` |
| 论元 | `<owner>:arg:<slot>:<vi>` | `role, document_id, event_id, owner` |
| 词面 | `lex:<sha256(json([role, 值]))[:24]>` | 同 role + 同字面串跨文档/跨事件共享；**不做同义/异体归一** |
| 证据片段 | `quote:<sample_id>:<qi>` | `matching_spans` = `re.finditer("(?="+re.escape(quote)+")", text)` 全部命中；`ambiguous=len(hits)>1`；8,512 条引文全部能在段落内定位（校验通过） |

边：`doc→BELONGS_TO_WITNESS→witness→BELONGS_TO_SOURCE_COMPONENT→source`；`doc→HAS_EVENT→event→HAS_BRANCH→branch→HAS_STEP→step`；
`step[i]→NEXT_STEP→step[i+1]`；`owner→ARGUMENT_<role>→论元→LEXICAL_FORM→词面`；`论元→SUPPORTED_BY→quote→LOCATED_IN→doc`。
字段 `证据` 下标 → `target.证据[qi]` 取引文串，全部校验 0 失败；24,105 条 `SUPPORTED_BY` 来自 24,071 个论元的证据索引展开（含同一论元多引文）。

## 3. 输出文件

| 文件 | 内容 | 大小 |
|---|---|---:|
| `corpus.json` | `{docs, units, graph, communities}`（与 30 文档 `corpus.json` 同构；`units` 每段 1 个摘录单元） | 31.3 MB |
| `graph_nodes.json` | `graph.nodes` 原样导出（59,877） | 13.4 MB |
| `graph_edges.json` | `graph.edges` 原样导出（106,936） | 14.4 MB |
| `graph_counts.json` | `graph.counts` | 0.3 KB |
| `documents_1672.json` | 每段的来源/见证映射（sample_id ↔ witness_id） | 0.7 MB |
| `communities.json` | 32 个社区 + 方法/种子/边数/规模 | 54 KB |
| `freeze.json` | 上列文件与两个输入的 SHA-256 | 0.7 KB |
| `manifest.json` | 节点/谓词计数、构建器哈希、输入路径、说明 | 2 KB |
| `validation.json` | 构建器自检（11 项全部通过） | 0.4 KB |
| `verify_report.json` | 独立复检（哈希复算、引文字符区间全量核验、导出一致性等） | — |
| `build_frozen_graph_4329.py` / `verify_frozen_graph_4329.py` | 构建脚本 / 独立复检脚本 | — |

`corpus.json` 关键哈希：`ebad0fb888fa4914ef3dc823baa8fa77e47bbba60cc4cd76493a0eb5f45b3b56`（见 `freeze.json`）。

## 4. 示例（自动追溯一条事件）

```
doc:PX27:51f96f4aa7a7fd1e  ("朱砂…雷公云…" 段落, classical, train, G267)
 ├─BELONGS_TO_WITNESS→ witness:af16832aaba7895ef9bc545a → source:zh.wikisource.org
 └─HAS_EVENT→ event:PX27:51f96f4aa7a7fd1e:0   (original_event_id=CR03:L001:952366936b8257:01)
        ├─ARGUMENT_药物→ 论元「朱砂」
        ├─ARGUMENT_约束→ 论元「勿令水火缺失」
        └─HAS_BRANCH→ branch ─HAS_STEP→ 14 个工序 (NEXT_STEP 线性链 0→1→…→13)
              step0 操作=浴, 辅料=香水      → SUPPORTED_BY → quote「浴」「香水」 → LOCATED_IN doc
              step1 操作=拭干, 终点=拭干     → quote「拭干」→ spans
              step2 操作=碎捣               → quote「碎捣」
              step3 操作=研, 器具=钵, 持续时间=三伏时 → quote「研」「钵」「三伏时」→ spans
```

## 5. 校验（`validation.json` + `verify_report.json`）

全部通过：事件 4,329 / 步骤 9,819 / 论元 24,071 / `NEXT_STEP` 5,490；每个论元有 `SUPPORTED_BY` 与 `LEXICAL_FORM`；
每条引文 `LOCATED_IN` 自己文档且 `matching_spans` 切片逐字等于引文串（8,512 条全量核验）；每个事件步骤为 0..n-1 线性链；
所有边端点在节点表内；1,672 段全部有事件；`expert_gold=0`；分区 1,338/167/167（事件 3,466/328/535）；
`graph_nodes.json`/`graph_edges.json` 与 `corpus.json#graph` 逐字节一致；`freeze.json` 哈希复算一致。

## 6. 与 30 文档冻结图谱的关系与局限

- **同构**：9 类节点、23 种谓词、id 公式、引文 span 规则、社区方法（Louvain on shared (role,值), seed 43）完全相同；区别只是文档对象从「30 篇精选摘录」扩为「1,672 个语料段落」、规模约 51 倍。
- **文档粒度为段落**：`doc` 节点是语料一个段落（`text`），不是原始文献全文；`matching_spans` 是段落内 Unicode 码点区间，`units` 为每段 1 个单元。
- **来源组件是代理口径**：语料无 family 标签，`source_family` 取 URL host（22 个），`independence="尚未裁决"`；见证 = (原文件哈希, 来源网址) 去重 530；语料含 598 个独立 CoW 副本，未合并（与源语料一致）。
- **语义层缺失**：没有跨事件/跨文档的传承、时间、版本、冲突关系边；事件间连通仅通过共享 `词面` 与共享见证/来源组件。`witness_time` 等留空。
- **质量**：全部事件为 `AI候选_非专家金标`（`expert_gold=0`），1,107 条被排除事件不在语料中；图只保证「结构/引文可定位」，不保证内容正确。
- **社区**：32 个（最大 462、260、257、255、225、174，另有 6 个 ≥11 的组与 20 个小/单篇组）；Louvain 结果随 seed，seed 43 已固定并记录。

## 7. 复现

```powershell
cd "F:\AI+炮制\任务一\PaoZhiHeritage-main\research_results\20261217\frozen_graph_4329"
python -B build_frozen_graph_4329.py      # 重建 corpus.json 等并重写 freeze.json
python -B verify_frozen_graph_4329.py     # 独立复检，写 verify_report.json
```
