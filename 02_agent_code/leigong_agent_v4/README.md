# LeiGong Agent v4（作答版）

这里是论文中 **Agent v4** 的检索与作答部分（Plan → Retrieve → Read → Verify → Final answer generation）。它在固定的炮制事件库上查材料、核对分支与工序、补查药物与辅料或去除对象，最后输出带来源编号、原文引句和可答性判断的中文答案。

本目录只含作答（答案生成）相关代码。

**看代码**可从 [Agent.run](agent.py) 开始。

## 模块

| 模块 | 功能 |
| --- | --- |
| [index.py](index.py) | 原文分窗、TF-IDF、事件投影、稀有片段重排、药物与角色联合索引 |
| [retrieval.py](retrieval.py) | 多药和书名定位、分段摘录、同源扩展、固定预算、补查 |
| [agent.py](agent.py) · [prompts.py](prompts.py) | 规划、读稿、核证、扩展材料终答及相应提示词 |
| [provider.py](provider.py) | 三种请求格式、返回模型检查、输出截断重试、缓存（Commonstack） |
| [common.py](common.py) | 序列化、哈希与模型别名 |
| [__main__.py](__main__.py) | 命令行：`retrieve`（离线检索回放）与 `run`（生成新答案，需显式 `--live`） |
| [plans.jsonl](plans.jsonl) | 120 题的冻结检索规划（可离线回放证据包） |
| [tests/test_pipeline.py](tests/test_pipeline.py) | 离线单元测试（虚构标签 + 假客户端，无网络调用） |

## 流程要点

1. **先取 4 条材料。** 索引来自 1,672 个文本单元、4,329 个事件和 9,819 个步骤，共 2,183 个文本窗口。事件以原段、分支、步骤和参数表示。窗口长 580 字符，重叠 128 字符。
2. **按计划补到 8 条。** 规划器给出至多两条短查询和索引选择。无效规划退回题干混合检索。稀有片段、重复覆盖、多药与书名匹配共同决定重排。初答与核证只读取这 8 条。
3. **扩展后联合补查。** 在同源、书名及药物相关候选中保留种子片段，按工序中的药物与辅料或去除对象联合查找，最多新增 3 条，不移除前 8 条。最终不超过 20 条，原文共 18,000 字符以内，单条原文至多 4,800 字符，事件摘要至多 480 字符。见证码用于追溯来源，不能据此断定史料相互独立。
4. **三阶段生成。** 读稿（初答）→ 核证（草稿）→ 终答（扩展材料后的正式回答），每阶段提示词固定于 [prompts.py](prompts.py)。

## 离线测试

在代码目录的上一级（含 `leigong_agent_v4/` 的目录）执行。推荐 Python 3.10 或 3.11。

```bash
python -m venv leigong_agent_v4/.venv
source leigong_agent_v4/.venv/bin/activate
python -m pip install -r leigong_agent_v4/requirements.txt
python -m unittest discover -s leigong_agent_v4/tests -v
```

单题检索回放会输出标题、见证、文段、区间、事件分支、加入及移出的来源编号。该命令只做检索，不联网。

```bash
python -m leigong_agent_v4 retrieve --model sol --id LG-00295DAB7 > packet.json
```

语料由 [common.py](common.py) 的 `CORPUS` 路径指定：上一级目录下的 `datasets/all_text_event_pairs.jsonl`（本包 `02_agent_code/datasets/` 已带，1,672 段，sha256 `30d4ea9f…`）。Windows 终端请用 `python -X utf8 -m leigong_agent_v4 ...` 或设置 `PYTHONUTF8=1`，否则打印原文遇到特殊字符可能报 GBK 编码错误。

## 运行新问题

`run` 必须显式传入 `--live`。该命令会把所需材料发送至 Commonstack，并可能产生费用。请用可信的环境管理工具设置 `COMMONSTACK_API_KEY`；程序不读取本机其他配置文件，请勿将密钥写进代码、题目或 Git。

```bash
python -m leigong_agent_v4 run --live --model sol \
  --question '《炮炙大法》桔梗条中的“四两”和“五分”分别指什么？请给出原句。' \
  --out leigong_agent_v4/runs/example.jsonl
```

自备题面时，用 `--questions questions.jsonl` 替代 `--question`（每行唯一的 `id` 和 `question`，默认执行一题）。`--benchmark --limit 120` 可重新跑整套归档题面，模型将重新规划检索。

| 别名 | 模型标识 | 接口 |
| --- | --- | --- |
| luna | openai/gpt-6-luna | responses |
| sol | openai/gpt-6.1-sol | responses |
| sonnet | anthropic/claude-sonnet-5-5 | messages |
| qwen | qwen/qwen3.8-max | chat/completions |
| flash | deepseek/deepseek-flash-v4.1 | chat/completions |

输出按行保存。成功答卷的 `trace.seed` 是首次核读的 8 条材料，`trace.packet` 是最终材料，`trace.added` 和 `trace.dropped` 记录联合补查的变化。每条 `ranges` 以原段 Unicode 字符为单位，左闭右开；断开的原文用 `〔…〕` 标识。`draft`、`checked`、`answer` 分别保存初读、第一次核证和最终回答。调用记录保留请求指纹、输出上限重试、用量和延迟，不写鉴权头。

同一输出路径不会被覆盖；中断后选择新的 `--out`，沿用原 `--cache` 可复用完全相同的请求（默认 `leigong_agent_v4/.leigong-cache/`）。单题普通失败写为 `ok=false`，整批存在失败则返回非零状态；权限、余额或认证错误会停止批次并保留此前各行。
