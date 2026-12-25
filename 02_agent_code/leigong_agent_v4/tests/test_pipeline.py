"""Offline tests. The integration fixture uses invented labels and a fake client."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from leigong_agent_v4.__main__ import live_run, questions
from leigong_agent_v4.agent import BUDGETS, Agent, parse_plan
from leigong_agent_v4.common import MODELS, enc, sha
from leigong_agent_v4.index import graph_index, select
from leigong_agent_v4.provider import Commonstack, decode, request_body
from leigong_agent_v4.retrieval import Retrieval


def example(j):
    drug = "甲样品" if j < 3 else "乙样品"
    text = "登记试验" + str(j) + drug + "加辅料甲。"
    if j == 0:
        text += "填充" * 650 + "终点描述。"
    return {
        "id": f"D{j:03}",
        "text": text,
        "drugs": [drug],
        "event_ids": [str(j)],
        "target": {
            "事件": [
                {
                    "药物": {"值": drug},
                    "步骤": [
                        {"操作": {"值": "拌匀"}, "辅料": {"值": "辅料甲"}},
                        {"操作": {"值": "静置"}},
                    ],
                }
            ]
        },
        "sources": [
            {
                "本地原文件": "unexposed/subfolder/试验.txt",
                "来源网址": "urn:fixture:" + str(j),
                "原文件哈希": str(j),
            }
        ],
    }


class FakeClient:
    def __init__(self):
        self.calls = []

    def complete(self, model, stage, system, data, caps, *, effort, schema=None):
        self.calls.append((stage, data))
        return {
            "plan": '{"queries":["甲样品","辅料甲"],"tool":"hybrid"}',
            "read": "初读",
            "verify": "核证",
            "final": "成稿",
        }[stage]


class TestChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = Retrieval([example(i) for i in range(25)])

    def test_five_models_use_the_same_stage_contract(self):
        for m in BUDGETS:
            with self.subTest(model=m):
                fake = FakeClient()
                r = Agent(self.index, fake, m).run("甲样品的辅料甲和终点描述是什么？")
                plan, read, verify, final = fake.calls
                self.assertEqual(
                    [x[0] for x in fake.calls], ["plan", "read", "verify", "final"]
                )
                self.assertEqual(len(plan[1]["首轮材料"]), 4)
                self.assertEqual(len(read[1]["材料"]), 8)
                self.assertEqual(verify[1]["草稿"], "初读")
                self.assertEqual(final[1]["初答"], "核证")
                self.assertEqual(r["answer"], "成稿")
                self.assertNotIn("unexposed", enc(fake.calls))
                self.assertNotIn("判据", enc(fake.calls))
                self.assertTrue(
                    all(
                        "ranges" not in x and "offset" not in x
                        for x in final[1]["文献"]
                    )
                )
                self.assertTrue(
                    all(
                        "doc" in row and "原文" in row
                        for row in r["trace"]["packet"]
                    )
                )
                self.assertEqual(r["trace"]["hash"], sha(r["trace"]["packet"]))

    def test_joint_retrieval_preserves_first_eight(self):
        db = self.index.db
        ids = list(db)[3:23]
        packet = [
            dict(doc=i, 原文=db[i]["text"], ranges=[[0, len(db[i]["text"])]])
            for i in ids
        ]
        out = select(
            db,
            graph_index(db),
            dict(packet=packet, k="case", q="甲样品的辅料甲", hash=sha(packet)),
        )
        self.assertEqual(out["packet"][:8], packet[:8])
        self.assertEqual(len(out["added"]), 3)
        self.assertEqual(len(out["dropped"]), 3)

    def test_non_contiguous_snippets_remain_traceable(self):
        d = "D000"
        z = self.index.segment(d, "甲样品和终点描述", dict(doc=d))
        t = self.index.db[d]["text"]
        self.assertGreater(len(z["ranges"]), 1)
        self.assertEqual(z["原文"], "〔…〕".join(t[a:b] for a, b in z["ranges"]))

    def test_planning_fallback(self):
        for bad in (
            "broken",
            '{"queries":[],"tool":"text"}',
            '{"queries":"a","tool":"text"}',
        ):
            self.assertEqual(
                parse_plan("原问题", bad),
                dict(terms=["原问题"], tool="hybrid", valid=False),
            )

    def test_live_batch_does_not_use_injected_keys_and_retains_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "rows").write_text(
                "\n".join(enc(example(i)) for i in range(15)), encoding="utf-8"
            )
            (p / "queries").write_text(
                "\n".join(
                    enc(dict(id=str(i), question="问题", claims=["unused"]))
                    for i in range(2)
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                corpus=p / "rows",
                questions=p / "queries",
                question=None,
                limit=2,
                model="sol",
                benchmark=False,
            )
            self.assertEqual(questions(args), {"0": "问题", "1": "问题"})
            fake = FakeClient()
            with patch.object(
                fake, "complete", side_effect=RuntimeError("unavailable")
            ):
                answers = list(live_run(args, fake))
            self.assertEqual([x["id"] for x in answers], ["0", "1"])
            self.assertFalse(any(x["ok"] for x in answers))

class TestTransport(unittest.TestCase):
    def test_endpoint_and_response_types(self):
        for model in MODELS:
            endpoint, body = request_body(model, "system", {"问题": "?"}, 300)
            if model == "sonnet":
                self.assertEqual(endpoint, "messages")
                response = {
                    "content": [
                        {"type": "other", "text": "ignored"},
                        {"type": "text", "text": "答"},
                    ],
                    "stop_reason": "end_turn",
                }
            elif model in ("luna", "sol"):
                self.assertEqual(endpoint, "responses")
                response = {"output_text": "答", "status": "completed"}
            else:
                self.assertEqual(endpoint, "chat/completions")
                response = {
                    "choices": [{"message": {"content": "答"}, "finish_reason": "stop"}]
                }
            self.assertEqual(
                decode(endpoint, body, dict(response, model=MODELS[model])), "答"
            )
            with self.assertRaises(ValueError):
                decode(endpoint, body, dict(response, model="unknown"))

    def test_cache_and_truncation(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(
            os.environ, COMMONSTACK_API_KEY="local-fixture"
        ):
            client = Commonstack(d)
            result = dict(model=MODELS["sol"], status="completed", output_text="成稿")
            cut = dict(result, status="incomplete")
            with patch.object(
                client, "_post", side_effect=[(cut, 1), (result, 1)]
            ) as send:
                for _ in range(2):
                    self.assertEqual(
                        client.complete(
                            "sol", "read", "system", {}, (80, 160), effort="low"
                        ),
                        "成稿",
                    )
                self.assertEqual(send.call_count, 2)
            for p in Path(d).glob("*.json"):
                self.assertNotIn("local-fixture", p.read_text(encoding="utf-8"))

    def test_default_has_no_api_credentials(self):
        with patch.dict(os.environ, COMMONSTACK_API_KEY=""):
            with self.assertRaises(RuntimeError):
                Commonstack("unused")

