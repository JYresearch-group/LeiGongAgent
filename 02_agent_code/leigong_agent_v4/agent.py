"""One question per planning, reading, verification and source-expansion chain."""

from typing import Protocol

from .common import MODELS, obj, sha
from .prompts import CAUTION, GUARD, GUIDE, INSTR, PLANNER, PROMPT
from .retrieval import Retrieval

# Per-model planning and 8-source generation budgets from the experiment.
BUDGETS = {
    "qwen": (2300, 4300),
    "sonnet": (3100, 6000),
    "flash": (1950, 3900),
    "luna": (290, 1200),
    "sol": (820, 2150),
}


class Client(Protocol):
    def complete(
        self,
        model: str,
        stage: str,
        system: str,
        data: dict,
        caps: tuple[int, ...],
        *,
        effort: str,
        schema: dict | None = None,
    ) -> str: ...


def parse_plan(question, text):
    """Invalid planner JSON falls back to the unmodified question."""
    try:
        plan = obj(text)
        if isinstance(plan["queries"], list) and plan["tool"] in (
            "text",
            "graph",
            "hybrid",
        ):
            terms = [
                x.strip()[:70]
                for x in plan["queries"]
                if isinstance(x, str) and x.strip()
            ][:2]
            if terms:
                return dict(terms=terms, tool=plan["tool"], valid=True)
    except (ValueError, KeyError, TypeError):
        pass
    return dict(terms=[question], tool="hybrid", valid=False)


def final_request(question, checked, packet, added):
    """The verified eight-source answer is context, never an extra document."""
    prompt = PROMPT if added else INSTR
    visible = [
        {k: v for k, v in row.items() if k not in ("offset", "ranges")}
        for row in packet
    ]
    return prompt, {"问题": question, "初答": checked, "文献": visible}


class Agent:
    def __init__(self, index: Retrieval, client: Client, model: str):
        if model not in BUDGETS:
            raise ValueError(f"Unknown generation model {model}")
        self.index, self.client, self.model = index, client, model

    def run(self, question: str, qid: str = "query") -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("A non-empty question is required")
        m = self.model

        def call(stage, system, data):
            cap = BUDGETS[m][int(stage != "plan")]
            return self.client.complete(
                m,
                stage,
                system,
                data,
                (cap, min(13000, cap * 2)),
                effort="none" if m == "luna" else "low",
            )

        top = self.index.initial(question)
        raw_plan = call("plan", PLANNER, {"问题": question, "首轮材料": top})
        plan = parse_plan(question, raw_plan)
        trace = self.index.retrieve(question, plan, qid=qid, initial=top)
        seed = trace["seed"]
        note = CAUTION if any("ranges" in row for row in seed) else ""
        data = {"问题": question, "材料": seed}
        draft = call("read", GUIDE + note, data)
        checked = call("verify", GUARD + note, {**data, "草稿": draft})
        system, user = final_request(question, checked, trace["packet"], trace["added"])
        caps = (4600, 8800, 15000) if m == "sonnet" else (4600, 8800)
        answer = self.client.complete(m, "final", system, user, caps, effort="medium")
        return dict(
            id=qid,
            question=question,
            model=MODELS[m],
            plan=plan,
            trace=trace,
            draft=draft,
            checked=checked,
            answer=answer,
            answer_hash=sha(answer),
            prompt_hash=sha(system),
        )
