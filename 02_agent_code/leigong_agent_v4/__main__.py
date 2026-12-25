"""Command line for offline retrieval replay and isolated answer generation."""

import argparse
import json
import sys
from pathlib import Path

from .agent import BUDGETS, Agent
from .common import CORPUS, MODELS, PLANS, enc, records, sha
from .provider import Commonstack


def parser():
    cli = argparse.ArgumentParser(prog="python -m leigong_agent_v4")
    cmd = cli.add_subparsers(dest="cmd", required=True)
    get = cmd.add_parser("retrieve", help="从冻结规划重建一个证据包，不联网")
    get.add_argument("--id", help="默认示范第一题")
    run = cmd.add_parser("run", help="通过 Commonstack 运行新推理，需显式启用")
    src = run.add_mutually_exclusive_group(required=True)
    src.add_argument("--question", help="单道新问题")
    src.add_argument("--questions", type=Path, help="带 id、question 的 JSONL")
    src.add_argument(
        "--benchmark", action="store_true", help="仅取归档题面，重新调用规划器"
    )
    run.add_argument("--limit", type=int, default=1, help="最多运行多少题，默认 1")
    for p in (get, run):
        p.add_argument("--model", choices=tuple(BUDGETS), default="sol")
        p.add_argument("--corpus", type=Path, default=CORPUS)
    for p in (run,):
        p.add_argument(
            "--live",
            action="store_true",
            required=True,
            help="确认将材料发送到 Commonstack 并产生费用",
        )
        p.add_argument(
            "--out", type=Path, required=True, help="新建 JSONL 文件，不覆盖旧文件"
        )
        p.add_argument(
            "--cache", type=Path, default=Path("leigong_agent_v4/.leigong-cache")
        )
    return cli


def questions(args):
    if args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.question is not None:
        source = [{"id": "query", "question": args.question}]
    else:
        source = records(PLANS if args.benchmark else args.questions)
    result = {}
    for row in source:
        qid, q = row["id"], row["question"]
        if (
            not isinstance(qid, str)
            or not qid
            or qid in result
            or not isinstance(q, str)
            or not q.strip()
        ):
            raise ValueError("Missing question or invalid/duplicate question ID")
        result[qid] = q
        if len(result) >= args.limit:
            break
    if not result:
        raise ValueError("No questions")
    return result


def offline_case(args):
    from .retrieval import Retrieval

    row = next(
        (x for x in records(PLANS) if args.id is None or x["id"] == args.id), None
    )
    if not row:
        raise ValueError("Unknown question ID")
    plan = row["plans"][args.model]
    trace = Retrieval(list(records(args.corpus))).retrieve(
        row["question"], plan, qid=row["id"]
    )
    for field in ("initial_hash", "seed_hash", "prev_hash", "hash"):
        if trace[field] != plan[field]:
            raise ValueError(f"{field} mismatch")
    return trace


def live_run(args, client):
    from .retrieval import Retrieval

    items = questions(args)
    agent = Agent(Retrieval(list(records(args.corpus))), client, args.model)
    for i, q in items.items():
        client.calls.clear()
        try:
            result = agent.run(q, i)
            yield dict(ok=True, **result, calls=list(client.calls))
        except PermissionError:
            raise
        except (
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            IndexError,
            ConnectionError,
        ) as exc:
            yield dict(
                ok=False,
                id=i,
                model=MODELS[args.model],
                question=q,
                error=type(exc).__name__,
                calls=list(client.calls),
            )


def main():
    args = parser().parse_args()
    if args.cmd == "retrieve":
        print(enc(offline_case(args)))
        return 0
    if args.out.exists():
        raise FileExistsError("Choose a new output path")
    client = Commonstack(args.cache)
    counts = {"rows": 0, "failed": 0}
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with args.out.open("x", encoding="utf-8") as f:
        for result in live_run(args, client):
            f.write(enc(result) + "\n")
            f.flush()
            counts["rows"] += 1
            counts["failed"] += int(not result["ok"])
    print(enc(counts))
    return int(bool(counts["failed"]))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(f"{type(exc).__name__}: {exc}")
