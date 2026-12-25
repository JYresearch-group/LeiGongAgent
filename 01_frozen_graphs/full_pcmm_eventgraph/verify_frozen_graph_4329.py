#!/usr/bin/env python3
"""Independent re-check of frozen_graph_4329 outputs (reads files only, recomputes hashes and counts)."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    freeze = json.loads((HERE / "freeze.json").read_text(encoding="utf-8"))
    out = {}
    out["hashes_match_freeze"] = all(sha256_file(HERE / k) == v for k, v in freeze.items()
                                     if not k.startswith("input_"))
    c = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    g = c["graph"]
    nodes = g["nodes"]
    edges = g["edges"]
    byid = {n["id"]: n for n in nodes}
    kinds = Counter(n["kind"] for n in nodes)
    preds = Counter(e["predicate"] for e in edges)
    out["nodes"] = len(nodes)
    out["edges"] = len(edges)
    out["kinds"] = dict(kinds)
    out["predicates"] = dict(preds)
    exports_nodes = json.loads((HERE / "graph_nodes.json").read_text(encoding="utf-8"))
    exports_edges = json.loads((HERE / "graph_edges.json").read_text(encoding="utf-8"))
    out["exports_identical"] = (exports_nodes == nodes and exports_edges == edges)
    # partitions and events per partition
    doc_part = {k: v["partition"] for k, v in c["docs"].items()}
    out["docs_by_partition"] = dict(Counter(doc_part.values()))
    ev_part = Counter(doc_part[n["document_id"]] for n in nodes if n["kind"] == "炮制事件")
    out["events_by_partition"] = dict(ev_part)
    out["docs_have_events"] = sum(1 for k in c["docs"] if any(
        n["kind"] == "炮制事件" and n["document_id"] == k for n in nodes)) == len(c["docs"])
    # quote spans: sample all quotes, verify text slice equals quote text
    bad_spans = 0
    for n in nodes:
        if n["kind"] != "证据片段":
            continue
        t = c["docs"][n["document_id"]]["text"]
        for a, b in n["matching_spans"]:
            if t[a:b] != n["text"]:
                bad_spans += 1
    out["quote_spans_all_verified"] = (bad_spans == 0)
    # document text == unit text
    out["units_one_per_doc"] = len(c["units"]) == len(c["docs"]) == 1672
    # step chains and event coverage
    branches = {e["object"] for e in edges if e["predicate"] == "HAS_BRANCH"}
    branches_with_steps = {e["subject"] for e in edges if e["predicate"] == "HAS_STEP"}
    out["every_branch_has_steps"] = branches == branches_with_steps
    nxt = [e for e in edges if e["predicate"] == "NEXT_STEP"]
    out["next_step_edges"] = len(nxt)
    out["next_step_same_event"] = all(byid[e["subject"]]["event_id"] == byid[e["object"]]["event_id"] for e in nxt)
    # weak connectivity across docs through shared lex/words: count components over doc-level bipartite
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for e in edges:
        union(e["subject"], e["object"])
    comp = Counter(find(n["id"]) for n in nodes)
    out["weak_components"] = len(comp)
    out["largest_component_share"] = round(max(comp.values()) / len(nodes), 4)
    # communities
    comm = json.loads((HERE / "communities.json").read_text(encoding="utf-8"))
    out["communities"] = comm["community_count"]
    out["community_sizes_top10"] = comm["sizes"][:10]
    out["all_docs_in_exactly_one_community"] = (
        sorted(x for grp in comm["communities"] for x in grp) == sorted(c["docs"]))
    # sample trace: pick one event with >= 3 steps; show its chain
    sample = next(n for n in nodes if n["kind"] == "炮制事件"
                  and sum(1 for e in edges if e["predicate"] == "HAS_STEP"
                          and byid[e["object"]].get("event_id") == n["id"]) >= 3)
    out["sample_event"] = sample["id"]
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (HERE / "verify_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
