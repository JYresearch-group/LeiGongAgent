#!/usr/bin/env python3
"""Build a frozen rule-based event graph over the 1,672-paragraph / 4,329-event corpus.

The node/edge conventions mirror
  research/20261108/gpt_graph_holdouts/scripts/event_graph.py :: build_graph(mode="ordered")
exactly (same 9 node kinds, same 23 predicates, same id formulas):

  doc:<sample_id>                     文档
  witness:sha256([原文件哈希, 来源网址])[:24]   资料见证
  source:sha256(host)[:24]            来源组件 (label = url host, independence = 尚未裁决)
  event:<sample_id>:<ei>              炮制事件 (ei 0-based)
  event:<sample_id>:<ei>:branch       事件范围
  event:<sample_id>:<ei>:step:<si>    工序 (ordinal = si)
  <owner>:arg:<slot>:<vi>             论元
  lex:sha256([role, 值])[:24]         词面  (role + literal string shared across all docs/events)
  quote:<sample_id>:<qi>              证据片段 (matching_spans = all regex hits in the paragraph)

Edge predicates: BELONGS_TO_WITNESS, BELONGS_TO_SOURCE_COMPONENT, HAS_EVENT, HAS_BRANCH,
HAS_STEP, NEXT_STEP, ARGUMENT_<role>, LEXICAL_FORM, SUPPORTED_BY, LOCATED_IN.

Communities: Louvain (seed 43) on documents sharing (role, 论元 text) lexical forms,
  exactly as research_results/20261208/fixed_packet_readers/code/graph.py :: Index.

Inputs (read-only, from the E2E benchmark source package):
  corpus/corpus_1672_all_text_event_pairs.jsonl   (1,672 samples, 4,329 events, 9,819 steps)
  corpus/corpus_index_1672.jsonl                  (partition, source_group_id)
No model call, no label modification, no split change.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from urllib.parse import urlparse

import networkx as nx

ROOT = Path(__file__).resolve().parents[3]  # .../PaoZhiHeritage-main
PKG = ROOT / "LeiGong_E2E_Benchmark_Source_Package"
CORPUS = PKG / "corpus" / "corpus_1672_all_text_event_pairs.jsonl"
INDEX = PKG / "corpus" / "corpus_index_1672.jsonl"
OUT = Path(__file__).resolve().parent

SCALAR_ROLES = ["操作", "用量或比例", "火候或温度", "持续时间", "终点", "器具", "重复次数或频次", "时机"]
SCOPE = "由1,672段语料标注（AI候选_非专家金标）按冻结事件Schema规则构图；完整结构不等于内容全部正确，时间未知未伪填"


def digest(x) -> str:
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows(p: Path):
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def host_of(url: str) -> str:
    url = url or ""
    return urlparse(url).netloc or "(no-url)"


def build(documents, mode="ordered"):
    """documents: list of dicts with id, text, domain, partition, source_group_id, witnesses[(sha,url)]"""
    docs = {d["id"]: d for d in documents}
    nodes = {}
    edges = set()
    counts = Counter()
    counts["documents_with_no_predicted_events"] = 0
    counts["failed_documents"] = 0
    owners = {}

    def node(i, kind, text="", **extra):
        if i not in nodes:
            nodes[i] = {"id": i, "kind": kind, "text": text, **extra}
        return i

    def edge(a, p, b):
        edges.add((a, p, b))

    for d in documents:
        did = d["id"]
        wits = d["witnesses"] or [("", "")]
        primary_sha, primary_url = wits[0]
        dn = node("doc:" + did, "文档", text="",
                  source_url=primary_url, source_sha256=primary_sha,
                  source_family=host_of(primary_url),
                  domain=d.get("domain"), partition=d.get("partition"),
                  source_group_id=d.get("source_group_id"),
                  n_witnesses=len(wits))
        counts["documents"] += 1
        for wsha, wurl in wits:
            wn = node("witness:" + digest([wsha, wurl])[:24], "资料见证", text="",
                      source_url=wurl, source_sha256=wsha,
                      witness_time=None, asserted_practice_time=None,
                      time_status="当前材料未核，不从文件名推定")
            host = host_of(wurl)
            sn = node("source:" + digest(host)[:24], "来源组件", text="",
                      label=host, label_kind="url_host", independence="尚未裁决")
            edge(dn, "BELONGS_TO_WITNESS", wn)
            edge(wn, "BELONGS_TO_SOURCE_COMPONENT", sn)

    for d in documents:
        did = d["id"]
        text = d["text"]
        quotes = d["evidence"]
        dn = "doc:" + did
        if not d["events"]:
            counts["documents_with_no_predicted_events"] += 1
        for ei, event in enumerate(d["events"]):
            en = node(f"event:{did}:{ei}", "炮制事件", text="", document_id=did, event_index=ei,
                      original_event_id=(d.get("event_ids") or [None] * len(d["events"]))[ei])
            counts["events"] += 1
            bn = node(en + ":branch", "事件范围", text="",
                      scope="冻结Schema中一个事件的流程边界；不推定跨事件传承或备选关系")
            edge(dn, "HAS_EVENT", en)
            edge(en, "HAS_BRANCH", bn)

            def field(value, role, owner, slot):
                if value is None:
                    return
                vals = value if isinstance(value, list) else [value]
                for vi, f in enumerate(vals):
                    if not isinstance(f, dict) or not f.get("值"):
                        continue
                    occ = node(f"{owner}:arg:{slot}:{vi}", "论元", f["值"],
                               role=role, document_id=did, event_id=en, owner=owner)
                    assert occ not in owners or owners[occ] == owner
                    owners[occ] = owner
                    counts["argument_occurrences"] += 1
                    concept = node("lex:" + digest([role, f["值"]])[:24], "词面", f["值"], role=role)
                    edge(owner, "ARGUMENT_" + role, occ)
                    edge(occ, "LEXICAL_FORM", concept)
                    for qi in f["证据"]:
                        assert isinstance(qi, int) and 0 <= qi < len(quotes), (did, qi)
                        quote = quotes[qi]
                        hits = [[m.start(), m.start() + len(quote)]
                                for m in re.finditer("(?=" + re.escape(quote) + ")", text)]
                        assert hits, ("Quote outside document", did, qi, quote[:40])
                        qn = node(f"quote:{did}:{qi}", "证据片段", quote, document_id=did,
                                  matching_spans=hits, ambiguous=len(hits) > 1)
                        edge(occ, "SUPPORTED_BY", qn)
                        edge(qn, "LOCATED_IN", dn)

            field(event["药物"], "药物", en, "drug")
            for k in ["上下文", "炮制目的记载", "约束"]:
                field(event.get(k), k, en, k)
            previous = None
            for si, step in enumerate(event["步骤"]):
                st = node(f"{en}:step:{si}", "工序", text="", event_id=en, document_id=did,
                          ordinal=si if mode == "ordered" else None)
                counts["steps"] += 1
                edge(bn, "HAS_STEP", st)
                if mode == "ordered" and previous is not None:
                    edge(previous, "NEXT_STEP", st)
                previous = st
                for k, v in step.items():
                    field(v, k, st, k)

    for a, p, b in edges:
        assert a in nodes and b in nodes
        if p == "NEXT_STEP":
            assert nodes[a]["event_id"] == nodes[b]["event_id"]

    kind_counter = Counter(n["kind"] for n in nodes.values())
    counts["witnesses"] = kind_counter.get("资料见证", 0)
    counts["source_components"] = kind_counter.get("来源组件", 0)
    counts["lexical_forms"] = kind_counter.get("词面", 0)
    counts["quotes"] = kind_counter.get("证据片段", 0)
    counts["ambiguous_quotes"] = sum(1 for n in nodes.values()
                                     if n["kind"] == "证据片段" and n.get("ambiguous"))

    graph = {
        "mode": mode,
        "nodes": list(nodes.values()),
        "edges": [{"subject": a, "predicate": p, "object": b} for a, p, b in sorted(edges)],
        "counts": dict(counts),
        "documents": len(documents),
        "field_evidence_bound_to_occurrence": True,
        "expert_gold": 0,
        "scope": SCOPE,
    }
    return graph, nodes


def communities(nodes, documents):
    """Louvain on documents sharing (role, 论元 text) lexical forms; seed 43; same as 30-doc graph."""
    lex = defaultdict(set)
    for n in nodes.values():
        if n["kind"] == "论元":
            lex[n["document_id"]].add((n["role"], n["text"]))
    all_docs = [d["id"] for d in documents]
    dg = nx.Graph()
    dg.add_nodes_from(all_docs)
    for a, b in combinations(all_docs, 2):
        w = len(lex.get(a, set()) & lex.get(b, set()))
        if w:
            dg.add_edge(a, b, weight=w)
    comms = nx.community.louvain_communities(dg, seed=43, weight="weight") if dg.number_of_edges() else [{x} for x in dg]
    groups = sorted([sorted(g) for g in comms])
    return groups, dg.number_of_edges()


def main():
    corpus = rows(CORPUS)
    idx = {r["sample_id"]: r for r in rows(INDEX)}
    documents = []
    for r in corpus:
        sources = r.get("sources") or []
        wits = []
        for s in sources:
            t = (s.get("原文件哈希") or "", s.get("来源网址") or "")
            if t not in wits:
                wits.append(t)
        documents.append({
            "id": r["id"],
            "text": r["text"],
            "evidence": r["target"]["证据"],
            "events": r["target"]["事件"],
            "event_ids": r.get("event_ids") or [],
            "domain": r.get("domain"),
            "partition": idx.get(r["id"], {}).get("partition"),
            "source_group_id": idx.get(r["id"], {}).get("source_group_id"),
            "witnesses": wits,
            "sources": sources,
        })

    graph, nodes = build(documents, mode="ordered")
    groups, n_doc_edges = communities(nodes, documents)

    # ---- freeze package ----
    docs_out = {}
    for d in documents:
        docs_out[d["id"]] = {
            "sample_id": d["id"], "text": d["text"], "domain": d["domain"],
            "partition": d["partition"], "source_group_id": d["source_group_id"],
            "n_witnesses": len(d["witnesses"]),
        }
    units_out = {f"{d['id']}.1": {"doc": d["id"], "start": 0, "end": len(d["text"]), "text": d["text"]}
                 for d in documents}
    corpus_out = {"docs": docs_out, "units": units_out, "graph": graph, "communities": groups}

    def write_json(name, obj, pretty=False):
        p = OUT / name
        with p.open("w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2 if pretty else None)
            f.write("\n")
        return p

    write_json("corpus.json", corpus_out)
    write_json("graph_nodes.json", graph["nodes"])
    write_json("graph_edges.json", graph["edges"])
    write_json("graph_counts.json", graph["counts"], pretty=True)
    write_json("documents_1672.json", [{"sample_id": d["id"], "domain": d["domain"],
                                        "partition": d["partition"],
                                        "source_group_id": d["source_group_id"],
                                        "witnesses": [{"source_sha256": s, "source_url": u,
                                                       "witness_id": "witness:" + digest([s, u])[:24]}
                                                      for s, u in d["witnesses"]]}
                                       for d in documents], pretty=True)
    write_json("communities.json", {
        "communities": groups,
        "community_count": len(groups),
        "method": "Louvain on documents sharing model-extracted lexical forms (role, 论元 text)",
        "seed": 43, "edges": n_doc_edges, "documents": len(documents),
        "sizes": sorted([len(g) for g in groups], reverse=True),
    }, pretty=True)

    files = ["corpus.json", "graph_nodes.json", "graph_edges.json", "graph_counts.json",
             "documents_1672.json", "communities.json"]
    freeze = {f: sha256_file(OUT / f) for f in files}
    freeze["input_corpus_sha256"] = sha256_file(CORPUS)
    freeze["input_index_sha256"] = sha256_file(INDEX)
    write_json("freeze.json", freeze, pretty=True)

    manifest = {
        "name": "frozen_graph_4329",
        "created": "2026-12-17",
        "inputs": {"corpus": str(CORPUS), "index": str(INDEX)},
        "builder_sha256": sha256_file(Path(__file__)),
        "method": "same rule as research/20261108/gpt_graph_holdouts/scripts/event_graph.py::build_graph(mode='ordered')",
        "node_kinds": dict(Counter(n["kind"] for n in graph["nodes"])),
        "predicates": dict(Counter(e["predicate"] for e in graph["edges"])),
        "counts": graph["counts"],
        "n_nodes": len(graph["nodes"]), "n_edges": len(graph["edges"]),
        "communities": len(groups),
        "human_expert_gold": 0,
        "note": "AI候选_非专家金标；规则构图不改标签、不重新切分；无模型调用",
    }
    write_json("manifest.json", manifest, pretty=True)

    # ---- validation ----
    node_by_id = {n["id"]: n for n in graph["nodes"]}
    out_edges = defaultdict(list)
    for e in graph["edges"]:
        out_edges[e["subject"]].append((e["predicate"], e["object"]))
    checks = {}
    checks["events_4329"] = graph["counts"]["events"] == 4329
    checks["steps_9819"] = graph["counts"]["steps"] == 9819
    checks["arguments_24071"] = graph["counts"]["argument_occurrences"] == 24071
    checks["next_step_5490"] = manifest["predicates"].get("NEXT_STEP", 0) == 9819 - 4329
    arg_nodes = [n for n in graph["nodes"] if n["kind"] == "论元"]
    checks["every_argument_supported"] = all(any(p == "SUPPORTED_BY" for p, _ in out_edges[n["id"]])
                                             for n in arg_nodes)
    checks["every_argument_lexical"] = all(any(p == "LEXICAL_FORM" for p, _ in out_edges[n["id"]])
                                           for n in arg_nodes)
    quote_nodes = [n for n in graph["nodes"] if n["kind"] == "证据片段"]
    checks["every_quote_located"] = all(any(p == "LOCATED_IN" and o == "doc:" + n["document_id"]
                                            for p, o in out_edges[n["id"]]) for n in quote_nodes)
    ev_steps = defaultdict(list)
    for n in graph["nodes"]:
        if n["kind"] == "工序":
            ev_steps[n["event_id"]].append(n["ordinal"])
    checks["each_event_linear_chain"] = (len(ev_steps) == 4329 and
                                         all(sorted(v) == list(range(len(v))) for v in ev_steps.values()))
    checks["edges_reference_existing_nodes"] = all(e["subject"] in node_by_id and e["object"] in node_by_id
                                                   for e in graph["edges"])
    checks["all_docs_have_event"] = graph["counts"]["documents_with_no_predicted_events"] == 0
    checks["expert_gold_is_0"] = graph["expert_gold"] == 0
    write_json("validation.json", {"checks": checks, "all_passed": all(checks.values())}, pretty=True)
    assert all(checks.values()), checks

    print(json.dumps({"counts": graph["counts"], "nodes": len(graph["nodes"]),
                      "edges": len(graph["edges"]), "node_kinds": manifest["node_kinds"],
                      "predicates": manifest["predicates"], "communities": len(groups),
                      "community_sizes": sorted([len(g) for g in groups], reverse=True)[:20],
                      "doc_graph_edges": n_doc_edges}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
