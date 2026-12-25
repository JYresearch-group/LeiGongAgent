"""Project the source-only corpus into passage and ordered-event TF-IDF indexes."""

import math
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .common import sha

BUDGET = 8
FIELD = 480
PASSAGE = 580


@lru_cache(maxsize=16384)
def norm(s):
    z = unicodedata.normalize("NFKC", s).lower()
    return re.sub(
        r"[^\u3400-\u9fffa-z0-9]",
        "",
        z.translate(
            str.maketrans(
                dict(
                    zip(
                        "黃藥蘆頭燥溫體炮曬麩燒煉乾晾頭愛蓮實烏達別記雞煮脈經薑棗個浸煎蘇淨綠製連醬劑綱條當歸兒諸麥後湯與時鹽燻過塩熱緩鐵燙輕搗煨齊變濃陳",
                        "黄药芦头燥温体炮晒麸烧炼干晾头爱莲实乌达别记鸡煮脉经姜枣个浸煎苏净绿制连酱剂纲条当归儿诸麦后汤与时盐熏过盐热缓铁烫轻捣煨齐变浓陈",
                    )
                )
            )
        ),
    )


def tok(x):
    v = norm(x)
    return [v[i : i + n] for n in (1, 2, 3) for i in range(len(v) - n + 1)]


def attrs(z):
    if isinstance(z, dict) and "值" in z:
        return str(z["值"])
    if isinstance(z, list):
        return "、".join(filter(None, map(attrs, z)))
    return ""


def get_e(rows):
    data = {}
    for r in rows:
        gr = []
        for id_, e in zip(r["event_ids"], r["target"]["事件"], strict=True):
            head = {k: attrs(v) for k, v in e.items() if k != "步骤" and v}
            steps = [{k: attrs(v) for k, v in s.items() if v} for s in e["步骤"]]
            gr.append((id_, head, steps))
        # Expose only bibliographic titles and anonymous witness IDs, never local paths or URLs.
        sources = list(
            dict.fromkeys(
                [
                    Path(x["本地原文件"]).stem
                    for x in r["sources"]
                    if x.get("本地原文件")
                ]
            )
        )
        name = (
            "、".join(
                re.sub("^[A-Za-z0-9_ .-]+", "", v)[:52]
                for v in sources[:2]
                if re.search("[\u4e00-\u9fff]", v)
            )
            or "登记文献"
        )
        wit = list(
            dict.fromkeys(
                [
                    sha([x.get("原文件哈希"), x.get("来源网址")])[:10]
                    for x in r["sources"]
                ]
            )
        )
        data[r["id"]] = dict(
            text=r["text"], name=name, witness="、".join(wit[:3]), graph=gr
        )
    return data


def graph_text(doc, query, mode):
    if mode == "text":
        return ""
    q = set(tok(query))
    cand = []
    for i, (j, h, steps) in enumerate(doc["graph"]):
        title = " ".join(f"{k}={v}" for k, v in h.items())
        if mode == "no_owner":
            steps0 = "→".join(x.get("操作", "?") for x in steps)
            attrs0 = sorted(
                [k + "=" + v for x in steps for k, v in x.items() if k != "操作"]
            )
            text = title + "；工序=" + steps0 + "；独立参数=" + ",".join(attrs0)
        else:
            ss = [
                " ".join((f"{k}=" if k != "操作" else "") + v for k, v in x.items())
                for x in steps
            ]
            text = title + "；" + "→".join(ss)
        weight = len(q & set(tok(text[:760]))) + 16 * int(
            bool(h.get("药物")) and norm(h["药物"]) in norm(query)
        )
        cand.append((-weight, i, f"分支{i+1} " + text))
    ans = " | ".join(x[2] for x in sorted(cand))
    return ans if len(ans) <= FIELD else ans[: FIELD - 1] + "…"


def chunks(t):
    if len(t) <= PASSAGE:
        return [(0, t)]
    return [
        (i, t[i : i + PASSAGE])
        for i in range(0, len(t), PASSAGE - 128)
        if i == 0 or i + 128 < len(t)
    ]


class Search:
    def __init__(self, rows):
        self.db = get_e(rows)
        if len(self.db) != len(rows) or len(rows) < BUDGET:
            raise ValueError(
                "Index needs at least eight unique records. Duplicate IDs are invalid."
            )
        self.ids = list(self.db)
        self.w = []
        self.proj = []
        for d, v in self.db.items():
            for j, t in chunks(v["text"]):
                self.w.append((d, j, t))
            self.proj.append(
                " ".join(
                    str(h.get("药物", ""))
                    + " "
                    + str(h.get("上下文", ""))
                    + " "
                    + " ".join(str(x.get("操作", "")) for x in seq)
                    for _, h, seq in v["graph"]
                )
            )

        def fit(txt):
            v = TfidfVectorizer(analyzer=tok, sublinear_tf=True, dtype=np.float64)
            a = v.fit_transform(txt)
            return lambda q: (a @ v.transform([q]).T).toarray().ravel()

        self.lex = fit([self.db[d]["name"] + " " + t for d, j, t in self.w])
        self.g = fit(self.proj)
        self.pid = {k: i for i, k in enumerate(self.ids)}

    def lookup(self, query, mode, n, old=(), tool="hybrid"):
        lex = self.lex(query)
        graph = self.g(query) if mode != "text" else np.zeros(len(self.ids))
        gain = {"graph": 0.62, "hybrid": 0.35, "text": 0}.get(tool, 0.35)
        if mode == "text":
            gain = 0
        vals = [s + gain * graph[self.pid[d]] for s, (d, j, t) in zip(lex, self.w)]
        chosen = {r["doc"] for r in old}
        result = []
        for z in sorted(range(len(self.w)), key=lambda i: (-vals[i], i)):
            d, j, t = self.w[z]
            if d in chosen:
                continue
            chosen.add(d)
            doc = self.db[d]
            out = dict(doc=d, offset=j, 原文=t)
            if mode != "no_lineage":
                out.update(标题=doc["name"], 见证=doc["witness"])
            if mode != "text":
                out["有序事件"] = graph_text(doc, query, mode)
            result.append(out)
            if len(result) >= n:
                break
        return result


def grams(t):
    s = norm(t)
    return {s[i : i + n] for n in range(2, 7) for i in range(len(s) - n + 1)}


def build(s):
    # Weighted rare spans complement the original term-frequency score.
    s.index2 = defaultdict(list)
    for i, (d, j, t) in enumerate(s.w):
        for x in grams(s.db[d]["name"] + " " + t):
            s.index2[x].append(i)


def reweight(s, q, p, mode):
    if mode == "no_plan":
        return p
    out = p["packet"][:4]
    used = {d["doc"] for d in out}
    prior = {d["doc"]: i for i, d in enumerate(p["packet"])}
    terms = p["terms"]
    windows = len(s.w)
    val = np.zeros(windows)
    matched = defaultdict(dict)
    for t in sorted(grams(q) | set().union(*(grams(x) for x in terms))):
        his = s.index2.get(t, ())
        if not his:
            continue
        weight = (
            (1.0 if t in norm(q) else 0.14)
            * (len(t) - 1) ** 0.55
            * math.log((windows + 1) / len(his))
        )
        for i in his:
            val[i] += weight
            matched[i][t] = weight
    cap = max(1.0, max(val))
    extra = s.lex(q)
    graph = s.g(q) if mode != "text" else np.zeros(len(s.ids))
    cx = [
        (
            val[i] / cap
            + 0.9 * extra[i]
            + 0.33 * graph[s.pid[d]]
            + 0.21 * (d in prior),
            i,
        )
        for i, (d, j, t) in enumerate(s.w)
        if d not in used
    ]
    ranked = sorted(cx, reverse=True)
    candidates = ranked[:80]
    if len({s.w[i][0] for _, i in candidates}) < BUDGET - len(out):
        candidates = ranked
    seen = set().union(*(grams(r["原文"]) for r in out))
    while len(out) < 8:
        _, i = max(
            (
                w + 0.75 * sum(v for k, v in matched[i].items() if k not in seen) / cap,
                -i,
            )
            for w, i in candidates
            if s.w[i][0] not in used
        )
        d, j, t = s.w[-i]
        doc = s.db[d]
        if len(doc["text"]) > PASSAGE:
            j = min(j, len(doc["text"]) - PASSAGE)
            t = doc["text"][j : j + PASSAGE]
        z = dict(doc=d, offset=j, 原文=t)
        if mode != "no_lineage":
            z.update(标题=doc["name"], 见证=doc["witness"])
        if mode != "text":
            z["有序事件"] = graph_text(doc, q, mode)
        used.add(d)
        seen.update(grams(t))
        out.append(z)
    return {
        **p,
        "packet": out,
        "hash": sha(out),
        "initial_hash": p["hash"],
        "rank": "rare-span+coverage-v2",
    }


def graph_index(db):
    out = defaultdict(dict)
    for d, z in db.items():
        for event, h, steps in z["graph"]:
            drug = norm(h.get("药物", ""))
            if not (2 <= len(drug) <= 12) or drug not in norm(z["text"]):
                continue
            for i, step in enumerate(steps):
                for role in ["辅料", "去除对象"]:
                    value = norm(step.get(role, ""))
                    if (
                        2 <= len(value) <= 12
                        and value != drug
                        and value not in drug
                        and value in norm(z["text"])
                    ):
                        out[drug, value][d] = max(
                            out[drug, value].get(d, 0), len(steps)
                        )
    return out


def select(db, g, frame):
    """Match drug and role in one event, without evicting the first eight sources."""
    q = norm(frame["q"])
    packet = frame["packet"]
    curr = [z["doc"] for z in packet]
    if not (len(curr) == len(set(curr)) <= 20 and frame["hash"] == sha(packet)):
        raise ValueError("Invalid expansion integrity or duplicate document")
    pairs = [(x, y) for x, y in g if x in q and y in q]
    details = {}
    scores = {}
    for k in sorted(pairs):
        for d, n in g[k].items():
            txt = norm(db[d]["text"])
            # Prefer multi-step records with anchors close together, plus matches to query bi- and tri-grams.
            proximity = min(
                (
                    abs(i.start() - j.start())
                    for i in re.finditer(re.escape(k[0]), txt)
                    for j in re.finditer(re.escape(k[1]), txt)
                ),
                default=len(txt),
            )
            r = sum(1 for u in set(tok(q)) if len(u) > 1 and u in txt)
            score = min(n, 10) * 1.5 + min(r, 18) * 0.8 + 5 / (1 + proximity / 60)
            scores[d] = max(scores.get(d, 0), score)
            details.setdefault(d, []).append([*k, n, proximity])
    added = []
    dropped = []
    final = list(packet)
    for d in sorted(
        (p for p in scores if p not in curr), key=lambda k: (-scores[k], k)
    ):
        if len(added) >= 3:
            break
        z = db[d]
        if len(z["text"]) > 4800:
            continue
        x = {
            "doc": d,
            "标题": z["name"],
            "见证": z["witness"],
            "原文": z["text"],
            "offset": 0,
            "ranges": [[0, len(z["text"])]],
            "有序事件": graph_text(z, frame["q"], "full"),
        }
        trial = final + [x]
        take = []
        while len(trial) > 20 or sum(len(r["原文"]) for r in trial) > 18000:
            j = next(
                (
                    i
                    for i in range(len(trial) - 1, 7, -1)
                    if trial[i]["doc"] not in scores
                ),
                None,
            )
            if j is None:
                break
            take.append(trial.pop(j)["doc"])
        if len(trial) > 20 or sum(len(r["原文"]) for r in trial) > 18000:
            continue
        final = trial
        dropped.extend(take)
        added.append(d)
    if not (
        (
            len(final) == len(set(v["doc"] for v in final)) <= 20
            and final[:8] == packet[:8]
        )
    ):
        raise ValueError(
            "Joint lookup lost a protected source or exceeded its document limit"
        )
    if not (
        all(
            v["原文"] == "〔…〕".join(db[v["doc"]]["text"][i:j] for i, j in v["ranges"])
            for v in final
        )
    ):
        raise ValueError("Joint evidence offsets do not match original text")
    return dict(
        id=frame["k"],
        q=frame["q"],
        hash=sha(final),
        prev_hash=frame["hash"],
        packet=final,
        matched=pairs,
        added=added,
        dropped=dropped,
        candidate_features=details,
    )
