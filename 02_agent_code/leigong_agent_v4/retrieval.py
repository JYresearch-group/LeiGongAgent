"""Multi-subject reranking, discontinuous spans, source expansion and joint lookup."""

import copy
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from urllib.parse import unquote

import numpy as np

from .common import sha
from .index import (
    BUDGET,
    FIELD,
    PASSAGE,
    Search,
    build,
    graph_index,
    graph_text,
    norm,
    reweight,
    select,
)

N = 20
TOTAL = 18000
CAP = 4800


@lru_cache(maxsize=16384)
def smooth(t):
    return norm(t).translate(
        str.maketrans(
            {
                "論": "论",
                "錄": "录",
                "暉": "晖",
                "書": "书",
                "傳": "传",
                "點": "点",
                "條": "条",
                "錢": "钱",
                "間": "间",
                "萬": "万",
                "雙": "双",
                "藥": "药",
                "劑": "剂",
                "術": "术",
                "屬": "属",
                "續": "续",
                "對": "对",
                "櫱": "蘖",
                "澤": "泽",
            }
        )
    )


class Retrieval:
    """One reusable corpus index. No reference answers or gold labels."""

    def __init__(self, rows):
        # Bound caches to one corpus instance. These functions never mutate their outputs.
        self.signals = lru_cache(32)(self.signals)
        self.index_query = lru_cache(32)(self.index_query)
        self.center = lru_cache(48)(self.center)
        self.snippets = lru_cache(48)(self.snippets)
        self.index = Search(rows)
        self.db = self.index.db
        build(self.index)
        self.meta = {}
        self.df = Counter()
        self.drugmap = defaultdict(set)
        for r in rows:
            d = r["id"]
            a = self.db[d]
            title = a["name"]
            if title == "登记文献":
                for x in r["sources"]:
                    z = re.search(
                        r"/(?:book|wiki)/([\u3400-\u9fff]{2,40})(?:[/#?]|$)",
                        unquote(x.get("来源网址") or ""),
                    )
                    if z:
                        title = z[1]
                        break
            for x in r["drugs"]:
                if 2 <= len(smooth(x)) <= 10:
                    self.drugmap[smooth(x)].add(d)
            t = smooth(a["text"])
            self.meta[d] = (title, t)
            self.df.update(
                set(t[i : i + u] for u in (2, 3, 4) for i in range(len(t) - u + 1))
            )
        self.counts = Counter(
            x for doc in self.db.values() for x in doc["witness"].split("、") if x
        )
        self.joint_index = graph_index(self.db)

    def signals(self, q):
        z = smooth(q)
        nums = re.findall(r"\d+(?:[.]\d+)?(?:%|％|克|毫升|千克|小时|分钟|次|年)?", q)
        spans = set(z[i : i + n] for n in range(2, 5) for i in range(len(z) - n + 1))
        w = {
            a: math.log((len(self.db) + 1) / (self.df[a] + 1)) * (len(a) - 1) ** 0.5
            for a in spans
            if self.df[a] and self.df[a] < 480
        }
        w.update({n: 10 for x in nums if len(n := smooth(x)) >= 2})
        for name in re.findall("[“《]([^”》]{2,28})[”》]", q):
            if smooth(name):
                w[smooth(name)] = 22.0
        return w

    def center(self, d, q):
        t = self.db[d]["text"]
        if len(t) <= PASSAGE:
            return 0, False
        w = self.signals(q)
        # character-by-character source alignment, preserving original offset reference
        ar = [(i, smooth(ch)) for i, ch in enumerate(t)]
        y = "".join(a for i, a in ar)
        back = [i for i, a in ar for c in a]
        a = np.zeros(len(t))
        for k, v in w.items():
            hits = list(re.finditer(re.escape(k), y))
            for x in hits:
                j = back[x.start()]
                a[j] += v / math.sqrt(len(hits))
        for x in re.finditer("文献[〔［【\\[]?(\\d+)", q):
            for b in re.finditer("[〔［【\\[]" + x[1] + "[〕］】\\]]", t):
                a[b.start()] += 55
        mix = np.concatenate(
            [np.arange(80) / 80, np.ones(PASSAGE - 160), np.arange(80)[::-1] / 80]
        )
        v = np.convolve(a, mix, "valid")
        j = int(np.argmax(v))
        return j, v

    def index_query(self, q):
        z = smooth(q)
        w = self.signals(q)
        titles = set(smooth(n) for n in re.findall("《([^》]{2,25})》", q))
        drugs = [n for n in self.drugmap if n in z]
        drugs = [n for n in drugs if not any(n in b and len(b) > len(n) for b in drugs)]
        # Parallel searches for each named entity and field. The authoring file itself is never passed to a model.
        candidates = set(d for n in drugs for d in self.drugmap[n])
        for d, (name, tx) in self.meta.items():
            if any(h in tx or h in smooth(name) for h in titles) or any(
                n in tx for n in drugs
            ):
                candidates.add(d)
        bg = {
            d: sum(v for k, v in w.items() if k in self.meta[d][1])
            / max(1, math.log(1 + len(self.meta[d][1])) ** 0.6)
            for d in candidates
        }
        extras = []
        for n in drugs:
            ranked = []
            for d, wt in bg.items():
                title, tx = self.meta[d]
                if n not in tx and d not in self.drugmap[n]:
                    continue
                same = any(h == smooth(title) or h in tx[:40] for h in titles)
                wt += 10 * same + 3 * (d in self.drugmap[n]) + 2 * (n in tx[:24])
                # The record closest to the stated protocol, rather than an incidental mention.
                if any(
                    x in q
                    for x in ("盐", "酒", "蜜", "炒", "炮", "醋", "姜", "蒸", "燀")
                ):
                    for c in ("盐", "酒", "蜜", "炒", "炮", "醋", "姜", "蒸", "燀"):
                        if (
                            c in z
                            and (c + n in z or c + "制" in z)
                            and c in tx
                            and len(tx) < 500
                        ):
                            wt += 2.4
                ranked.append((wt, d))
            extras.extend(d for _, d in sorted(ranked, reverse=True)[:2])
        return list(dict.fromkeys(extras)), titles

    def adapt(self, q, initial):
        """Cover additional named medicines and anchor long windows to the question."""
        rows = copy.deepcopy(initial)
        extras, titles = self.index_query(q)
        why = []
        existing = [x["doc"] for x in rows]
        swaps = [d for d in extras if d not in existing][:3]
        dests = [j for j in (7, 6, 5, 4) if existing[j] not in extras]
        for j, d in zip(dests, swaps):
            t = self.db[d]
            rows[j] = dict(
                doc=d,
                标题=self.meta[d][0],
                见证=t["witness"],
                原文=t["text"][:PASSAGE],
                offset=0,
                有序事件=graph_text(t, q, "full"),
            )
            why.append("multi-subject")
        for i, x in enumerate(rows):
            d = x["doc"]
            t = self.db[d]["text"]
            title = self.meta[d][0]
            if x["标题"] != title and smooth(title) in titles:
                x["标题"] = title
                why.append("catalogue")
            if len(t) > PASSAGE and (i < 3 or d in extras):
                a, v = self.center(d, q)
                if v[a] > 0 and (
                    x["offset"] > len(v) - 1
                    or v[a] > v[x["offset"]] * 1.12 + 1.0
                    or (abs(a - x["offset"]) >= 80 and v[a] > v[x["offset"]] * 1.03)
                ):
                    x.update(原文=t[a : a + PASSAGE], offset=a)
                    why.append("window")
            if not (
                (
                    len(x["原文"]) <= PASSAGE
                    and x["原文"] == t[x["offset"] : x["offset"] + len(x["原文"])]
                )
            ):
                raise ValueError("Refocused excerpt does not align with the source")
        if not (len(rows) == len(set(x["doc"] for x in rows)) == 8):
            raise ValueError("Eight distinct seed records are required")
        return rows, why

    def snippets(self, d, q):
        txt = self.db[d]["text"]
        if len(txt) <= PASSAGE:
            return [(0, txt)]
        terms = self.signals(q)
        seq = [(i, smooth(c)) for i, c in enumerate(txt)]
        z = "".join(x for i, x in seq)
        pos = [i for i, x in seq for c in x]
        features = defaultdict(list)
        for a, w in terms.items():
            loc = list(re.finditer(re.escape(a), z))
            for r in loc:
                features[a].append((pos[r.start()], w / math.sqrt(len(loc))))
        for w in re.findall(r"文献\s*[〔［【\[]?(\d+)", q):
            for r in re.finditer("[〔［【\\[]" + w + "[〕］】\\]]", txt):
                features["R" + w].append((r.start(), 115.0))
        for n in re.findall(
            r"(?<![\d.])\d+(?:\.\d+)?\s*(?:千克|克|%|％|毫升|小时|分钟|℃|次|轮)", q
        ):
            for r in re.finditer(
                re.sub(r"\s+", r"\\s*", re.escape(n.strip())).replace(
                    "千克", r"\s*千克"
                ),
                txt,
            ):
                features[n].append((r.start(), 65.0))
        for b in re.findall("《([^》]+)》", q):
            if not smooth(b):
                continue
            for r in re.finditer(re.escape(smooth(b)), z):
                features["B" + b].append((pos[r.start()], 68.0))
        sizes = [300, 270] if len(txt) < 1900 else [226, 184, 154]
        taken = []
        used = set()
        for width in sizes:
            density = np.zeros(len(txt))
            for a, vals in features.items():
                for j, w in vals:
                    density[j] += w * (0.08 if a in used else 1)
            cushion = min(74, width // 3)
            weights = np.minimum(
                1, np.minimum(np.arange(width), np.arange(width)[::-1]) / cushion
            )
            energy = np.convolve(density, weights, "valid")
            for j, k in taken:
                energy[max(0, j - width + 1) : k] = -1
            if energy.max() < 0:
                runs = sorted(taken)
                avail = [
                    (hi - lo, lo)
                    for lo, hi in zip(
                        [0] + [b for a, b in runs], [a for a, b in runs] + [len(txt)]
                    )
                ]
                size, i = max(avail)
                width = min(size, width)
                if width < 40:
                    break
            else:
                i = int(np.argmax(energy))
            taken.append((i, i + width))
            used.update(
                a for a, v in features.items() if any(i <= j < i + width for j, _ in v)
            )
        return [(lo, txt[lo:hi]) for lo, hi in sorted(taken)]

    def segment(self, d, q, row):
        chunks = self.snippets(d, q)
        if len(chunks) == 1:
            return row
        spans = [(j, j + len(t)) for j, t in chunks]
        z = {
            **row,
            "offset": spans[0][0],
            "ranges": spans,
            "原文": "〔…〕".join(t for j, t in chunks),
        }
        if not (len(z["原文"]) <= PASSAGE):
            raise ValueError("Seed excerpt exceeds budget")
        return z

    def terms(self, q):
        qq = smooth(q)
        drugs = [n for n in sorted(self.drugmap) if n in qq]
        drugs = [n for n in drugs if not any(n in b and len(b) > len(n) for b in drugs)]
        return drugs

    def ranking(self, q, seed):
        names = self.terms(q)
        qw = self.signals(q)
        extras, titles = self.index_query(q)
        A = [x["doc"] for x in seed]
        if not (len(A) == len(set(A)) == 8):
            raise ValueError("Expansion requires eight unique seeds")

        def roots(d):
            return {
                x
                for x in self.db[d]["witness"].split("、")
                if x and self.counts[x] < 95
            }

        first = Counter(x for d in A for x in roots(d))
        key = re.findall(r"[《“]([^”》]{2,24})[”》]", q)
        # Rank independent mentions and source siblings without any answer-to-document mappings.
        ds = {}
        for d, (ti, txt) in self.meta.items():
            title = smooth(ti)
            rel = sum(
                w for term, w in sorted(qw.items()) if term in txt or term in title
            )
            s = max([0] + [min(first[x], 3) for x in roots(d)])
            n = [w for w in names if w in txt or w in title or d in self.drugmap[w]]
            book = any(smooth(h) in txt or smooth(h) in title for h in key)
            snip = any(w in txt[:55] for w in n)
            if d in A or not (n or s or book or not names):
                continue
            a = (
                rel / (max(1, math.log(1 + len(txt))) ** 0.45)
                + 15 * bool(n)
                + 9 * bool(s)
                + 4 * s
                + 4 * snip
                + 12 * book
                + 7 * (d in extras)
            )
            if any(w in title for w in n):
                a += 9
            ds[d] = (a, n, s)
        use = list(A)

        def add(z, n):
            for d in sorted(
                (x for x in ds if x not in use and z(x)), key=lambda x: (-ds[x][0], x)
            )[:n]:
                if len(use) < N:
                    use.append(d)

        for n in names:
            add(lambda d, n=n: n in ds[d][1], min(3, 6 // len(names)))
        add(lambda d: ds[d][2] > 0, 4)
        add(lambda d: True, N - len(use))
        return use

    def clip(self, d, q, lohi, budget):
        t = self.db[d]["text"]
        if len(t) <= budget:
            return [(0, len(t))]
        # Preserve every seed quotation. Grow around query peaks and previously exposed intervals.
        b = np.zeros(len(t), dtype=bool)
        for low, high in lohi:
            b[low:high] = True
        if not (b.sum() <= budget):
            raise ValueError("Seed evidence exceeds character budget")
        w = self.signals(q)
        ix = [(i, smooth(c)) for i, c in enumerate(t)]
        y = "".join(a for i, a in ix)
        idx = [i for i, a in ix for c in a]
        a = np.zeros(len(t))
        for k, v in sorted(w.items()):
            hits = list(re.finditer(re.escape(k), y))
            for x in hits:
                a[idx[x.start()]] += v / math.sqrt(len(hits))
        for n in re.findall(r"文献\s*[〔［【\[]?(\d+)", q):
            for x in re.finditer(r"[〔［【\[]" + n + r"[〕］】\]]", t):
                a[x.start()] += 90
        a += b * 0.025
        for _ in range(12):
            left = budget - b.sum() - 18
            if left < 60:
                break
            width = min(left, 940)
            gain = np.convolve((a + 0.0001) * (~b), np.hanning(width), "valid")
            j = int(np.argmax(gain))
            b[j : j + width] = True
        runs = [
            z.span() for z in re.finditer("1+", "".join("1" if x else "0" for x in b))
        ]
        while sum(h - low for low, h in runs) + 3 * (len(runs) - 1) > budget:
            lengths = [
                (h - low, i)
                for i, (low, h) in enumerate(runs)
                if not any(low <= x < h for x, y in lohi)
            ]
            if not lengths:
                raise ValueError("over budget")
            runs.pop(min(lengths)[1])
        if not (all(any(low <= x and y <= h for low, h in runs) for x, y in lohi)):
            raise ValueError("A source interval was dropped")
        return runs

    def expand(self, q, prior):
        """Allocate a shared character budget, retaining every previously seen span."""
        seed = prior["packet"]
        ids = self.ranking(q, seed)
        sizes = [min(len(self.db[d]["text"]), CAP) for d in ids]
        # Distribute the total across long and short passages.
        if sum(sizes) > TOTAL:
            alloc = [min(650, n) for n in sizes]
            for i, n in enumerate(sizes):
                alloc[i] += min(TOTAL - sum(alloc), n - alloc[i])
            sizes = alloc
        out = []
        for i, (d, z) in enumerate(zip(ids, sizes)):
            doc = self.db[d]
            t = doc["text"]
            src = seed[i] if i < len(seed) else {}
            last = src.get("offset", 0)
            prior_ranges = src.get(
                "ranges", [(last, last + len(src["原文"]))] if src else []
            )
            if not (
                (
                    not src
                    or "〔…〕".join(t[lo:h] for lo, h in prior_ranges) == src["原文"]
                )
            ):
                raise ValueError("Seed intervals do not reconstruct the excerpt")
            spans = self.clip(d, q, prior_ranges, z)
            excerpt = "〔…〕".join(t[lo:h] for lo, h in spans)
            ev = src.get("有序事件") or graph_text(doc, q, "full")
            out.append(
                dict(
                    doc=d,
                    标题=self.meta[d][0],
                    见证=doc["witness"],
                    原文=excerpt,
                    offset=spans[0][0],
                    ranges=spans,
                    有序事件=ev,
                )
            )
            if not (len(excerpt) <= z and len(ev) <= FIELD):
                raise ValueError("Text or graph exceeds per-document budget")
        if not (len(out) == len(set(x["doc"] for x in out)) <= N):
            raise ValueError("Too many or duplicate expanded records")
        if not (sum(len(x["原文"]) for x in out) <= TOTAL):
            raise ValueError("Total text exceeds evidence budget")
        return out

    def initial(self, question):
        return self.index.lookup(question, "full", 4)

    def retrieve(self, question, plan, *, qid="", initial=None):
        """Replay from a planner's two short queries, returning both evidence budgets."""
        packet = list(self.initial(question) if initial is None else initial)
        terms = plan["terms"]
        tool = plan["tool"]
        if not 1 <= len(terms) <= 2 or tool not in ("graph", "text", "hybrid"):
            raise ValueError("Invalid retrieval plan")
        for i, term in enumerate(terms):
            n = 2 if len(terms) == 2 and i == 0 else BUDGET - len(packet)
            packet.extend(
                self.index.lookup(
                    term + " " + term + " " + question, "full", n, packet, tool
                )
            )
        initial_hash = sha(packet)
        reranked = reweight(
            self.index,
            question,
            {"packet": packet, "hash": initial_hash, "terms": terms},
            "full",
        )
        seed, adjustments = self.adapt(question, reranked["packet"])
        extras, _ = self.index_query(question)
        for i, x in enumerate(seed):
            d = x["doc"]
            if len(self.db[d]["text"]) > PASSAGE and (i < 3 or d in extras):
                seed[i] = self.segment(d, question, x)
        expanded = self.expand(question, {"packet": seed})
        result = select(
            self.db,
            self.joint_index,
            {"q": question, "k": qid, "packet": expanded, "hash": sha(expanded)},
        )
        result.update(
            seed=seed,
            seed_hash=sha(seed),
            initial_hash=initial_hash,
            adjustments=adjustments,
        )
        return result
