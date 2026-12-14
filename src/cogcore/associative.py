"""Association: analogical retrieval (the MAC stage) and spreading activation.

The MAC/FAC idea (Forbes, Gentner & Law, 1995): first pick a few candidate
sources with a cheap vector similarity (MAC), then run the expensive structure
mapping only on those (FAC). Here MAC combines two signals:
  * VSA structural similarity (the relational skeleton, independent of entity names)
  * spreading activation in a concept graph (shared predicates and attributes)
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .kb import Domain, subexprs
from .vsa import VSA

METHODS = ("surface", "bag", "structure", "spreading", "combined")


class SpreadingActivation:
    def __init__(self, domains: list[Domain], vsa: VSA, tau: float = 0.6,
                 decay: float = 0.5, steps: int = 3):
        self.decay, self.steps = decay, steps
        self.adj: dict[tuple, dict[tuple, float]] = defaultdict(lambda: defaultdict(float))
        self.domain_nodes: dict[str, list[tuple]] = defaultdict(list)
        preds = set()
        for d in domains:
            for e, attrs in d.entities.items():
                node = ("E", d.name, e)
                self.domain_nodes[d.name].append(node)
                for a in sorted(attrs):   # sorted: keeps the float summation order reproducible
                    self._link(node, ("A", a), 0.5)        # surface attribute link (weak)
            for f in d.facts:
                for s in subexprs(f):
                    preds.add(s[0])
                    for a in s[1:]:
                        if isinstance(a, str):
                            self._link(("E", d.name, a), ("P", s[0]), 1.0)  # relational link
        preds = sorted(preds)
        for i, p in enumerate(preds):          # links between synonymous predicates
            for q in preds[i + 1:]:
                s = vsa.pred_sim(p, q)
                if s >= tau:
                    self._link(("P", p), ("P", q), s)

    def _link(self, a, b, w):
        self.adj[a][b] += w
        self.adj[b][a] += w

    def run(self, target: str) -> dict[str, float]:
        act = {n: 1.0 for n in self.domain_nodes[target]}
        total = defaultdict(float)
        for _ in range(self.steps):
            nxt = defaultdict(float)
            for n, a in act.items():
                nb = self.adj[n]
                deg = sum(nb.values())
                for m, w in nb.items():          # fan effect: divided by degree
                    nxt[m] += self.decay * a * w / deg
            act = nxt
            for n, a in act.items():
                total[n] += a
        scores = {}
        for d, nodes in self.domain_nodes.items():
            if d != target:
                scores[d] = sum(total[n] for n in nodes) / np.sqrt(len(nodes))
        return scores


def zscore(d: dict[str, float]) -> dict[str, float]:
    v = np.array(list(d.values()))
    mu, sd = v.mean(), v.std() + 1e-9
    return {k: (x - mu) / sd for k, x in d.items()}


def retrieve(target: Domain, library: list[Domain], vsa: VSA, method: str = "combined",
             k: int = 3) -> list[tuple[str, float]]:
    """Return the k best candidate source domains with their scores."""
    lib = [d for d in library if d.name != target.name]
    if method == "surface":
        t = vsa.domain_surface(target)
        sc = {d.name: vsa.cos(t, vsa.domain_surface(d)) for d in lib}
    elif method == "structure":
        t = vsa.domain_structure(target)
        sc = {d.name: vsa.cos(t, vsa.domain_structure(d)) for d in lib}
    elif method == "bag":   # no role signatures: effectively a bag of predicates
        t = vsa.domain_structure(target, role_signatures=False)
        sc = {d.name: vsa.cos(t, vsa.domain_structure(d, role_signatures=False)) for d in lib}
    elif method == "spreading":
        sc = SpreadingActivation(lib + [target], vsa).run(target.name)
    elif method == "combined":
        t = vsa.domain_structure(target)
        a = zscore({d.name: vsa.cos(t, vsa.domain_structure(d)) for d in lib})
        b = zscore(SpreadingActivation(lib + [target], vsa).run(target.name))
        sc = {n: a[n] + b[n] for n in a}
    else:
        raise ValueError(f"unknown retrieval method: {method}")
    return sorted(sc.items(), key=lambda kv: -kv[1])[:k]
