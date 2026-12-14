"""Structure mapping (a simplified SME, after Gentner's Structure-Mapping Theory).

Steps:
 1. Match hypotheses (MH): pairs of expressions with similar predicates
    (similarity >= tau) and equal arity.
 2. Structural consistency: an expression MH is valid only if its argument
    pairs are valid MHs too.
 3. Trickle-down scoring: the score of a parent is passed to its arguments, so
    entities that take part in deep, systematic structure are mapped more strongly.
 4. Kernels + greedy merge: the highest-scoring, one-to-one consistent global
    mapping (gmap).
 5. Candidate inferences: unmapped source structure, translated into the target.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .kb import (Domain, Expr, entities_of, height, is_expr, is_higher_order,
                 substitute, subexprs)

TRICKLE = 0.8


@dataclass
class Mapping:
    source: str
    target: str
    ent_map: dict[str, str] = field(default_factory=dict)
    expr_map: dict[Expr, Expr] = field(default_factory=dict)
    pred_map: dict[str, str] = field(default_factory=dict)
    ent_scores: dict[str, float] = field(default_factory=dict)
    score: float = 0.0
    coverage: float = 0.0           # share of the target's known facts that got mapped
    n_hypotheses: int = 0           # computational cost indicator


def _all_subexprs(facts):
    seen, out = set(), []
    for f in facts:
        for s in subexprs(f):
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out


def structure_map(src: Domain, tgt: Domain, pred_sim, tau: float = 0.6) -> Mapping:
    S, T = _all_subexprs(src.facts), _all_subexprs(tgt.facts)
    neg_s = {f[1] for f in src.facts if f[0] == "NOT"}
    neg_t = {f[1] for f in tgt.facts if f[0] == "NOT"}

    # 1) local match hypotheses (except opposite polarity: VISIBLE(water) must
    #    not match the VISIBLE(charge) that sits inside NOT(VISIBLE(charge)))
    local: dict[tuple, float] = {}
    for s in S:
        for t in T:
            if (s in neg_s) != (t in neg_t):
                continue
            if len(s) == len(t):
                sim = pred_sim(s[0], t[0])
                if sim >= tau:
                    local[(s, t)] = sim
    n_hyp = len(local)

    # 2) structural consistency (prune until a fixed point)
    def arg_ok(a, b, valid):
        if is_expr(a) != is_expr(b):
            return False
        return (not is_expr(a)) or (a, b) in valid

    valid = dict(local)
    changed = True
    while changed:
        changed = False
        for (s, t) in list(valid):
            if not all(arg_ok(a, b, valid) for a, b in zip(s[1:], t[1:])):
                del valid[(s, t)]
                changed = True

    # 3) trickle-down scoring
    score = dict(valid)
    ent_score: dict[tuple, float] = {}
    for (s, t) in sorted(valid, key=lambda st: -height(st[0])):
        for a, b in zip(s[1:], t[1:]):
            if is_expr(a):
                score[(a, b)] += TRICKLE * score[(s, t)]
            else:
                ent_score[(a, b)] = ent_score.get((a, b), 0.0) + TRICKLE * score[(s, t)]

    # 4) kernels: root MHs, i.e. MHs that are not an argument of another MH
    child_pairs = {(a, b) for (s, t) in valid for a, b in zip(s[1:], t[1:]) if is_expr(a)}
    roots = [st for st in valid if st not in child_pairs]

    def kernel(st):
        exprs, ents = {}, {}
        stack = [st]
        while stack:
            s, t = stack.pop()
            exprs[s] = t
            for a, b in zip(s[1:], t[1:]):
                if is_expr(a):
                    stack.append((a, b))
                else:
                    if ents.get(a, b) != b:
                        return None
                    ents[a] = b
        if len(set(ents.values())) != len(ents):
            return None
        k_score = sum(score[(s, t)] for s, t in exprs.items())
        return exprs, ents, k_score

    kernels = [k for k in (kernel(r) for r in roots) if k is not None]
    kernels.sort(key=lambda k: -k[2])

    m = Mapping(src.name, tgt.name, n_hypotheses=n_hyp)
    used_t_ents, used_t_exprs = set(), set()
    for exprs, ents, k_score in kernels:
        ok = all(m.ent_map.get(a, b) == b for a, b in ents.items())
        ok &= all(b not in used_t_ents or m.ent_map.get(a) == b for a, b in ents.items())
        ok &= all(m.expr_map.get(s, t) == t and (t not in used_t_exprs or m.expr_map.get(s) == t)
                  for s, t in exprs.items())
        if not ok:
            continue
        m.ent_map.update(ents)
        m.expr_map.update(exprs)
        used_t_ents.update(ents.values())
        used_t_exprs.update(exprs.values())
        m.score += k_score

    for s, t in m.expr_map.items():
        if s[0] != t[0]:
            m.pred_map[s[0]] = t[0]
    for (a, b), v in ent_score.items():
        if m.ent_map.get(a) == b:
            m.ent_scores[a] = v
    tgt_top = [f for f in tgt.facts if f[0] != "NOT"]
    m.coverage = sum(f in used_t_exprs for f in tgt_top) / max(1, len(tgt_top))
    return m


@dataclass
class CandidateInference:
    source_fact: Expr
    translated: Expr
    support: float
    systematic: float
    coverage: float
    skolems: list[str]


def candidate_inferences(src: Domain, m: Mapping) -> list[CandidateInference]:
    """Translate the unmapped source facts into the target and score them.

    support = systematicity × coverage
      systematicity: share of the fact's entities that occur inside a
                     higher-order (causal, mathematical) structure in the source.
                     Gentner's systematicity principle: isolated facts do not
                     transfer.
      coverage     : share of the fact's entities that have a counterpart in the target.
    """
    anchored = set()
    for f in src.facts:
        if is_higher_order(f):
            anchored.update(entities_of(f))

    out = []
    for f in src.facts:
        if f in m.expr_map:
            continue
        ents = entities_of(f)
        if not ents:
            continue
        mapped = [e for e in ents if e in m.ent_map]
        partial = any(s in m.expr_map for s in subexprs(f) if s != f)
        if not mapped and not partial:
            continue  # no connection to the target at all
        skolems = sorted({e for e in ents if e not in m.ent_map})
        ent_map = dict(m.ent_map)
        ent_map.update({e: e if e.startswith("?") else f"?{e}" for e in skolems})
        translated = substitute(f, ent_map, m.pred_map)
        uniq = set(ents)
        systematic = len(uniq & anchored) / len(uniq)
        coverage = len(uniq - set(skolems)) / len(uniq)
        out.append(CandidateInference(f, translated, systematic * coverage,
                                      systematic, coverage, skolems))
    return out
