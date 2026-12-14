"""Inference: forward chaining, proof traces and hypothesis checks.

Every fact is held as a Belief with a status (known / transferred / derived), a
confidence and its premises, so every answer can be explained by a proof tree.
The rules come either from rules.py (induced from worked examples, the default)
or from `handwritten_rules` below (v0.1, kept as a baseline).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .kb import E, Expr, fmt, is_expr


@dataclass
class Belief:
    fact: Expr
    status: str                 # "known" | "transferred" | "derived"
    confidence: float
    why: str = ""
    premises: list[Expr] = field(default_factory=list)


def _direction(e):
    """INCREASE(x) -> (x, +1), DECREASE(x) -> (x, -1)."""
    if is_expr(e) and e[0] in ("INCREASE", "DECREASE") and len(e) == 2 and not is_expr(e[1]):
        return e[1], (1 if e[0] == "INCREASE" else -1)
    return None


def _change(x, sign):
    return E("INCREASE" if sign > 0 else "DECREASE", x)


def handwritten_rules(beliefs: dict[Expr, Belief]):
    """The hand-written rules of v0.1, kept as a baseline for the induced ones.
    One step of forward chaining; yields (new_fact, premises, rule_name, reliability)."""
    for fact, prem, name in _rules(beliefs):
        yield fact, prem, name, 1.0


def _rules(beliefs: dict[Expr, Belief]):
    facts = list(beliefs)
    for f in facts:
        # R1: y = x / z  ⊢  z↑ -> y↓ ,  x↑ -> y↑
        if f[0] == "EQUALS" and is_expr(f[2]) and f[2][0] == "RATIO":
            y, (_, x, z) = f[1], f[2]
            yield (E("CAUSE", _change(z, +1), _change(y, -1)), [f],
                   "ratio rule (larger denominator, smaller quotient)")
            yield (E("CAUSE", _change(x, +1), _change(y, +1)), [f],
                   "ratio rule (larger numerator, larger quotient)")
    for f in facts:
        # R2/R3: a ∝ z  and  z↑ -> y(s)  ⊢  a↑ -> y(s);   a ∝ 1/z flips the sign
        if f[0] in ("PROPORTIONAL", "INV_PROPORTIONAL") and not is_expr(f[1]) and not is_expr(f[2]):
            a, z = f[1], f[2]
            flip = -1 if f[0] == "INV_PROPORTIONAL" else 1
            for g in facts:
                if g[0] != "CAUSE":
                    continue
                c, eff = _direction(g[1]), _direction(g[2])
                if c and eff and c[0] == z and c[1] == +1:
                    yield (E("CAUSE", _change(a, +1), _change(eff[0], eff[1] * flip)), [f, g],
                           "monotonicity chain" + (" (inverse proportion flips the sign)"
                                                   if flip < 0 else ""))


def forward_chain(beliefs: dict[Expr, Belief], max_iter: int = 5,
                  rule_step=handwritten_rules) -> dict[Expr, Belief]:
    """Apply `rule_step` until nothing new is derived. A derived belief's
    confidence is the weakest premise times the rule's reliability."""
    beliefs = dict(beliefs)
    for _ in range(max_iter):
        new = {}
        for fact, prem, rule, reliability in rule_step(beliefs):
            conf = min(beliefs[p].confidence for p in prem) * reliability
            old = beliefs.get(fact)
            if old is not None and (old.status in ("known", "derived")
                                    and old.confidence >= conf):
                continue
            if fact in new and new[fact].confidence >= conf:
                continue
            if old is not None and old.status == "transferred":
                # The same conclusion was transferred directly and can also be
                # derived: two independent lines of evidence, combined by
                # noisy-OR; the more explanatory derivation is kept as the proof.
                conf = 1 - (1 - conf) * (1 - old.confidence)
                rule += " (also transferred directly by analogy)"
            new[fact] = Belief(fact, "derived", round(conf, 3), rule, prem)
        if not new:
            break
        beliefs.update(new)
    return beliefs


def explain(fact: Expr, beliefs: dict[Expr, Belief], indent: int = 0, seen=None) -> list[str]:
    seen = seen or set()
    b = beliefs.get(fact)
    pad = "  " * indent
    if b is None:  # premise of a transferred hypothesis: a fact of the source domain
        return [f"{pad}- {fmt(fact)}  [known fact in the source domain]"]
    line = f"{pad}- {fmt(fact)}  [{b.status}, confidence={b.confidence:.2f}]"
    if b.why:
        line += f"  <- {b.why}"
    out = [line]
    if fact in seen:
        return out
    seen.add(fact)
    for p in b.premises:
        out += explain(p, beliefs, indent + 1, seen)
    return out


def contradicts(fact: Expr, beliefs: dict[Expr, Belief]) -> bool:
    if E("NOT", fact) in beliefs:
        return True
    d = _direction(fact[2]) if fact[0] == "CAUSE" and len(fact) == 3 else None
    if d:  # the same cause is already known to have the opposite effect
        opposite = E("CAUSE", fact[1], _change(d[0], -d[1]))
        return opposite in beliefs and beliefs[opposite].status == "known"
    return False
