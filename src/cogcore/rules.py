"""Rule induction: inference rules learned from worked examples instead of written by hand.

A rule is a set of premise patterns and a conclusion pattern over variables:
    EQUALS(?y, RATIO(?x, ?z))  =>  CAUSE(INCREASE(?z), DECREASE(?y))

Induction, in four steps:
 1. Instances: inside each worked-example domain, every fact c is a possible
    conclusion of every set P of one or two other facts that covers all of c's
    entities (and, for two facts, that share an entity).
 2. Lifting: entities are replaced by variables in order of appearance, which
    turns an instance into a candidate rule. Two instances from different
    domains with the same lifted form are the same candidate.
 3. Support and exceptions: a candidate needs instances in at least
    `min_domains` domains. It is then matched against every worked example;
    a match whose conclusion is missing is an exception (closed world: the
    worked examples are complete). Any exception rejects the rule.
 4. Minimality: a two-premise rule is dropped when one of its premises alone
    already yields the same conclusion through an accepted rule.

This is lifting and counting across domains, not full inductive logic
programming: patterns have no constants and no negation, premises are at most
two facts, and the worked examples themselves are still written by hand.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from .kb import Domain, Expr, entities_of, fmt, is_expr


def is_var(x) -> bool:
    return isinstance(x, str) and x.startswith("?")


def _lift(premises: tuple[Expr, ...], conclusion: Expr) -> tuple:
    """Replace entities by ?v0, ?v1, ... in order of first appearance."""
    names: dict[str, str] = {}

    def lift(e):
        if is_expr(e):
            return (e[0], *(lift(a) for a in e[1:]))
        if e not in names:
            names[e] = f"?v{len(names)}"
        return names[e]

    lp = tuple(lift(p) for p in premises)
    return lp, lift(conclusion)


def canonical(premises: tuple[Expr, ...], conclusion: Expr) -> tuple:
    """Canonical lifted form, independent of premise order."""
    forms = [_lift(order, conclusion) for order in
             ([premises] if len(premises) == 1 else [premises, premises[::-1]])]
    return min(forms, key=repr)


def unify(pattern, fact, binding: dict) -> dict | None:
    """Match a pattern against a ground fact. Variables bind entities only, and
    the binding is injective (two variables never bind the same entity)."""
    if is_var(pattern):
        if is_expr(fact):
            return None
        if pattern in binding:
            return binding if binding[pattern] == fact else None
        if fact in binding.values():
            return None
        return {**binding, pattern: fact}
    if is_expr(pattern) != is_expr(fact):
        return None
    if not is_expr(pattern):
        return binding if pattern == fact else None
    if pattern[0] != fact[0] or len(pattern) != len(fact):
        return None
    for p, f in zip(pattern[1:], fact[1:]):
        binding = unify(p, f, binding)
        if binding is None:
            return None
    return binding


def instantiate(pattern, binding: dict):
    if is_expr(pattern):
        return (pattern[0], *(instantiate(a, binding) for a in pattern[1:]))
    return binding.get(pattern, pattern)


def matches(premises, facts) -> list[tuple[dict, list[Expr]]]:
    """Every binding under which all premises hold in `facts`, with the facts used."""
    out = []

    def go(i, binding, used):
        if i == len(premises):
            out.append((binding, used))
            return
        for f in facts:
            b = unify(premises[i], f, binding)
            if b is not None and f not in used:
                go(i + 1, b, used + [f])

    go(0, {}, [])
    return out


@dataclass
class Rule:
    premises: tuple
    conclusion: Expr
    domains: set[str] = field(default_factory=set)   # where instances were found
    confirmations: int = 0
    exceptions: int = 0
    status: str = "candidate"   # accepted | low_support | exceptions | redundant

    @property
    def reliability(self) -> float:
        """Laplace's rule of succession over all matches in the worked examples."""
        return (self.confirmations + 1) / (self.confirmations + self.exceptions + 2)

    def __str__(self):
        return f"{' & '.join(fmt(p) for p in self.premises)}  =>  {fmt(self.conclusion)}"


def _candidates(domains: list[Domain]) -> dict[tuple, Rule]:
    found: dict[tuple, Rule] = {}
    for d in domains:
        facts = [f for f in d.facts if f[0] != "NOT"]
        for c in facts:
            ce = set(entities_of(c))
            others = [f for f in facts if f != c]
            for k in (1, 2):
                for P in combinations(others, k):
                    pe = [set(entities_of(p)) for p in P]
                    if not ce <= set().union(*pe):
                        continue
                    if k == 2 and not (pe[0] & pe[1]):
                        continue
                    key = canonical(P, c)
                    r = found.setdefault(key, Rule(key[0], key[1]))
                    r.domains.add(d.name)
    return found


def induce_rules(domains: list[Domain], min_domains: int = 2,
                 check_exceptions: bool = True) -> tuple[list[Rule], list[Rule]]:
    """Return (accepted rules, all candidates with their status)."""
    cands = _candidates(domains)
    for r in cands.values():
        if len(r.domains) < min_domains:
            r.status = "low_support"
            continue
        for d in domains:
            facts = set(d.facts)
            for binding, _ in matches(r.premises, list(facts)):
                if instantiate(r.conclusion, binding) in facts:
                    r.confirmations += 1
                else:
                    r.exceptions += 1
        r.status = "exceptions" if (check_exceptions and r.exceptions) else "accepted"

    accepted = {k: r for k, r in cands.items() if r.status == "accepted"}
    for k, r in list(accepted.items()):
        if len(r.premises) == 2:
            for p in r.premises:
                if set(_vars(r.conclusion)) <= set(_vars(p)) and canonical((p,), r.conclusion) in accepted:
                    r.status = "redundant"
                    del accepted[k]
                    break
    ordered = sorted(accepted.values(), key=lambda r: (len(r.premises), str(r)))
    return ordered, sorted(cands.values(), key=lambda r: (r.status, len(r.premises), str(r)))


def _vars(e) -> list[str]:
    return [v for v in entities_of(e) if is_var(v)] if is_expr(e) else ([e] if is_var(e) else [])


def apply_rules(rules: list[Rule], beliefs: dict):
    """One step of forward chaining with learned rules.
    Yields (new_fact, premises, explanation, reliability)."""
    facts = list(beliefs)
    for i, r in enumerate(rules):
        for binding, used in matches(r.premises, facts):
            yield (instantiate(r.conclusion, binding), used,
                   f"induced rule #{i + 1}: {r}  (from {len(r.domains)} worked examples)",
                   r.reliability)
