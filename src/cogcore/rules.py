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
 3. Scoring: a candidate needs instances in at least `min_domains` domains. It
    is then matched against every worked example, and each match is a
    confirmation (conclusion observed), a contradiction (the opposite observed)
    or missing (neither observed). Two ways to judge the counts:
      closed world (v0.2): the examples are complete, so a missing conclusion
        is a counterexample too; any counterexample rejects the rule.
      open world (v0.3, default): a missing conclusion is only unobserved.
        A rule is rejected if contradictions exceed a noise tolerance, or if it
        is confirmed significantly less often than true rules are observed
        (a one-sided binomial test against an estimated observation rate).
 4. Minimality: a two-premise rule is dropped when one of its premises alone
    already yields the same conclusion through an accepted rule.

This is lifting and counting across domains, not full inductive logic
programming: patterns have no constants and no negation, premises are at most
two facts, and the worked examples themselves are still written by hand or
generated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import comb

from .kb import Domain, Expr, entities_of, fmt, is_expr, opposite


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


def is_contradicted(fact: Expr, facts: set) -> bool:
    """Is the opposite of `fact` observed? Opposite effect or proportionality
    (either argument order, both relations are symmetric), or the same quantity
    defined by a different law."""
    opp = opposite(fact)
    if opp != fact and (opp in facts or (opp[0] != "CAUSE" and (opp[0], opp[2], opp[1]) in facts)):
        return True
    if fact[0] == "EQUALS":
        return any(g[0] == "EQUALS" and g[1] == fact[1] and g != fact for g in facts)
    return False


@dataclass
class Rule:
    premises: tuple
    conclusion: Expr
    domains: set[str] = field(default_factory=set)   # where instances were found
    confirmations: int = 0
    contradictions: int = 0
    missing: int = 0
    status: str = "candidate"   # accepted | low_support | exceptions | contradicted
    #                             | rarely_confirmed | redundant

    @property
    def exceptions(self) -> int:
        """Closed-world counterexamples: every match whose conclusion is not observed."""
        return self.contradictions + self.missing

    @property
    def matches(self) -> int:
        return self.confirmations + self.contradictions + self.missing

    @property
    def reliability(self) -> float:
        """Laplace's rule of succession over confirmations and contradictions."""
        return (self.confirmations + 1) / (self.confirmations + self.contradictions + 2)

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


def binom_cdf(k: int, n: int, p: float) -> float:
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def observation_rate(rules: list[Rule], min_matches: int = 2, iters: int = 50) -> float:
    """Estimate how often a true conclusion is actually observed.

    True rules are confirmed at about the observation rate, false rules less
    often, so the confirmation rates form two groups. They are split with a
    one-dimensional 2-means (weighted by the number of matches) and the centre of
    the upper group is returned. Two earlier versions, the median and the upper
    quartile of all rates, were biased: most candidates are false, and candidates
    are generated from the very instances that confirm them. A third, which only
    used rules with at least 5 matches, failed on small corpora: there only false
    rules match that often, so the "upper" group was made of false rules."""
    pts = [(r.confirmations / r.matches, r.matches) for r in rules if r.matches >= min_matches]
    if not pts:
        return 1.0
    lo, hi = min(p for p, _ in pts), max(p for p, _ in pts)
    if hi - lo < 1e-9:
        return hi
    for _ in range(iters):
        groups = ([], [])
        for p, w in pts:
            groups[abs(p - hi) < abs(p - lo)].append((p, w))
        new_lo = sum(p * w for p, w in groups[0]) / sum(w for _, w in groups[0]) if groups[0] else lo
        new_hi = sum(p * w for p, w in groups[1]) / sum(w for _, w in groups[1]) if groups[1] else hi
        if (new_lo, new_hi) == (lo, hi):
            break
        lo, hi = new_lo, new_hi
    return hi


def induce_rules(domains: list[Domain], min_domains: int = 2,
                 check_exceptions: bool = True, mode: str = "open",
                 alpha: float = 0.05, noise_tolerance: float = 0.25,
                 min_confirmations: int = 2) -> tuple[list[Rule], list[Rule]]:
    """Return (accepted rules, all candidates with their status).

    mode="closed": v0.2 behaviour, every unobserved conclusion is a counterexample.
    mode="open"  : see the module docstring. `check_exceptions=False` switches off
                   every rejection except the support threshold (ablation).
    """
    if mode not in ("open", "closed"):
        raise ValueError(f"unknown induction mode: {mode}")
    cands = _candidates(domains)
    scored = []
    for r in cands.values():
        if len(r.domains) < min_domains:
            r.status = "low_support"
            continue
        for d in domains:
            facts = set(d.facts)
            for binding, _ in matches(r.premises, list(facts)):
                concl = instantiate(r.conclusion, binding)
                if concl in facts:
                    r.confirmations += 1
                elif is_contradicted(concl, facts):
                    r.contradictions += 1
                else:
                    r.missing += 1
        scored.append(r)

    p_obs = observation_rate(scored) if mode == "open" else 1.0
    for r in scored:
        if not check_exceptions:
            r.status = "accepted"
        elif mode == "closed":
            r.status = "exceptions" if r.exceptions else "accepted"
        elif r.contradictions > noise_tolerance * (r.confirmations + r.contradictions):
            r.status = "contradicted"
        elif (r.confirmations < min_confirmations
              or binom_cdf(r.confirmations, r.matches, p_obs) < alpha):
            r.status = "rarely_confirmed"
        else:
            r.status = "accepted"

    accepted = {(r.premises, r.conclusion): r for r in scored if r.status == "accepted"}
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
        for binding, _ in matches(r.premises, facts):
            used = [instantiate(p, binding) for p in r.premises]
            yield (instantiate(r.conclusion, binding), used,
                   f"induced rule #{i + 1}: {r}  (from {len(r.domains)} worked examples)",
                   r.reliability)
