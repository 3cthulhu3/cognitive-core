"""Memory: episodic records, fast-path cache and consolidation (schema abstraction).

Consolidation = abstraction by compression:
  the mapped common structure of two domains becomes a single schema, with the
  entities replaced by role variables. Entity attributes are abstracted by
  intersection (e.g. 'water_related' is dropped, 'potential' is kept). The gain
  is measured with a rough MDL score.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .kb import Domain, Expr, entities_of, fmt, subexprs, substitute
from .mapping import Mapping


@dataclass
class Episode:
    goal: Expr
    target: str
    source: str | None
    mapping: Mapping | None
    accepted: list[Expr]
    answer: bool
    cycles: int
    beliefs: list = field(default_factory=list)   # hypotheses acquired in this episode
    consolidated: bool = False


@dataclass
class EpisodicMemory:
    episodes: list[Episode] = field(default_factory=list)
    answered: dict = field(default_factory=dict)   # (target_domain, goal) -> confidence

    def record(self, ep: Episode, confidence: float):
        self.episodes.append(ep)
        if ep.answer:
            self.answered[(ep.target, ep.goal)] = confidence


def description_length(facts: list[Expr], entities: dict[str, set]) -> int:
    """Rough MDL: number of symbols in the facts + number of entity attributes."""
    n = sum(len(s) for f in facts for s in subexprs(f))
    return n + sum(1 + len(a) for a in entities.values())


def consolidate(ep: Episode, source: Domain, target: Domain, schema_id: int) -> tuple[Domain, dict]:
    m = ep.mapping
    assert m is not None
    # role variables, named after the source/target pair so they stay readable
    role = {s: f"?{s}~{t}" for s, t in m.ent_map.items()}
    facts = []
    for sf in source.facts:
        if sf in m.expr_map or substitute(sf, m.ent_map, m.pred_map) in ep.accepted:
            if any(e not in m.ent_map for e in entities_of(sf)):
                continue
            facts.append(substitute(sf, role))  # source predicates are kept
    ents = {role[s]: source.entities[s] & target.entities.get(t, set())
            for s, t in m.ent_map.items()}
    schema = Domain(f"schema_{schema_id}({source.name}∩{target.name})", ents, facts,
                    is_schema=True)

    dl_before = (description_length(source.facts, source.entities)
                 + description_length(target.facts, target.entities))
    # schema + a binding list per domain + the residual facts the schema does not cover
    covered_src = {sf for sf in source.facts if substitute(sf, role) in set(facts)}
    tgt_covered = {substitute(sf, m.ent_map, m.pred_map) for sf in covered_src}
    resid_src = [f for f in source.facts if f not in covered_src]
    resid_tgt = [f for f in target.facts if f not in tgt_covered]
    binding = 2 * len(m.ent_map)
    dl_after = (description_length(facts, ents) + 2 * binding
                + sum(len(s) for f in resid_src + resid_tgt for s in subexprs(f)))
    stats = {"dl_before": dl_before, "dl_after": dl_after,
             "compression_ratio": round(dl_before / dl_after, 3),
             "schema_facts": len(facts)}
    return schema, stats


def describe_schema(schema: Domain) -> list[str]:
    lines = [f"  {fmt(f)}" for f in schema.facts]
    lines += [f"  {v}: {sorted(a)}" for v, a in schema.entities.items()]
    return lines
