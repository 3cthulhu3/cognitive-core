"""Global workspace: modules make proposals, the winners are broadcast to all.

In every cycle:
  1. The winners of the previous cycle have been broadcast to every module; each
     module reacts by preparing its pending proposals.
  2. Proposals compete on salience; the first `capacity` of them win.
  3. Winners are broadcast; losers compete again in the next cycle.
The loop stops when an 'answer' or 'unknown' wins, or when the budget runs out.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .associative import retrieve
from .inference import Belief, contradicts, explain, forward_chain, handwritten_rules
from .kb import E, Domain, Expr, entities_of, fmt, worked_examples
from .mapping import Mapping, candidate_inferences, structure_map
from .memory import EpisodicMemory, Episode, consolidate, describe_schema
from .rules import apply_rules, induce_rules
from .vsa import VSA


@dataclass
class Item:
    kind: str
    content: Any
    salience: float
    source: str


@dataclass
class Config:
    use_analogy: bool = True
    use_systematicity: bool = True
    use_contradiction: bool = True
    use_purpose: bool = True        # purpose constraint when choosing a mapping (Holyoak & Thagard)
    use_episodic_recall: bool = True
    retrieval: str = "combined"
    k_candidates: int = 4
    map_tau: float = 0.6            # predicate match threshold
    min_coverage: float = 0.5       # target coverage needed to accept a mapping
    min_support: float = 0.5        # support needed to accept a candidate inference
    capacity: int = 2               # workspace capacity (winners per cycle)
    rules: str = "induced"          # "induced" from worked examples, or "handwritten" (v0.1)
    rule_min_domains: int = 2       # induction: worked examples a rule must appear in
    rule_exceptions: bool = True    # induction: reject rules with counterexamples
    rule_mode: str = "open"         # induction: "open" world (v0.3) or "closed" world (v0.2)
    max_cycles: int = 40


@dataclass
class State:
    goal: Expr
    target: Domain
    beliefs: dict[Expr, Belief]
    candidates: list[str] | None = None
    ranked_mappings: list[tuple[float, Mapping]] | None = None
    tried_mappings: int = 0
    source: str | None = None
    mapping: Mapping | None = None
    accepted: list[Expr] = field(default_factory=list)
    open_questions: list[Expr] = field(default_factory=list)
    rejected: list[tuple[Expr, str]] = field(default_factory=list)
    n_hypotheses: int = 0


class Module:
    name = "module"

    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.pending: list[Item] = []

    def receive(self, item: Item, st: State):
        pass

    def offer(self, kind, content, salience):
        self.pending.append(Item(kind, content, salience, self.name))


class Perception(Module):
    """In this prototype the question arrives already structured; perception
    only posts the goal."""
    name = "perception"


class FastPath(Module):
    """System 1: recalls a goal that was answered before, in one step."""
    name = "fast_path"

    def receive(self, item, st):
        if item.kind == "goal":
            conf = self.agent.episodic.answered.get((st.target.name, st.goal))
            if conf is not None:
                self.offer("answer", {"value": True, "confidence": conf,
                                      "proof": ["- recalled from an earlier episode (fast path)"]},
                           0.95)


class EpisodicRecall(Module):
    """Brings back hypotheses acquired by analogy in the same domain earlier
    (and not consolidated yet)."""
    name = "episodic_recall"

    def receive(self, item, st):
        if item.kind != "goal" or not self.agent.cfg.use_episodic_recall:
            return
        recalled = []
        for ep in self.agent.episodic.episodes:
            if ep.target != st.target.name:
                continue
            for b in ep.beliefs:
                if b.fact not in st.beliefs:
                    st.beliefs[b.fact] = Belief(b.fact, b.status, b.confidence,
                                                f"episodic memory ({b.why})", b.premises)
                    recalled.append(b.fact)
        if recalled:
            self.offer("hypotheses", {"accepted": recalled, "rejected": [], "open": [],
                                      "note": "from episodic memory"}, 0.7)


class Deduction(Module):
    """System 2 deduction: forward chaining over the target domain's beliefs."""
    name = "deduction"

    def receive(self, item, st):
        if item.kind not in ("goal", "hypotheses"):
            return
        st.beliefs = forward_chain(st.beliefs, rule_step=self.agent.rule_step)
        if st.goal in st.beliefs:
            b = st.beliefs[st.goal]
            self.offer("answer", {"value": True, "confidence": b.confidence,
                                  "proof": explain(st.goal, st.beliefs)}, 0.9)
        elif E("NOT", st.goal) in st.beliefs:
            self.offer("answer", {"value": False, "confidence": 1.0,
                                  "proof": explain(E("NOT", st.goal), st.beliefs)}, 0.9)
        else:
            self.offer("unproven", fmt(st.goal), 0.6)


class Metacognition(Module):
    """Monitors uncertainty; decides when to turn to analogy and when to give up."""
    name = "metacognition"

    def receive(self, item, st):
        if item.kind not in ("unproven", "no_mapping"):
            return
        # several 'unproven' items in one broadcast round -> decide once
        if any(p.kind in ("analogy_needed", "unknown") for p in self.pending):
            return
        cfg = self.agent.cfg
        exhausted = (st.ranked_mappings is not None
                     and st.tried_mappings >= len(st.ranked_mappings))
        if item.kind == "no_mapping" or not cfg.use_analogy or exhausted:
            self.offer("unknown", "no proof found", 0.7)
        else:
            self.offer("analogy_needed", "target domain knowledge is insufficient", 0.8)


class Associative(Module):
    """MAC stage: candidate sources from VSA structure similarity + spreading activation."""
    name = "associative"

    def receive(self, item, st):
        if item.kind != "analogy_needed" or st.candidates is not None:
            return
        a = self.agent
        ranked = retrieve(st.target, list(a.library.values()), a.vsa,
                          a.cfg.retrieval, a.cfg.k_candidates)
        st.candidates = [n for n, _ in ranked]
        self.offer("source_candidates", ranked, 0.75)


class Mapper(Module):
    """FAC stage: structure mapping against every candidate, then a
    multi-constraint choice: structure (coverage) + purpose (how many
    transferable inferences concern the question)."""
    name = "mapper"

    def receive(self, item, st):
        a = self.agent
        if item.kind == "source_candidates":
            scored = []
            for name, _ in item.content:
                src = a.library[name]
                m = structure_map(src, st.target, a.vsa.pred_sim, a.cfg.map_tau)
                st.n_hypotheses += m.n_hypotheses
                if m.coverage < a.cfg.min_coverage:
                    continue
                goal_ents = set(entities_of(st.goal))
                useful = [c for c in candidate_inferences(src, m)
                          if not c.skolems and c.support >= a.cfg.min_support
                          and c.translated not in st.beliefs]
                purpose = sum(bool(goal_ents & set(entities_of(c.translated))) for c in useful)
                # Source efficiency (an Occam/MDL bias): how much of the source was
                # either mapped or produced a useful inference? Noise-free, compressed
                # sources (e.g. consolidated schemas) win ties.
                mapped_top = sum(f in m.expr_map for f in src.facts)
                efficiency = (mapped_top + len(useful)) / max(1, len(src.facts))
                key = (purpose if a.cfg.use_purpose else 0) + m.coverage + 0.5 * efficiency
                scored.append((key, m, purpose))
            scored.sort(key=lambda x: -x[0])
            st.ranked_mappings = [(k, m) for k, m, _ in scored]
            if not scored:
                self.offer("no_mapping", "no candidate gave enough structural overlap", 0.7)
                return
            a.log("    FAC: " + ", ".join(f"{m.source}(coverage={m.coverage:.2f}, purpose={p})"
                                         for _, m, p in scored))
            self._next(st)
        elif item.kind == "analogy_needed" and st.ranked_mappings is not None:
            self._next(st)

    def _next(self, st):
        if st.tried_mappings < len(st.ranked_mappings):
            _, m = st.ranked_mappings[st.tried_mappings]
            st.tried_mappings += 1
            self.offer("mapping", m, 0.5 + 0.5 * m.coverage)


class Transfer(Module):
    """Generates candidate inferences, checks them and adds them to the target
    domain as hypotheses."""
    name = "transfer"

    def receive(self, item, st):
        if item.kind != "mapping":
            return
        a, m = self.agent, item.content
        src = a.library[m.source]
        accepted, rejected, open_q = [], [], []
        for c in candidate_inferences(src, m):
            f = c.translated
            if f in st.beliefs:
                continue
            if c.skolems:
                open_q.append(f)
            elif a.cfg.use_contradiction and contradicts(f, st.beliefs):
                rejected.append((f, "contradicts the target domain"))
            elif a.cfg.use_systematicity and c.support < a.cfg.min_support:
                rejected.append((f, f"not systematic, support={c.support:.2f}"))
            else:
                conf = round(c.support * m.coverage, 3)
                st.beliefs[f] = Belief(f, "transferred", conf, f"analogy: {m.source} -> {m.target}",
                                       [c.source_fact])
                accepted.append(f)
        st.mapping, st.source = m, m.source
        st.accepted += accepted
        st.open_questions += open_q
        st.rejected += rejected
        self.offer("hypotheses", {"accepted": accepted, "rejected": rejected, "open": open_q}, 0.85)


# ---------------------------------------------------------------------------
class Agent:
    def __init__(self, library: list[Domain], cfg: Config | None = None,
                 vsa: VSA | None = None, verbose: bool = True,
                 examples: list[Domain] | None = None):
        self.library = {d.name: d.copy() for d in library}
        self.cfg = cfg or Config()
        if self.cfg.rules == "induced":
            self.rules, _ = induce_rules(examples if examples is not None else worked_examples(),
                                         self.cfg.rule_min_domains, self.cfg.rule_exceptions,
                                         self.cfg.rule_mode)
            self.rule_step = lambda beliefs: apply_rules(self.rules, beliefs)
        elif self.cfg.rules == "handwritten":
            self.rules, self.rule_step = [], handwritten_rules
        else:
            raise ValueError(f"unknown rule source: {self.cfg.rules}")
        self.vsa = vsa or VSA()
        self.episodic = EpisodicMemory()
        self.verbose = verbose
        self.schema_count = 0
        self.consolidated_pairs: set[tuple[str, str]] = set()
        self.trace: list[str] = []

    def log(self, s: str):
        self.trace.append(s)
        if self.verbose:
            print(s)

    def ask(self, target_name: str, goal: Expr) -> dict:
        target = self.library[target_name]
        st = State(goal, target, {f: Belief(f, "known", 1.0) for f in target.facts})
        modules = [Perception(self), FastPath(self), EpisodicRecall(self), Deduction(self),
                   Metacognition(self), Associative(self), Mapper(self), Transfer(self)]
        modules[0].offer("goal", goal, 1.0)
        self.log(f"\nQUESTION [{target_name}]: {fmt(goal)}")
        result, cycle = None, 0
        while cycle < self.cfg.max_cycles:
            cycle += 1
            proposals = [(m, it) for m in modules for it in m.pending]
            if not proposals:
                result = {"value": None, "reason": "nothing left to propose"}
                break
            proposals.sort(key=lambda mi: -mi[1].salience)
            winners = proposals[: self.cfg.capacity]
            for m, it in winners:
                m.pending.remove(it)
                self.log(f"  cycle {cycle:2d} | {it.source:>15} -> {it.kind:<17} "
                         f"({it.salience:.2f}) {self._short(it)}")
            for _, it in winners:
                if it.kind == "answer":
                    result = dict(it.content)
                elif it.kind == "unknown":
                    result = {"value": None, "reason": it.content}
            if result is not None:
                break
            for _, it in winners:          # broadcast
                for m in modules:
                    m.receive(it, st)
        if result is None:
            result = {"value": None, "reason": "cycle budget exceeded"}
        result.setdefault("confidence", 0.0)
        result.update(cycles=cycle, source=st.source, accepted=st.accepted,
                      rejected=st.rejected, open=st.open_questions,
                      n_hypotheses=st.n_hypotheses,
                      mh_chosen=st.mapping.n_hypotheses if st.mapping else 0,
                      candidates=st.candidates)
        ep = Episode(goal, target_name, st.source, st.mapping, st.accepted,
                     result["value"] is True, cycle,
                     [st.beliefs[f] for f in st.accepted if f in st.beliefs])
        self.episodic.record(ep, result["confidence"])
        self._report(result)
        return result

    def sleep(self) -> list[dict]:
        """Consolidation ("sleep" phase): extract schemas from successful analogical
        episodes and make the accepted hypotheses part of the target domain."""
        out = []
        for ep in self.episodic.episodes:
            if ep.consolidated or not ep.answer or ep.mapping is None:
                continue
            ep.consolidated = True
            src, tgt = self.library[ep.source], self.library[ep.target]
            for f in ep.accepted:
                if f not in tgt.facts:
                    tgt.facts.append(f)
            pair = (ep.source, ep.target)
            if src.is_schema or pair in self.consolidated_pairs:
                continue
            self.consolidated_pairs.add(pair)
            self.schema_count += 1
            schema, stats = consolidate(ep, src, tgt, self.schema_count)
            self.library[schema.name] = schema
            self.log(f"\nCONSOLIDATION -> {schema.name}  {stats}")
            for line in describe_schema(schema):
                self.log(line)
            out.append({"schema": schema.name, **stats})
        # the consolidated knowledge now lives in the domains; clear the episodic traces
        for ep in self.episodic.episodes:
            ep.beliefs = []
        return out

    @staticmethod
    def _short(it: Item) -> str:
        c = it.content
        if it.kind == "mapping":
            return f"{c.source} -> {c.target}, coverage={c.coverage:.2f}"
        if it.kind == "source_candidates":
            return ", ".join(f"{n}({s:.2f})" for n, s in c)
        if it.kind == "hypotheses":
            extra = f" [{c['note']}]" if "note" in c else ""
            return (f"accepted={len(c['accepted'])} rejected={len(c['rejected'])} "
                    f"open={len(c['open'])}{extra}")
        if it.kind == "answer":
            return f"value={c['value']} confidence={c['confidence']:.2f}"
        if isinstance(c, tuple):
            return fmt(c)
        return str(c)

    def _report(self, r: dict):
        if not self.verbose:
            return
        self.log(f"  RESULT: {r['value']}  ({r['cycles']} cycles, source={r['source']})")
        for line in r.get("proof", []):
            self.log("    " + line)
        if r["accepted"]:
            self.log("  Transferred hypotheses:")
            for f in r["accepted"]:
                self.log(f"    + {fmt(f)}")
        if r["rejected"]:
            self.log("  Rejected candidate inferences:")
            for f, why in r["rejected"]:
                self.log(f"    - {fmt(f)}  ({why})")
        if r["open"]:
            self.log("  Open questions (entity with no known counterpart in the target):")
            for f in r["open"]:
                self.log(f"    ? {fmt(f)}")
