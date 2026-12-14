# Cognitive Core

*Non mens, sed partes.* Cognitive Core assembles the parts a mind is usually broken
into and studies what the assembly is not. Retrieval finds a kindred domain, mapping
lines up its bones, deduction carries the borrowed law to an answer; what the whole
still lacks (relevance, representation, rule) had to be handed in from outside, and no
further part supplies it.

---

A minimal cognitive architecture that answers questions by analogy. The system does
**not** know Ohm's law. Asked *"if resistance increases, why does current decrease?"*,
it retrieves a domain it does know (hydraulics), maps its relational structure onto
electricity, transfers the hydraulic law, and deduces the answer. It explains the
answer with a proof tree.

Status: **v0.1, prototype.** Hand-built knowledge base, structured input, no learning
of rules. See [Limitations](#limitations).

**Criterion:** can the system build a correct mapping for a new analogy and transfer
correct inferences from it?

## Architecture

The cognitive process is split into modules that compete for a limited-capacity
global workspace (Baars, Dehaene). Winners are broadcast to all modules every cycle.

| Component | Module | What it does here |
| --- | --- | --- |
| Representation | `vsa.py` | Vector Symbolic Architecture (torchhd, MAP). Predicates are superpositions of semantic features, so synonyms get similar vectors. Entities are encoded by their **role signature**, not their name. |
| Knowledge base | `kb.py` | Hydraulics, electricity, heat conduction, diffusion, a surface distractor (toy robot), the solar system, and a random distractor generator. |
| Association (MAC) | `associative.py` | VSA structural similarity + spreading activation in a concept graph. Returns candidate source domains. |
| Analogy (FAC) | `mapping.py` | Simplified SME (Gentner): match hypotheses, structural consistency, trickle-down scoring, greedy global mapping, candidate inferences. |
| Inference | `inference.py` | Forward chaining with ratio and monotonicity rules. Every belief carries a status, a confidence and its premises. |
| Memory | `memory.py` | Episodic records, a fast-path cache, consolidation (schema extraction, rough MDL score). |
| Global workspace + metacognition | `workspace.py` | 8 modules propose; proposals compete on salience; capacity 2 winners per cycle. |

One question, cycle by cycle (from `examples/demo.py`):

```
cycle 1  perception    -> goal               CAUSE(INCREASE(electrical_resistance), DECREASE(current))
cycle 2  deduction     -> unproven
cycle 3  metacognition -> analogy_needed
cycle 4  associative   -> source_candidates  diffusion, heat_conduction, hydraulics, toy_robot
         FAC: hydraulics(coverage=1.00, purpose=5), diffusion(purpose=0), heat_conduction(purpose=0)
cycle 5  mapper        -> mapping            hydraulics -> electricity
cycle 6  transfer      -> hypotheses         accepted=5 rejected=3 open=1
cycle 7  deduction     -> answer             True
  CAUSE(INCREASE(electrical_resistance), DECREASE(current))  <- ratio rule
    EQUALS(current, RATIO(voltage, electrical_resistance))  <- analogy: hydraulics -> electricity
      EQUALS(flow_rate, RATIO(pressure_difference, hydraulic_resistance))  [source fact]
```

Rejected: `WETS(charge, wire)` and `EVAPORATES(charge)` are not systematic. `VISIBLE(charge)`
contradicts the known `NOT(VISIBLE(charge))`. Open question:
`CAUSE(INCREASE(?height), INCREASE(voltage))`, i.e. "something in electricity should
play the role of height". The analogy also produces new questions to investigate.

## Usage

```bash
pip install -e ".[dev]"      # optional: tests, demo and eval also run from a plain checkout
pytest
python examples/demo.py      # end-to-end demo with a cycle-by-cycle trace
python eval/run_eval.py      # writes eval/results/report.md and results.json (about 40 s)
```

Requires Python 3.10+. The VSA library is **torchhd** (`torch-hd` on PyPI): the most
mature maintained VSA library, with MAP/HRR/FHRR and other models behind one interface.
Its cost is the PyTorch dependency. On Windows the PyPI torch wheel is CPU-only.

## Results

Full tables: [`eval/results/report.md`](eval/results/report.md). 10 seeds where randomness is involved.

| Experiment | Result |
| --- | --- |
| E2 Mapping | Hydraulics → electricity, heat conduction, diffusion: precision 1.0, recall 1.0. With shuffled arguments (structure destroyed) recall drops to 0.02–0.04. The mapping is carried by relational structure, not by predicate names. |
| E3 Transfer | Full system: precision 1.0, recall 1.0 on all three targets. Without the systematicity filter, precision falls to 0.67–0.71 ("charge wets the wire" is accepted). Without both checks, 0.57–0.63. |
| E1 Retrieval | Role-signature encoding ranks hydraulics first in 10/10 seeds among 100 random distractors and 5 structure-destroyed twins. The first encoding without role signatures (bag of predicates) drops to mean rank 16.9. Surface similarity consistently prefers the toy robot. At d=256 top-1 is 0.5; at d≥1024 it is 1.0. |
| E4 End to end | 28/28 on a battery of true and false statements over 3 domains, including two-step derivations. Analogy off: 12/28 (scores only by not asserting false statements). No systematicity: 25/28. No purpose constraint: same accuracy, mean cycles 9.4 → 13.9. |
| E5 Memory | Asking the same question again: 7 → 2 cycles. Consolidation compresses the description by 1.56× (rough MDL) but does not speed up transfer to a new domain at this scale. |

### Two findings

1. **The most similar source is not the most useful one.** Retrieval ranks diffusion and heat conduction as most similar to electricity, but those domains do not know the law either, so there is nothing to transfer. Using only the best candidate (k=1) drops the battery from 28/28 to 12/28. The fix was to run mapping on several candidates in parallel and choose by **purpose**: how many transferable inferences concern the question (the pragmatic constraint in Holyoak & Thagard's multi-constraint theory). A small, concrete instance of the relevance problem.
2. **Encoding all entities with one symbol turns a domain into a bag of predicates.** The first VSA encoding collapsed among distractors. Encoding each entity by the relations and argument positions it occurs in (a role signature, similar to one Weisfeiler-Lehman step) fixed it.

## Limitations

- **No perception.** Questions and domains enter as hand-written relational expressions. Extracting this structure from text or raw data is a separate, hard problem.
- **The shared predicate vocabulary is hand-built.** Synonyms (DRIVES/PUSHES) match through shared features, but I chose which features are shared. Re-representation is not solved.
- **Inference rules are hand-written** (ratio, proportionality, monotonicity). The system does not learn them.
- **Small, clean domains.** The true and false statements were defined by hand. The 100% battery result shows the system works as designed in a controlled setting; it is not evidence of general ability. Random distractors are fairly easy; the structure-destroyed twins are the harder test.
- **Thresholds were set by hand:** predicate match 0.6, coverage 0.5, support 0.5.
- **Consolidation gives no speed-up here.** Schema extraction compresses descriptions, reduces open questions and makes accepted knowledge permanent in the target domain, but cycle counts on a new domain stay the same (7 → 7). After consolidation the enriched electricity domain is usually chosen as the source, not the schema. Without the systematicity filter, false transfers leak into permanent knowledge through consolidation, which is a second argument for the filter.

## Next steps

1. A larger library that is not hand-written, e.g. relations extracted by an LLM from physics textbook chapters, to test robustness to noisy knowledge.
2. Transferring or learning the inference rules themselves.
3. A setting where consolidation should pay off: many noisy sources, measuring whether a schema speeds up retrieval.

## License

Apache-2.0
