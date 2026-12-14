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

Status: **v0.3, prototype.** Hand-built knowledge base, structured input. Since v0.2
the inference rules are induced from worked examples instead of being written by hand;
since v0.3 the examples may be incomplete and noisy. See [Limitations](#limitations).

**Criterion:** can the system build a correct mapping for a new analogy and transfer
correct inferences from it?

## Architecture

The cognitive process is split into modules that compete for a limited-capacity
global workspace (Baars, Dehaene). Winners are broadcast to all modules every cycle.

| Component | Module | What it does here |
| --- | --- | --- |
| Representation | `vsa.py` | Vector Symbolic Architecture (torchhd, MAP). Predicates are superpositions of semantic features, so synonyms get similar vectors. Entities are encoded by their **role signature**, not their name. |
| Knowledge base | `kb.py` | Hydraulics, electricity, heat conduction, diffusion, a surface distractor (toy robot), the solar system, a random distractor generator, and four worked examples for rule induction (pressure, kinematics, density, economics). |
| Association (MAC) | `associative.py` | VSA structural similarity + spreading activation in a concept graph. Returns candidate source domains. |
| Analogy (FAC) | `mapping.py` | Simplified SME (Gentner): match hypotheses, structural consistency, trickle-down scoring, greedy global mapping, candidate inferences. |
| Rule induction | `rules.py` | Learns inference rules from worked examples: lifts facts to patterns and keeps those seen in ≥2 examples. Open-world scoring: only an observed contradiction counts against a rule, and a rule confirmed significantly less often than true conclusions are observed is rejected. Redundant rules are dropped. |
| Inference | `inference.py` | Forward chaining with the induced rules (the hand-written v0.1 rules remain as a baseline). Every belief carries a status, a confidence and its premises. |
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
  CAUSE(INCREASE(electrical_resistance), DECREASE(current))
      <- induced rule: EQUALS(?y, RATIO(?x, ?z)) => CAUSE(INCREASE(?z), DECREASE(?y))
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
python eval/run_eval.py      # writes eval/results/report.md and results.json (about 4 min)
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
| E6 Rule induction | From 4 worked examples, 54 candidate rules → 14 accepted, all of them valid for monotone dependencies. With the induced rules the battery stays at 28/28, the same as with the hand-written rules. Learning curve: no rules from 0–1 examples (battery 22/28: the two-step questions fail), 9 rules from 2 (≈26.5/28 on average), 14 from 3 or more (28/28). Without the counterexample check 23 rules are accepted, among them "if a raises y and b lowers y, then y = a/b", and the system then wrongly asserts that population = births / deaths. |
| E7 Noisy induction | Synthetic examples with facts dropped (p_keep) and reversed (p_flip), 20 held-out seeds. With 44 examples and 20% of facts missing: open world recovers 0.95 of the true rules with 0.45 false rules on average; closed world (v0.2) recovers 0.06. With 10% reversed facts: 0.74 recall, 0.05 false rules. Worst setting (40% missing and 10% reversed): 0.66 recall, about 3 false rules. Downstream battery with rules from the noisiest corpus: 27/28 on average (open) vs 22/28 (closed). |

### Four findings

1. **The most similar source is not the most useful one.** Retrieval ranks diffusion and heat conduction as most similar to electricity, but those domains do not know the law either, so there is nothing to transfer. Using only the best candidate (k=1) drops the battery from 28/28 to 12/28. The fix was to run mapping on several candidates in parallel and choose by **purpose**: how many transferable inferences concern the question (the pragmatic constraint in Holyoak & Thagard's multi-constraint theory). A small, concrete instance of the relevance problem.
2. **Encoding all entities with one symbol turns a domain into a bag of predicates.** The first VSA encoding collapsed among distractors. Encoding each entity by the relations and argument positions it occurs in (a role signature, similar to one Weisfeiler-Lehman step) fixed it.
3. **Induction is held in check by counterexamples, not by support.** Every rejected backward rule ("if a lowers y and y = x/z, then a ∝ z") is supported by several examples; it falls only because some example contains a factor that lowers y through a different path. The worked examples therefore need such "spoilers" (a factor inversely proportional to the numerator, for instance). A second safeguard covers examples that lack them: with closed-world scoring (v0.2), lowering the two-example threshold to one adds 6 rules about DIFFERENCE, all from the economics example, and 2 of them are unsound backward rules, because economics has no spoiler. In v0.3 the requirement of at least two confirmations blocks the same rules.

4. **With incomplete data, treating the unobserved as false gets worse as data grows.** Closed-world recall falls from 0.32 to 0.06 as the corpus grows from 11 to 44 examples at 20% missing facts, because every extra example adds more missing conclusions that count as counterexamples. Open-world scoring improves with more data instead (0.82 → 0.95). Its weak point is estimating how often a true conclusion is observed: candidate rules are generated from the very instances that confirm them, and most candidates are false, so the median or a high quantile of the confirmation rates is biased. Splitting the rates into two groups (2-means) and taking the upper one works. Restricting the estimate to rules with many matches broke it on small corpora: there only false rules match often, and 8 unsound rules got through until this was fixed.

## Limitations

- **No perception.** Questions and domains enter as hand-written relational expressions. Extracting this structure from text or raw data is a separate, hard problem.
- **The shared predicate vocabulary is hand-built.** Synonyms (DRIVES/PUSHES) match through shared features, but I chose which features are shared. Re-representation is not solved.
- **Rules are learned, but from hand-written or generated worked examples.** The noisy-data results use synthetic examples with two simple kinds of noise (dropped facts, reversed directions), not real extracted text. Over-general rules are still rejected only when some example contradicts them or lowers their confirmation rate, so the examples must contain such cases. Patterns are limited to one or two premises, with no constants and no negation. This is lifting and counting across examples, not full inductive logic programming.
- **The observation-rate estimate and the test thresholds are heuristics**, chosen on seeds 0–9 and reported on held-out seeds. Under heavy noise about 3 false rules still pass on average.
- **Small, clean domains.** The true and false statements were defined by hand. The 100% battery result shows the system works as designed in a controlled setting; it is not evidence of general ability. Random distractors are fairly easy; the structure-destroyed twins are the harder test.
- **Thresholds were set by hand:** predicate match 0.6, coverage 0.5, support 0.5.
- **Consolidation gives no speed-up here.** Schema extraction compresses descriptions, reduces open questions and makes accepted knowledge permanent in the target domain, but cycle counts on a new domain stay the same (7 → 7). After consolidation the enriched electricity domain is usually chosen as the source, not the schema. Without the systematicity filter, false transfers leak into permanent knowledge through consolidation, which is a second argument for the filter.

## Next steps

1. A larger library that is not hand-written, e.g. relations extracted by an LLM from physics textbook chapters, to test robustness to noisy knowledge.
2. Rule induction on the extracted, noisy library of step 1 instead of synthetic examples.
3. A setting where consolidation should pay off: many noisy sources, measuring whether a schema speeds up retrieval.

## License

Apache-2.0
