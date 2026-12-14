# Evaluation results

## E1. Retrieval (MAC): is the right source found?
Target: electricity. Library: hydraulics (the right source), toy robot (surface distractor), solar system, 5 'structure-destroyed twins' of hydraulics (same predicates, shuffled arguments) + N random distractor domains (same predicate vocabulary). Mean over 10 seeds. 'top-4' = share of runs in which the source is among the candidates passed to the FAC stage. 'bag' = the first VSA encoding, without role signatures (a bag of predicates).

| distractors N | method | top-1 | top-4 | mean rank |
|---|---|---|---|---|
| 0 | surface | 0 | 1 | 2 |
| 0 | bag | 1 | 1 | 1 |
| 0 | structure | 1 | 1 | 1 |
| 0 | spreading | 0 | 1 | 2.1 |
| 0 | combined | 1 | 1 | 1 |
| 25 | surface | 0 | 1 | 2.2 |
| 25 | bag | 0 | 0.5 | 4.4 |
| 25 | structure | 1 | 1 | 1 |
| 25 | spreading | 0.6 | 1 | 1.5 |
| 25 | combined | 1 | 1 | 1 |
| 100 | surface | 0 | 0.7 | 3.8 |
| 100 | bag | 0 | 0 | 16.9 |
| 100 | structure | 1 | 1 | 1 |
| 100 | spreading | 0.8 | 1 | 1.4 |
| 100 | combined | 1 | 1 | 1 |

Dimension sweep (method=structure, N=100):

| dimension d | top-1 | top-4 | mean rank |
|---|---|---|---|
| 256 | 0.5 | 1 | 1.6 |
| 1024 | 1 | 1 | 1 |
| 4096 | 1 | 1 | 1 |
| 10000 | 1 | 1 | 1 |

## E2. Structure mapping (FAC): are the entity correspondences correct?
Source: hydraulics. Control: hydraulics with shuffled arguments (structure destroyed), 10 seeds.

| target | precision | recall | coverage | control: precision | control: recall | control: coverage |
|---|---|---|---|---|---|---|
| electricity | 1.0 | 1.0 | 1.0 | 0.037 | 0.022 | 0.333 |
| heat_conduction | 1.0 | 1.0 | 1.0 | 0.065 | 0.037 | 0.35 |
| diffusion | 1.0 | 1.0 | 1.0 | 0.045 | 0.025 | 0.362 |

## E3. Inference transfer: are the transferred facts correct?
Source: hydraulics. True set = the target's held-out facts (Ohm's law etc.). False accept = a transferred fact that is not among the held-out truths (e.g. 'charge wets the wire').

| target | condition | precision | recall | falsely accepted |
|---|---|---|---|---|
| electricity | full | 1.0 | 1.0 | - |
| electricity | no systematicity | 0.714 | 1.0 | WETS(charge, wire); EVAPORATES(charge) |
| electricity | no contradiction check | 1.0 | 1.0 | - |
| electricity | neither | 0.625 | 1.0 | WETS(charge, wire); VISIBLE(charge); EVAPORATES(charge) |
| heat_conduction | full | 1.0 | 1.0 | - |
| heat_conduction | no systematicity | 0.667 | 1.0 | WETS(heat, wall); EVAPORATES(heat) |
| heat_conduction | no contradiction check | 1.0 | 1.0 | - |
| heat_conduction | neither | 0.571 | 1.0 | WETS(heat, wall); VISIBLE(heat); EVAPORATES(heat) |
| diffusion | full | 1.0 | 1.0 | - |
| diffusion | no systematicity | 0.667 | 1.0 | WETS(molecule, membrane); EVAPORATES(molecule) |
| diffusion | no contradiction check | 1.0 | 1.0 | - |
| diffusion | neither | 0.571 | 1.0 | WETS(molecule, membrane); VISIBLE(molecule); EVAPORATES(molecule) |

## E4. End-to-end question battery
Library: 6 domains + 25 random distractors. A fresh agent for every question (no help from earlier episodes). 'Correct' = True for a true statement; any answer other than True (False or unknown) for a false one.

| domain | question | expected | answer | confidence | cycles | source | correct |
|---|---|---|---|---|---|---|---|
| electricity | resistance↑ → flow↓ | true | True | 1.0 | 7 | hydraulics | ✓ |
| electricity | potential↑ → flow↑ | true | True | 1.0 | 7 | hydraulics | ✓ |
| electricity | length↑ → flow↓ (2 steps) | true | True | 0.83 | 7 | hydraulics | ✓ |
| electricity | cross-section↑ → flow↑ (2 steps, inverse) | true | True | 0.4 | 7 | hydraulics | ✓ |
| electricity | flow = potential / resistance | true | True | 1.0 | 7 | hydraulics | ✓ |
| electricity | flow is conserved at the node | true | True | 0.5 | 7 | hydraulics | ✓ |
| electricity | [false] resistance↑ → flow↑ | false | None | 0.0 | 16 | heat_conduction | ✓ |
| electricity | [false] length↑ → flow↑ | false | None | 0.0 | 16 | heat_conduction | ✓ |
| electricity | [false] the flowing thing wets the conduit | false | None | 0.0 | 16 | hydraulics | ✓ |
| electricity | [false] the flowing thing is visible | false | False | 1.0 | 2 | None | ✓ |
| heat_conduction | resistance↑ → flow↓ | true | True | 1.0 | 7 | hydraulics | ✓ |
| heat_conduction | potential↑ → flow↑ | true | True | 1.0 | 7 | hydraulics | ✓ |
| heat_conduction | length↑ → flow↓ (2 steps) | true | True | 0.83 | 7 | hydraulics | ✓ |
| heat_conduction | cross-section↑ → flow↑ (2 steps, inverse) | true | True | 0.4 | 7 | hydraulics | ✓ |
| heat_conduction | flow = potential / resistance | true | True | 1.0 | 7 | hydraulics | ✓ |
| heat_conduction | [false] resistance↑ → flow↑ | false | None | 0.0 | 16 | electricity | ✓ |
| heat_conduction | [false] length↑ → flow↑ | false | None | 0.0 | 16 | electricity | ✓ |
| heat_conduction | [false] the flowing thing wets the conduit | false | None | 0.0 | 16 | hydraulics | ✓ |
| heat_conduction | [false] the flowing thing is visible | false | False | 1.0 | 2 | None | ✓ |
| diffusion | resistance↑ → flow↓ | true | True | 1.0 | 7 | hydraulics | ✓ |
| diffusion | potential↑ → flow↑ | true | True | 1.0 | 7 | hydraulics | ✓ |
| diffusion | length↑ → flow↓ (2 steps) | true | True | 0.83 | 7 | hydraulics | ✓ |
| diffusion | cross-section↑ → flow↑ (2 steps, inverse) | true | True | 0.4 | 7 | hydraulics | ✓ |
| diffusion | flow = potential / resistance | true | True | 1.0 | 7 | hydraulics | ✓ |
| diffusion | [false] resistance↑ → flow↑ | false | None | 0.0 | 16 | electricity | ✓ |
| diffusion | [false] length↑ → flow↑ | false | None | 0.0 | 16 | electricity | ✓ |
| diffusion | [false] the flowing thing wets the conduit | false | None | 0.0 | 16 | hydraulics | ✓ |
| diffusion | [false] the flowing thing is visible | false | False | 1.0 | 2 | None | ✓ |

Ablations (same battery):

| condition | correct | mean cycles |
|---|---|---|
| full | 28/28 | 9.357 |
| analogy off | 12/28 | 2.893 |
| no purpose constraint | 28/28 | 13.929 |
| retrieval = surface only | 28/28 | 9.357 |
| single candidate (k=1) | 12/28 | 7.357 |
| single candidate (k=1), surface only | 12/28 | 6.714 |
| hand-written rules (v0.1) | 28/28 | 9.357 |
| no systematicity | 25/28 | 9.25 |
| no contradiction check | 28/28 | 9.357 |
| neither | 25/28 | 9.25 |

## E5. Consolidation: does a schema make transfer to a new domain faster or cleaner?
'before': the agent solves the question with hydraulics and the other domains. 'after': the agent first solved the electricity question and slept (extracted a schema), then solves the same question. MH = number of match hypotheses computed (FAC cost); 'chosen' counts only the source that was used, 'total' all candidates.

| target | condition | when | answer | cycles | source | MH (chosen) | MH (total) | false accepts | open questions |
|---|---|---|---|---|---|---|---|---|---|
| heat_conduction | full | before | True | 7 | hydraulics | 10 | 43 | 0 | 3 |
| heat_conduction | full | after | True | 7 | electricity | 12 | 44 | 0 | 2 |
| heat_conduction | no systematicity | before | True | 7 | hydraulics | 10 | 43 | 2 | 3 |
| heat_conduction | no systematicity | after | True | 7 | electricity | 12 | 44 | 2 | 2 |
| diffusion | full | before | True | 7 | hydraulics | 10 | 40 | 0 | 3 |
| diffusion | full | after | True | 7 | electricity | 12 | 44 | 0 | 2 |
| diffusion | no systematicity | before | True | 7 | hydraulics | 10 | 40 | 2 | 3 |
| diffusion | no systematicity | after | True | 7 | electricity | 12 | 44 | 2 | 2 |

Schema compression (rough MDL): the two domains described separately take 214 symbols; schema + bindings + residual facts take 137 symbols, a ratio of 1.562.

Cycles when the same question is asked a second time: 7 → 2 (fast path / episodic memory).

## E6. Rule induction: can the inference rules be learned instead of written?
Worked examples: three complete quotient-law domains (pressure, kinematics, density) and one difference-law domain (economics). Candidate rules come from lifting every fact/premise combination inside each example; a rule needs at least 2 supporting examples. Open-world scoring (the default since v0.3) then rejects rules whose conclusion is contradicted, or confirmed significantly less often than true conclusions are observed. On these complete examples it accepts exactly the same 14 rules as the closed-world scoring of v0.2.

| candidates | accepted | redundant | rejected: contradicted | rejected: rarely confirmed | rejected: support < 2 |
|---|---|---|---|---|---|
| 54 | 14 | 14 | 1 | 8 | 17 |

Accepted rules:

| # | rule | examples | confirmations | reliability |
|---|---|---|---|---|
| 1 | `EQUALS(?v0, RATIO(?v1, ?v2))  =>  CAUSE(INCREASE(?v1), INCREASE(?v0))` | 3 | 3 | 0.8 |
| 2 | `EQUALS(?v0, RATIO(?v1, ?v2))  =>  CAUSE(INCREASE(?v2), DECREASE(?v0))` | 3 | 3 | 0.8 |
| 3 | `CAUSE(INCREASE(?v0), DECREASE(?v1)) & INV_PROPORTIONAL(?v0, ?v2)  =>  CAUSE(INCREASE(?v2), INCREASE(?v1))` | 3 | 3 | 0.8 |
| 4 | `CAUSE(INCREASE(?v0), DECREASE(?v1)) & INV_PROPORTIONAL(?v2, ?v0)  =>  CAUSE(INCREASE(?v2), INCREASE(?v1))` | 3 | 3 | 0.8 |
| 5 | `CAUSE(INCREASE(?v0), DECREASE(?v1)) & PROPORTIONAL(?v0, ?v2)  =>  CAUSE(INCREASE(?v2), DECREASE(?v1))` | 4 | 4 | 0.83 |
| 6 | `CAUSE(INCREASE(?v0), DECREASE(?v1)) & PROPORTIONAL(?v2, ?v0)  =>  CAUSE(INCREASE(?v2), DECREASE(?v1))` | 4 | 4 | 0.83 |
| 7 | `CAUSE(INCREASE(?v0), INCREASE(?v1)) & INV_PROPORTIONAL(?v0, ?v2)  =>  CAUSE(INCREASE(?v2), DECREASE(?v1))` | 3 | 3 | 0.8 |
| 8 | `CAUSE(INCREASE(?v0), INCREASE(?v1)) & INV_PROPORTIONAL(?v2, ?v0)  =>  CAUSE(INCREASE(?v2), DECREASE(?v1))` | 3 | 3 | 0.8 |
| 9 | `CAUSE(INCREASE(?v0), INCREASE(?v1)) & PROPORTIONAL(?v0, ?v2)  =>  CAUSE(INCREASE(?v2), INCREASE(?v1))` | 4 | 4 | 0.83 |
| 10 | `CAUSE(INCREASE(?v0), INCREASE(?v1)) & PROPORTIONAL(?v2, ?v0)  =>  CAUSE(INCREASE(?v2), INCREASE(?v1))` | 4 | 4 | 0.83 |
| 11 | `EQUALS(?v0, RATIO(?v1, ?v2)) & INV_PROPORTIONAL(?v3, ?v1)  =>  CAUSE(INCREASE(?v3), DECREASE(?v0))` | 3 | 3 | 0.8 |
| 12 | `EQUALS(?v0, RATIO(?v1, ?v2)) & INV_PROPORTIONAL(?v3, ?v2)  =>  CAUSE(INCREASE(?v3), INCREASE(?v0))` | 3 | 3 | 0.8 |
| 13 | `EQUALS(?v0, RATIO(?v1, ?v2)) & PROPORTIONAL(?v3, ?v1)  =>  CAUSE(INCREASE(?v3), INCREASE(?v0))` | 3 | 3 | 0.8 |
| 14 | `EQUALS(?v0, RATIO(?v1, ?v2)) & PROPORTIONAL(?v3, ?v2)  =>  CAUSE(INCREASE(?v3), DECREASE(?v0))` | 3 | 3 | 0.8 |

Rejected rules (largest counts against them):

| rule | status | confirmations | contradictions | unobserved |
|---|---|---|---|---|
| `CAUSE(INCREASE(?v0), DECREASE(?v1)) & CAUSE(INCREASE(?v2), INCREASE(?v1))  =>  EQUALS(?v1, RATIO(?v2, ?v0))` | contradicted | 3 | 28 | 0 |
| `CAUSE(INCREASE(?v0), DECREASE(?v1)) & CAUSE(INCREASE(?v2), INCREASE(?v1))  =>  INV_PROPORTIONAL(?v0, ?v2)` | rarely_confirmed | 3 | 0 | 28 |
| `CAUSE(INCREASE(?v0), DECREASE(?v1)) & CAUSE(INCREASE(?v2), INCREASE(?v1))  =>  INV_PROPORTIONAL(?v2, ?v0)` | rarely_confirmed | 3 | 0 | 28 |
| `CAUSE(INCREASE(?v0), DECREASE(?v1)) & CAUSE(INCREASE(?v2), DECREASE(?v1))  =>  PROPORTIONAL(?v0, ?v2)` | rarely_confirmed | 4 | 0 | 16 |
| `CAUSE(INCREASE(?v0), INCREASE(?v1)) & CAUSE(INCREASE(?v2), INCREASE(?v1))  =>  PROPORTIONAL(?v0, ?v2)` | rarely_confirmed | 4 | 0 | 16 |

Learning curve: battery of E4 with rules induced from subsets of the worked examples (mean over all subsets of each size).

| worked examples | accepted rules | battery accuracy |
|---|---|---|
| 0 | 0 | 0.786 |
| 1 | 0 | 0.786 |
| 2 | 9 | 0.946 |
| 3 | 14 | 1.0 |
| 4 | 14 | 1.0 |

Why counterexamples matter: population probe. Births raise and deaths lower the population; the question is whether population = births / deaths (false). Analogy is switched off so only the rules can answer.

| condition | accepted rules | answer to the false probe | E4 battery |
|---|---|---|---|
| full induction | 14 | None | 28/28 |
| no counterexample check | 23 | True | 28/28 |
| support of 1 example suffices | 14 | None | 28/28 |

## E7. Induction from incomplete and noisy examples
Synthetic worked examples: quotient-law and difference-law domains like those of E6, in three corpus sizes. Each fact is kept with probability p_keep, and a kept causal or proportionality fact is reversed with probability p_flip. 'Gold' rules = the rules accepted on the complete corpus. Closed world (v0.2) treats every unobserved conclusion as a counterexample; open world (v0.3) counts only observed contradictions and tests confirmation rates against an estimated observation rate. Settings were chosen on seeds 0–9; the table uses 20 held-out seeds (100–119).

| examples | p_keep | p_flip | closed: recall | closed: false rules | open: recall | open: false rules |
|---|---|---|---|---|---|---|
| 11 | 1.0 | 0.0 | 1.0 | 0 | 1.0 | 0 |
| 11 | 0.8 | 0.0 | 0.32 | 1.7 | 0.823 | 1.6 |
| 11 | 0.6 | 0.0 | 0.107 | 1 | 0.455 | 1.25 |
| 11 | 1.0 | 0.1 | 0.287 | 1.05 | 0.74 | 1.8 |
| 11 | 0.6 | 0.1 | 0.073 | 1.05 | 0.297 | 0.95 |
| 22 | 1.0 | 0.0 | 1.0 | 0 | 1.0 | 0 |
| 22 | 0.8 | 0.0 | 0.18 | 2.1 | 0.963 | 1.35 |
| 22 | 0.6 | 0.0 | 0.077 | 1.9 | 0.753 | 2.8 |
| 22 | 1.0 | 0.1 | 0.155 | 1.55 | 0.715 | 0.15 |
| 22 | 0.6 | 0.1 | 0.043 | 1.8 | 0.53 | 3.25 |
| 44 | 1.0 | 0.0 | 1.0 | 0 | 1.0 | 0 |
| 44 | 0.8 | 0.0 | 0.062 | 0.6 | 0.953 | 0.45 |
| 44 | 0.6 | 0.0 | 0.03 | 1.35 | 0.907 | 2.95 |
| 44 | 1.0 | 0.1 | 0.068 | 1.8 | 0.735 | 0.05 |
| 44 | 0.6 | 0.1 | 0.023 | 1.7 | 0.655 | 2.95 |

Downstream: the E4 battery with rules induced from the 44-example corpus (seeds 100–102).

| p_keep | p_flip | induction | battery accuracy |
|---|---|---|---|
| 0.8 | 0.0 | closed | 0.786 |
| 0.8 | 0.0 | open | 0.964 |
| 0.6 | 0.1 | closed | 0.786 |
| 0.6 | 0.1 | open | 0.964 |
