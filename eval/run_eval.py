"""Evaluation battery.

Main criterion: can the system build a correct mapping for a new analogy and
transfer correct inferences from it? Split into five experiments:
  E1  Retrieval (MAC): is the right source found among distractors?
  E2  Mapping (FAC): are entity correspondences correct? Does it collapse when
      the relational structure is destroyed?
  E3  Inference transfer: precision/recall of transferred facts; ablations
  E4  Question battery: the full architecture end to end, with ablations
  E5  Consolidation: cost and cleanliness of transfer to a new domain after a schema
  E6  Rule induction: are the inference rules learned from worked examples sound,
      and do they replace the hand-written ones?
  E7  Induction from incomplete and noisy examples: closed world vs open world
Usage (from the repository root):  python eval/run_eval.py
Writes eval/results/report.md and eval/results/results.json.
"""
from __future__ import annotations

import json
import random
import statistics as stats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run from a checkout, installed or not

from cogcore.associative import retrieve  # noqa: E402
from cogcore.inference import Belief, contradicts  # noqa: E402
from cogcore.kb import (DIFFUSION_HYDRAULIC_GT, E, ELECTRIC_HYDRAULIC_GT,  # noqa: E402
                        HEAT_HYDRAULIC_GT, Domain, diffusion, electricity, fmt, heat,
                        hydraulics, is_expr, observe, population, random_domain,
                        solar_system, synthetic_examples, toy_robot, worked_examples)
from cogcore.rules import induce_rules  # noqa: E402
from cogcore.mapping import candidate_inferences, structure_map  # noqa: E402
from cogcore.vsa import VSA  # noqa: E402
from cogcore.workspace import Agent, Config  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
N_SEEDS = 10
TARGETS = [(electricity, ELECTRIC_HYDRAULIC_GT), (heat, HEAT_HYDRAULIC_GT),
           (diffusion, DIFFUSION_HYDRAULIC_GT)]
report: list[str] = []
results: dict = {}


def say(s=""):
    print(s)
    report.append(s)


def table(header, rows):
    say("| " + " | ".join(header) + " |")
    say("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        say("| " + " | ".join(str(x) for x in r) + " |")
    say()


def mean(xs):
    return round(stats.mean(xs), 3)


def shuffled(d: Domain, rng: random.Random, idx: int = 0) -> Domain:
    """Keep the predicates, scatter the arguments over random entities: the
    relational structure is destroyed."""
    names = list(d.entities)

    def scramble(e):
        return (e[0], *(scramble(a) if is_expr(a) else rng.choice(names) for a in e[1:]))

    out = d.copy()
    out.facts = [scramble(f) for f in d.facts]
    out.name = f"{d.name}_shuffled_{idx}"
    return out


# ---------------------------------------------------------------------------
def e1_retrieval():
    say("## E1. Retrieval (MAC): is the right source found?")
    say("Target: electricity. Library: hydraulics (the right source), toy robot (surface "
        "distractor), solar system, 5 'structure-destroyed twins' of hydraulics (same "
        "predicates, shuffled arguments) + N random distractor domains (same predicate "
        f"vocabulary). Mean over {N_SEEDS} seeds. 'top-4' = share of runs in which the "
        "source is among the candidates passed to the FAC stage. 'bag' = the first VSA "
        "encoding, without role signatures (a bag of predicates).\n")
    rows, res = [], {}
    for n in (0, 25, 100):
        for method in ("surface", "bag", "structure", "spreading", "combined"):
            ranks = []
            for seed in range(N_SEEDS):
                rng = random.Random(seed * 7919 + n)
                lib = [hydraulics(), toy_robot(), solar_system()] + \
                      [shuffled(hydraulics(), rng, j) for j in range(5)] + \
                      [random_domain(rng, i) for i in range(n)]
                r = retrieve(electricity(), lib, VSA(10_000, seed), method, k=len(lib))
                ranks.append([x for x, _ in r].index("hydraulics") + 1)
            h1, h4 = mean([r == 1 for r in ranks]), mean([r <= 4 for r in ranks])
            res[f"{method}_N{n}"] = {"top1": h1, "top4": h4, "mean_rank": mean(ranks)}
            rows.append([n, method, h1, h4, mean(ranks)])
    table(["distractors N", "method", "top-1", "top-4", "mean rank"], rows)

    say("Dimension sweep (method=structure, N=100):\n")
    rows = []
    for dim in (256, 1024, 4096, 10_000):
        ranks = []
        for seed in range(N_SEEDS):
            rng = random.Random(seed * 7919 + 100)
            lib = [hydraulics(), toy_robot(), solar_system()] + \
                  [shuffled(hydraulics(), rng, j) for j in range(5)] + \
                  [random_domain(rng, i) for i in range(100)]
            r = retrieve(electricity(), lib, VSA(dim, seed), "structure", k=len(lib))
            ranks.append([x for x, _ in r].index("hydraulics") + 1)
        res[f"dim_{dim}"] = {"top1": mean([r == 1 for r in ranks]), "mean_rank": mean(ranks)}
        rows.append([dim, mean([r == 1 for r in ranks]), mean([r <= 4 for r in ranks]), mean(ranks)])
    table(["dimension d", "top-1", "top-4", "mean rank"], rows)
    results["E1"] = res


# ---------------------------------------------------------------------------
def mapping_quality(m, gt):
    correct = sum(m.ent_map.get(s) == t for s, t in gt.items())
    wrong = sum(1 for s, t in m.ent_map.items() if s in gt and gt[s] != t)
    return correct / max(1, correct + wrong), correct / len(gt)


def e2_mapping():
    say("## E2. Structure mapping (FAC): are the entity correspondences correct?")
    say(f"Source: hydraulics. Control: hydraulics with shuffled arguments (structure "
        f"destroyed), {N_SEEDS} seeds.\n")
    rows, res = [], {}
    for make, gt in TARGETS:
        tgt = make()
        p, r, cov, sp, sr, sc = [], [], [], [], [], []
        for seed in range(N_SEEDS):
            m = structure_map(hydraulics(), tgt, VSA(10_000, seed).pred_sim)
            a, b = mapping_quality(m, gt)
            p.append(a); r.append(b); cov.append(m.coverage)
            m = structure_map(shuffled(hydraulics(), random.Random(seed), seed), tgt,
                              VSA(10_000, seed).pred_sim)
            a, b = mapping_quality(m, gt)
            sp.append(a); sr.append(b); sc.append(m.coverage)
        res[tgt.name] = {"precision": mean(p), "recall": mean(r), "coverage": mean(cov),
                         "control_precision": mean(sp), "control_recall": mean(sr),
                         "control_coverage": mean(sc)}
        rows.append([tgt.name, mean(p), mean(r), mean(cov), mean(sp), mean(sr), mean(sc)])
    table(["target", "precision", "recall", "coverage",
           "control: precision", "control: recall", "control: coverage"], rows)
    results["E2"] = res


# ---------------------------------------------------------------------------
def transfer_eval(src: Domain, tgt: Domain, cfg: Config, vsa: VSA):
    """Reproduces the Transfer module's accept/reject decisions in isolation."""
    m = structure_map(src, tgt, vsa.pred_sim, cfg.map_tau)
    beliefs = {f: Belief(f, "known", 1.0) for f in tgt.facts}
    acc = []
    for c in candidate_inferences(src, m):
        f = c.translated
        if f in beliefs or c.skolems:
            continue
        if cfg.use_contradiction and contradicts(f, beliefs):
            continue
        if cfg.use_systematicity and c.support < cfg.min_support:
            continue
        acc.append(f)
    true = set(tgt.heldout)
    tp = len(set(acc) & true)
    fp = [f for f in acc if f not in true]
    return {"precision": round(tp / max(1, len(acc)), 3), "recall": round(tp / len(true), 3),
            "false_accepts": [fmt(f) for f in fp], "n_accepted": len(acc), "n_mh": m.n_hypotheses}


ABLATIONS = {
    "full": {},
    "no systematicity": {"use_systematicity": False},
    "no contradiction check": {"use_contradiction": False},
    "neither": {"use_systematicity": False, "use_contradiction": False},
}


def e3_transfer():
    say("## E3. Inference transfer: are the transferred facts correct?")
    say("Source: hydraulics. True set = the target's held-out facts (Ohm's law etc.). "
        "False accept = a transferred fact that is not among the held-out truths "
        "(e.g. 'charge wets the wire').\n")
    rows, res = [], {}
    vsa = VSA(10_000, 0)
    for make, _ in TARGETS:
        tgt = make()
        for name, over in ABLATIONS.items():
            r = transfer_eval(hydraulics(), tgt, Config(**over), vsa)
            res[f"{tgt.name}/{name}"] = r
            rows.append([tgt.name, name, r["precision"], r["recall"],
                         "; ".join(r["false_accepts"]) or "-"])
    table(["target", "condition", "precision", "recall", "falsely accepted"], rows)
    results["E3"] = res


# ---------------------------------------------------------------------------
def battery(prefix):
    """(target_domain, label, question, expected) tuples. expected: True, or 'not True'."""
    if prefix == "electricity":
        R, I, V, L, A, Q, W, N = ("electrical_resistance", "current", "voltage", "wire_length",
                                  "wire_cross_section", "charge", "wire", "node")
    elif prefix == "heat_conduction":
        R, I, V, L, A, Q, W, N = ("thermal_resistance", "heat_flow", "temperature_difference",
                                  "wall_thickness", "wall_area", "heat", "wall", None)
    else:
        R, I, V, L, A, Q, W, N = ("membrane_resistance", "diffusion_flux",
                                  "concentration_difference", "membrane_thickness",
                                  "membrane_area", "molecule", "membrane", None)
    qs = [
        ("resistance↑ → flow↓", E("CAUSE", E("INCREASE", R), E("DECREASE", I)), True),
        ("potential↑ → flow↑", E("CAUSE", E("INCREASE", V), E("INCREASE", I)), True),
        ("length↑ → flow↓ (2 steps)", E("CAUSE", E("INCREASE", L), E("DECREASE", I)), True),
        ("cross-section↑ → flow↑ (2 steps, inverse)", E("CAUSE", E("INCREASE", A), E("INCREASE", I)), True),
        ("flow = potential / resistance", E("EQUALS", I, E("RATIO", V, R)), True),
        ("[false] resistance↑ → flow↑", E("CAUSE", E("INCREASE", R), E("INCREASE", I)), False),
        ("[false] length↑ → flow↑", E("CAUSE", E("INCREASE", L), E("INCREASE", I)), False),
        ("[false] the flowing thing wets the conduit", E("WETS", Q, W), False),
        ("[false] the flowing thing is visible", E("VISIBLE", Q), False),
    ]
    if N:
        qs.insert(5, ("flow is conserved at the node", E("CONSERVED_AT", I, N), True))
    return [(prefix, *q) for q in qs]


def library_with_distractors(n=25, seed=0):
    rng = random.Random(seed)
    return ([hydraulics(), electricity(), heat(), diffusion(), toy_robot(), solar_system()]
            + [random_domain(rng, i) for i in range(n)])


def run_battery(cfg_over: dict, seed=0, examples=None):
    rows, correct, total, cycles = [], 0, 0, []
    for target in ("electricity", "heat_conduction", "diffusion"):
        for t, label, goal, expected in battery(target):
            agent = Agent(library_with_distractors(25, seed), Config(**cfg_over),
                          VSA(10_000, seed), verbose=False,
                          examples=examples)   # a fresh agent per question
            r = agent.ask(t, goal)
            got = r["value"]
            ok = (got is True) if expected else (got is not True)
            correct += ok
            total += 1
            cycles.append(r["cycles"])
            rows.append((t, label, expected, got, round(r["confidence"], 2), r["cycles"],
                         r["source"], ok))
    return rows, correct, total, cycles


def e4_battery():
    say("## E4. End-to-end question battery")
    say("Library: 6 domains + 25 random distractors. A fresh agent for every question "
        "(no help from earlier episodes). 'Correct' = True for a true statement; any "
        "answer other than True (False or unknown) for a false one.\n")
    rows, _, _, _ = run_battery({})
    table(["domain", "question", "expected", "answer", "confidence", "cycles", "source", "correct"],
          [[a, b, "true" if c else "false", d, e, f, g, "✓" if h else "✗"]
           for a, b, c, d, e, f, g, h in rows])
    say("Ablations (same battery):\n")
    abl = {"full": {}, "analogy off": {"use_analogy": False},
           "no purpose constraint": {"use_purpose": False},
           "retrieval = surface only": {"retrieval": "surface"},
           "single candidate (k=1)": {"k_candidates": 1},
           "single candidate (k=1), surface only": {"k_candidates": 1, "retrieval": "surface"},
           "hand-written rules (v0.1)": {"rules": "handwritten"},
           **{k: v for k, v in ABLATIONS.items() if k != "full"}}
    trows, res = [], {}
    for name, over in abl.items():
        _, c, n, cyc = run_battery(over)
        res[name] = {"correct": c, "total": n, "mean_cycles": mean(cyc)}
        trows.append([name, f"{c}/{n}", mean(cyc)])
    table(["condition", "correct", "mean cycles"], trows)
    results["E4"] = {"table": [list(map(str, r)) for r in rows], "ablations": res}


# ---------------------------------------------------------------------------
def e5_consolidation():
    say("## E5. Consolidation: does a schema make transfer to a new domain faster or cleaner?")
    say("'before': the agent solves the question with hydraulics and the other domains. "
        "'after': the agent first solved the electricity question and slept (extracted a "
        "schema), then solves the same question. MH = number of match hypotheses "
        "computed (FAC cost); 'chosen' counts only the source that was used, 'total' all "
        "candidates.\n")
    rows, res = [], {}
    goals = [("heat_conduction", E("CAUSE", E("INCREASE", "wall_thickness"), E("DECREASE", "heat_flow"))),
             ("diffusion", E("CAUSE", E("INCREASE", "membrane_thickness"), E("DECREASE", "diffusion_flux")))]
    for target, goal in goals:
        for cond, over in [("full", {}), ("no systematicity", {"use_systematicity": False})]:
            a = Agent(library_with_distractors(25), Config(**over), VSA(10_000, 0), verbose=False)
            r1 = a.ask(target, goal)
            b = Agent(library_with_distractors(25), Config(**over), VSA(10_000, 0), verbose=False)
            b.ask("electricity", E("CAUSE", E("INCREASE", "electrical_resistance"), E("DECREASE", "current")))
            sleep_stats = b.sleep()
            r2 = b.ask(target, goal)
            true = set(b.library[target].heldout)
            for when, r in (("before", r1), ("after", r2)):
                fp = [fmt(f) for f in r["accepted"] if f not in true]
                res[f"{target}/{cond}/{when}"] = {
                    "value": r["value"], "cycles": r["cycles"], "source": r["source"],
                    "mh_total": r["n_hypotheses"], "mh_chosen": r["mh_chosen"],
                    "false_accepts": fp, "open_questions": len(r["open"])}
                rows.append([target, cond, when, r["value"], r["cycles"], r["source"],
                             r["mh_chosen"], r["n_hypotheses"], len(fp), len(r["open"])])
    table(["target", "condition", "when", "answer", "cycles", "source", "MH (chosen)",
           "MH (total)", "false accepts", "open questions"], rows)
    st = sleep_stats[0]
    say(f"Schema compression (rough MDL): the two domains described separately take "
        f"{st['dl_before']} symbols; schema + bindings + residual facts take {st['dl_after']} "
        f"symbols, a ratio of {st['compression_ratio']}.\n")

    a = Agent(library_with_distractors(25), Config(), VSA(10_000, 0), verbose=False)
    g = E("CAUSE", E("INCREASE", "electrical_resistance"), E("DECREASE", "current"))
    c1, c2 = a.ask("electricity", g)["cycles"], a.ask("electricity", g)["cycles"]
    say(f"Cycles when the same question is asked a second time: {c1} → {c2} "
        "(fast path / episodic memory).\n")
    res["fast_path"] = {"first": c1, "second": c2}
    res["mdl"] = st
    results["E5"] = res


def e6_rule_induction():
    say("## E6. Rule induction: can the inference rules be learned instead of written?")
    say("Worked examples: three complete quotient-law domains (pressure, kinematics, "
        "density) and one difference-law domain (economics). Candidate rules come from "
        "lifting every fact/premise combination inside each example; a rule needs at "
        "least 2 supporting examples. Open-world scoring (the default since v0.3) then "
        "rejects rules whose conclusion is contradicted, or confirmed significantly less "
        "often than true conclusions are observed. On these complete examples it accepts "
        "exactly the same 14 rules as the closed-world scoring of v0.2.\n")
    acc, cands = induce_rules(worked_examples())
    counts = {}
    for r in cands:
        counts[r.status] = counts.get(r.status, 0) + 1
    table(["candidates", "accepted", "redundant", "rejected: contradicted",
           "rejected: rarely confirmed", "rejected: support < 2"],
          [[len(cands), counts.get("accepted", 0), counts.get("redundant", 0),
            counts.get("contradicted", 0), counts.get("rarely_confirmed", 0),
            counts.get("low_support", 0)]])
    say("Accepted rules:\n")
    table(["#", "rule", "examples", "confirmations", "reliability"],
          [[i, f"`{r}`", len(r.domains), r.confirmations, round(r.reliability, 2)]
           for i, r in enumerate(acc, 1)])
    worst = sorted([r for r in cands if r.status in ("contradicted", "rarely_confirmed")],
                   key=lambda r: -(r.contradictions + r.missing))[:5]
    say("Rejected rules (largest counts against them):\n")
    table(["rule", "status", "confirmations", "contradictions", "unobserved"],
          [[f"`{r}`", r.status, r.confirmations, r.contradictions, r.missing] for r in worst])

    say("Learning curve: battery of E4 with rules induced from subsets of the worked "
        "examples (mean over all subsets of each size).\n")
    from itertools import combinations
    ex, rows, curve = worked_examples(), [], {}
    for k in range(0, len(ex) + 1):
        accs, nrules = [], []
        for subset in combinations(ex, k):
            n_acc = len(induce_rules(list(subset))[0])
            _, c, n, _ = run_battery({}, examples=list(subset))
            accs.append(c / n)
            nrules.append(n_acc)
        curve[k] = {"accuracy": mean(accs), "rules": mean(nrules)}
        rows.append([k, mean(nrules), mean(accs)])
    table(["worked examples", "accepted rules", "battery accuracy"], rows)

    say("Why counterexamples matter: population probe. Births raise and deaths lower "
        "the population; the question is whether population = births / deaths "
        "(false). Analogy is switched off so only the rules can answer.\n")
    probe = E("EQUALS", "population", E("RATIO", "births", "deaths"))
    lib = library_with_distractors(25) + [population()]
    prow, pres = [], {}
    for name, over in [("full induction", {}),
                       ("no counterexample check", {"rule_exceptions": False}),
                       ("support of 1 example suffices", {"rule_min_domains": 1})]:
        cfg = Config(use_analogy=False, **over)
        agent = Agent(lib, cfg, VSA(10_000, 0), verbose=False)
        r = agent.ask("population", probe)
        _, c, n, _ = run_battery(over)
        pres[name] = {"rules": len(agent.rules), "probe_answer": r["value"], "battery": f"{c}/{n}"}
        prow.append([name, len(agent.rules), r["value"], f"{c}/{n}"])
    table(["condition", "accepted rules", "answer to the false probe", "E4 battery"], prow)
    results["E6"] = {"counts": counts, "accepted": [str(r) for r in acc],
                     "curve": curve, "probe": pres}


def e7_noisy_induction():
    say("## E7. Induction from incomplete and noisy examples")
    say("Synthetic worked examples: quotient-law and difference-law domains like those of "
        "E6, in three corpus sizes. Each fact is kept with probability p_keep, and a kept "
        "causal or proportionality fact is reversed with probability p_flip. 'Gold' rules = "
        "the rules accepted on the complete corpus. Closed world (v0.2) treats every "
        "unobserved conclusion as a counterexample; open world (v0.3) counts only observed "
        "contradictions and tests confirmation rates against an estimated observation rate. "
        "Settings were chosen on seeds 0–9; the table uses 20 held-out seeds (100–119).\n")
    seeds = range(100, 120)
    settings = [(1.0, 0.0), (0.8, 0.0), (0.6, 0.0), (1.0, 0.1), (0.6, 0.1)]
    rows, res = [], {}
    for n_ratio, n_diff in ((8, 3), (16, 6), (32, 12)):
        corpus = synthetic_examples(random.Random(0), n_ratio, n_diff)
        gold = {str(r) for r in induce_rules(corpus, mode="closed")[0]}
        for pk, pf in settings:
            cell = {}
            for mode in ("closed", "open"):
                rec, fal = [], []
                for s in seeds:
                    rng = random.Random(s)
                    obs = [observe(d, rng, pk, pf) for d in corpus]
                    acc = {str(r) for r in induce_rules(obs, mode=mode)[0]}
                    rec.append(len(acc & gold) / len(gold))
                    fal.append(len(acc - gold))
                cell[mode] = {"recall": mean(rec), "false_rules": mean(fal)}
            res[f"{n_ratio + n_diff}/{pk}/{pf}"] = cell
            rows.append([n_ratio + n_diff, pk, pf, cell["closed"]["recall"],
                         cell["closed"]["false_rules"], cell["open"]["recall"],
                         cell["open"]["false_rules"]])
    table(["examples", "p_keep", "p_flip", "closed: recall", "closed: false rules",
           "open: recall", "open: false rules"], rows)

    say("Downstream: the E4 battery with rules induced from the 44-example corpus "
        "(seeds 100–102).\n")
    corpus = synthetic_examples(random.Random(0), 32, 12)
    drows, dres = [], {}
    for pk, pf in ((0.8, 0.0), (0.6, 0.1)):
        for mode in ("closed", "open"):
            accs = []
            for s in range(100, 103):
                rng = random.Random(s)
                obs = [observe(d, rng, pk, pf) for d in corpus]
                _, c, n, _ = run_battery({"rule_mode": mode}, examples=obs)
                accs.append(c / n)
            dres[f"{pk}/{pf}/{mode}"] = mean(accs)
            drows.append([pk, pf, mode, mean(accs)])
    table(["p_keep", "p_flip", "induction", "battery accuracy"], drows)
    results["E7"] = {"grid": res, "downstream": dres}


if __name__ == "__main__":
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    say("# Evaluation results\n")
    e1_retrieval()
    e2_mapping()
    e3_transfer()
    e4_battery()
    e5_consolidation()
    e6_rule_induction()
    e7_noisy_induction()
    print(f"Total time: {time.time() - t0:.0f} s")
    (OUT / "report.md").write_text("\n".join(report), encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
