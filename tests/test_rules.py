"""Rule induction from worked examples."""
import random

from cogcore.kb import (E, electricity, hydraulics, observe, population, synthetic_examples,
                        worked_examples)
from cogcore.rules import induce_rules, is_contradicted, unify
from cogcore.vsa import VSA
from cogcore.workspace import Agent, Config

RATIO_LAW = ("EQUALS", "?v0", ("RATIO", "?v1", "?v2"))


def accepted_strs(**kw):
    acc, _ = induce_rules(worked_examples(), **kw)
    return {str(r) for r in acc}, acc


def test_unify_is_injective():
    assert unify(("P", "?a", "?b"), ("P", "x", "y"), {}) == {"?a": "x", "?b": "y"}
    assert unify(("P", "?a", "?b"), ("P", "x", "x"), {}) is None


def test_ratio_and_chain_rules_are_induced():
    rules, acc = accepted_strs()
    assert "EQUALS(?v0, RATIO(?v1, ?v2))  =>  CAUSE(INCREASE(?v2), DECREASE(?v0))" in rules
    assert "EQUALS(?v0, RATIO(?v1, ?v2))  =>  CAUSE(INCREASE(?v1), INCREASE(?v0))" in rules
    assert ("CAUSE(INCREASE(?v0), DECREASE(?v1)) & PROPORTIONAL(?v2, ?v0)  =>  "
            "CAUSE(INCREASE(?v2), DECREASE(?v1))") in rules
    assert ("CAUSE(INCREASE(?v0), DECREASE(?v1)) & INV_PROPORTIONAL(?v2, ?v0)  =>  "
            "CAUSE(INCREASE(?v2), INCREASE(?v1))") in rules
    assert all(r.exceptions == 0 and len(r.domains) >= 2 for r in acc)


def test_counterexamples_reject_backward_rules():
    backward = ("CAUSE(INCREASE(?v0), DECREASE(?v1)) & CAUSE(INCREASE(?v2), INCREASE(?v1))"
                "  =>  EQUALS(?v1, RATIO(?v2, ?v0))")
    for mode, expected in (("closed", "exceptions"), ("open", "contradicted")):
        _, cands = induce_rules(worked_examples(), mode=mode)
        assert {str(r): r.status for r in cands}[backward] == expected


def test_open_and_closed_agree_on_complete_examples():
    closed = {str(r) for r in induce_rules(worked_examples(), mode="closed")[0]}
    assert closed == {str(r) for r in induce_rules(worked_examples(), mode="open")[0]}


def test_opposites_are_contradictions():
    facts = {E("CAUSE", E("INCREASE", "a"), E("DECREASE", "y")),
             E("INV_PROPORTIONAL", "b", "c"), E("EQUALS", "y", E("DIFFERENCE", "x", "z"))}
    assert is_contradicted(E("CAUSE", E("INCREASE", "a"), E("INCREASE", "y")), facts)
    assert is_contradicted(E("PROPORTIONAL", "c", "b"), facts)
    assert is_contradicted(E("EQUALS", "y", E("RATIO", "x", "z")), facts)
    assert not is_contradicted(E("PROPORTIONAL", "a", "y"), facts)


def test_open_world_survives_missing_facts():
    corpus = synthetic_examples(random.Random(0), 32, 12)
    gold = {str(r) for r in induce_rules(corpus, mode="closed")[0]}
    rng = random.Random(7)
    observed = [observe(d, rng, p_keep=0.8) for d in corpus]
    recall = {m: len({str(r) for r in induce_rules(observed, mode=m)[0]} & gold) / len(gold)
              for m in ("closed", "open")}
    assert recall["open"] >= 0.8 > 0.3 >= recall["closed"]


def test_single_example_is_not_enough():
    _, cands = induce_rules(worked_examples())
    diff = [r for r in cands if "DIFFERENCE" in str(r)]
    assert diff and all(r.status == "low_support" for r in diff)


def test_no_rules_from_one_domain():
    acc, _ = induce_rules(worked_examples()[:1])
    assert acc == []


def test_without_exception_check_an_unsound_rule_misleads():
    probe = E("EQUALS", "population", E("RATIO", "births", "deaths"))
    lib = [hydraulics(), electricity(), population()]
    sound = Agent(lib, Config(use_analogy=False), VSA(2048, 0), verbose=False)
    naive = Agent(lib, Config(use_analogy=False, rule_exceptions=False), VSA(2048, 0), verbose=False)
    assert sound.ask("population", probe)["value"] is not True
    assert naive.ask("population", probe)["value"] is True


def test_induced_and_handwritten_rules_agree_on_ohm():
    goal = E("CAUSE", E("INCREASE", "wire_length"), E("DECREASE", "current"))
    for rules in ("induced", "handwritten"):
        agent = Agent([hydraulics(), electricity()], Config(rules=rules), VSA(2048, 0), verbose=False)
        assert agent.ask("electricity", goal)["value"] is True
