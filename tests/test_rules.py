"""Rule induction from worked examples."""
from cogcore.kb import E, electricity, hydraulics, population, worked_examples
from cogcore.rules import induce_rules, unify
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
    _, cands = induce_rules(worked_examples())
    status = {str(r): r.status for r in cands}
    assert status["CAUSE(INCREASE(?v0), DECREASE(?v1)) & CAUSE(INCREASE(?v2), INCREASE(?v1))"
                  "  =>  EQUALS(?v1, RATIO(?v2, ?v0))"] == "exceptions"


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
