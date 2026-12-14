"""Core behaviour: mapping, transfer filters, deduction and the end-to-end loop."""
import random

import pytest

from cogcore.inference import Belief, forward_chain
from cogcore.kb import (E, ELECTRIC_HYDRAULIC_GT, electricity, heat, hydraulics, is_expr,
                        solar_system, toy_robot)
from cogcore.mapping import candidate_inferences, structure_map
from cogcore.vsa import VSA
from cogcore.workspace import Agent, Config

OHM_QUESTION = E("CAUSE", E("INCREASE", "electrical_resistance"), E("DECREASE", "current"))


@pytest.fixture(scope="module")
def vsa():
    return VSA(dim=4096, seed=0)


def library():
    return [hydraulics(), electricity(), heat(), toy_robot(), solar_system()]


def test_synonyms_are_similar_and_opposites_are_not(vsa):
    assert vsa.pred_sim("DRIVES", "PUSHES") > 0.6
    assert vsa.pred_sim("DRIVES", "OPPOSES") < 0.6
    assert vsa.pred_sim("PROPORTIONAL", "INV_PROPORTIONAL") < 0.6


def test_hydraulics_maps_onto_electricity(vsa):
    m = structure_map(hydraulics(), electricity(), vsa.pred_sim)
    assert m.coverage == 1.0
    for s, t in ELECTRIC_HYDRAULIC_GT.items():
        assert m.ent_map[s] == t
    assert m.pred_map["DRIVES"] == "PUSHES"


def test_shuffled_structure_breaks_the_mapping(vsa):
    src = hydraulics()
    rng, names = random.Random(0), list(src.entities)

    def scramble(e):
        return (e[0], *(scramble(a) if is_expr(a) else rng.choice(names) for a in e[1:]))

    src.facts = [scramble(f) for f in src.facts]
    m = structure_map(src, electricity(), vsa.pred_sim)
    correct = sum(m.ent_map.get(s) == t for s, t in ELECTRIC_HYDRAULIC_GT.items())
    assert correct <= 2


def test_systematicity_separates_laws_from_surface_facts(vsa):
    m = structure_map(hydraulics(), electricity(), vsa.pred_sim)
    support = {c.translated: c.support for c in candidate_inferences(hydraulics(), m)}
    assert support[E("EQUALS", "current", E("RATIO", "voltage", "electrical_resistance"))] == 1.0
    assert support[E("WETS", "charge", "wire")] == 0.0
    assert support[E("EVAPORATES", "charge")] == 0.0


def test_ratio_rule_and_monotonicity_chain():
    facts = [E("EQUALS", "y", E("RATIO", "x", "z")), E("PROPORTIONAL", "a", "z"),
             E("INV_PROPORTIONAL", "b", "z")]
    beliefs = forward_chain({f: Belief(f, "known", 1.0) for f in facts})
    assert E("CAUSE", E("INCREASE", "z"), E("DECREASE", "y")) in beliefs
    assert E("CAUSE", E("INCREASE", "a"), E("DECREASE", "y")) in beliefs
    assert E("CAUSE", E("INCREASE", "b"), E("INCREASE", "y")) in beliefs
    assert E("CAUSE", E("INCREASE", "z"), E("INCREASE", "y")) not in beliefs


def test_end_to_end_ohm_by_analogy(vsa):
    agent = Agent(library(), Config(), vsa, verbose=False)
    r = agent.ask("electricity", OHM_QUESTION)
    assert r["value"] is True
    assert r["source"] == "hydraulics"
    assert E("WETS", "charge", "wire") not in r["accepted"]
    assert E("VISIBLE", "charge") not in r["accepted"]


def test_false_statement_is_not_asserted(vsa):
    agent = Agent(library(), Config(), vsa, verbose=False)
    r = agent.ask("electricity",
                  E("CAUSE", E("INCREASE", "electrical_resistance"), E("INCREASE", "current")))
    assert r["value"] is not True


def test_without_analogy_the_question_is_unanswered(vsa):
    agent = Agent(library(), Config(use_analogy=False), vsa, verbose=False)
    assert agent.ask("electricity", OHM_QUESTION)["value"] is None


def test_fast_path_and_consolidation(vsa):
    agent = Agent(library(), Config(), vsa, verbose=False)
    first = agent.ask("electricity", OHM_QUESTION)["cycles"]
    second = agent.ask("electricity", OHM_QUESTION)["cycles"]
    assert second < first
    stats = agent.sleep()
    assert len(stats) == 1 and stats[0]["compression_ratio"] > 1.0
    assert any(d.is_schema for d in agent.library.values())
    r = agent.ask("heat_conduction",
                  E("CAUSE", E("INCREASE", "wall_thickness"), E("DECREASE", "heat_flow")))
    assert r["value"] is True
