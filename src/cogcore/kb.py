"""Knowledge base: relational expressions, domains and the predicate lexicon.

An expression (Expr) is a tuple: (PREDICATE, arg1, arg2, ...). Arguments are
either entity names (str) or nested expressions. Example:
    ("CAUSE", ("INCREASE", "resistance"), ("DECREASE", "current"))
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

Expr = tuple


def E(pred: str, *args) -> Expr:
    return (pred, *args)


def is_expr(x) -> bool:
    return isinstance(x, tuple)


def subexprs(e: Expr):
    """e and all of its sub-expressions (root first)."""
    yield e
    for a in e[1:]:
        if is_expr(a):
            yield from subexprs(a)


def entities_of(e: Expr) -> list[str]:
    out = []
    for a in e[1:]:
        if is_expr(a):
            out.extend(entities_of(a))
        else:
            out.append(a)
    return out


def height(e: Expr) -> int:
    return 1 + max((height(a) for a in e[1:] if is_expr(a)), default=0)


def is_higher_order(e: Expr) -> bool:
    return any(is_expr(a) for a in e[1:])


def fmt(e) -> str:
    if not is_expr(e):
        return str(e)
    return f"{e[0]}({', '.join(fmt(a) for a in e[1:])})"


def substitute(e, ent_map: dict, pred_map: dict | None = None):
    pred_map = pred_map or {}
    if not is_expr(e):
        return ent_map.get(e, e)
    return (pred_map.get(e[0], e[0]), *(substitute(a, ent_map, pred_map) for a in e[1:]))


# ---------------------------------------------------------------------------
# Predicate lexicon: every predicate is a bundle of semantic features.
# Synonyms (DRIVES ~ PUSHES) share most features and therefore get similar VSA
# vectors. This is a minimal stand-in for the "re-representation" problem.
# ---------------------------------------------------------------------------
PRED_FEATURES: dict[str, list[str]] = {
    "CREATES": ["generative", "causal", "source"],
    "PRODUCES": ["generative", "causal", "source"],
    "DRIVES": ["causal", "positive_influence", "flow"],
    "PUSHES": ["causal", "positive_influence", "flow"],
    "OPPOSES": ["causal", "negative_influence", "flow"],
    "IMPEDES": ["causal", "negative_influence", "flow"],
    "FLOWS_THROUGH": ["motion", "flow", "spatial"],
    "EQUALS": ["mathematical", "equality"],
    "RATIO": ["mathematical", "division"],
    "DIFFERENCE": ["mathematical", "subtraction"],
    "CAUSE": ["higher_order", "causal"],
    "INCREASE": ["change", "up"],
    "DECREASE": ["change", "down"],
    "PROPORTIONAL": ["mathematical", "monotone_positive"],
    "INV_PROPORTIONAL": ["mathematical", "monotone_negative"],
    "CONSERVED_AT": ["conservation", "mathematical"],
    "PROPERTY_OF": ["possession", "attribute"],
    "GEOMETRY_OF": ["possession", "geometry"],
    "LOCATED_IN": ["spatial", "containment"],
    "VISIBLE": ["perceptual", "attribute"],
    "WETS": ["physical", "contact"],
    "EVAPORATES": ["physical", "phase"],
    "NOT": ["logical", "negation"],
    # used by the distractor domains
    "ATTRACTS": ["force", "causal"],
    "GREATER": ["comparison", "mathematical"],
    "REVOLVES_AROUND": ["motion", "spatial"],
    "HOTTER": ["comparison", "physical"],
    "AND": ["logical", "conjunction"],
    "CONTAINS": ["containment", "possession"],
    "CONNECTS": ["spatial", "contact"],
    "ROTATES": ["motion", "force"],
    "PART_OF": ["containment", "possession"],
}


@dataclass
class Domain:
    name: str
    entities: dict[str, set[str]]          # entity -> surface attributes
    facts: list[Expr]                       # what the system knows
    heldout: list[Expr] = field(default_factory=list)       # true but hidden (evaluation)
    false_probes: list[Expr] = field(default_factory=list)  # false in this domain
    is_schema: bool = False

    def copy(self) -> "Domain":
        return Domain(self.name, {k: set(v) for k, v in self.entities.items()},
                      list(self.facts), list(self.heldout), list(self.false_probes),
                      self.is_schema)


# ---------------------------------------------------------------------------
# Domains
# ---------------------------------------------------------------------------
def hydraulics() -> Domain:
    ents = {
        "pump": {"machine", "mechanical", "water_related", "object"},
        "pipe": {"tube", "metal", "water_related", "long", "object", "conduit"},
        "water": {"liquid", "water_related", "substance", "flowing_thing"},
        "pressure_difference": {"quantity", "potential", "difference"},
        "flow_rate": {"quantity", "flow_rate"},
        "hydraulic_resistance": {"quantity", "resistance"},
        "pipe_length": {"quantity", "geometric", "length"},
        "pipe_width": {"quantity", "geometric", "cross_section"},
        "junction": {"place", "water_related", "junction"},
        "height": {"quantity", "geometric", "vertical"},
    }
    facts = [
        E("CREATES", "pump", "pressure_difference"),
        E("FLOWS_THROUGH", "water", "pipe"),
        E("DRIVES", "pressure_difference", "flow_rate"),
        E("OPPOSES", "hydraulic_resistance", "flow_rate"),
        E("EQUALS", "flow_rate", E("RATIO", "pressure_difference", "hydraulic_resistance")),
        E("CAUSE", E("INCREASE", "hydraulic_resistance"), E("DECREASE", "flow_rate")),
        E("CAUSE", E("INCREASE", "pressure_difference"), E("INCREASE", "flow_rate")),
        E("PROPORTIONAL", "pipe_length", "hydraulic_resistance"),
        E("INV_PROPORTIONAL", "pipe_width", "hydraulic_resistance"),
        E("CONSERVED_AT", "flow_rate", "junction"),
        E("PROPERTY_OF", "hydraulic_resistance", "pipe"),
        E("GEOMETRY_OF", "pipe_length", "pipe"),
        E("GEOMETRY_OF", "pipe_width", "pipe"),
        E("LOCATED_IN", "junction", "pipe"),
        # surface facts that must NOT transfer to electricity:
        E("WETS", "water", "pipe"),
        E("VISIBLE", "water"),
        E("EVAPORATES", "water"),
        # systematic, but involves an entity with no known counterpart in the target:
        E("CAUSE", E("INCREASE", "height"), E("INCREASE", "pressure_difference")),
    ]
    return Domain("hydraulics", ents, facts)


def electricity() -> Domain:
    ents = {
        "battery": {"device", "chemical", "electric", "metal", "object"},
        "wire": {"metal", "long", "electric", "conductive", "object", "conduit"},
        "charge": {"particle", "electric", "flowing_thing"},
        "voltage": {"quantity", "potential", "difference", "electric"},
        "current": {"quantity", "flow_rate", "electric"},
        "electrical_resistance": {"quantity", "resistance", "electric"},
        "wire_length": {"quantity", "geometric", "length"},
        "wire_cross_section": {"quantity", "geometric", "cross_section"},
        "node": {"place", "electric", "junction"},
    }
    facts = [  # known (synonymous predicates chosen on purpose)
        E("PRODUCES", "battery", "voltage"),
        E("FLOWS_THROUGH", "charge", "wire"),
        E("PUSHES", "voltage", "current"),
        E("IMPEDES", "electrical_resistance", "current"),
        E("PROPORTIONAL", "wire_length", "electrical_resistance"),
        E("PROPERTY_OF", "electrical_resistance", "wire"),
        E("GEOMETRY_OF", "wire_length", "wire"),
        E("GEOMETRY_OF", "wire_cross_section", "wire"),
        E("LOCATED_IN", "node", "wire"),
        E("NOT", E("VISIBLE", "charge")),
    ]
    heldout = [  # true, but never given to the system
        E("EQUALS", "current", E("RATIO", "voltage", "electrical_resistance")),
        E("CAUSE", E("INCREASE", "electrical_resistance"), E("DECREASE", "current")),
        E("CAUSE", E("INCREASE", "voltage"), E("INCREASE", "current")),
        E("INV_PROPORTIONAL", "wire_cross_section", "electrical_resistance"),
        E("CONSERVED_AT", "current", "node"),
    ]
    false_probes = [
        E("WETS", "charge", "wire"),
        E("VISIBLE", "charge"),
        E("EVAPORATES", "charge"),
    ]
    return Domain("electricity", ents, facts, heldout, false_probes)


ELECTRIC_HYDRAULIC_GT = {  # correct mapping (evaluation only)
    "pressure_difference": "voltage", "flow_rate": "current",
    "hydraulic_resistance": "electrical_resistance", "pump": "battery", "pipe": "wire",
    "water": "charge", "pipe_length": "wire_length", "pipe_width": "wire_cross_section",
    "junction": "node",
}
HEAT_HYDRAULIC_GT = {
    "pressure_difference": "temperature_difference", "flow_rate": "heat_flow",
    "hydraulic_resistance": "thermal_resistance", "pump": "stove", "pipe": "wall",
    "water": "heat", "pipe_length": "wall_thickness", "pipe_width": "wall_area",
}
DIFFUSION_HYDRAULIC_GT = {
    "pressure_difference": "concentration_difference", "flow_rate": "diffusion_flux",
    "hydraulic_resistance": "membrane_resistance", "pump": "cell_pump", "pipe": "membrane",
    "water": "molecule", "pipe_length": "membrane_thickness", "pipe_width": "membrane_area",
}


def heat() -> Domain:
    ents = {
        "stove": {"device", "hot", "object"},
        "wall": {"structure", "solid", "object", "conduit"},
        "heat": {"energy", "flowing_thing"},
        "temperature_difference": {"quantity", "potential", "difference"},
        "heat_flow": {"quantity", "flow_rate"},
        "thermal_resistance": {"quantity", "resistance"},
        "wall_thickness": {"quantity", "geometric", "length"},
        "wall_area": {"quantity", "geometric", "cross_section"},
    }
    facts = [
        E("CREATES", "stove", "temperature_difference"),
        E("FLOWS_THROUGH", "heat", "wall"),
        E("DRIVES", "temperature_difference", "heat_flow"),
        E("OPPOSES", "thermal_resistance", "heat_flow"),
        E("PROPORTIONAL", "wall_thickness", "thermal_resistance"),
        E("PROPERTY_OF", "thermal_resistance", "wall"),
        E("GEOMETRY_OF", "wall_thickness", "wall"),
        E("GEOMETRY_OF", "wall_area", "wall"),
        E("NOT", E("VISIBLE", "heat")),
    ]
    heldout = [
        E("EQUALS", "heat_flow", E("RATIO", "temperature_difference", "thermal_resistance")),
        E("CAUSE", E("INCREASE", "thermal_resistance"), E("DECREASE", "heat_flow")),
        E("CAUSE", E("INCREASE", "temperature_difference"), E("INCREASE", "heat_flow")),
        E("INV_PROPORTIONAL", "wall_area", "thermal_resistance"),
    ]
    false_probes = [E("WETS", "heat", "wall"), E("VISIBLE", "heat"), E("EVAPORATES", "heat")]
    return Domain("heat_conduction", ents, facts, heldout, false_probes)


def diffusion() -> Domain:
    ents = {
        "cell_pump": {"biological", "object"},
        "membrane": {"biological", "thin", "object", "conduit"},
        "molecule": {"particle", "chemical", "flowing_thing"},
        "concentration_difference": {"quantity", "potential", "difference"},
        "diffusion_flux": {"quantity", "flow_rate"},
        "membrane_resistance": {"quantity", "resistance"},
        "membrane_thickness": {"quantity", "geometric", "length"},
        "membrane_area": {"quantity", "geometric", "cross_section"},
    }
    facts = [
        E("PRODUCES", "cell_pump", "concentration_difference"),
        E("FLOWS_THROUGH", "molecule", "membrane"),
        E("PUSHES", "concentration_difference", "diffusion_flux"),
        E("IMPEDES", "membrane_resistance", "diffusion_flux"),
        E("PROPORTIONAL", "membrane_thickness", "membrane_resistance"),
        E("PROPERTY_OF", "membrane_resistance", "membrane"),
        E("GEOMETRY_OF", "membrane_thickness", "membrane"),
        E("GEOMETRY_OF", "membrane_area", "membrane"),
        E("NOT", E("VISIBLE", "molecule")),
    ]
    heldout = [
        E("EQUALS", "diffusion_flux",
          E("RATIO", "concentration_difference", "membrane_resistance")),
        E("CAUSE", E("INCREASE", "membrane_resistance"), E("DECREASE", "diffusion_flux")),
        E("CAUSE", E("INCREASE", "concentration_difference"), E("INCREASE", "diffusion_flux")),
        E("INV_PROPORTIONAL", "membrane_area", "membrane_resistance"),
    ]
    false_probes = [E("WETS", "molecule", "membrane"), E("VISIBLE", "molecule"),
                    E("EVAPORATES", "molecule")]
    return Domain("diffusion", ents, facts, heldout, false_probes)


def toy_robot() -> Domain:
    """Superficially very similar to electricity (battery, wire, metal) but
    structurally different: a surface distractor."""
    ents = {
        "robot_battery": {"device", "chemical", "electric", "metal", "object"},
        "robot_wire": {"metal", "long", "electric", "conductive", "object"},
        "motor": {"machine", "electric", "metal", "object"},
        "wheel": {"round", "rubber", "object"},
        "chassis": {"metal", "object", "electric"},
    }
    facts = [
        E("CONTAINS", "chassis", "robot_battery"),
        E("CONNECTS", "robot_wire", "motor"),
        E("CONNECTS", "robot_wire", "robot_battery"),
        E("ROTATES", "motor", "wheel"),
        E("PART_OF", "wheel", "chassis"),
        E("PART_OF", "motor", "chassis"),
    ]
    return Domain("toy_robot", ents, facts)


def solar_system() -> Domain:
    ents = {
        "sun": {"star", "hot", "large"},
        "planet": {"rock", "small"},
        "sun_mass": {"quantity"},
        "planet_mass": {"quantity"},
    }
    facts = [
        E("ATTRACTS", "sun", "planet"),
        E("GREATER", "sun_mass", "planet_mass"),
        E("REVOLVES_AROUND", "planet", "sun"),
        E("CAUSE", E("AND", E("ATTRACTS", "sun", "planet"),
                     E("GREATER", "sun_mass", "planet_mass")),
          E("REVOLVES_AROUND", "planet", "sun")),
        E("HOTTER", "sun", "planet"),
        E("PROPERTY_OF", "sun_mass", "sun"),
        E("PROPERTY_OF", "planet_mass", "planet"),
    ]
    return Domain("solar_system", ents, facts)


# ---------------------------------------------------------------------------
# Worked examples: small, *complete* textbook domains from which inference rules
# are induced (see rules.py). "Complete" means every true statement of the
# restricted vocabulary is listed, so a missing conclusion counts as a
# counterexample (closed-world assumption, applied only to these domains).
# ---------------------------------------------------------------------------
def _quotient_domain(name, y, x, z, x_up, x_down, z_up, z_down, extra=(),
                     law: str = "RATIO") -> Domain:
    """y = x / z (or y = x - z with law="DIFFERENCE"), with one factor proportional
    and one inversely proportional to each of x and z, and every causal
    consequence written out. Both laws are monotone in the same directions."""
    up, down = (lambda v: E("INCREASE", v)), (lambda v: E("DECREASE", v))
    facts = [
        E("EQUALS", y, E(law, x, z)),
        E("CAUSE", up(x), up(y)),
        E("CAUSE", up(z), down(y)),
        E("PROPORTIONAL", x_up, x), E("CAUSE", up(x_up), up(y)),
        E("INV_PROPORTIONAL", x_down, x), E("CAUSE", up(x_down), down(y)),
        E("PROPORTIONAL", z_up, z), E("CAUSE", up(z_up), down(y)),
        E("INV_PROPORTIONAL", z_down, z), E("CAUSE", up(z_down), up(y)),
        *extra,
    ]
    ents = {v: {"quantity"} for v in (y, x, z, x_up, x_down, z_up, z_down)}
    for f in extra:
        for e in entities_of(f):
            ents.setdefault(e, {"object"})
    return Domain(name, ents, facts)


def pressure() -> Domain:
    return _quotient_domain("pressure", "pressure", "force", "area",
                            "hand_effort", "friction", "blade_width", "sharpness",
                            extra=[E("PROPERTY_OF", "sharpness", "blade"),
                                   E("PROPERTY_OF", "blade_width", "blade")])


def kinematics() -> Domain:
    return _quotient_domain("kinematics", "speed", "distance", "time",
                            "route_length", "shortcuts", "traffic", "lane_count",
                            extra=[E("LOCATED_IN", "traffic", "city")])


def density() -> Domain:
    return _quotient_domain("density", "density", "mass", "volume",
                            "filler", "porosity", "temperature", "compression")


def economics() -> Domain:
    """profit = revenue - cost: monotone like a quotient, but not a ratio. A single
    example of a difference law, so no rule about DIFFERENCE can reach the
    two-domain support threshold."""
    up, down = (lambda v: E("INCREASE", v)), (lambda v: E("DECREASE", v))
    facts = [
        E("EQUALS", "profit", E("DIFFERENCE", "revenue", "cost")),
        E("CAUSE", up("revenue"), up("profit")),
        E("CAUSE", up("cost"), down("profit")),
        E("PROPORTIONAL", "price", "revenue"), E("CAUSE", up("price"), up("profit")),
        E("PROPORTIONAL", "wages", "cost"), E("CAUSE", up("wages"), down("profit")),
    ]
    ents = {v: {"quantity", "monetary"} for v in
            ("profit", "revenue", "cost", "price", "wages")}
    return Domain("economics", ents, facts)


def worked_examples() -> list[Domain]:
    return [pressure(), kinematics(), density(), economics()]


def synthetic_examples(rng: random.Random, n_ratio: int = 8, n_difference: int = 3) -> list[Domain]:
    """A larger, synthetic textbook: quotient-law and difference-law domains with
    abstract names. Used to study induction from incomplete and noisy examples."""
    out = []
    for i, law in enumerate(["RATIO"] * n_ratio + ["DIFFERENCE"] * n_difference):
        n = f"s{i}"
        out.append(_quotient_domain(f"synthetic_{i}_{law.lower()}", f"{n}_y", f"{n}_x", f"{n}_z",
                                    f"{n}_xu", f"{n}_xd", f"{n}_zu", f"{n}_zd", law=law))
    rng.shuffle(out)
    return out


def opposite(f: Expr) -> Expr:
    """The contradicting version of a fact: opposite effect, opposite proportionality.
    Facts without an opposite are returned unchanged."""
    swap = {"INCREASE": "DECREASE", "DECREASE": "INCREASE",
            "PROPORTIONAL": "INV_PROPORTIONAL", "INV_PROPORTIONAL": "PROPORTIONAL"}
    if f[0] == "CAUSE":
        return E("CAUSE", f[1], (swap[f[2][0]], *f[2][1:]))
    if f[0] in ("PROPORTIONAL", "INV_PROPORTIONAL"):
        return (swap[f[0]], *f[1:])
    return f


def observe(d: Domain, rng: random.Random, p_keep: float = 1.0, p_flip: float = 0.0) -> Domain:
    """A partial, noisy observation of a domain: every fact is kept with
    probability p_keep, and a kept causal or proportionality fact is reversed
    with probability p_flip."""
    out = d.copy()
    out.facts = []
    for f in d.facts:
        if rng.random() >= p_keep:
            continue
        out.facts.append(opposite(f) if rng.random() < p_flip else f)
    return out


def population() -> Domain:
    """Probe for over-general rules: births raise and deaths lower the population,
    but the population is not births / deaths."""
    facts = [E("CAUSE", E("INCREASE", "births"), E("INCREASE", "population")),
             E("CAUSE", E("INCREASE", "deaths"), E("DECREASE", "population"))]
    ents = {v: {"quantity"} for v in ("population", "births", "deaths")}
    return Domain("population", ents, facts,
                  false_probes=[E("EQUALS", "population", E("RATIO", "births", "deaths"))])


ATTR_POOL = sorted({a for d in (hydraulics(), electricity(), heat(), diffusion(),
                                toy_robot(), solar_system())
                    for attrs in d.entities.values() for a in attrs})
BINARY_PREDS = [p for p in PRED_FEATURES
                if p not in ("CAUSE", "INCREASE", "DECREASE", "RATIO", "DIFFERENCE", "EQUALS",
                             "NOT", "VISIBLE", "EVAPORATES", "AND")]


def random_domain(rng: random.Random, idx: int) -> Domain:
    """Random distractor domain built from the same predicate vocabulary.

    Because the vocabulary is shared, these domains can resemble the real source
    on the surface and partly in structure, which makes retrieval harder.
    """
    n_ent = rng.randint(5, 9)
    names = [f"r{idx}_e{i}" for i in range(n_ent)]
    ents = {n: set(rng.sample(ATTR_POOL, rng.randint(2, 4))) for n in names}
    facts = []
    for _ in range(rng.randint(6, 12)):
        a, b = rng.sample(names, 2)
        facts.append(E(rng.choice(BINARY_PREDS), a, b))
    for _ in range(rng.randint(0, 2)):  # random higher-order structure
        a, b, c = rng.sample(names, 3)
        if rng.random() < 0.5:
            facts.append(E("CAUSE", E("INCREASE", a), E(rng.choice(["INCREASE", "DECREASE"]), b)))
        else:
            facts.append(E("EQUALS", a, E("RATIO", b, c)))
    return Domain(f"random_{idx}", ents, facts)
