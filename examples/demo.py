"""End-to-end demo: "If resistance increases, why does current decrease?"

The system does not know Ohm's law. It knows hydraulics, heat conduction,
diffusion, a toy robot and the solar system. It answers by analogy + deduction,
extracts a schema in a consolidation ("sleep") phase, and transfers to a new domain.

Run from the repository root:  python examples/demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run from a checkout

from cogcore.kb import E, diffusion, electricity, heat, hydraulics, solar_system, toy_robot  # noqa: E402
from cogcore.workspace import Agent  # noqa: E402

agent = Agent([hydraulics(), electricity(), heat(), diffusion(), toy_robot(), solar_system()])

print("=" * 78)
print("1) First encounter: analogy is needed")
agent.ask("electricity", E("CAUSE", E("INCREASE", "electrical_resistance"), E("DECREASE", "current")))

print("=" * 78)
print("2) Episodic memory + two-step derivation: longer wire -> current?")
agent.ask("electricity", E("CAUSE", E("INCREASE", "wire_length"), E("DECREASE", "current")))

print("=" * 78)
print("3) Same question again: fast path (System 1)")
agent.ask("electricity", E("CAUSE", E("INCREASE", "electrical_resistance"), E("DECREASE", "current")))

print("=" * 78)
print("4) A surface fact must not transfer: is charge visible?")
agent.ask("electricity", E("VISIBLE", "charge"))

print("=" * 78)
print("5) Sleep / consolidation")
agent.sleep()

print("=" * 78)
print("6) Transfer to a new domain: thicker wall -> heat flow?")
agent.ask("heat_conduction", E("CAUSE", E("INCREASE", "wall_thickness"), E("DECREASE", "heat_flow")))
