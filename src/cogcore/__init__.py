"""cogcore: a minimal cognitive architecture that answers questions by analogy.

Global workspace + VSA retrieval + structure mapping + deduction + consolidation.
"""
from .kb import E, Domain, fmt
from .workspace import Agent, Config

__version__ = "0.1.0"
__all__ = ["Agent", "Config", "Domain", "E", "fmt", "__version__"]
