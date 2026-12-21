"""The live model: the weights the coordinator serves and updates, and the step they are at."""
from dataclasses import dataclass
from typing import Any


@dataclass(eq=False)
class ModelState:
    """One instance for the life of the server. Read its fields each time you need them instead of
    keeping a copy: a reload, restore or reset swaps the tensors."""
    step: int = 0
    weights: Any = None          # flat float32 CPU tensor, MODEL_SIZE long; None until loaded
    engram_weights: Any = None   # flat float32 CPU tensor, ENG_PARAMS long; None until loaded
