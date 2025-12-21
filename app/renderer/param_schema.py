from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ParamSpec:
    name: str
    min: float
    max: float
    default: float
    step: float


# Core visual parameter schema (extend as needed)
PARAMS: Dict[str, ParamSpec] = {
    "hue_shift": ParamSpec("hue_shift", 0.0, 180.0, 0.0, 1.0),
    "contrast": ParamSpec("contrast", 0.5, 2.0, 1.0, 0.01),
    "blur": ParamSpec("blur", 0.0, 25.0, 0.0, 1.0),
    "effect_mix": ParamSpec("effect_mix", 0.0, 1.0, 0.0, 0.01),
}
