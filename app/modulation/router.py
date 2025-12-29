from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal

from app.renderer.param_schema import PARAMS


CurveName = Literal["linear", "square", "sqrt", "smoothstep", "abs"]


@dataclass
class ModulationRoute:
    enabled: bool
    source: str
    target: str
    amount: float
    curve: CurveName = "linear"


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def _smoothstep(x: float) -> float:
    x = _clamp01(x)
    return x * x * (3.0 - 2.0 * x)


def apply_curve(x: float, curve: CurveName) -> float:
    x = float(x)
    if curve == "linear":
        return x
    if curve == "square":
        if x < 0:
            return -x * x
        return x * x
    if curve == "sqrt":
        if x < 0:
            return -((-x) ** 0.5)
        return x**0.5
    if curve == "smoothstep":
        return _smoothstep(x)
    if curve == "abs":
        return abs(x)
    return x


class ModulationRouter:
    def resolve(self, base_params: Dict[str, float], signals: Dict[str, float], routes: List[ModulationRoute]) -> Dict[str, float]:
        out: Dict[str, float] = {k: float(v) for k, v in base_params.items()}

        for r in routes:
            if not r.enabled:
                continue
            if r.target not in out:
                continue
            if r.target not in PARAMS:
                continue
            if r.source not in signals:
                continue

            src = float(signals.get(r.source, 0.0))
            shaped = apply_curve(src, r.curve)
            out[r.target] = float(out[r.target]) + float(r.amount) * float(shaped)

        # Clamp to param schema
        for name, val in list(out.items()):
            spec = PARAMS.get(name)
            if spec is None:
                continue
            if val < spec.min:
                val = spec.min
            if val > spec.max:
                val = spec.max
            out[name] = float(val)

        return out
