from __future__ import annotations

from typing import Dict


class ExponentialSmoother:
    def __init__(self, alpha: float = 0.15):
        self.alpha = float(alpha)
        self.values: Dict[str, float] = {}

    def reset(self):
        self.values.clear()

    def update(self, targets: Dict[str, float]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        a = self.alpha
        for k, t in targets.items():
            if k not in self.values:
                self.values[k] = float(t)
            else:
                prev = self.values[k]
                self.values[k] = a * float(t) + (1.0 - a) * float(prev)
            out[k] = self.values[k]
        return out
