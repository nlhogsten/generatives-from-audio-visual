from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


@dataclass(frozen=True)
class RenderContext:
    width: int
    height: int


class RenderBackend:
    def start(self, ctx: RenderContext) -> None:
        raise NotImplementedError()

    def stop(self) -> None:
        raise NotImplementedError()

    def render(
        self,
        frame_bgr: Optional[np.ndarray],
        params: Dict[str, float],
        signals: Dict[str, float],
        time_seconds: float,
    ) -> np.ndarray:
        raise NotImplementedError()
