"""AI2-THOR controller with a configurable build cache."""

import math
import os
from pathlib import Path

from ai2thor import build
from ai2thor.controller import Controller


class SimulatorTimeout(TimeoutError):
    """The simulator failed to acknowledge a step. Its effect is unknown."""


class WorkspaceController(Controller):
    def __init__(self, *args, **kwargs):
        build.base_url = build.base_url.replace("http://", "https://", 1)
        # Reachable positions inherit small off-grid offsets from collision resolution.
        kwargs.setdefault("snapToGrid", False)
        super().__init__(*args, **kwargs)

    def step(self, *args, **kwargs):
        try:
            return super().step(*args, **kwargs)
        except TimeoutError as exc:
            raise SimulatorTimeout(str(exc)) from exc

    def reset(self, scene=None, **init_params):
        """Retry initialization when THOR places the agent outside scene bounds."""
        self.initialization_attempts = []
        for attempt in range(3):
            event = super().reset(scene, **init_params)
            metadata = event.metadata
            position = metadata.get("agent", {}).get("position", {})
            bounds = metadata.get("sceneBounds", {})
            center, size = bounds.get("center", {}), bounds.get("size", {})
            valid = all(
                math.isfinite(position[axis]) and abs(position[axis] - center[axis]) <= size[axis] / 2
                for axis in ("x", "y", "z")
                if axis in position and axis in center and axis in size
            )
            self.initialization_attempts.append(
                {
                    "attempt": attempt,
                    "scene": self.scene,
                    "position": dict(position),
                    "scene_bounds": bounds,
                    "agent_within_bounds": valid,
                }
            )
            if valid:
                return event
        raise RuntimeError("Simulator initialized the agent outside scene bounds after three attempts")

    def settle_for_planning(self, *, max_passes=20):
        """Refresh containment after initialization or a free release."""
        if max_passes < 1:
            raise ValueError("Physics updates require a positive bound")
        # The reset event can report rest even while objects are about to fall.
        consecutive = 0
        for count in range(1, max_passes + 1):
            meta = self.step(action="Pass").metadata
            if not meta.get("lastActionSuccess"):
                raise RuntimeError("Scene physics update failed: " + str(meta.get("errorMessage")))
            consecutive = consecutive + 1 if meta.get("isSceneAtRest") is True else 0
            if consecutive == 2 or "isSceneAtRest" not in meta:
                break
        return dict(physics_passes=count, settled=consecutive == 2)

    @property
    def base_dir(self):
        return os.getenv("ROBOSAFE_THOR_CACHE", str(Path.home() / ".ai2thor"))
