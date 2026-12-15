"""Controller interface shared by classical baselines and (later) learned policies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..sim import VehicleState
from ..track import Track


class Controller(ABC):
    """Maps a ``VehicleState`` to a ``(steering_angle, target_speed)`` command."""

    name: str = "controller"

    def reset(self, track: Track) -> None:
        """Called once per episode, before the first ``act``."""

    @abstractmethod
    def act(self, state: VehicleState) -> tuple[float, float]:
        ...
