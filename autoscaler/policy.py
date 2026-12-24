import math
import time
from dataclasses import dataclass
from enum import Enum


class ScalingAction(str, Enum):
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    HOLD = "hold"


@dataclass(frozen=True)
class ScalingConfig:
    min_workers: int = 1
    max_workers: int = 2
    scale_up_rps: float = 5.0
    scale_down_rps: float = 1.0
    scale_up_duration: float = 10.0
    scale_down_duration: float = 30.0
    cooldown_seconds: float = 30.0


class ScalingPolicy:

    def __init__(self, config=None):
        self.config = config or ScalingConfig()
        self.high_since = None
        self.low_since = None
        self.last_scaled_at = None

    def evaluate(self, rps, active_workers, now=None):

        now = time.monotonic() if now is None else now
        config = self.config

        if rps is None or not math.isfinite(rps) or rps < 0:
            self.high_since = None
            self.low_since = None
            return ScalingAction.HOLD

        if active_workers < config.min_workers:
            return ScalingAction.SCALE_UP

        if rps >= config.scale_up_rps:
            self.low_since = None

            if self.high_since is None:
                self.high_since = now

        elif rps <= config.scale_down_rps:
            self.high_since = None

            if self.low_since is None:
                self.low_since = now

        else:
            self.high_since = None
            self.low_since = None

        if self.last_scaled_at is not None:
            if now - self.last_scaled_at < config.cooldown_seconds:
                return ScalingAction.HOLD

        if (
            self.high_since is not None
            and active_workers < config.max_workers
            and now - self.high_since >= config.scale_up_duration
        ):
            return ScalingAction.SCALE_UP

        if (
            self.low_since is not None
            and active_workers > config.min_workers
            and now - self.low_since >= config.scale_down_duration
        ):
            return ScalingAction.SCALE_DOWN

        return ScalingAction.HOLD

    def record_scaling(self, now=None):
        self.last_scaled_at = (
            time.monotonic() if now is None else now
        )
        self.high_since = None
        self.low_since = None


class AvailabilityGuard:
    """Protect capacity when healthy workers become unavailable."""

    def __init__(self):
        self.zero_samples = 0

    def reset(self):
        self.zero_samples = 0

    def adjust(self, action, running, routable, maximum):
        if routable == 0:
            self.zero_samples += 1
        else:
            self.reset()

        if running == 0 and maximum > 0:
            return ScalingAction.SCALE_UP

        if (
            self.zero_samples >= 2
            and running < maximum
        ):
            return ScalingAction.SCALE_UP

        if action == ScalingAction.SCALE_DOWN:
            if routable < running:
                return ScalingAction.HOLD

        return action
