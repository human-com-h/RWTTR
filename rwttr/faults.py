"""Causal missing-data simulation with paired spike views."""

from dataclasses import dataclass

import numpy as np


VIEWS = ("Pure-Blackout", "Recovery-Spike", "Random-Spike")
LEGACY_VIEW_NAMES = {"Only-Missing": VIEWS[0], "Random-Obs-Spike": VIEWS[2]}
PROTOCOLS = ("original", "fixed-rate")


@dataclass(frozen=True)
class BurstConfig:
    missing_rate: float
    mean_burst: float
    recovery_probability: float = 0.3
    spike_std: float = 2.0
    fixed_spike_rate: float = 0.015

    def __post_init__(self):
        if not 0 < self.missing_rate < 1 or self.mean_burst < 1:
            raise ValueError("Missing rate must be in (0, 1) and mean burst at least 1.")
        if not 0 <= self.recovery_probability <= 1 or not 0 <= self.fixed_spike_rate < 1:
            raise ValueError("Spike probabilities must be valid.")
        if self.spike_std < 0:
            raise ValueError("Spike standard deviation must be nonnegative.")

    @property
    def p_recover(self):
        return 1 / self.mean_burst

    @property
    def p_fail(self):
        return min(0.95, self.missing_rate * self.p_recover / (1 - self.missing_rate))

    @property
    def stationary_missing(self):
        return self.p_fail / (self.p_fail + self.p_recover)

    def spike_probabilities(self, length, protocol):
        if protocol == "original":
            return self.recovery_probability, 0.0
        if protocol != "fixed-rate" or length < 1:
            raise ValueError("Unknown protocol or invalid lookback.")
        recovery_rate = (length - 1) / length * self.stationary_missing * self.p_recover
        ordinary_rate = 1 - self.stationary_missing - recovery_rate
        if self.fixed_spike_rate > recovery_rate + ordinary_rate:
            raise ValueError("Requested exposure exceeds the expected number of observations.")
        recovery_prob = min(1.0, self.fixed_spike_rate / recovery_rate) if recovery_rate else 0.0
        remaining = max(0.0, self.fixed_spike_rate - recovery_rate * recovery_prob)
        return recovery_prob, remaining / ordinary_rate if remaining else 0.0


def make_mask(config, shape, rng):
    length, channels = shape
    observed = np.empty(shape, dtype=bool)
    observed[0] = rng.random(channels) >= config.stationary_missing
    draws = rng.random(shape)
    for step in range(1, length):
        observed[step] = np.where(
            observed[step - 1], draws[step] >= config.p_fail, draws[step] < config.p_recover
        )
    return observed


def recovery_mask(observed):
    recovered = np.zeros_like(observed)
    recovered[1:] = observed[1:] & ~observed[:-1]
    return recovered


def paired_spikes(config, observed, rng, protocol):
    """Use the identical signed amplitudes in the two spike views."""
    recovered = recovery_mask(observed)
    ordinary = observed & ~recovered
    probability, supplement_probability = config.spike_probabilities(len(observed), protocol)
    draws = rng.random(observed.shape)
    at_recovery = recovered & (draws < probability)
    supplement = ordinary & (draws < supplement_probability)
    recovery_spike = at_recovery | supplement
    amplitudes = rng.normal(0, config.spike_std, np.count_nonzero(recovery_spike)).astype(np.float32)
    recovery_noise = np.zeros(observed.shape, dtype=np.float32)
    recovery_noise[recovery_spike] = amplitudes

    # Prefer non-recovery positions. In a sparse window the observed pool still
    # suffices, since the recovery view cannot select more points than observed.
    ordinary_positions = rng.permutation(np.flatnonzero(ordinary))
    recovery_positions = rng.permutation(np.flatnonzero(recovered))
    selected = np.concatenate((ordinary_positions, recovery_positions))[:len(amplitudes)]
    random_noise = np.zeros_like(recovery_noise)
    random_noise.flat[selected] = amplitudes
    return recovery_noise, random_noise, int(at_recovery.sum()), int(supplement.sum())


def evaluation_draw(config, shape, seed, dataset_id, split_id, sample_id):
    """Stable under reordering, batching, model seeds, and protocol selection."""
    mask_sequence, spike_sequence = np.random.SeedSequence(
        [seed, dataset_id, split_id, sample_id, round(config.missing_rate * 1_000_000),
         round(config.mean_burst * 1_000)]
    ).spawn(2)
    observed = make_mask(config, shape, np.random.default_rng(mask_sequence))
    return observed, spike_sequence


def locf(values, observed):
    """Legacy baseline fill, over the lookback dimension of [..., time, channel]."""
    length = values.shape[-2]
    positions = np.arange(1, length + 1).reshape(length, 1)
    last = np.maximum.accumulate(np.where(observed, positions, 0), axis=-2)
    padded = np.concatenate((np.zeros_like(values[..., :1, :]), values), axis=-2)
    return np.take_along_axis(padded, last, axis=-2)
