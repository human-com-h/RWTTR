"""Controlled gate, key-initialization, anchor, and fast-solver variants for Stage 3 recheck."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from rwttr.models import ForecastModel
from rwttr.operators import RIDGE_SCALE, RidgeTokenizer, ridge_update


GATE_MODES = (
    "current",
    "decay_only",
    "no_spread_iso_boost",
    "confirmed_causal",
    "symmetric_median",
    "hard",
    "vanilla",
)
KEY_INITS = ("default", "zero_bias", "ortho_pos", "smooth_pos", "smooth_pos_w10", "smooth_pos_w15", "smooth_pos_w20")


@torch.jit.script
def _causal_scan_legacy(values, observed, slope, spread, threshold, intercept):
    """Original Stage 2/3 single-reference causal carrier scan (kept standalone for archival tests)."""
    carrier = torch.zeros_like(values[:, 0])
    variance = torch.ones_like(carrier)
    carried = torch.jit.annotate(list[torch.Tensor], [])
    weights = torch.jit.annotate(list[torch.Tensor], [])
    innovations = torch.jit.annotate(list[torch.Tensor], [])
    for step in range(values.shape[1]):
        present = observed[:, step]
        reading = torch.where(present, values[:, step], carrier)
        delta = reading - carrier
        scale = variance.sqrt()
        innovation = delta.abs() / (scale * spread[:, step] + 1e-5)
        weight = torch.sigmoid(intercept - slope[:, step] * (innovation - threshold).relu())
        gain = torch.where(present, weight, torch.zeros_like(weight))
        carrier = carrier + gain * delta
        residual = delta.detach().abs() / spread[:, step].detach()
        capped = torch.minimum(residual, 3.0 * scale)
        variance = (variance + 0.05 * gain.detach() * (capped.square() - variance)).clamp_min(0.01)
        carried.append(carrier)
        weights.append(weight)
        innovations.append(innovation)
    return torch.stack(carried, 1), torch.stack(weights, 1), torch.stack(innovations, 1)


@torch.jit.script
def _causal_scan_confirmed(values, observed, slope, spread, threshold, intercept):
    """Strictly causal scan with dual reference (carrier and immediately preceding observation)."""
    carrier = torch.zeros_like(values[:, 0])
    variance = torch.ones_like(carrier)
    last_obs = torch.zeros_like(carrier)
    prev_present = torch.zeros_like(observed[:, 0])
    carried = torch.jit.annotate(list[torch.Tensor], [])
    weights = torch.jit.annotate(list[torch.Tensor], [])
    innovations = torch.jit.annotate(list[torch.Tensor], [])
    for step in range(values.shape[1]):
        present = observed[:, step]
        reading = torch.where(present, values[:, step], carrier)
        delta_carrier = reading - carrier
        delta_prev = reading - last_obs
        use_prev = present & prev_present
        delta_abs = torch.where(
            use_prev,
            torch.minimum(delta_carrier.abs(), delta_prev.abs()),
            delta_carrier.abs(),
        )
        scale = variance.sqrt()
        innovation = delta_abs / (scale * spread[:, step] + 1e-5)
        weight = torch.sigmoid(intercept - slope[:, step] * (innovation - threshold).relu())
        gain = torch.where(present, weight, torch.zeros_like(weight))
        carrier = carrier + gain * delta_carrier
        residual = delta_abs.detach() / spread[:, step].detach()
        capped = torch.minimum(residual, 3.0 * scale)
        variance = (variance + 0.05 * gain.detach() * (capped.square() - variance)).clamp_min(0.01)
        last_obs = torch.where(present, reading, last_obs)
        prev_present = present
        carried.append(carrier)
        weights.append(weight)
        innovations.append(innovation)
    return torch.stack(carried, 1), torch.stack(weights, 1), torch.stack(innovations, 1)


@torch.jit.script
def _causal_scan_with_ref(values, observed, slope, spread, threshold, intercept, ext_ref, use_ext):
    """Causal carrier scan that scores points against an external reference when available."""
    carrier = torch.zeros_like(values[:, 0])
    variance = torch.ones_like(carrier)
    carried = torch.jit.annotate(list[torch.Tensor], [])
    weights = torch.jit.annotate(list[torch.Tensor], [])
    innovations = torch.jit.annotate(list[torch.Tensor], [])
    for step in range(values.shape[1]):
        present = observed[:, step]
        reading = torch.where(present, values[:, step], carrier)
        delta = reading - carrier
        delta_score = torch.where(use_ext[:, step], reading - ext_ref[:, step], delta)
        scale = variance.sqrt()
        innovation = delta_score.abs() / (scale * spread[:, step] + 1e-5)
        weight = torch.sigmoid(intercept - slope[:, step] * (innovation - threshold).relu())
        gain = torch.where(present, weight, torch.zeros_like(weight))
        carrier = carrier + gain * delta
        residual = delta_score.detach().abs() / spread[:, step].detach()
        capped = torch.minimum(residual, 3.0 * scale)
        variance = (variance + 0.05 * gain.detach() * (capped.square() - variance)).clamp_min(0.01)
        carried.append(carrier)
        weights.append(weight)
        innovations.append(innovation)
    return torch.stack(carried, 1), torch.stack(weights, 1), torch.stack(innovations, 1)


def _symmetric_median_reference(values, observed, radius=3):
    """Leave-one-out observed median inside a symmetric local window within lookback."""
    length = values.shape[1]
    safe = torch.where(observed, values, 0.0)
    padded_v = F.pad(safe, (0, 0, radius, radius))
    padded_m = F.pad(observed, (0, 0, radius, radius), value=False)
    offsets = [offset for offset in range(-radius, radius + 1) if offset != 0]
    v_nbr = torch.stack([padded_v[:, radius + off : radius + off + length] for off in offsets], dim=-1)
    m_nbr = torch.stack([padded_m[:, radius + off : radius + off + length] for off in offsets], dim=-1)
    n_valid = m_nbr.sum(dim=-1)
    sorted_v, _ = torch.where(m_nbr, v_nbr, float("inf")).sort(dim=-1)
    sorted_v = torch.where(sorted_v.isfinite(), sorted_v, 0.0)
    max_idx = len(offsets) - 1
    idx_lo = ((n_valid - 1) // 2).clamp(0, max_idx).unsqueeze(-1)
    idx_hi = (n_valid // 2).clamp(0, max_idx).unsqueeze(-1)
    median = 0.5 * (sorted_v.gather(-1, idx_lo).squeeze(-1) + sorted_v.gather(-1, idx_hi).squeeze(-1))
    return median, n_valid >= 2


def _locf_tensor(values, observed):
    safe = torch.where(observed, values, 0.0)
    ticks = torch.arange(1, values.shape[1] + 1, device=values.device)[None, :, None]
    positions = torch.where(observed, ticks, 0).cummax(dim=1).values
    return torch.cat((torch.zeros_like(safe[:, :1]), safe), dim=1).gather(1, positions)


class LegacyReliabilityGate(nn.Module):
    """Original 6-parameter reliability gate (with beta & drift) kept for R2/R3 comparisons."""

    def __init__(self, eta0=0.5, missing_floor=0.0):
        super().__init__()
        if not 0 <= missing_floor <= eta0 <= 1:
            raise ValueError("Require 0 <= missing_floor <= eta0 <= 1.")
        self.eta0 = eta0
        self.missing_floor = missing_floor
        self.intercept = nn.Parameter(torch.tensor(3.0))
        initial = torch.tensor([2.0, 3.0, 0.7, 0.25, 0.25, 2.5])
        self.raw = nn.Parameter(torch.expm1(initial).log())

    def forward(self, values, observed):
        with torch.autocast(values.device.type, enabled=False):
            values = values.float()
            alpha1, alpha2, beta, decay, drift, threshold = F.softplus(self.raw.float()).unbind()
            ticks = torch.arange(1, values.shape[1] + 1, device=values.device)[None, :, None]
            last_seen = torch.where(observed, ticks, 0).cummax(dim=1).values
            missing_age = ticks - last_seen
            prev_missing = F.pad(missing_age[:, :-1], (0, 0, 1, 0))
            recovery = observed & (prev_missing > 0)
            last_recovery = torch.where(recovery, ticks, 0).cummax(dim=1).values
            boost = torch.where(last_recovery > 0, (-beta * (ticks - last_recovery)).exp(), 0)
            slope = alpha1 + alpha2 * boost
            spread = (1 + drift * prev_missing).sqrt()
            carrier, observed_weight, innovation = _causal_scan_legacy(
                values, observed, slope, spread, threshold, self.intercept.float()
            )
            filled = torch.where(observed, values, carrier)
            missing_weight = self.missing_floor + (self.eta0 - self.missing_floor) * (
                -decay * missing_age
            ).exp()
            weights = torch.where(observed, observed_weight, missing_weight)
        return filled, weights, carrier, innovation


class RecheckGate(LegacyReliabilityGate):
    """Configurable gate for R2 mechanism isolation while keeping parameter layout intact."""

    def __init__(self, eta0=0.5, missing_floor=0.0, gate_mode="current", median_radius=3):
        super().__init__(eta0=eta0, missing_floor=missing_floor)
        if gate_mode not in {"current", "decay_only", "no_spread_iso_boost", "confirmed_causal", "symmetric_median"}:
            raise ValueError(f"Unsupported RecheckGate mode: {gate_mode}")
        self.gate_mode = gate_mode
        self.median_radius = median_radius

    def forward(self, values, observed):
        if self.gate_mode == "current":
            return super().forward(values, observed)
        with torch.autocast(values.device.type, enabled=False):
            values = values.float()
            alpha1, alpha2, _, decay, drift, threshold = F.softplus(self.raw.float()).unbind()
            ticks = torch.arange(1, values.shape[1] + 1, device=values.device)[None, :, None]
            last_seen = torch.where(observed, ticks, 0).cummax(dim=1).values
            missing_age = ticks - last_seen
            missing_weight = self.missing_floor + (self.eta0 - self.missing_floor) * (
                -decay * missing_age
            ).exp()
            if self.gate_mode == "decay_only":
                carrier = _locf_tensor(values, observed)
                weights = torch.where(observed, torch.ones_like(values), missing_weight)
                return carrier, weights, carrier, torch.zeros_like(values)

            prev_missing = F.pad(missing_age[:, :-1], (0, 0, 1, 0))
            recovery = observed & (prev_missing > 0)
            # Isolate recovery boost strictly to the recovery step to prevent t+1 lock-in.
            slope = alpha1 + alpha2 * recovery.float()
            if self.gate_mode == "no_spread_iso_boost":
                spread = torch.ones_like(values)
                carrier, observed_weight, innovation = _causal_scan_legacy(
                    values, observed, slope, spread, threshold, self.intercept.float()
                )
            elif self.gate_mode == "confirmed_causal":
                spread = torch.ones_like(values)
                carrier, observed_weight, innovation = _causal_scan_confirmed(
                    values, observed, slope, spread, threshold, self.intercept.float()
                )
            else:
                ext_ref, use_ext = _symmetric_median_reference(values, observed, self.median_radius)
                spread = torch.where(use_ext, 1.0, (1 + drift * prev_missing).sqrt())
                carrier, observed_weight, innovation = _causal_scan_with_ref(
                    values, observed, slope, spread, threshold, self.intercept.float(), ext_ref, use_ext
                )
            filled = torch.where(observed, values, carrier)
            weights = torch.where(observed, observed_weight, missing_weight)
        return filled, weights, carrier, innovation


def apply_key_init(tokenizer, key_init):
    """Apply controlled key initialization without perturbing downstream model weights."""
    if key_init not in KEY_INITS:
        raise ValueError(f"Unknown key_init {key_init}")
    if key_init == "default":
        return
    patch, width = tokenizer.key_position.shape
    target_row_norm = math.sqrt(width) * 0.2
    with torch.no_grad():
        tokenizer.keys.bias.zero_()
        if key_init == "zero_bias":
            nn.init.normal_(tokenizer.keys.weight, std=0.2)
            return
        weight_std = {"smooth_pos_w10": 0.10, "smooth_pos_w15": 0.15, "smooth_pos_w20": 0.20}.get(key_init, 0.05)
        nn.init.normal_(tokenizer.keys.weight, std=weight_std)
        if key_init == "ortho_pos":
            nn.init.orthogonal_(tokenizer.key_position, gain=target_row_norm)
            return
        # smooth_pos: temporal correlation exp(-|t - s| / 4) matching the sufficient condition in idea.md.
        device = tokenizer.key_position.device
        idx = torch.arange(patch, device=device, dtype=torch.float32)
        cov = torch.exp(-(idx[:, None] - idx[None, :]).abs() / 4.0)
        chol = torch.linalg.cholesky(cov)
        if width >= patch:
            q_mat, _ = torch.linalg.qr(torch.randn(width, patch, device=device))
            basis = chol @ q_mat.T
        else:
            basis = chol @ torch.randn(patch, width, device=device) / math.sqrt(width)
        tokenizer.key_position.copy_(basis * target_row_norm)


def _solve_anchored_batched_cholesky(keys, targets, weights, diagonal, initial_anchor, valid, ema,
                                     method, diagnostics=False):
    """Pre-factorize all patch Gram matrices in one batched Cholesky call before causal anchor scan."""
    with torch.autocast(keys.device.type, enabled=False):
        keys, targets, weights = keys.float(), targets.float(), weights.float()
        diagonal, anchor = diagonal.float(), initial_anchor.float()
        inverse_root = diagonal.rsqrt()[:, None]
        inv_root_row = inverse_root.transpose(-1, -2)
        positive = weights > 0
        root = torch.where(positive, torch.where(positive, weights, 1).sqrt(), 0)[..., None]
        design = root * keys * inv_root_row
        gram = design @ design.transpose(-1, -2)
        eye = torch.eye(keys.shape[-2], device=keys.device)
        chol = torch.linalg.cholesky(gram + RIDGE_SCALE * eye)
        # Precompute K @ (d^-0.5 * k_t) avoidance? No, K * anchor stays 16x4 in the loop.
        coefficients, measures = [], []
        for index in range(keys.shape[2]):
            k_p = keys[:, :, index]
            v_p = targets[:, :, index]
            w_p = weights[:, :, index]
            r_p = root[:, :, index]
            d_p = design[:, :, index]
            residual = v_p - k_p @ anchor
            if method == "first" or diagnostics:
                first = inverse_root * (k_p.transpose(-1, -2) @ (w_p[..., None] * residual)) / RIDGE_SCALE
            if method == "full" or diagnostics:
                sol = torch.cholesky_solve(r_p * residual, chol[:, :, index])
                full = d_p.transpose(-1, -2) @ sol
            delta = first if method == "first" else full
            coefficient = anchor + inverse_root * delta
            coefficients.append(coefficient)
            if diagnostics:
                spectral = torch.linalg.eigvalsh(gram[:, :, index])[..., -1].clamp_min(0) / RIDGE_SCALE
                error = (first - full).square().sum(dim=(-1, -2)).sqrt()
                measures.append(torch.stack((spectral, error), dim=-1))
            anchor = torch.where(
                valid[:, :, index, None, None],
                anchor + ema * (coefficient - anchor),
                anchor,
            )
        stacked = torch.stack(coefficients, dim=2)
        diag = torch.stack(measures, dim=2) if diagnostics else None
        return stacked, diag


class RecheckTokenizer(RidgeTokenizer):
    """Generalized RidgeTokenizer supporting all R2/R3/R4 controlled configurations."""

    def __init__(self, patch=16, width=128, heads=4, mode="full", ema=0.25, missing_floor=0.0,
                 gate_mode="current", use_anchor=True, fast_solve=False, median_radius=3):
        base_mode = "full" if mode != "first" else "first"
        super().__init__(patch=patch, width=width, heads=heads, mode=base_mode, ema=ema,
                         missing_floor=missing_floor, anchored=use_anchor, gate_mode="confirmed",
                         key_init="default", fast_solve=fast_solve)
        self.solve_method = "first" if mode == "first" else "full"
        self.gate_mode = gate_mode
        self.use_anchor = use_anchor
        self.fast_solve = fast_solve
        if gate_mode in {"vanilla", "hard"}:
            self.gate = None
        else:
            self.gate = RecheckGate(
                missing_floor=missing_floor, gate_mode=gate_mode, median_radius=median_radius
            )
        if not use_anchor:
            self.initial = None

    def forward(self, values, observed, phase, clean=False, diagnostics=False):
        batch, length, channels = values.shape
        if length % self.patch:
            raise ValueError("Lookback must be divisible by patch length.")
        if clean:
            filled, weights = values, torch.ones_like(values)
        elif self.gate is not None:
            filled, weights, _, _ = self.gate(values, observed)
        else:
            filled = _locf_tensor(values, observed)
            weights = observed.float() if self.gate_mode == "hard" else torch.ones_like(values)

        patches = filled.transpose(1, 2).reshape(batch, channels, -1, self.patch)
        weights = weights.transpose(1, 2).reshape_as(patches)
        keys = self.keys(patches[..., None])
        keys = F.normalize(keys.float() + self.key_position.float(), dim=-1)
        targets = self.targets(patches[..., None]) + self.target_position
        diagonal = F.softplus(self.raw_diagonal.float()) + 1e-3

        if self.use_anchor:
            anchor = self.initial(phase).reshape(batch, 1, self.width, self.heads)
            valid = observed.transpose(1, 2).reshape_as(patches).any(-1)
            if self.fast_solve:
                coefficients, measures = _solve_anchored_batched_cholesky(
                    keys, targets, weights, diagonal, anchor, valid, self.ema,
                    self.solve_method, diagnostics
                )
            else:
                coefficients, measures = [], []
                for index in range(patches.shape[2]):
                    coefficient, metric = ridge_update(
                        keys[:, :, index], targets[:, :, index], weights[:, :, index],
                        diagonal, anchor, self.solve_method, diagnostics
                    )
                    coefficients.append(coefficient)
                    if diagnostics:
                        measures.append(metric)
                    anchor = torch.where(
                        valid[:, :, index, None, None],
                        anchor + self.ema * (coefficient - anchor),
                        anchor,
                    )
                coefficients = torch.stack(coefficients, dim=2)
                measures = torch.stack(measures, dim=2) if diagnostics else None
        else:
            anchor = keys.new_zeros((self.width, self.heads))
            coefficients, measures = ridge_update(
                keys, targets, weights, diagonal, anchor, self.solve_method, diagnostics
            )
        return self.output(coefficients.flatten(-2).to(targets.dtype)), measures


def build_recheck_model(method="full", gate_mode="current", use_anchor=True, key_init="default",
                        lookback=96, horizon=96, patch=16, width=128, heads=4, layers=2,
                        dropout=0.1, missing_floor=0.0, fast_solve=False, median_radius=3):
    """Build ForecastModel with consistent backbone RNG initialization across recheck variants."""
    base_mode = "first" if method == "first" else "full"
    model = ForecastModel(
        base_mode, lookback=lookback, horizon=horizon, patch=patch, width=width,
        heads=heads, layers=layers, dropout=dropout, missing_floor=missing_floor,
        key_init="default",
    )
    ref_tok = model.tokenizer
    tok = RecheckTokenizer(
        patch=patch, width=width, heads=heads, mode=base_mode, ema=ref_tok.ema,
        missing_floor=missing_floor, gate_mode=gate_mode, use_anchor=use_anchor,
        fast_solve=fast_solve, median_radius=median_radius,
    )
    with torch.no_grad():
        for name in ("keys", "targets", "output"):
            getattr(tok, name).load_state_dict(getattr(ref_tok, name).state_dict())
        tok.key_position.copy_(ref_tok.key_position)
        tok.target_position.copy_(ref_tok.target_position)
        tok.raw_diagonal.copy_(ref_tok.raw_diagonal)
        if tok.initial is not None and ref_tok.initial is not None:
            tok.initial.load_state_dict(ref_tok.initial.state_dict())
    apply_key_init(tok, key_init)
    model.tokenizer = tok
    return model
