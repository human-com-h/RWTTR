"""Shared channel-independent PatchTST-style Pilot backbone."""

import torch
from torch import nn
from torch.nn import functional as F

from rwttr.operators import RidgeTokenizer


VARIANTS = ("linear", "first", "vanilla", "hard", "full")
EXTRA_VARIANTS = ("learnable_scalar", "diag_dual")


class ForecastModel(nn.Module):
    def __init__(self, mode, lookback=96, horizon=96, patch=16, width=128, heads=4,
                 layers=2, dropout=0.1, missing_floor=0.0, anchored=None,
                 gate_mode="confirmed", key_init="smooth_pos",
                 fast_solve=False, cudagraph_scan=False, eta0=0.5,
                 ema=0.25, use_phase_init=True, prior_mode="ema", init_mode="zero"):
        super().__init__()
        if (mode not in VARIANTS and mode not in EXTRA_VARIANTS) or lookback % patch:
            raise ValueError("Unknown mode or lookback not divisible by patch length.")
        self.mode, self.patch = mode, patch
        self.tokenizer = (
            nn.Linear(patch, width) if mode == "linear"
            else RidgeTokenizer(
                patch, width, heads, mode, ema=ema, missing_floor=missing_floor,
                anchored=anchored, gate_mode=gate_mode, key_init=key_init,
                fast_solve=fast_solve, cudagraph_scan=cudagraph_scan, eta0=eta0,
                use_phase_init=use_phase_init, prior_mode=prior_mode, init_mode=init_mode,
            )
        )
        self.position = nn.Parameter(torch.empty(lookback // patch, width))
        nn.init.normal_(self.position, std=0.02)
        block = nn.TransformerEncoderLayer(
            width, 4, dim_feedforward=width * 2, dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.forecast = nn.Linear((lookback // patch) * width, horizon)

    def tokens(self, values, observed, phase, clean=False, diagnostics=False):
        if self.mode == "linear":
            if not clean:
                ticks = torch.arange(1, values.shape[1] + 1, device=values.device)[None, :, None]
                last = torch.where(observed, ticks, 0).cummax(dim=1).values
                values = torch.cat((torch.zeros_like(values[:, :1]), values), dim=1).gather(1, last)
            return self.tokenizer(values.transpose(1, 2).unflatten(-1, (-1, self.patch))), None
        return self.tokenizer(values, observed, phase, clean, diagnostics)

    def clean_tokens(self, values, phase, clean_obs=None):
        mask = torch.ones_like(values, dtype=torch.bool) if clean_obs is None else clean_obs
        with torch.no_grad():
            tokens, _ = self.tokens(values, mask, phase, clean=clean_obs is None)
        return tokens

    def forward(self, values, observed, phase, diagnostics=False):
        tokens, metrics = self.tokens(values, observed, phase, diagnostics=diagnostics)
        batch, channels, count, width = tokens.shape
        encoded = self.encoder((tokens + self.position).reshape(batch * channels, count, width))
        prediction = self.forecast(encoded.flatten(1)).reshape(batch, channels, -1)
        return prediction.transpose(1, 2), tokens, metrics

    def objective(self, values, observed, clean, phase, target, consistency_weight,
                  clean_obs=None, target_mask=None):
        prediction, tokens, _ = self(values, observed, phase)
        diff_sq = (prediction.float() - target.float()).square()
        if target_mask is None:
            loss = diff_sq.mean()
        else:
            valid = target_mask.float()
            loss = (diff_sq * valid).sum() / valid.sum().clamp_min(1.0)
        if consistency_weight:
            target_tokens = self.clean_tokens(clean, phase, clean_obs=clean_obs)
            loss = loss + consistency_weight * F.smooth_l1_loss(
                tokens.float(), target_tokens.float()
            )
        return loss
