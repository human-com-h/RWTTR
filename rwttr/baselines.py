"""Stage 4 multi-backbone models and external baselines (iTransformer, DLinear, CREST, CRIB, Timeflies)."""

import torch
from torch import nn
from torch.nn import functional as F

from rwttr.operators import RidgeTokenizer, locf_values


def _make_encoder(width=128, heads=4, layers=2, dropout=0.1):
    block = nn.TransformerEncoderLayer(
        width,
        heads,
        dim_feedforward=width * 2,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(block, layers, enable_nested_tensor=False)


def masked_mse_loss(prediction, target, target_mask=None):
    """Compute MSE strictly over valid (observed) target entries when target_mask is supplied."""
    diff_sq = (prediction.float() - target.float()).square()
    if target_mask is None:
        return diff_sq.mean()
    valid = target_mask.to(diff_sq.dtype)
    return (diff_sq * valid).sum() / valid.sum().clamp_min(1.0)


def _missing_age_ratio(observed):
    """Normalized causal time-since-last-observation in [0, 1] for Timeflies observation stream."""
    ticks = torch.arange(1, observed.shape[1] + 1, device=observed.device)[None, :, None]
    last_seen = torch.where(observed, ticks, 0).cummax(dim=1).values
    return (ticks - last_seen).float() / float(observed.shape[1])


class ITransformerForecastModel(nn.Module):
    """iTransformer backbone (variate-level attention) paired with RW-TTR or LOCF linear tokenization."""

    def __init__(
        self,
        mode="full",
        lookback=96,
        horizon=96,
        patch=16,
        width=128,
        heads=4,
        layers=2,
        dropout=0.1,
        missing_floor=0.0,
        anchored=None,
        gate_mode="confirmed",
        key_init="smooth_pos",
        fast_solve=False,
        cudagraph_scan=False,
        eta0=0.5,
    ):
        super().__init__()
        if lookback % patch:
            raise ValueError("Lookback must be divisible by patch length.")
        self.mode = mode
        self.patch = patch
        n_patches = lookback // patch
        if mode == "linear":
            self.tokenizer = None
            self.variate_embed = nn.Linear(lookback, width)
        else:
            self.tokenizer = RidgeTokenizer(
                patch=patch,
                width=width,
                heads=heads,
                mode=mode,
                missing_floor=missing_floor,
                eta0=eta0,
                anchored=anchored,
                gate_mode=gate_mode,
                key_init=key_init,
                fast_solve=fast_solve,
                cudagraph_scan=cudagraph_scan,
            )
            self.patch_to_variate = nn.Linear(n_patches * width, width)
        self.encoder = _make_encoder(width=width, heads=4, layers=layers, dropout=dropout)
        self.forecast = nn.Linear(width, horizon)

    def tokens(self, values, observed, phase, clean=False, diagnostics=False):
        if self.mode == "linear":
            filled = values if clean else locf_values(values, observed)
            return self.variate_embed(filled.transpose(1, 2)), None
        return self.tokenizer(values, observed, phase, clean, diagnostics)

    def clean_tokens(self, values, phase, clean_obs=None):
        mask = torch.ones_like(values, dtype=torch.bool) if clean_obs is None else clean_obs
        with torch.no_grad():
            toks, _ = self.tokens(values, mask, phase, clean=clean_obs is None)
        return toks

    def forward(self, values, observed, phase, diagnostics=False):
        toks, metrics = self.tokens(values, observed, phase, diagnostics=diagnostics)
        variates = toks if self.mode == "linear" else self.patch_to_variate(toks.flatten(-2))
        encoded = self.encoder(variates)
        prediction = self.forecast(encoded).transpose(1, 2)
        return prediction, toks, metrics

    def objective(self, values, observed, clean, phase, target, consistency_weight,
                  clean_obs=None, target_mask=None):
        prediction, toks, _ = self(values, observed, phase)
        loss = masked_mse_loss(prediction, target, target_mask)
        if consistency_weight and self.mode != "linear":
            target_toks = self.clean_tokens(clean, phase, clean_obs=clean_obs)
            loss = loss + consistency_weight * F.smooth_l1_loss(toks.float(), target_toks.float())
        return loss


class DLinearModel(nn.Module):
    """Channel-independent moving-average decomposition + linear projection baseline."""

    def __init__(self, lookback=96, horizon=96, kernel_size=25):
        super().__init__()
        self.mode = "dlinear"
        self.pad = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1)
        self.seasonal = nn.Linear(lookback, horizon)
        self.trend = nn.Linear(lookback, horizon)

    def forward(self, values, observed, phase=None, diagnostics=False):
        filled = locf_values(values, observed).transpose(1, 2)  # (B, C, L)
        padded = F.pad(filled, (self.pad, self.pad), mode="replicate")
        trend = self.avg(padded)
        seasonal = filled - trend
        out = (self.seasonal(seasonal) + self.trend(trend)).transpose(1, 2)
        return out, filled, None

    def objective(self, values, observed, clean, phase, target, consistency_weight=0.0,
                  clean_obs=None, target_mask=None):
        pred, _, _ = self(values, observed, phase)
        return masked_mse_loss(pred, target, target_mask)


class CRESTModel(nn.Module):
    """CREST (MACE learnable fill + MDCS channel reliability scaling + RALW loss weighting on iTransformer)."""

    def __init__(
        self,
        channels,
        lookback=96,
        horizon=96,
        width=128,
        layers=2,
        dropout=0.1,
        beta=1.0,
        gamma=1.0,
        legacy_ralw=False,
    ):
        super().__init__()
        self.mode = "crest"
        self.beta = beta
        self.gamma = gamma
        self.legacy_ralw = legacy_ralw
        self.fill_embed = nn.Parameter(torch.zeros(channels, lookback))
        self.variate_embed = nn.Linear(lookback, width)
        self.encoder = _make_encoder(width=width, heads=4, layers=layers, dropout=dropout)
        self.forecast = nn.Linear(width, horizon)

    def forward(self, values, observed, phase=None, diagnostics=False):
        # Eq. (1) MACE: X ⊙ M + E_fill^T ⊙ (1 - M)
        fill = self.fill_embed.t().unsqueeze(0).to(values.dtype)
        x_mace = torch.where(observed, values, fill)
        rho = 1.0 - observed.float().mean(dim=1)  # (B, C) channel missing rate
        # Eq. (4) MDCS: alpha_n = max(1 - rho_n, 0.05)^beta
        alpha = (1.0 - rho).clamp_min(0.05).pow(self.beta).to(values.dtype)
        tokens = self.variate_embed(x_mace.transpose(1, 2)) * alpha.unsqueeze(-1)
        encoded = self.encoder(tokens)
        pred = self.forecast(encoded).transpose(1, 2)
        return pred, tokens, None

    def objective(self, values, observed, clean, phase, target, consistency_weight=0.0,
                  clean_obs=None, target_mask=None):
        pred, _, _ = self(values, observed, phase)
        rho = 1.0 - observed.float().mean(dim=1)
        # Equations (6)–(7) weight squared errors without normalizing the weights.
        rel_w = (1.0 - rho).clamp_min(0.1).pow(self.gamma)
        if self.legacy_ralw:
            rel_w = rel_w / rel_w.mean(dim=-1, keepdim=True).clamp_min(1e-6)
        diff_sq = (pred.float() - target.float()).square() * rel_w.unsqueeze(1)
        if target_mask is None:
            return diff_sq.mean()
        valid = target_mask.to(torch.bool)
        denominator = (valid * rel_w.unsqueeze(1)).sum() if self.legacy_ralw else valid.sum()
        return torch.where(valid, diff_sq, 0.0).sum() / denominator.clamp_min(1.0)



class CRIBModel(nn.Module):
    """CRIB baseline: patching + dilated TCN conv + unified-variate attention + view consistency."""

    def __init__(self, lookback=96, horizon=96, patch=16, width=128, layers=2, dropout=0.1,
                 ib_reg=1e-3):
        super().__init__()
        if lookback % patch:
            raise ValueError("Lookback must be divisible by patch length.")
        self.mode = "crib"
        self.patch = patch
        self.n_patches = lookback // patch
        self.ib_reg = ib_reg
        self.patch_embed = nn.Linear(patch * 2, width)
        self.tcn1 = nn.Conv1d(width, width, kernel_size=3, padding=1, dilation=1)
        self.tcn2 = nn.Conv1d(width, width, kernel_size=3, padding=2, dilation=2)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.pos_t = nn.Parameter(torch.empty(1, 1, self.n_patches, width))
        nn.init.normal_(self.pos_t, std=0.02)
        self.encoder = _make_encoder(width=width, heads=4, layers=layers, dropout=dropout)
        self.forecast = nn.Linear(self.n_patches * width, horizon)

    def _encode_patches(self, values, observed):
        batch, _, channels = values.shape
        filled = locf_values(values, observed)
        vp = filled.transpose(1, 2).reshape(batch, channels, self.n_patches, self.patch)
        mp = observed.float().transpose(1, 2).reshape(batch, channels, self.n_patches, self.patch)
        emb = self.patch_embed(torch.cat((vp, mp), dim=-1)) + self.pos_t
        bc = batch * channels
        h = emb.reshape(bc, self.n_patches, -1).transpose(1, 2)  # (B*C, D, P_num)
        h = h + F.gelu(self.tcn1(h))
        h = self.norm1(h.transpose(1, 2)).transpose(1, 2)
        h = h + F.gelu(self.tcn2(h))
        h = self.norm2(h.transpose(1, 2)).reshape(batch, channels, self.n_patches, -1)
        return h

    def forward(self, values, observed, phase=None, diagnostics=False):
        h_tcn = self._encode_patches(values, observed)
        batch, channels, n_patches, width = h_tcn.shape
        unified = h_tcn.reshape(batch, channels * n_patches, width)
        encoded = self.encoder(unified).reshape(batch, channels, n_patches, width)
        pred = self.forecast(encoded.flatten(-2)).transpose(1, 2)
        return pred, h_tcn, None

    def objective(self, values, observed, clean, phase, target, consistency_weight,
                  clean_obs=None, target_mask=None):
        pred, h_tcn, _ = self(values, observed, phase)
        loss = masked_mse_loss(pred, target, target_mask)
        loss = loss + self.ib_reg * h_tcn.float().square().mean()
        if consistency_weight:
            c_mask = torch.ones_like(clean, dtype=torch.bool) if clean_obs is None else clean_obs
            with torch.no_grad():
                h_clean = self._encode_patches(clean, c_mask)
            loss = loss + consistency_weight * F.smooth_l1_loss(h_tcn.float(), h_clean.float())
        return loss


class _ObsGuidedAttnBlock(nn.Module):
    """Pre-norm self-attention block whose attention logits are modulated by observation confidence."""

    def __init__(self, width=128, heads=4, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.obs_scale = nn.Parameter(torch.tensor(1.0))
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
            nn.Dropout(dropout),
        )

    def forward(self, x, log_conf):
        bsz, seq, width = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        # Key-side additive log-reliability bias attenuates missing-heavy patches in attention.
        bias = (self.obs_scale.to(x.dtype) * log_conf.to(x.dtype)).unsqueeze(1).unsqueeze(2)
        bias = bias.expand(bsz, self.heads, seq, seq)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.drop.p if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq, width)
        x = x + self.drop(self.proj(attn_out))
        return x + self.mlp(self.norm2(x))


class TimefliesModel(nn.Module):
    """Timeflies dual-stream (observation + value) reliability-aware baseline with dual existence/value heads."""

    def __init__(self, lookback=96, horizon=96, patch=16, width=128, layers=2, dropout=0.1,
                 exist_weight=0.05):
        super().__init__()
        if lookback % patch:
            raise ValueError("Lookback must be divisible by patch length.")
        self.mode = "timeflies"
        self.patch = patch
        self.n_patches = lookback // patch
        self.exist_weight = exist_weight
        self.val_embed = nn.Linear(patch, width)
        self.obs_stream = nn.Sequential(
            nn.Linear(patch * 2, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.conf_head = nn.Linear(width, 1)
        self.pos = nn.Parameter(torch.empty(self.n_patches, width))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([_ObsGuidedAttnBlock(width, 4, dropout) for _ in range(layers)])
        self.norm_out = nn.LayerNorm(width)
        self.val_head = nn.Linear(self.n_patches * width, horizon)
        self.exist_head = nn.Linear(self.n_patches * width, horizon)

    def _encode(self, values, observed):
        batch, _, channels = values.shape
        filled = locf_values(values, observed)
        age = _missing_age_ratio(observed)
        vp = filled.transpose(1, 2).reshape(batch, channels, self.n_patches, self.patch)
        mp = observed.float().transpose(1, 2).reshape(batch, channels, self.n_patches, self.patch)
        ap = age.transpose(1, 2).reshape(batch, channels, self.n_patches, self.patch)
        val_emb = self.val_embed(vp)
        obs_emb = self.obs_stream(torch.cat((mp, ap), dim=-1))
        conf = torch.sigmoid(self.conf_head(obs_emb))
        tokens = conf * val_emb + (1.0 - conf) * obs_emb + self.pos
        bc = batch * channels
        x = tokens.reshape(bc, self.n_patches, -1)
        log_conf = conf.reshape(bc, self.n_patches).float().clamp_min(1e-4).log()
        for blk in self.blocks:
            x = blk(x, log_conf)
        x = self.norm_out(x).reshape(batch, channels, self.n_patches, -1)
        flat = x.flatten(-2)
        return self.val_head(flat).transpose(1, 2), self.exist_head(flat).transpose(1, 2), tokens

    def forward(self, values, observed, phase=None, diagnostics=False):
        pred, _, tokens = self._encode(values, observed)
        return pred, tokens, None

    def objective(self, values, observed, clean, phase, target, consistency_weight=0.0,
                  clean_obs=None, target_mask=None):
        pred, exist_logits, _ = self._encode(values, observed)
        loss = masked_mse_loss(pred, target, target_mask)
        if target_mask is not None and self.exist_weight > 0:
            loss = loss + self.exist_weight * F.binary_cross_entropy_with_logits(
                exist_logits.float(), target_mask.float()
            )
        return loss
