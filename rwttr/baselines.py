"""Stage 4 multi-backbone models and external baselines (iTransformer, DLinear, CREST, CRIB, Timeflies)."""

import math

import torch
from torch import nn
from torch.distributions.normal import Normal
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
        ema=0.25,
        use_phase_init=True,
        prior_mode="ema",
        init_mode="zero",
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
                ema=ema,
                missing_floor=missing_floor,
                eta0=eta0,
                anchored=anchored,
                gate_mode=gate_mode,
                key_init=key_init,
                fast_solve=fast_solve,
                cudagraph_scan=cudagraph_scan,
                use_phase_init=use_phase_init,
                prior_mode=prior_mode,
                init_mode=init_mode,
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


class _MetaAttentionBlock(nn.Module):
    """Meta-attention + FFN block from MeaTS (Section II-C & II-D, Eq. 8-16)."""

    def __init__(self, feat_dim, heads=4, dropout=0.1):
        super().__init__()
        if feat_dim % heads:
            raise ValueError(f"MeaTS feat_dim={feat_dim} must be divisible by heads={heads}.")
        self.feat_dim = feat_dim
        self.heads = heads
        self.head_dim = feat_dim // heads

        self.w_q = nn.Linear(feat_dim, feat_dim)
        self.w_k = nn.Linear(feat_dim, feat_dim)
        self.w_v = nn.Linear(feat_dim, feat_dim)
        self.w_o = nn.Linear(feat_dim, feat_dim)

        self.m_q = nn.Parameter(torch.empty(feat_dim, feat_dim))
        self.m_k = nn.Parameter(torch.empty(feat_dim, feat_dim))
        self.m_v = nn.Parameter(torch.empty(feat_dim, feat_dim))
        nn.init.normal_(self.m_q, std=0.02)
        nn.init.normal_(self.m_k, std=0.02)
        nn.init.normal_(self.m_v, std=0.02)

        self.inter_conv = nn.Conv1d(2, 1, kernel_size=3, padding=1)
        self.inter_norm = nn.LayerNorm(feat_dim)
        self.gate_net = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim),
        )
        self.attn_drop = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(feat_dim)
        self.ffn_fc1 = nn.Linear(feat_dim, feat_dim * 2)
        self.ffn_fc2 = nn.Linear(feat_dim * 2, feat_dim)
        self.ffn_drop = nn.Dropout(dropout)

    def forward(self, x):
        bsz, channels, feat_dim = x.shape
        q_flat = self.w_q(x)
        k_flat = self.w_k(x)
        v_flat = self.w_v(x)

        k_bar = torch.matmul(k_flat, self.m_k.to(k_flat.dtype))
        q_bar = torch.matmul(q_flat, self.m_q.to(q_flat.dtype))
        v_bar = torch.matmul(v_flat, self.m_v.to(v_flat.dtype))

        kq_cat = torch.stack((k_bar, q_bar), dim=2).reshape(bsz * channels, 2, feat_dim)
        a_flat = self.inter_norm(self.inter_conv(kq_cat).squeeze(1).reshape(bsz, channels, feat_dim))
        g_flat = self.gate_net(a_flat)

        def to_heads(tensor):
            return tensor.reshape(bsz, channels, self.heads, self.head_dim).transpose(1, 2)

        q_mh = to_heads(q_flat)
        k_mh = to_heads(k_flat)
        v_mh = to_heads(v_flat)
        a_mh = to_heads(a_flat)
        v_bar_mh = to_heads(v_bar)
        g_mh = to_heads(g_flat)

        with torch.autocast(x.device.type, enabled=False):
            scale = math.sqrt(self.head_dim)
            cm = torch.matmul(a_mh.float(), a_mh.float().transpose(-1, -2)) / scale
            qk = torch.matmul(q_mh.float(), k_mh.float().transpose(-1, -2))
            scores = torch.matmul(qk, cm) / scale
            attn = F.softmax(scores, dim=-1)
            v_aug = v_mh.float() + (g_mh.float() + v_bar_mh.float())
            attended = torch.matmul(attn, v_aug)

        attended = attended.transpose(1, 2).reshape(bsz, channels, feat_dim).to(x.dtype)
        x_att = x + self.attn_drop(self.w_o(attended))
        h = self.ffn_norm(x_att)
        x_ffn = self.ffn_drop(self.ffn_fc2(F.gelu(self.ffn_fc1(h))))
        return x_att + x_ffn


class MeaTSModel(nn.Module):
    """MeaTS (IEEE TII 2026): ELV Fourier extraction + 3D Conv1d + Meta Attention + KL extraction loss."""

    def __init__(
        self,
        lookback=96,
        horizon=96,
        kernel_size=8,
        stride=4,
        embed_dim=16,
        num_layers=1,
        heads=4,
        dropout=0.1,
        elv_alpha=0.5,
    ):
        super().__init__()
        if lookback < kernel_size:
            raise ValueError(f"MeaTS lookback={lookback} must be >= kernel_size={kernel_size}.")
        self.mode = "meats"
        self.lookback = lookback
        self.horizon = horizon
        self.kernel_size = kernel_size
        self.stride = stride
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.heads = heads
        self.elv_alpha = elv_alpha

        self.n_tokens = (lookback - kernel_size) // stride + 1
        self.feat_dim = embed_dim * self.n_tokens
        if self.feat_dim % heads:
            raise ValueError(f"MeaTS feat_dim={self.feat_dim} must be divisible by heads={heads}.")

        freq_bins = lookback // 2 + 1
        self.elv_re_mlp = nn.Sequential(
            nn.Linear(freq_bins, freq_bins),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(freq_bins, freq_bins),
        )
        self.elv_im_mlp = nn.Sequential(
            nn.Linear(freq_bins, freq_bins),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(freq_bins, freq_bins),
        )

        self.emb_norm = nn.LayerNorm(lookback)
        self.conv_embed = nn.Conv1d(1, embed_dim, kernel_size=kernel_size, stride=stride)
        self.emb_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [_MetaAttentionBlock(self.feat_dim, heads=heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.proj = nn.Linear(self.feat_dim, horizon)

    @staticmethod
    def _masked_normalize(values, observed):
        """Masked per-(B, C) RevIN in float32; all-missing windows fall back to (mu=0, sigma=1)."""
        with torch.autocast(values.device.type, enabled=False):
            x = values.float()
            m = observed.bool()
            mf = m.to(x.dtype)
            x_obs = torch.where(m, x, torch.zeros_like(x))
            count = mf.sum(dim=1, keepdim=True)
            has_obs = count > 0
            denom = count.clamp_min(1.0)
            mu = torch.where(has_obs, x_obs.sum(dim=1, keepdim=True) / denom, torch.zeros_like(count))
            centered = torch.where(m, x - mu, torch.zeros_like(x))
            var = torch.where(has_obs, centered.square().sum(dim=1, keepdim=True) / denom, torch.ones_like(count))
            sigma = torch.where(has_obs, (var + 1e-5).sqrt(), torch.ones_like(count))
            x_norm = torch.where(m, centered / sigma, torch.zeros_like(x))
        return x_norm, mu, sigma

    def _encode(self, values, observed):
        # Masked RevIN prevents zero-filled missing entries from distorting mean/variance and
        # strictly prevents missing-value leakage.
        x_norm, mu, sigma = self._masked_normalize(values, observed)
        x_n = x_norm.transpose(1, 2)  # (B, C, L)

        with torch.autocast(values.device.type, enabled=False):
            fft_x = torch.fft.rfft(x_n.float(), dim=-1)
            re_f = self.elv_re_mlp(fft_x.real)
            im_f = self.elv_im_mlp(fft_x.imag)
            x_lv = torch.fft.irfft(torch.complex(re_f, im_f), n=self.lookback, dim=-1)
            x_bar = x_n.float() + x_lv

        x_bar_n = self.emb_norm(x_bar.to(values.dtype))
        bsz, channels, _ = x_bar_n.shape
        x_conv = self.conv_embed(x_bar_n.reshape(bsz * channels, 1, self.lookback))
        x_hat = self.emb_drop(F.gelu(x_conv)).reshape(bsz, channels, self.feat_dim)

        for blk in self.blocks:
            x_hat = blk(x_hat)

        pred_norm = self.proj(F.gelu(x_hat)).transpose(1, 2)  # (B, H, C)
        with torch.autocast(values.device.type, enabled=False):
            pred = (pred_norm.float() * sigma + mu).to(values.dtype)
        return pred, x_lv, mu, sigma

    def forward(self, values, observed, phase=None, diagnostics=False):
        pred, x_lv, _, _ = self._encode(values, observed)
        return pred, x_lv, None

    def objective(self, values, observed, clean, phase, target, consistency_weight=0.0,
                  clean_obs=None, target_mask=None):
        pred, x_lv, mu, sigma = self._encode(values, observed)
        l_pre = masked_mse_loss(pred, target, target_mask)
        if clean is None:
            return l_pre
        with torch.no_grad(), torch.autocast(values.device.type, enabled=False):
            scaled = (clean.float() - mu) / sigma
            if clean_obs is not None:
                scaled = torch.where(clean_obs.bool(), scaled, torch.zeros_like(scaled))
            clean_norm = scaled.transpose(1, 2).detach()
        with torch.autocast(values.device.type, enabled=False):
            log_p = F.log_softmax(x_lv.float().reshape(-1, self.lookback), dim=-1)
            target_q = F.softmax(clean_norm.float().reshape(-1, self.lookback), dim=-1)
            l_e = F.kl_div(log_p, target_q, reduction="batchmean")
        return l_pre + self.elv_alpha * l_e


class _SEERRevIN(nn.Module):
    """Exact RevIN normalization used in official SEER (affine=False)."""

    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x, mode):
        if mode == "norm":
            dim2reduce = tuple(range(1, x.ndim - 1))
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
            self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()
            return (x - self.mean) / self.stdev
        if mode == "denorm":
            return x * self.stdev + self.mean
        raise NotImplementedError(mode)


class _SEERPositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=True)

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class _SEERSparseDispatcher:
    """Exact SparseDispatcher from official SEER MoE cluster."""

    def __init__(self, num_experts, gates):
        self._gates = gates
        self._num_experts = num_experts
        sorted_experts, index_sorted_experts = torch.nonzero(gates).sort(0)
        _, self._expert_index = sorted_experts.split(1, dim=1)
        self._batch_index = torch.nonzero(gates)[index_sorted_experts[:, 1], 0]
        self._part_sizes = (gates > 0).sum(0).tolist()
        gates_exp = gates[self._batch_index.flatten()]
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, inp):
        inp_exp = inp[self._batch_index].squeeze(1)
        return torch.split(inp_exp, self._part_sizes, dim=0)

    def combine(self, expert_out):
        stitched = torch.cat(expert_out, 0)
        stitched = torch.einsum("i...,ij->i...", stitched, self._nonzero_gates)
        shape = list(expert_out[-1].shape)
        shape[0] = self._gates.size(0)
        zeros = torch.zeros(*shape, device=stitched.device, dtype=stitched.dtype)
        return zeros.index_add(0, self._batch_index, stitched.float())


class _SEERMoECluster(nn.Module):
    """Sparsely gated MoE patch feature extractor from official SEER."""

    def __init__(self, patch_len, d_model, num_experts=8, noisy_gating=True, k=2):
        super().__init__()
        self.noisy_gating = noisy_gating
        self.num_experts = num_experts
        self.k = k
        self.experts = nn.ModuleList([nn.Linear(patch_len, d_model, bias=False) for _ in range(num_experts)])
        self.gate_proj = nn.Linear(patch_len, num_experts, bias=False)
        self.noise_proj = nn.Linear(patch_len, num_experts, bias=False)
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(1)
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))

    @staticmethod
    def _cv_squared(x):
        if x.shape[0] == 1:
            return torch.tensor(0.0, device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + 1e-10)

    def _prob_in_top_k(self, clean_values, noisy_values, noise_stddev, noisy_top_values):
        batch = clean_values.size(0)
        m = noisy_top_values.size(1)
        top_values_flat = noisy_top_values.flatten()
        thresh_in_pos = torch.arange(batch, device=clean_values.device) * m + self.k
        thresh_in = torch.gather(top_values_flat, 0, thresh_in_pos).unsqueeze(1)
        is_in = torch.gt(noisy_values, thresh_in)
        thresh_out = torch.gather(top_values_flat, 0, thresh_in_pos - 1).unsqueeze(1)
        normal = Normal(self.mean, self.std)
        return torch.where(
            is_in,
            normal.cdf((clean_values - thresh_in) / noise_stddev),
            normal.cdf((clean_values - thresh_out) / noise_stddev),
        )

    def _noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        clean_logits = self.gate_proj(x)
        if self.noisy_gating and train:
            noise_stddev = self.softplus(self.noise_proj(x)) + noise_epsilon
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits
        else:
            logits = clean_logits
        logits = self.softmax(logits)
        top_logits, top_indices = logits.topk(min(self.k + 1, self.num_experts), dim=1)
        top_k_logits = top_logits[:, : self.k]
        top_k_indices = top_indices[:, : self.k]
        top_k_gates = top_k_logits / (top_k_logits.sum(1, keepdim=True) + 1e-6)
        gates = torch.zeros_like(logits).scatter(1, top_k_indices, top_k_gates)
        if self.noisy_gating and self.k < self.num_experts and train:
            load = self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_logits).sum(0)
        else:
            load = (gates > 0).sum(0)
        return gates, load

    def forward(self, x):
        gates, load = self._noisy_top_k_gating(x, self.training)
        loss = self._cv_squared(gates.sum(0)) + self._cv_squared(load)
        dispatcher = _SEERSparseDispatcher(self.num_experts, gates)
        expert_inputs = dispatcher.dispatch(x)
        expert_outputs = [self.experts[i](expert_inputs[i]) for i in range(self.num_experts)]
        return dispatcher.combine(expert_outputs), loss


class _SEERAugmentedEmbedding(nn.Module):
    """Exact AugmentedEmbedding (MoE patch embedding + probabilistic series global token)."""

    def __init__(self, seq_len, d_model, d_score, patch_len, stride, dropout, num_experts, k):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
        self.d_model = d_model
        self.series_value_embedding = nn.Linear(seq_len, d_model, bias=False)
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.gen1 = nn.Linear(d_model, d_model)
        self.gen2 = nn.Linear(d_model, d_score)
        self.gen3 = nn.Linear(d_model + d_score, d_model)
        self.gen4 = nn.Linear(d_model, d_model)
        self.position_embedding = _SEERPositionalEmbedding(d_model)
        self.cluster = _SEERMoECluster(patch_len, d_model, num_experts=num_experts, noisy_gating=True, k=k)
        self.dropout = nn.Dropout(p=dropout)

    def _augmented_patch_embedding(self, x):
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patch_num = x.shape[2]
        z = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        shared_embedding = self.value_embedding(z)
        moe_emb, l_imp = self.cluster(z.reshape(-1, self.patch_len))
        moe_emb = moe_emb.reshape(-1, patch_num, self.d_model)
        return moe_emb + self.position_embedding(z) + shared_embedding, l_imp

    def _augmented_series_embedding(self, x_enc, x_mark):
        series_emb = self.dropout(self.series_value_embedding(torch.cat([x_enc, x_mark.permute(0, 2, 1)], 1)))
        combined_mean = self.gen2(F.gelu(self.gen1(series_emb)))
        if self.training:
            ratio = F.softmax(combined_mean, dim=1).permute(0, 2, 1).reshape(-1, series_emb.size(1))
            indices = torch.multinomial(ratio, 1).view(series_emb.size(0), -1, 1).permute(0, 2, 1)
            combined_mean = torch.gather(combined_mean, 1, indices).repeat(1, series_emb.size(1), 1)
        else:
            weight = F.softmax(combined_mean, dim=1)
            combined_mean = torch.sum(combined_mean * weight, dim=1, keepdim=True).repeat(1, series_emb.size(1), 1)
        combined_cat = F.gelu(self.gen3(torch.cat([series_emb, combined_mean], -1)))
        series_global = self.gen4(combined_cat)[:, : x_enc.size(1), :]
        return series_global.reshape(-1, 1, series_global.size(-1))

    def forward(self, x_enc, x_mark):
        patch_emb, l_imp = self._augmented_patch_embedding(x_enc)
        series_emb = self._augmented_series_embedding(x_enc, x_mark)
        return torch.cat([series_emb, patch_emb], dim=1), l_imp


class _SEERFullAttention(nn.Module):
    def __init__(self, mask_flag=False, dropout=0.1):
        super().__init__()
        self.mask_flag = mask_flag
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, attn_mask=None):
        bsz, l_q, _, d_k = queries.shape
        scale = 1.0 / math.sqrt(d_k)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag:
            if attn_mask is None:
                attn_mask = torch.triu(torch.ones((bsz, 1, l_q, l_q), dtype=torch.bool, device=queries.device), diagonal=1)
            scores = scores.masked_fill(attn_mask, -math.inf)
        attn = self.dropout(torch.softmax(scale * scores, dim=-1))
        return torch.einsum("bhls,bshd->blhd", attn, values).contiguous()


class _SEEREncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, mask_flag=False, dropout=0.1):
        super().__init__()
        d_k = d_model // n_heads
        self.n_heads = n_heads
        self.q_proj = nn.Linear(d_model, d_k * n_heads)
        self.k_proj = nn.Linear(d_model, d_k * n_heads)
        self.v_proj = nn.Linear(d_model, d_k * n_heads)
        self.out_proj = nn.Linear(d_k * n_heads, d_model)
        self.inner = _SEERFullAttention(mask_flag=mask_flag, dropout=dropout)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        bsz, seq, _ = x.shape
        q = self.q_proj(x).view(bsz, seq, self.n_heads, -1)
        k = self.k_proj(x).view(bsz, seq, self.n_heads, -1)
        v = self.v_proj(x).view(bsz, seq, self.n_heads, -1)
        out = self.out_proj(self.inner(q, k, v).view(bsz, seq, -1))
        x = self.norm1(x + self.dropout(out))
        y = self.dropout(F.gelu(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class _SEEREncoder(nn.Module):
    def __init__(self, layers, norm_layer):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class SEERForecastModel(nn.Module):
    """SEER (ICML 2026): Augmented MoE Patch Embedding + Learnable Patch Scoring & Replacement."""

    def __init__(
        self,
        channels=7,
        lookback=96,
        horizon=96,
        patch_len=16,
        stride=8,
        d_model=256,
        d_ff=512,
        d_score=32,
        e_layers=1,
        n_heads=16,
        dropout=0.0,
        head_dropout=0.1,
        num_experts=8,
        k=2,
        scaling=0.5,
        score_threshold=0.5,
    ):
        super().__init__()
        self.mode = "seer"
        self.n_vars = channels
        self.lookback = lookback
        self.horizon = horizon
        self.patch_len = patch_len
        self.stride = stride
        self.scaling = scaling
        self.score_threshold = score_threshold
        self.mark_dim = 5 if channels == 21 else 4

        self.revin = _SEERRevIN(channels)
        self.patch_num = int((lookback - patch_len) / stride + 2)
        self.augmented_embedding = _SEERAugmentedEmbedding(
            lookback, d_model, d_score, patch_len, stride, dropout, num_experts, k
        )
        if score_threshold != 0:
            self.causal_encoder = _SEEREncoder(
                [_SEEREncoderLayer(d_model, n_heads, d_ff, mask_flag=True, dropout=dropout)],
                nn.LayerNorm(d_model),
            )
            self.linear_filter = nn.Sequential(nn.Linear(d_model, 1), nn.Sigmoid())
        self.full_encoder = _SEEREncoder(
            [_SEEREncoderLayer(d_model, n_heads, d_ff, mask_flag=False, dropout=dropout) for _ in range(e_layers)],
            nn.LayerNorm(d_model),
        )
        self.head_nf = int(d_model * scaling * (self.patch_num + 1))
        if scaling != 1:
            self.linear_projection = nn.Linear(d_model, int(d_model * scaling), bias=False)
        self.head = nn.Sequential(nn.Flatten(start_dim=-2), nn.Linear(self.head_nf, horizon), nn.Dropout(head_dropout))

    def _replaced_embedding(self, enc_out, score):
        mask_zero = score != 0
        inv = torch.zeros_like(score)
        inv[mask_zero] = (1.0 / score[mask_zero]).detach()
        raw_mask = (score * inv) * (score > self.score_threshold).float()
        raw_mask[:, 0] = 1.0
        series_token = enc_out[:, 0:1, :].expand(-1, self.patch_num + 1, -1)
        return enc_out * raw_mask.unsqueeze(-1) + series_token * (1.0 - raw_mask.unsqueeze(-1))

    def _fallback_mark(self, bsz, length, device, phase):
        marks = torch.zeros((bsz, length, self.mark_dim), device=device, dtype=torch.float32)
        if phase is not None:
            steps = torch.arange(length, device=device, dtype=torch.float32)[None, :]
            if self.n_vars == 21:
                total_min = phase.float()[:, None] * 60.0 + steps * 10.0
                marks[:, :, 0] = (total_min % 60.0) / 59.0 - 0.5
                marks[:, :, 1] = ((total_min // 60.0) % 24.0) / 23.0 - 0.5
            else:
                hours = (phase.float()[:, None] + steps) % 24.0
                marks[:, :, 0] = hours / 23.0 - 0.5
        return marks

    def forward(self, values, observed, phase=None, diagnostics=False, time_mark=None):
        bsz, length, _ = values.shape
        filled = locf_values(values, observed)
        x_mark = time_mark if time_mark is not None else self._fallback_mark(bsz, length, values.device, phase)
        with torch.autocast(values.device.type, enabled=False):
            x_in = self.revin(filled.float(), "norm")
            enc_out, l_imp = self.augmented_embedding(x_in.permute(0, 2, 1), x_mark.float())
            if self.score_threshold != 0:
                score = self.linear_filter(enc_out).squeeze(-1)
                enc_out = self._replaced_embedding(enc_out, score)
                enc_out = self.causal_encoder(enc_out)
            enc_out = self.full_encoder(enc_out)
            enc_out = enc_out.reshape(bsz, self.n_vars, enc_out.shape[-2], enc_out.shape[-1])
            if self.scaling != 1:
                enc_out = self.linear_projection(enc_out)
            dec_out = self.head(enc_out).permute(0, 2, 1)
            out = self.revin(dec_out, "denorm").to(values.dtype)
        return out, enc_out, l_imp

    def objective(self, values, observed, clean, phase, target, consistency_weight=0.0,
                  clean_obs=None, target_mask=None, time_mark=None):
        pred, _, l_imp = self(values, observed, phase, time_mark=time_mark)
        return masked_mse_loss(pred, target, target_mask) + l_imp.float()
