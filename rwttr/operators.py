"""Reliability-weighted local ridge tokenization."""

import math

import torch
from torch import nn
from torch.nn import functional as F


RIDGE_SCALE = 1.0001


def locf_values(values, observed):
    """Causal last-observation-carried-forward fill over [batch, time, channel]."""
    ticks = torch.arange(1, values.shape[1] + 1, device=values.device)[None, :, None]
    positions = torch.where(observed, ticks, 0).cummax(dim=1).values
    return torch.cat((torch.zeros_like(values[:, :1]), values), dim=1).gather(1, positions)


@torch.jit.script
def _causal_scan(values, observed, slope, threshold, intercept):
    """Causal robust scan comparing each observation to both the carrier and previous observation."""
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
        innovation = delta_abs / (scale + 1e-5)
        weight = torch.sigmoid(intercept - slope[:, step] * (innovation - threshold).relu())
        gain = torch.where(present, weight, torch.zeros_like(weight))
        carrier = carrier + gain * delta_carrier
        # Update running residual scale only after scoring this step; block gradients through it.
        residual = delta_abs.detach()
        capped = torch.minimum(residual, 3.0 * scale)
        variance = (variance + 0.05 * gain.detach() * (capped.square() - variance)).clamp_min(0.01)
        last_obs = torch.where(present, reading, last_obs)
        prev_present = present
        carried.append(carrier)
        weights.append(weight)
        innovations.append(innovation)
    return torch.stack(carried, 1), torch.stack(weights, 1), torch.stack(innovations, 1)


@torch.jit.script
def _causal_scan_first_valid(values, observed, slope, threshold, intercept):
    """Causal robust scan initializing carrier and weight=1 on the first observed step per channel."""
    carrier = torch.zeros_like(values[:, 0])
    variance = torch.ones_like(carrier)
    last_obs = torch.zeros_like(carrier)
    prev_present = torch.zeros_like(observed[:, 0])
    seen_any = torch.zeros_like(observed[:, 0])
    carried = torch.jit.annotate(list[torch.Tensor], [])
    weights = torch.jit.annotate(list[torch.Tensor], [])
    innovations = torch.jit.annotate(list[torch.Tensor], [])
    for step in range(values.shape[1]):
        present = observed[:, step]
        first_valid = present & (~seen_any)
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
        innovation = delta_abs / (scale + 1e-5)
        weight_std = torch.sigmoid(intercept - slope[:, step] * (innovation - threshold).relu())
        weight = torch.where(first_valid, torch.ones_like(weight_std), weight_std)
        gain = torch.where(present, weight, torch.zeros_like(weight))
        carrier = torch.where(first_valid, reading, carrier + gain * delta_carrier)
        residual = delta_abs.detach()
        capped = torch.minimum(residual, 3.0 * scale)
        upd_var = gain.detach() * (~first_valid).to(gain.dtype)
        variance = (variance + 0.05 * upd_var * (capped.square() - variance)).clamp_min(0.01)
        last_obs = torch.where(present, reading, last_obs)
        prev_present = present
        seen_any = seen_any | present
        carried.append(carrier)
        weights.append(weight)
        innovations.append(innovation)
    return torch.stack(carried, 1), torch.stack(weights, 1), torch.stack(innovations, 1)


def _init_smooth_keys(keys_linear, key_position, patch, width, weight_std=0.10):
    """Initialize zero-bias keys and smooth temporally correlated positions (exp(-|t-s|/4))."""
    target_row_norm = (width ** 0.5) * 0.2
    with torch.no_grad():
        keys_linear.bias.zero_()
        nn.init.normal_(keys_linear.weight, std=weight_std)
        device = key_position.device
        idx = torch.arange(patch, device=device, dtype=torch.float32)
        cov = torch.exp(-(idx[:, None] - idx[None, :]).abs() / 4.0)
        chol = torch.linalg.cholesky(cov)
        if width >= patch:
            q_mat, _ = torch.linalg.qr(torch.randn(width, patch, device=device))
            basis = chol @ q_mat.T
        else:
            basis = chol @ torch.randn(patch, width, device=device) / (width ** 0.5)
        key_position.copy_(basis * target_row_norm)


class ReliabilityGate(nn.Module):
    def __init__(self, eta0=0.5, missing_floor=0.0, gate_mode="confirmed", cudagraph_scan=False, init_mode="zero"):
        super().__init__()
        if not 0 <= missing_floor <= eta0 <= 1:
            raise ValueError("Require 0 <= missing_floor <= eta0 <= 1.")
        if gate_mode not in {"confirmed", "confirmed_locf", "decay_only"}:
            raise ValueError(f"Unknown gate_mode {gate_mode}")
        if init_mode not in {"zero", "first_valid"}:
            raise ValueError(f"Unknown init_mode {init_mode}")
        self.eta0 = eta0
        self.missing_floor = missing_floor
        self.gate_mode = gate_mode
        self.init_mode = init_mode
        self.cudagraph_scan = cudagraph_scan
        self._scan_graphs = {}
        self.intercept = nn.Parameter(torch.tensor(3.0))
        # Parameters: (alpha1, alpha2, decay, threshold); spread=1, recovery boost isolated to t_rec.
        initial = torch.tensor([2.0, 3.0, 0.25, 2.5])
        self.raw = nn.Parameter(torch.expm1(initial).log())

    def _run_scan(self, values, observed, slope, threshold, intercept):
        scan_fn = _causal_scan_first_valid if self.init_mode == "first_valid" else _causal_scan
        if (
            self.cudagraph_scan
            and not self.training
            and values.is_cuda
            and not torch.is_grad_enabled()
        ):
            key = (self.init_mode, tuple(values.shape), str(values.device))
            entry = self._scan_graphs.get(key)
            val_c = values.contiguous()
            obs_c = observed.to(torch.bool).contiguous()
            slope_c = slope.contiguous()
            if entry is None:
                buf_v = val_c.clone()
                buf_o = obs_c.clone()
                buf_s = slope_c.clone()
                buf_thr = threshold.detach().clone()
                buf_itc = intercept.detach().clone()
                stream = torch.cuda.Stream(device=values.device)
                stream.wait_stream(torch.cuda.current_stream(device=values.device))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        scan_fn(buf_v, buf_o, buf_s, buf_thr, buf_itc)
                torch.cuda.current_stream(device=values.device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out_c, out_w, out_i = scan_fn(buf_v, buf_o, buf_s, buf_thr, buf_itc)
                entry = (graph, buf_v, buf_o, buf_s, buf_thr, buf_itc, out_c, out_w, out_i)
                self._scan_graphs[key] = entry
            graph, buf_v, buf_o, buf_s, buf_thr, buf_itc, out_c, out_w, out_i = entry
            buf_v.copy_(val_c)
            buf_o.copy_(obs_c)
            buf_s.copy_(slope_c)
            buf_thr.copy_(threshold.detach())
            buf_itc.copy_(intercept.detach())
            graph.replay()
            return out_c.clone(), out_w.clone(), out_i.clone()
        return scan_fn(values, observed, slope, threshold, intercept)

    def forward(self, values, observed):
        with torch.autocast(values.device.type, enabled=False):
            values = values.float()
            alpha1, alpha2, decay, threshold = F.softplus(self.raw.float()).unbind()
            ticks = torch.arange(1, values.shape[1] + 1, device=values.device)[None, :, None]
            last_seen = torch.where(observed, ticks, 0).cummax(dim=1).values
            missing_age = ticks - last_seen
            missing_weight = self.missing_floor + (self.eta0 - self.missing_floor) * (
                -decay * missing_age
            ).exp()
            if self.gate_mode == "decay_only":
                carrier = locf_values(values, observed)
                weights = torch.where(observed, torch.ones_like(values), missing_weight)
                return carrier, weights, carrier, torch.zeros_like(values)

            prev_missing = F.pad(missing_age[:, :-1], (0, 0, 1, 0))
            recovery = observed & (prev_missing > 0)
            slope = alpha1 + alpha2 * recovery.float()
            carrier, observed_weight, innovation = self._run_scan(
                values, observed, slope, threshold, self.intercept.float()
            )
            fill = locf_values(values, observed) if self.gate_mode == "confirmed_locf" else carrier
            filled = torch.where(observed, values, fill)
            weights = torch.where(observed, observed_weight, missing_weight)
        return filled, weights, carrier, innovation


def ridge_update(keys, targets, weights, diagonal, anchor, method, diagnostics=False, scalar_alpha=None):
    """Solve for a patch, using one matrix factorization for all target heads."""
    with torch.autocast(keys.device.type, enabled=False):
        keys, targets, weights = keys.float(), targets.float(), weights.float()
        diagonal, anchor = diagonal.float(), anchor.float()
        residual = targets - keys @ anchor
        inverse_root = diagonal.rsqrt()[:, None]
        if method in {"first", "learnable_scalar"} or diagnostics:
            grad_term = inverse_root * (keys.transpose(-1, -2) @ (weights[..., None] * residual))
            first = grad_term / RIDGE_SCALE
        if method in {"full", "diag_dual"} or diagnostics:
            # Zero-weight rows are valid even in a fully masked patch. Avoid
            # an undefined sqrt derivative on those rows.
            positive = weights > 0
            root = torch.where(positive, torch.where(positive, weights, 1).sqrt(), 0)[..., None]
            design = root * keys * inverse_root.transpose(-1, -2)
        if method == "full" or diagnostics:
            gram = design @ design.transpose(-1, -2)
            eye = torch.eye(keys.shape[-2], device=keys.device)
            solution = torch.linalg.solve(gram + RIDGE_SCALE * eye, root * residual)
            full = design.transpose(-1, -2) @ solution
        if method == "first":
            delta = first
        elif method == "learnable_scalar":
            if scalar_alpha is None:
                raise ValueError("scalar_alpha is required when method='learnable_scalar'.")
            delta = grad_term * scalar_alpha.float()
        elif method == "diag_dual":
            diag_a = design.square().sum(dim=-1, keepdim=True) + RIDGE_SCALE
            delta = design.transpose(-1, -2) @ ((root * residual) / diag_a)
        else:
            delta = full
        metrics = None
        if diagnostics:
            spectral = torch.linalg.eigvalsh(gram)[..., -1].clamp_min(0) / RIDGE_SCALE
            error = (first - full).square().sum(dim=(-1, -2)).sqrt()
            metrics = torch.stack((spectral, error), dim=-1)
        return anchor + inverse_root * delta, metrics


def _anchored_fast_solve(keys, targets, weights, diagonal, anchor, valid, ema, method, scalar_alpha=None):
    """Batched single-call linear solve(A, I) followed by causal EMA anchor updates."""
    with torch.autocast(keys.device.type, enabled=False):
        keys, targets, weights = keys.float(), targets.float(), weights.float()
        diagonal, anchor = diagonal.float(), anchor.float()
        inverse_root = diagonal.rsqrt()[:, None]
        positive = weights > 0
        root = torch.where(positive, torch.where(positive, weights, 1).sqrt(), 0)[..., None]
        design = root * keys * inverse_root.transpose(-1, -2)
        use_ema = isinstance(ema, torch.Tensor) or bool(ema)
        if isinstance(ema, torch.Tensor):
            ema = ema.float()
        if method in {"first", "learnable_scalar"}:
            if method == "learnable_scalar":
                if scalar_alpha is None:
                    raise ValueError("scalar_alpha is required when method='learnable_scalar'.")
                alpha = scalar_alpha.float()
            coefficients = []
            for index in range(keys.shape[2]):
                residual = targets[:, :, index] - keys[:, :, index] @ anchor
                step_term = inverse_root * (
                    keys[:, :, index].transpose(-1, -2) @ (weights[:, :, index].unsqueeze(-1) * residual)
                )
                delta = step_term / RIDGE_SCALE if method == "first" else step_term * alpha
                coefficient = anchor + inverse_root * delta
                coefficients.append(coefficient)
                if use_ema:
                    anchor = torch.where(
                        valid[:, :, index, None, None],
                        anchor + ema * (coefficient - anchor),
                        anchor,
                    )
            return torch.stack(coefficients, dim=2)
        if method == "diag_dual":
            diag_a = design.square().sum(dim=-1, keepdim=True) + RIDGE_SCALE
            coefficients = []
            for index in range(keys.shape[2]):
                residual = targets[:, :, index] - keys[:, :, index] @ anchor
                solution = (root[:, :, index] * residual) / diag_a[:, :, index]
                delta = design[:, :, index].transpose(-1, -2) @ solution
                coefficient = anchor + inverse_root * delta
                coefficients.append(coefficient)
                if use_ema:
                    anchor = torch.where(
                        valid[:, :, index, None, None],
                        anchor + ema * (coefficient - anchor),
                        anchor,
                    )
            return torch.stack(coefficients, dim=2)
        gram = design @ design.transpose(-1, -2)
        eye = torch.eye(keys.shape[-2], device=keys.device).expand_as(gram)
        a_inv = torch.linalg.solve(gram + RIDGE_SCALE * eye, eye)
        coefficients = []
        for index in range(keys.shape[2]):
            residual = targets[:, :, index] - keys[:, :, index] @ anchor
            solution = a_inv[:, :, index] @ (root[:, :, index] * residual)
            delta = design[:, :, index].transpose(-1, -2) @ solution
            coefficient = anchor + inverse_root * delta
            coefficients.append(coefficient)
            if use_ema:
                anchor = torch.where(
                    valid[:, :, index, None, None],
                    anchor + ema * (coefficient - anchor),
                    anchor,
                )
        return torch.stack(coefficients, dim=2)


def _kalman_anchored_solve(keys, targets, weights, diagonal, anchor, valid, prior_mode,
                           proc_noise=None, diagnostics=False):
    """Exact FP32 diagonal-precision Kalman posterior / dynamic recursion across patches."""
    with torch.autocast(keys.device.type, enabled=False):
        keys, targets, weights = keys.float(), targets.float(), weights.float()
        diagonal, anchor = diagonal.float(), anchor.float()
        batch, channels, n_patches, patch, width = keys.shape
        prec = (RIDGE_SCALE * diagonal).view(1, 1, width).expand(batch, channels, width)
        positive = weights > 0
        root = torch.where(positive, torch.where(positive, weights, 1.0).sqrt(), 0.0)[..., None]
        eye = torch.eye(patch, device=keys.device, dtype=torch.float32)
        if prior_mode == "kalman_dyn":
            if proc_noise is None:
                raise ValueError("proc_noise is required when prior_mode='kalman_dyn'.")
            q_vec = proc_noise.float().view(1, 1, width)
        else:
            q_vec = None

        coefficients = []
        measures = [] if diagnostics else None
        for index in range(n_patches):
            inv_sqrt_prec = prec.rsqrt()  # (B, C, d)
            k_p = keys[:, :, index]  # (B, C, P, d)
            t_p = targets[:, :, index]  # (B, C, P, H)
            w_p = weights[:, :, index]  # (B, C, P)
            root_p = root[:, :, index]  # (B, C, P, 1)
            k_tilde = root_p * k_p * inv_sqrt_prec.unsqueeze(-2)
            rhs = root_p * (t_p - k_p @ anchor)
            gram = k_tilde @ k_tilde.transpose(-1, -2)
            solution = torch.linalg.solve(gram + eye, rhs)
            delta = k_tilde.transpose(-1, -2) @ solution
            coefficient = anchor + inv_sqrt_prec.unsqueeze(-1) * delta
            coefficients.append(coefficient)
            if diagnostics:
                spectral = torch.linalg.eigvalsh(gram)[..., -1].clamp_min(0.0)
                first_delta = k_tilde.transpose(-1, -2) @ rhs
                error = (first_delta - delta).square().sum(dim=(-1, -2)).sqrt()
                measures.append(torch.stack((spectral, error), dim=-1))

            v_mask = valid[:, :, index]
            info = (w_p.unsqueeze(-1) * k_p.square()).sum(dim=-2)
            prec_post = prec + info
            if q_vec is not None:
                prec_next = prec_post / (1.0 + q_vec * prec_post)
            else:
                prec_next = prec_post
            prec = torch.where(v_mask.unsqueeze(-1), prec_next, prec)
            anchor = torch.where(v_mask[..., None, None], coefficient, anchor)

        return (
            torch.stack(coefficients, dim=2),
            torch.stack(measures, dim=2) if diagnostics else None,
        )


class RidgeTokenizer(nn.Module):
    def __init__(
        self,
        patch=16,
        width=128,
        heads=4,
        mode="full",
        ema=0.25,
        missing_floor=0.0,
        anchored=None,
        gate_mode="confirmed",
        key_init="smooth_pos",
        fast_solve=False,
        cudagraph_scan=False,
        eta0=0.5,
        use_phase_init=True,
        prior_mode="ema",
        init_mode="zero",
    ):
        super().__init__()
        if mode not in {"full", "first", "vanilla", "hard", "learnable_scalar", "diag_dual"}:
            raise ValueError(f"Unknown tokenizer mode {mode}")
        if key_init not in {"smooth_pos", "default"}:
            raise ValueError(f"Unknown key_init {key_init}")
        if prior_mode not in {"ema", "kalman_static", "kalman_dyn", "learnable_beta"}:
            raise ValueError(f"Unknown prior_mode {prior_mode}")
        self.patch, self.width, self.heads = patch, width, heads
        self.mode, self.ema = mode, ema
        self.prior_mode = prior_mode
        self.init_mode = init_mode
        anchored_modes = {"full", "first", "learnable_scalar", "diag_dual"}
        self.use_anchor = (mode in anchored_modes) if anchored is None else bool(anchored)
        self.use_phase_init = bool(use_phase_init)
        self.fast_solve = fast_solve
        self.keys = nn.Linear(1, width)
        self.targets = nn.Linear(1, heads)
        self.key_position = nn.Parameter(torch.empty(patch, width))
        self.target_position = nn.Parameter(torch.empty(patch, heads))
        if key_init == "smooth_pos":
            _init_smooth_keys(self.keys, self.key_position, patch, width, weight_std=0.10)
        else:
            nn.init.normal_(self.key_position, std=0.2)
        nn.init.normal_(self.target_position, std=0.2)
        self.output = nn.Linear(width * heads, width)
        self.raw_diagonal = nn.Parameter(torch.zeros(width))
        use_gate = mode in anchored_modes and gate_mode != "none"
        self.gate = (
            ReliabilityGate(
                eta0=eta0,
                missing_floor=missing_floor,
                gate_mode=gate_mode,
                cudagraph_scan=cudagraph_scan,
                init_mode=init_mode,
            )
            if use_gate
            else None
        )
        self.initial = nn.Embedding(24, width * heads) if (self.use_anchor and self.use_phase_init) else None
        if self.initial is not None:
            nn.init.zeros_(self.initial.weight)
        self.raw_scalar = (
            nn.Parameter(torch.full((heads,), math.log(math.expm1(0.15))))
            if mode == "learnable_scalar"
            else None
        )
        if prior_mode == "kalman_dyn":
            d_init = math.log(2.0) + 1e-3
            q_target = 0.25 / (RIDGE_SCALE * d_init)
            init_rho_q = math.log(math.expm1(q_target - 1e-4))
            self.raw_proc_noise = nn.Parameter(torch.full((width,), init_rho_q))
        else:
            self.raw_proc_noise = None
        if prior_mode == "learnable_beta":
            self.raw_ema = nn.Parameter(torch.tensor(math.log(0.25 / 0.75)))
        else:
            self.raw_ema = None

    @property
    def anchored(self):
        return self.use_anchor

    def forward(self, values, observed, phase, clean=False, diagnostics=False):
        batch, length, channels = values.shape
        if length % self.patch:
            raise ValueError("Lookback must be divisible by patch length.")
        if clean:
            filled, weights = values, torch.ones_like(values)
        elif self.gate is not None:
            filled, weights, _, _ = self.gate(values, observed)
        else:
            filled = locf_values(values, observed)
            weights = observed.float() if self.mode == "hard" else torch.ones_like(values)
        patches = filled.transpose(1, 2).reshape(batch, channels, -1, self.patch)
        weights = weights.transpose(1, 2).reshape_as(patches)
        keys = self.keys(patches[..., None])
        keys = F.normalize(keys.float() + self.key_position.float(), dim=-1)
        targets = self.targets(patches[..., None]) + self.target_position
        diagonal = F.softplus(self.raw_diagonal.float()) + 1e-3
        method = self.mode if self.mode in {"first", "learnable_scalar", "diag_dual"} else "full"
        scalar_alpha = F.softplus(self.raw_scalar.float()) if self.raw_scalar is not None else None
        if self.use_anchor:
            if self.initial is not None:
                anchor = self.initial(phase).reshape(batch, 1, self.width, self.heads)
            else:
                anchor = keys.new_zeros((batch, 1, self.width, self.heads))
            valid = observed.transpose(1, 2).reshape_as(patches).any(-1)
            if self.prior_mode in {"kalman_static", "kalman_dyn"}:
                proc_noise = (
                    F.softplus(self.raw_proc_noise.float()) + 1e-4
                    if self.raw_proc_noise is not None
                    else None
                )
                coefficients, measures = _kalman_anchored_solve(
                    keys, targets, weights, diagonal, anchor, valid,
                    self.prior_mode, proc_noise=proc_noise, diagnostics=diagnostics,
                )
            else:
                ema_eff = (
                    torch.sigmoid(self.raw_ema.float())
                    if self.raw_ema is not None
                    else self.ema
                )
                use_ema = isinstance(ema_eff, torch.Tensor) or bool(ema_eff)
                if self.fast_solve and not diagnostics:
                    coefficients = _anchored_fast_solve(
                        keys, targets, weights, diagonal, anchor, valid, ema_eff, method,
                        scalar_alpha=scalar_alpha,
                    )
                    measures = None
                else:
                    coefficients, measures = [], []
                    for index in range(patches.shape[2]):
                        coefficient, metric = ridge_update(
                            keys[:, :, index], targets[:, :, index], weights[:, :, index],
                            diagonal, anchor, method, diagnostics, scalar_alpha=scalar_alpha,
                        )
                        coefficients.append(coefficient)
                        if diagnostics:
                            measures.append(metric)
                        if use_ema:
                            anchor = torch.where(
                                valid[:, :, index, None, None],
                                anchor + ema_eff * (coefficient - anchor),
                                anchor,
                            )
                    coefficients = torch.stack(coefficients, dim=2)
                    measures = torch.stack(measures, dim=2) if diagnostics else None
        else:
            anchor = keys.new_zeros((self.width, self.heads))
            coefficients, measures = ridge_update(
                keys, targets, weights, diagonal, anchor, method,
                diagnostics=diagnostics, scalar_alpha=scalar_alpha,
            )
        return self.output(coefficients.flatten(-2).to(targets.dtype)), measures
