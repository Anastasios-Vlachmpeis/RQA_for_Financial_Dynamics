"""Core differentiable β-divergence recurrence plot layer.

Replaces discrete (m, τ) with a non-negative lag bank w_ℓ, hard thresholding with a
scale-consistent soft sigmoid σ((ε − D̂)/T), and optionally fixed boxcar lookback W
with learned exponential recency decay g_i = exp(−λ · age_i) (Method B).
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

_LN2 = math.log(2.0)


def beta_divergence(x: torch.Tensor, y: torch.Tensor, beta: torch.Tensor,
                    sing_eps: float = 1e-2) -> torch.Tensor:
    """Element-wise directional β-divergence d_β(x | y) for strictly positive x, y.

    Smooth in x, y and β everywhere, including the removable singularities β = 0
    (Itakura-Saito) and β = 1 (generalized KL), using a 4th-order Taylor patch and
    double-where masking so autograd never produces NaN gradients.
    """
    x = x.clamp_min(1e-12)
    y = y.clamp_min(1e-12)
    r = x / y
    ell = torch.log(r)

    near_0 = beta.abs() < sing_eps
    delta = beta - 1.0
    near_1 = delta.abs() < sing_eps
    has_0 = bool(near_0.any())
    has_1 = bool(near_1.any())

    if not has_0 and not has_1:
        phi = (torch.exp(beta * ell) - 1.0 - beta * (r - 1.0)) / (beta * (beta - 1.0))
    else:
        # Safe beta for general branch so backward through torch.where never divides by 0.
        beta_safe = torch.where(near_0 | near_1, torch.full_like(beta, 2.0), beta)
        phi = (torch.exp(beta_safe * ell) - 1.0 - beta_safe * (r - 1.0)) / (beta_safe * (beta_safe - 1.0))
        ell2 = ell * ell
        ell3 = ell2 * ell
        ell4 = ell2 * ell2
        ell5 = ell4 * ell
        if has_0:
            b0 = torch.where(near_0, beta, torch.zeros_like(beta))
            phi_0 = ((r - 1.0 - ell)
                     - 0.5 * b0 * ell2
                     - (1.0 / 6.0) * (b0 * b0) * ell3
                     - (1.0 / 24.0) * (b0 ** 3) * ell4
                     - (1.0 / 120.0) * (b0 ** 4) * ell5) / (1.0 - b0)
            phi = torch.where(near_0, phi_0, phi)
        if has_1:
            d1 = torch.where(near_1, delta, torch.zeros_like(delta))
            phi_1 = ((r * ell - r + 1.0)
                     + r * (0.5 * d1 * ell2
                            + (1.0 / 6.0) * (d1 * d1) * ell3
                            + (1.0 / 24.0) * (d1 ** 3) * ell4
                            + (1.0 / 120.0) * (d1 ** 4) * ell5)) / (1.0 + d1)
            phi = torch.where(near_1, phi_1, phi)

    scale = torch.exp(beta * torch.log(y))
    return (scale * phi).clamp_min(0.0)


def _inv_sigmoid_bounded(val: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    p = ((val - lo) / (hi - lo)).clamp(1e-4, 1.0 - 1e-4)
    return torch.log(p / (1.0 - p))


class DifferentiableBetaRP(nn.Module):
    """Differentiable β-RP layer mapping positive windows (B, W) -> soft RPs (B, C, N, N).

    Here N = W - max_lag is the number of embedded states (state N - 1 is the most recent day).
    """

    def __init__(
        self,
        window: int = 126,
        max_lag: int = 22,
        n_channels: int = 1,
        beta_init: float | tuple[float, ...] = 2.0,
        beta_bounds: tuple[float, float] = (-0.5, 6.0),
        learn_beta: bool = True,
        learn_lags: bool = True,
        lag_init: str = 'fixed',
        fixed_lags: tuple[int, ...] = (0, 1, 2, 3),
        eps_init: float = -1.28,
        temperature: float = 0.35,
        ste: bool = False,
        use_decay: bool = False,
        half_life_init: float = 30.0,
        half_life_bounds: tuple[float, float] = (5.0, 252.0),
        log_eps: float = 1e-6,
    ):
        super().__init__()
        if window <= max_lag + 2:
            raise ValueError(f'window ({window}) must exceed max_lag + 2 ({max_lag + 2})')
        if any(lag < 0 or lag > max_lag for lag in fixed_lags):
            raise ValueError(f'fixed_lags {fixed_lags} out of range [0, {max_lag}]')

        self.window = window
        self.max_lag = max_lag
        self.n_states = window - max_lag
        self.n_channels = n_channels
        self.beta_bounds = beta_bounds
        self.learn_beta = learn_beta
        self.learn_lags = learn_lags
        self.temperature = temperature
        self.ste = ste
        self.use_decay = use_decay
        self.half_life_bounds = half_life_bounds
        self.log_eps = log_eps

        # β parameterization
        if isinstance(beta_init, (int, float)):
            b_init = torch.full((n_channels,), float(beta_init))
        else:
            if len(beta_init) != n_channels:
                raise ValueError(f'len(beta_init)={len(beta_init)} != n_channels={n_channels}')
            b_init = torch.tensor(beta_init, dtype=torch.float32)

        if learn_beta:
            self.gamma = nn.Parameter(_inv_sigmoid_bounded(b_init, *beta_bounds))
        else:
            self.register_buffer('beta_fixed', b_init)

        # Lag bank weights w_ℓ >= 0, sum_ℓ w_ℓ = 1
        if learn_lags:
            alpha0 = torch.zeros(n_channels, max_lag + 1)
            if lag_init == 'fixed':
                for lag in fixed_lags:
                    alpha0[:, lag] = 1.0
            elif lag_init != 'uniform':
                raise ValueError(f"lag_init must be 'fixed' or 'uniform', got {lag_init!r}")
            self.alpha = nn.Parameter(alpha0)
        else:
            w_fixed = torch.zeros(n_channels, max_lag + 1)
            for lag in fixed_lags:
                w_fixed[:, lag] = 1.0 / len(fixed_lags)
            self.register_buffer('w_fixed', w_fixed)

        # Threshold in standardized log-distance units (approx -1.28 ≈ 10% quantile for normal)
        self.epsilon = nn.Parameter(torch.full((n_channels,), float(eps_init)))

        # Method B: learned exponential recency decay g_i = exp(-λ · age_i), λ = ln(2) / half_life
        if use_decay:
            hl0 = torch.full((n_channels,), float(half_life_init))
            self.hl_logit = nn.Parameter(_inv_sigmoid_bounded(hl0, *half_life_bounds))

        # Static masks
        n = self.n_states
        self.register_buffer('offdiag', (~torch.eye(n, dtype=torch.bool)).float())
        self.register_buffer('ages', torch.arange(n - 1, -1, -1, dtype=torch.float32))

    @property
    def beta(self) -> torch.Tensor:
        if not self.learn_beta:
            return self.beta_fixed
        lo, hi = self.beta_bounds
        return lo + (hi - lo) * torch.sigmoid(self.gamma)

    @property
    def lag_weights(self) -> torch.Tensor:
        if not self.learn_lags:
            return self.w_fixed
        return F.softmax(self.alpha, dim=-1)

    @property
    def half_life(self) -> torch.Tensor | None:
        if not self.use_decay:
            return None
        lo, hi = self.half_life_bounds
        return lo + (hi - lo) * torch.sigmoid(self.hl_logit)

    def decay_mask(self) -> torch.Tensor:
        """Return (1, C, N, N) recency mask M_ij = g_i g_j (ones if use_decay=False)."""
        if not self.use_decay:
            return torch.ones(1, self.n_channels, self.n_states, self.n_states,
                              device=self.ages.device, dtype=self.ages.dtype)
        lam = _LN2 / self.half_life[:, None]            # (C, 1)
        g = torch.exp(-lam * self.ages[None, :])        # (C, N), today g[N-1] = 1
        return (g[:, :, None] * g[:, None, :]).unsqueeze(0)

    def lag_entropy_loss(self) -> torch.Tensor:
        """Optional entropy penalty H(w) to encourage sparse lag selection."""
        w = self.lag_weights.clamp_min(1e-12)
        return -(w * torch.log(w)).sum(dim=-1).mean()

    def distance_matrix(self, win: torch.Tensor) -> torch.Tensor:
        """Weighted directional β-divergence D_{b,c,i,j} of shape (B, C, N, N)."""
        # Median scale normalization: valid by degree-β homogeneity, avoids overflow at large β
        med = win.median(dim=1, keepdim=True).values.detach().clamp_min(1e-12)
        x = (win / med).clamp_min(1e-12)                # (B, W)

        # Lag-0 pairwise matrix P_{b,c,t,s} = d_β(x_{b,t} | x_{b,s}), shape (B, C, W, W)
        if not self.learn_beta and bool((self.beta_fixed == 2.0).all()):
            diff = x[:, None, :, None] - x[:, None, None, :]
            P = (0.5 * diff * diff).expand(-1, self.n_channels, -1, -1)
        else:
            beta_4d = self.beta.view(1, self.n_channels, 1, 1)
            P = beta_divergence(x[:, None, :, None], x[:, None, None, :], beta_4d)

        # Sum Σ_{ℓ=0}^L w_{c,ℓ} P_{b,c,L+i-ℓ,L+j-ℓ} along the (L+1) diagonal shifts only — O(L) FLOPs
        # Zero-copy view of shape (B, C, L+1, N, N) where k = L - ℓ indexes P[..., i+k, j+k]
        P = P.contiguous()
        B, C, W, _ = P.shape
        sB, sC, sH, sW = P.stride()
        diag_view = P.as_strided(
            size=(B, C, self.max_lag + 1, self.n_states, self.n_states),
            stride=(sB, sC, sH + sW, sH, sW),
        )
        w_rev = torch.flip(self.lag_weights, dims=(-1,))  # (C, L+1), index k -> lag L - k
        return torch.einsum('bclij,cl->bcij', diag_view, w_rev)

    def forward(self, win: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (soft_rp, mask) both of shape (B, C, N, N).

        soft_rp is weighted by mask when use_decay=True; mask is also returned so
        downstream masked pooling stays scale-invariant as half_life changes.
        """
        D = self.distance_matrix(win)                   # (B, C, N, N)
        logD = torch.log(D + self.log_eps)

        mask = self.decay_mask()                        # (1, C, N, N)
        w_off = mask * self.offdiag[None, None, :, :]   # exclude zero main diagonal from stats
        w_sum = w_off.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)

        mu = (w_off * logD).sum(dim=(-2, -1), keepdim=True) / w_sum
        var = (w_off * (logD - mu) ** 2).sum(dim=(-2, -1), keepdim=True) / w_sum
        D_hat = (logD - mu) / torch.sqrt(var + 1e-6)

        eps_4d = self.epsilon.view(1, self.n_channels, 1, 1)
        R_soft = torch.sigmoid((eps_4d - D_hat) / self.temperature)

        if self.ste:
            R_hard = (D_hat <= eps_4d).to(R_soft.dtype)
            R = R_hard + (R_soft - R_soft.detach())
        else:
            R = R_soft

        if self.use_decay:
            R = R * mask
        return R, mask

    @torch.no_grad()
    def summary(self) -> dict:
        w = self.lag_weights.detach().cpu().numpy()
        out = {
            'beta': self.beta.detach().cpu().tolist(),
            'epsilon': self.epsilon.detach().cpu().tolist(),
            'lag_weights': w.tolist(),
            'top_lags': [w[c].argsort()[::-1][:5].tolist() for c in range(self.n_channels)],
        }
        if self.use_decay:
            hl = self.half_life.detach().cpu().tolist()
            out['half_life'] = hl
            out['w_eff'] = [h / _LN2 for h in hl]
        return out
