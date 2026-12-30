"""Matched 2 × 3 factorial models: {Fixed W, Decay B} × {Raw series, Euclidean β=2 RP, Learned β-RP}.

All models output a zero-initialized bounded residual added to the HAR log-variance prediction,
so before training every arm equals HAR exactly and any shift comes strictly from the input arm.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from learned_beta_plots.layer import DifferentiableBetaRP, _inv_sigmoid_bounded

_LN2 = math.log(2.0)


def qlike_loss(log_pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Patton (2011) QLIKE loss for positive conditional variance forecasts."""
    f = torch.exp(log_pred.clamp(-20.0, 20.0))
    r = y / f
    return (r - torch.log(r) - 1.0).mean()


class DiffRPHARNet(nn.Module):
    """Differentiable β-RP (or fixed-β=2 Euclidean RP) + 2D CNN residual on top of HAR."""

    def __init__(self, rp_layer: DifferentiableBetaRP, hidden: int = 16, max_delta: float = 2.0):
        super().__init__()
        self.rp = rp_layer
        self.max_delta = max_delta
        c_in = rp_layer.n_channels
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(hidden, hidden * 2, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        # Concatenate masked global average + 2x2 adaptive pool (4 spatial quadrants) -> 5 * 2 * hidden
        self.head = nn.Linear(hidden * 2 * 5, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, win: torch.Tensor, har_log_pred: torch.Tensor) -> torch.Tensor:
        rp, mask = self.rp(win)                                 # (B, C, N, N)
        feat = self.conv(rp)                                    # (B, 2H, N', N')

        # Downsample recency mask to match feature map so pooling stays scale-invariant wrt half_life
        m_avg = mask.mean(dim=1, keepdim=True)                  # (1, 1, N, N)
        m_down = F.interpolate(m_avg, size=feat.shape[-2:], mode='bilinear', align_corners=False)
        w_sum = m_down.sum(dim=(-2, -1)).clamp_min(1e-6)        # (1, 1)
        g_pool = (feat * m_down).sum(dim=(-2, -1)) / w_sum      # (B, 2H)
        q_pool = F.adaptive_avg_pool2d(feat * m_down, (2, 2)).flatten(1)  # (B, 8H)

        raw_delta = self.head(torch.cat([g_pool, q_pool], dim=1)).squeeze(-1)
        delta = self.max_delta * torch.tanh(raw_delta)
        return har_log_pred + delta


class RawHARNet(nn.Module):
    """Matched 1D CNN on log(win / med) with optional Method B exponential decay, residual on HAR."""

    def __init__(
        self,
        window: int = 126,
        hidden: int = 16,
        use_decay: bool = False,
        half_life_init: float = 30.0,
        half_life_bounds: tuple[float, float] = (5.0, 252.0),
        max_delta: float = 2.0,
    ):
        super().__init__()
        self.window = window
        self.use_decay = use_decay
        self.half_life_bounds = half_life_bounds
        self.max_delta = max_delta

        if use_decay:
            hl0 = torch.tensor([float(half_life_init)])
            self.hl_logit = nn.Parameter(_inv_sigmoid_bounded(hl0, *half_life_bounds))
        self.register_buffer('ages', torch.arange(window - 1, -1, -1, dtype=torch.float32))

        self.conv = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(hidden, hidden * 2, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden * 2 * 5, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @property
    def half_life(self) -> torch.Tensor | None:
        if not self.use_decay:
            return None
        lo, hi = self.half_life_bounds
        return lo + (hi - lo) * torch.sigmoid(self.hl_logit)

    def decay_weights(self) -> torch.Tensor:
        if not self.use_decay:
            return torch.ones(1, 1, self.window, device=self.ages.device, dtype=self.ages.dtype)
        lam = _LN2 / self.half_life[0]
        return torch.exp(-lam * self.ages).view(1, 1, self.window)

    def forward(self, win: torch.Tensor, har_log_pred: torch.Tensor) -> torch.Tensor:
        med = win.median(dim=1, keepdim=True).values.detach().clamp_min(1e-12)
        lx = torch.log((win / med).clamp_min(1e-12)).unsqueeze(1)   # (B, 1, W)

        g = self.decay_weights()                                     # (1, 1, W)
        x = lx * g if self.use_decay else lx
        feat = self.conv(x)                                          # (B, 2H, W')

        g_down = F.interpolate(g, size=feat.shape[-1], mode='linear', align_corners=False)
        w_sum = g_down.sum(dim=-1).clamp_min(1e-6)
        g_pool = (feat * g_down).sum(dim=-1) / w_sum                 # (B, 2H)
        q_pool = F.adaptive_avg_pool1d(feat * g_down, 4).flatten(1)  # (B, 8H)

        raw_delta = self.head(torch.cat([g_pool, q_pool], dim=1)).squeeze(-1)
        delta = self.max_delta * torch.tanh(raw_delta)
        return har_log_pred + delta

    @torch.no_grad()
    def summary(self) -> dict:
        if not self.use_decay:
            return {}
        hl = self.half_life.detach().cpu().tolist()
        return {'half_life': hl, 'w_eff': [h / _LN2 for h in hl]}
