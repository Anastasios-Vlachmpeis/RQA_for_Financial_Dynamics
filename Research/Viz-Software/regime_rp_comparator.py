"""Compare two independent rolling recurrence plots across financial regimes (2003-2014 training panel)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.widgets import RadioButtons, Slider

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from geobench.rqa import rqa_batch
from recplay.recurrence import euclidean_distances


MARKETS = {
    "AEX": "Netherlands",
    "BFX": "Belgium",
    "FCHI": "France",
    "FTSE": "United Kingdom",
    "GDAXI": "Germany",
    "IBEX": "Spain",
    "OSEAX": "Norway",
    "SSMI": "Switzerland",
}

# Actual European financial regimes spanning the 2003-2014 development/training panel.
# Aligns with rqadesc.data.EPISODES while covering every session in 2003-2014.
REGIMES = (
    ("2003-01-01", "2003-04-30", "2003 Iraq / Dot-com tail", "#e6d0be"),
    ("2003-05-01", "2007-06-30", "2003–07 Great Moderation (Calm)", "#d9ead3"),
    ("2007-07-01", "2008-08-31", "2007–08 Credit Crunch", "#fce5cd"),
    ("2008-09-01", "2009-06-30", "2008–09 GFC (Lehman)", "#f4cccc"),
    ("2009-07-01", "2010-04-30", "2009–10 Post-GFC Recovery", "#d9e2f3"),
    ("2010-05-01", "2011-06-30", "2010–11 Euro Stress I", "#fff2cc"),
    ("2011-07-01", "2012-06-30", "2011–12 Euro Crisis", "#ea9999"),
    ("2012-07-01", "2014-12-31", "2012–14 Post-Draghi Calm", "#cfe2f3"),
)

MEASURES = ("Euc (log rv5)", "Euc (raw rv5)", "β-div")
THRESHOLDS = ("RR%", "FAN", "Manual ε")
EMBEDDINGS = ("1", "2", "4")

W_MIN, W_MAX, W_DEFAULT = 15, 252, 63
BETA_MIN, BETA_MAX, BETA_DEFAULT = -4.0, 4.0, 0.0
RR_MIN, RR_MAX, RR_DEFAULT = 0.01, 0.50, 0.10

DATA = ROOT / "data/processed/european_indices/train.csv"


def load_history():
    """Load the 8 retained development indices from the 2003-2014 training panel."""
    if not DATA.is_file():
        raise SystemExit(f"Missing {DATA}. Export it from Research/Main/Index_training_panel.ipynb.")
    panel = pd.read_csv(
        DATA,
        usecols=["Symbol", "date", "regular_session", "rv5", "bv"],
        parse_dates=["date"],
    )
    history = {}
    for symbol in MARKETS:
        f = panel.loc[panel.Symbol.eq(f".{symbol}")].sort_values("date").set_index("date")
        if len(f) < W_MAX or not f.index.is_unique:
            raise SystemExit(f"{symbol} needs at least {W_MAX} unique sessions in {DATA}.")
        rv = f["rv5"].where(np.isfinite(f["rv5"]) & f["rv5"].gt(0))
        bv = f["bv"].where(np.isfinite(f["bv"]) & f["bv"].gt(0))
        lrv = np.log(rv)
        level22 = lrv.rolling(22, min_periods=11).mean()
        high_cut = float(np.nanquantile(level22.to_numpy(), 0.75))
        f["rv_clean"] = rv
        f["bv_clean"] = bv
        f["ann_vol_pct"] = np.sqrt(252.0 * rv) * 100.0
        f["level22"] = level22
        f["high_vol"] = level22 > high_cut
        f["high_cut_vol_pct"] = np.sqrt(252.0 * np.exp(high_cut)) * 100.0
        f["rv_median"] = float(rv.median())
        history[symbol] = f
    return history


def embed_series(values: np.ndarray, m: int, tau: int = 1) -> np.ndarray:
    """Delay-embed a 1D array into shape (W - (m - 1)*tau, m)."""
    n = len(values) - (m - 1) * tau
    idx = np.arange(n)[:, None] + tau * np.arange(m)[None, :]
    return values[idx]


def compute_dissimilarity(rv_win: np.ndarray, rv_median: float, measure: str, beta: float, m: int):
    """Return (D, valid_pairs, valid_state) for one window of rv5 values.

    Missing or nonpositive rv5 entries propagate as NaN and are never dropped or filled.
    For Euc (raw rv5) and β-div, rv5 is divided by the index's training median so that
    distances remain numerically well-conditioned across β in [-4, 4] while keeping RR%,
    FAN, and cross-chunk manual-ε comparisons exact.
    """
    states = embed_series(rv_win, m=m, tau=1)
    valid_state = np.all(np.isfinite(states) & (states > 0), axis=1)
    valid_pairs = valid_state[:, None] & valid_state[None, :]
    n = len(states)
    D = np.full((n, n), np.nan, dtype=float)
    if valid_state.sum() < 2:
        return D, valid_pairs, valid_state

    idx = np.flatnonzero(valid_state)
    sv = states[idx]

    if measure == "Euc (log rv5)":
        Dv = euclidean_distances(np.log(sv))
    elif measure == "Euc (raw rv5)":
        Dv = euclidean_distances(sv / rv_median)
    else:
        s = sv / rv_median
        if abs(beta - 1.0) < 1e-4:
            ls = np.log(s)
            diff_s = s[:, None, :] - s[None, :, :]
            diff_l = ls[:, None, :] - ls[None, :, :]
            sum_l = ls[:, None, :] + ls[None, :, :]
            Dv = 0.5 * (diff_s * diff_l * (1.0 + 0.5 * (beta - 1.0) * sum_l)).sum(axis=-1)
        else:
            f = (s ** (beta - 1.0)) / (beta - 1.0)
            Dv = 0.5 * ((s[:, None, :] - s[None, :, :]) * (f[:, None, :] - f[None, :, :])).sum(axis=-1)
        Dv = np.maximum(Dv, 0.0)

    D[np.ix_(idx, idx)] = Dv
    return D, valid_pairs, valid_state


def threshold_rp(D: np.ndarray, valid_pairs: np.ndarray, valid_state: np.ndarray,
                 mode: str, rr_val: float, manual_eps: float):
    """Threshold D into a binary RP (main diagonal True on valid states) and return (R, tag)."""
    n = len(D)
    R = np.zeros((n, n), dtype=bool)
    eye = np.eye(n, dtype=bool)

    if mode == "RR%":
        iu = np.triu_indices(n, 1)
        vals = D[iu]
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return R, "ε=—"
        eps = float(np.quantile(vals, rr_val))
        R = valid_pairs & (D <= eps)
        R[eye & valid_pairs] = True
        return R, f"{eps:.3g}"

    if mode == "FAN":
        n_valid = int(valid_state.sum())
        if n_valid < 2:
            return R, "k=—"
        k = max(1, min(n_valid - 1, int(round(rr_val * (n_valid - 1)))))
        D_work = np.where(valid_pairs & ~eye, D, np.inf)
        for j in np.flatnonzero(valid_state):
            order = np.argsort(D_work[:, j], kind="stable")[:k]
            R[order, j] = True
        R[eye & valid_pairs] = True
        return R, f"k={k}"

    # Manual ε
    R = valid_pairs & (D <= manual_eps)
    R[eye & valid_pairs] = True
    return R, f"{manual_eps:.3g}"


def rp_metrics(R: np.ndarray, valid_pairs: np.ndarray):
    """Compute (RR, DET, LAM, ENTR, L) excluding main diagonal and invalid pairs.

    Works for both symmetric (RR%, Manual ε) and asymmetric (FAN) recurrence plots.
    """
    n = len(R)
    eye = np.eye(n, dtype=bool)
    valid_off = valid_pairs & ~eye
    pairs = int(np.count_nonzero(valid_off))
    if pairs == 0:
        return (np.nan,) * 5
    off = R & valid_off
    pts = int(np.count_nonzero(off))
    if pts == 0:
        return (0.0, np.nan, np.nan, np.nan, np.nan)
    res = rqa_batch(off[None, :, :], lmin=2)[0]
    det, mean_l, _lmax, entr, lam = float(res[0]), float(res[1]), float(res[2]), float(res[3]), float(res[4])
    if det == 0.0:
        mean_l = np.nan
        entr = np.nan
    return (pts / pairs, det, lam, entr, mean_l)


def chunk_regime_summary(chunk: pd.DataFrame) -> str:
    """Return actual historical regime label(s) + empirical volatility/jump summary."""
    dates = chunk.index
    counts = []
    for order_idx, (start_s, end_s, label, _color) in enumerate(REGIMES):
        n_in = int(((dates >= start_s) & (dates <= end_s)).sum())
        if n_in > 0:
            counts.append((n_in, order_idx, label))
    counts.sort(key=lambda t: t[0], reverse=True)
    if not counts:
        hist_label = "Unclassified"
    elif len(counts) == 1 or counts[0][0] / len(dates) >= 0.85:
        hist_label = counts[0][2]
    else:
        top2 = sorted(counts[:2], key=lambda t: t[1])
        hist_label = f"{top2[0][2]} → {top2[1][2]}"

    hv = chunk["high_vol"]
    hv_pct = 100.0 * float(hv.mean()) if len(hv) else np.nan
    vol_mean = float(chunk["ann_vol_pct"].mean()) if chunk["ann_vol_pct"].notna().any() else np.nan
    rv = chunk["rv_clean"]
    bv = chunk["bv_clean"]
    both = rv.notna() & bv.notna()
    if both.any() and rv[both].sum() > 0:
        j_share = 100.0 * float((rv[both] - np.minimum(rv[both], bv[both])).sum() / rv[both].sum())
        j_str = f"jump {j_share:.1f}%"
    else:
        j_str = "jump —"
    return f"{hist_label}  |  {hv_pct:.0f}% High-Vol · ann. vol {vol_mean:.1f}% · {j_str}"


class ChunkPanel:
    """One side of the side-by-side RP comparison."""

    def __init__(self, fig, name: str, accent: str, left: float):
        self.name = name
        self.accent = accent
        self.ax = fig.add_axes([left, 0.468, 0.365, 0.382])
        self.ax.set_aspect("equal", adjustable="box")
        self.cmap = plt.get_cmap("copper").with_extremes(bad="#bdbdbd")
        self.im = self.ax.imshow(
            np.zeros((1, 1)), cmap=self.cmap, origin="lower", vmin=0, vmax=1, interpolation="nearest",
        )
        self.ax.set_xlabel("State i", fontsize=8.5, labelpad=2)
        self.ax.set_ylabel("State j", fontsize=8.5, labelpad=2)
        self.header = fig.text(left + 0.1825, 0.892, "", ha="center", va="center",
                               fontsize=11.5, weight="bold", color=accent)
        self.regime_text = fig.text(left + 0.1825, 0.866, "", ha="center", va="center",
                                    fontsize=8.5, color="#333333")

        banner = fig.add_axes([left, 0.382, 0.365, 0.046], facecolor="#f4ebe3")
        banner.set_xticks([])
        banner.set_yticks([])
        for spine in banner.spines.values():
            spine.set_color(accent)
            spine.set_linewidth(1.1)
        self.metric_labels = []
        self.metric_values = []
        xs = np.linspace(0.085, 0.915, 6)
        for x, label in zip(xs, ("RR", "DET", "LAM", "ENTR", "L", "Thresh")):
            self.metric_labels.append(
                banner.text(x, 0.72, label, ha="center", va="center", fontsize=8.5, weight="bold")
            )
            self.metric_values.append(
                banner.text(x, 0.27, "", ha="center", va="center", fontsize=9.2)
            )

    def render(self, chunk: pd.DataFrame, R: np.ndarray, valid_pairs: np.ndarray,
               thresh_tag: str, mode: str, measure_str: str):
        n = len(R)
        self.im.set_data(np.ma.array(R, mask=~valid_pairs))
        self.im.set_extent((-0.5, n - 0.5, -0.5, n - 0.5))
        ticks = [0, n // 2, n - 1]
        self.ax.set_xticks(ticks, [i + 1 for i in ticks], fontsize=8)
        self.ax.set_yticks(ticks, [i + 1 for i in ticks], fontsize=8)
        self.header.set_text(
            f"{self.name}  ·  {chunk.index[0]:%Y-%m-%d} → {chunk.index[-1]:%Y-%m-%d}  ·  {measure_str}"
        )
        self.regime_text.set_text(chunk_regime_summary(chunk))

        metrics = rp_metrics(R, valid_pairs)
        self.metric_labels[-1].set_text("k" if mode == "FAN" else "ε")
        for text, value, fmt in zip(self.metric_values[:-1], metrics,
                                    (".1%", ".1%", ".1%", ".3f", ".2f")):
            text.set_text(format(value, fmt) if np.isfinite(value) else "—")
        self.metric_values[-1].set_text(thresh_tag)


class RegimeRPComparator:
    def __init__(self, history):
        self.history = history
        self.symbol = next(iter(MARKETS))
        self.measure_a = MEASURES[0]
        self.measure_b = MEASURES[0]
        self.thresh_mode = THRESHOLDS[0]
        self.m = int(EMBEDDINGS[0])
        self.width = W_DEFAULT
        self.beta_a = BETA_DEFAULT
        self.beta_b = BETA_DEFAULT
        self._updating_sliders = False
        self._cached_D = [None, None]

        self.fig = plt.figure(figsize=(16, 9.4))
        self.fig.canvas.manager.set_window_title("RecPlay · Regime RP Comparator (2003–2014 Training Panel)")

        self.title = self.fig.text(0.56, 0.964, "", ha="center", va="center", fontsize=13, weight="bold")
        self.subtitle = self.fig.text(0.56, 0.932, "", ha="center", va="center", fontsize=9, color="#444444")

        # Side-by-side RP panels
        self.panel_a = ChunkPanel(self.fig, "Chunk A", "#1f6f9f", 0.195)
        self.panel_b = ChunkPanel(self.fig, "Chunk B", "#b85a1c", 0.595)

        # Shared timeline with financial regimes
        self.timeline = self.fig.add_axes([0.195, 0.212, 0.765, 0.105])
        self.vol_line, = self.timeline.plot([], [], color="#222222", linewidth=0.7, alpha=0.85, zorder=3)
        self.cut_line = self.timeline.axhline(20.0, color="#a61c00", linestyle="--", linewidth=0.85, alpha=0.75, zorder=4)
        self.span_a = Rectangle((0, 0), 0, 1, transform=self.timeline.get_xaxis_transform(),
                                facecolor="#1f6f9f", edgecolor="#1f6f9f", alpha=0.28, linewidth=1.5, zorder=5)
        self.span_b = Rectangle((0, 0), 0, 1, transform=self.timeline.get_xaxis_transform(),
                                facecolor="#d96b1f", edgecolor="#b85a1c", alpha=0.28, linewidth=1.5, zorder=6)
        self.timeline.add_patch(self.span_a)
        self.timeline.add_patch(self.span_b)
        self.regime_patches = []
        self.timeline.set_yscale("log")
        self.timeline.set_ylabel("Ann. vol (%)", fontsize=8.5)
        self.timeline.tick_params(axis="y", labelsize=8)

        # Compact regime legend above timeline
        legend_handles = [Patch(facecolor=c, edgecolor="#888888", linewidth=0.5, label=lbl)
                          for _, _, lbl, c in REGIMES]
        self.fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.578, 0.324),
            ncol=4,
            fontsize=7.3,
            frameon=False,
            handlelength=1.1,
            columnspacing=1.1,
        )

        # Left sidebar controls
        markets_ax = self.fig.add_axes([0.015, 0.675, 0.130, 0.235])
        markets_ax.set_title("Dev Index (03–14)", loc="left", fontsize=9.2, weight="bold")
        self.markets_radio = RadioButtons(markets_ax, tuple(MARKETS))

        measure_a_ax = self.fig.add_axes([0.015, 0.520, 0.130, 0.115])
        measure_a_ax.set_title("Measure A", loc="left", fontsize=9.2, weight="bold", color="#1f6f9f")
        self.measure_a_radio = RadioButtons(measure_a_ax, MEASURES)

        measure_b_ax = self.fig.add_axes([0.015, 0.365, 0.130, 0.115])
        measure_b_ax.set_title("Measure B", loc="left", fontsize=9.2, weight="bold", color="#b85a1c")
        self.measure_b_radio = RadioButtons(measure_b_ax, MEASURES)

        thresh_ax = self.fig.add_axes([0.015, 0.210, 0.130, 0.115])
        thresh_ax.set_title("Threshold", loc="left", fontsize=9.2, weight="bold")
        self.thresh_radio = RadioButtons(thresh_ax, THRESHOLDS)

        embed_ax = self.fig.add_axes([0.015, 0.080, 0.130, 0.090])
        embed_ax.set_title("Embedding m", loc="left", fontsize=9.2, weight="bold")
        self.embed_radio = RadioButtons(embed_ax, EMBEDDINGS)

        self.fig.text(
            0.015, 0.020,
            "←/→: Chunk A · a/d: Chunk B\nShift: ±5 sessions",
            fontsize=7.8, color="#444444", va="bottom",
        )

        # Bottom sliders (5 compact rows)
        n_init = len(self.market)
        w_ax = self.fig.add_axes([0.245, 0.150, 0.285, 0.020])
        self.w_slider = Slider(w_ax, "Window W", W_MIN, W_MAX, valinit=W_DEFAULT,
                               valstep=1, valfmt="%d", initcolor="none")
        self.w_slider.drawon = False

        rr_ax = self.fig.add_axes([0.640, 0.150, 0.285, 0.020])
        self.rr_slider = Slider(rr_ax, "RR% / FAN", RR_MIN, RR_MAX, valinit=RR_DEFAULT,
                                valfmt="%.2f", initcolor="none")
        self.rr_slider.drawon = False

        beta_a_ax = self.fig.add_axes([0.245, 0.118, 0.285, 0.020])
        self.beta_a_slider = Slider(beta_a_ax, "β A", BETA_MIN, BETA_MAX, valinit=BETA_DEFAULT,
                                    valfmt="%.2f", color="#1f6f9f", initcolor="none")
        self.beta_a_slider.drawon = False

        beta_b_ax = self.fig.add_axes([0.640, 0.118, 0.285, 0.020])
        self.beta_b_slider = Slider(beta_b_ax, "β B", BETA_MIN, BETA_MAX, valinit=BETA_DEFAULT,
                                    valfmt="%.2f", color="#b85a1c", initcolor="none")
        self.beta_b_slider.drawon = False

        eps_a_ax = self.fig.add_axes([0.245, 0.086, 0.285, 0.020])
        self.eps_a_slider = Slider(eps_a_ax, "Manual ε A", 0.0, 2.0, valinit=0.4,
                                   valfmt="%.3g", color="#1f6f9f", initcolor="none")
        self.eps_a_slider.drawon = False

        eps_b_ax = self.fig.add_axes([0.640, 0.086, 0.285, 0.020])
        self.eps_b_slider = Slider(eps_b_ax, "Manual ε B", 0.0, 2.0, valinit=0.4,
                                   valfmt="%.3g", color="#b85a1c", initcolor="none")
        self.eps_b_slider.drawon = False

        a_ax = self.fig.add_axes([0.245, 0.049, 0.680, 0.022])
        self.a_slider = Slider(a_ax, "Chunk A end", W_DEFAULT - 1, n_init - 1,
                               valinit=W_DEFAULT - 1, valstep=1, color="#1f6f9f", initcolor="none")
        self.a_slider.drawon = False

        b_ax = self.fig.add_axes([0.245, 0.016, 0.680, 0.022])
        self.b_slider = Slider(b_ax, "Chunk B end", W_DEFAULT - 1, n_init - 1,
                               valinit=n_init - 1, valstep=1, color="#b85a1c", initcolor="none")
        self.b_slider.drawon = False

        # Wire callbacks
        self.markets_radio.on_clicked(self._on_market)
        self.measure_a_radio.on_clicked(self._on_measure_a)
        self.measure_b_radio.on_clicked(self._on_measure_b)
        self.thresh_radio.on_clicked(self._on_thresh_mode)
        self.embed_radio.on_clicked(self._on_embed)
        self.w_slider.on_changed(self._on_width)
        self.beta_a_slider.on_changed(self._on_beta_a)
        self.beta_b_slider.on_changed(self._on_beta_b)
        self.rr_slider.on_changed(self._on_threshold_param)
        self.eps_a_slider.on_changed(self._on_threshold_param)
        self.eps_b_slider.on_changed(self._on_threshold_param)
        self.a_slider.on_changed(self._on_chunk_a)
        self.b_slider.on_changed(self._on_chunk_b)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        # Initial placement: Chunk A in Calm 2005-06, Chunk B in 2008-09 GFC
        self._load_market(pd.Timestamp("2006-06-30"), pd.Timestamp("2008-11-28"))

    @property
    def market(self) -> pd.DataFrame:
        return self.history[self.symbol]

    @staticmethod
    def _style_slider(slider: Slider, active: bool):
        slider.poly.set_alpha(0.95 if active else 0.18)
        slider.label.set_alpha(1.0 if active else 0.38)
        slider.valtext.set_alpha(1.0 if active else 0.38)

    def _set_slider_active_style(self):
        self._style_slider(self.beta_a_slider, self.measure_a == "β-div")
        self._style_slider(self.beta_b_slider, self.measure_b == "β-div")
        manual_on = self.thresh_mode == "Manual ε"
        self._style_slider(self.eps_a_slider, manual_on)
        self._style_slider(self.eps_b_slider, manual_on)
        self._style_slider(self.rr_slider, not manual_on)

    @staticmethod
    def _fmt_measure(measure: str, beta: float) -> str:
        return f"β-div (β = {beta:.2f})" if measure == "β-div" else measure

    def _load_market(self, date_a: pd.Timestamp, date_b: pd.Timestamp):
        m = self.market
        n = len(m)
        x = np.arange(n)
        self.vol_line.set_data(x, m["ann_vol_pct"].to_numpy())
        cut_val = float(m["high_cut_vol_pct"].iloc[0])
        self.cut_line.set_ydata([cut_val, cut_val])

        for p in self.regime_patches:
            p.remove()
        self.regime_patches.clear()
        dates = m.index
        for start_s, end_s, _lbl, color in REGIMES:
            i0 = int(dates.searchsorted(pd.Timestamp(start_s), side="left"))
            i1 = int(dates.searchsorted(pd.Timestamp(end_s), side="right")) - 1
            if i0 <= i1 < n:
                self.regime_patches.append(
                    self.timeline.axvspan(i0, i1, facecolor=color, alpha=0.75, zorder=1)
                )

        self.timeline.relim()
        self.timeline.autoscale_view(scalex=False)
        self.timeline.set_xlim(0, n - 1)
        ticks = np.linspace(0, n - 1, 13, dtype=int)
        self.timeline.set_xticks(ticks, dates[ticks].strftime("%Y-%m"), fontsize=7.8)

        idx_a = int(dates.searchsorted(date_a, side="right") - 1)
        idx_b = int(dates.searchsorted(date_b, side="right") - 1)
        self._sync_chunk_sliders(idx_a, idx_b)
        self._set_slider_active_style()
        self._recompute_distances(rescale_a=True, rescale_b=True)

    def _sync_chunk_sliders(self, idx_a: int, idx_b: int):
        n = len(self.market)
        lo, hi = self.width - 1, n - 1
        self._updating_sliders = True
        try:
            for s, idx in ((self.a_slider, idx_a), (self.b_slider, idx_b)):
                s.valmin, s.valmax = lo, hi
                s.ax.set_xlim(lo, max(lo + 1, hi))
                s.set_val(int(np.clip(idx, lo, hi)))
        finally:
            self._updating_sliders = False

    def _rescale_one_eps_slider(self, slider: Slider, D: np.ndarray):
        iu = np.triu_indices(len(D), 1)
        v = D[iu]
        v = v[np.isfinite(v)]
        if len(v) == 0:
            return
        eps_hi = float(np.quantile(v, 0.98))
        if not np.isfinite(eps_hi) or eps_hi <= 0:
            eps_hi = float(np.max(v)) if float(np.max(v)) > 0 else 1.0
        eps_init = float(np.quantile(v, self.rr_slider.val))
        self._updating_sliders = True
        try:
            slider.valmin = 0.0
            slider.valmax = eps_hi
            slider.ax.set_xlim(0.0, eps_hi)
            slider.set_val(float(np.clip(eps_init, 0.0, eps_hi)))
        finally:
            self._updating_sliders = False

    def _recompute_distances(self, *, rescale_a: bool = False, rescale_b: bool = False,
                             side: str = "both"):
        m = self.market
        end_a = int(self.a_slider.val)
        end_b = int(self.b_slider.val)
        start_a = end_a - self.width + 1
        start_b = end_b - self.width + 1

        chunk_a = m.iloc[start_a:end_a + 1]
        chunk_b = m.iloc[start_b:end_b + 1]
        rv_med = float(m["rv_median"].iloc[0])

        if side in ("both", "a") or self._cached_D[0] is None:
            self._cached_D[0] = compute_dissimilarity(
                chunk_a["rv_clean"].to_numpy(), rv_med, self.measure_a, self.beta_a, self.m
            )
        if side in ("both", "b") or self._cached_D[1] is None:
            self._cached_D[1] = compute_dissimilarity(
                chunk_b["rv_clean"].to_numpy(), rv_med, self.measure_b, self.beta_b, self.m
            )

        if rescale_a:
            self._rescale_one_eps_slider(self.eps_a_slider, self._cached_D[0][0])
        if rescale_b:
            self._rescale_one_eps_slider(self.eps_b_slider, self._cached_D[1][0])

        self._render_thresholds(chunk_a, chunk_b, start_a, end_a, start_b, end_b)

    def _render_thresholds(self, chunk_a=None, chunk_b=None,
                           start_a=None, end_a=None, start_b=None, end_b=None):
        if self._cached_D[0] is None or self._cached_D[1] is None:
            return
        m = self.market
        if end_a is None:
            end_a = int(self.a_slider.val)
            end_b = int(self.b_slider.val)
            start_a = end_a - self.width + 1
            start_b = end_b - self.width + 1
            chunk_a = m.iloc[start_a:end_a + 1]
            chunk_b = m.iloc[start_b:end_b + 1]

        (Da, vpa, vsa), (Db, vpb, vsb) = self._cached_D
        rr_val = float(self.rr_slider.val)
        eps_a_val = float(self.eps_a_slider.val)
        eps_b_val = float(self.eps_b_slider.val)

        Ra, tag_a = threshold_rp(Da, vpa, vsa, self.thresh_mode, rr_val, eps_a_val)
        Rb, tag_b = threshold_rp(Db, vpb, vsb, self.thresh_mode, rr_val, eps_b_val)

        meas_a_str = self._fmt_measure(self.measure_a, self.beta_a)
        meas_b_str = self._fmt_measure(self.measure_b, self.beta_b)

        self.panel_a.render(chunk_a, Ra, vpa, tag_a, self.thresh_mode, meas_a_str)
        self.panel_b.render(chunk_b, Rb, vpb, tag_b, self.thresh_mode, meas_b_str)

        # Update timeline spans
        self.span_a.set_x(start_a)
        self.span_a.set_width(end_a - start_a)
        self.span_b.set_x(start_b)
        self.span_b.set_width(end_b - start_b)

        # Slider labels
        self.a_slider.valtext.set_text(f"{m.index[end_a]:%Y-%m-%d}")
        self.b_slider.valtext.set_text(f"{m.index[end_b]:%Y-%m-%d}")
        self.rr_slider.valtext.set_text(f"{rr_val:.0%}")

        overlap = max(0, min(end_a, end_b) - max(start_a, start_b) + 1)
        if self.thresh_mode == "RR%":
            th_str = f"RR% ({rr_val:.0%})"
        elif self.thresh_mode == "FAN":
            th_str = f"FAN ({rr_val:.0%}, A:{tag_a} / B:{tag_b})"
        else:
            th_str = f"Manual ε (A:{eps_a_val:.3g} / B:{eps_b_val:.3g})"

        self.title.set_text(
            f".{self.symbol} · {MARKETS[self.symbol]} · W = {self.width} · m = {self.m} · {th_str}"
        )
        ov_str = f"Overlap: {overlap} sessions" if overlap > 0 else "No overlap"
        self.subtitle.set_text(
            f"{ov_str}  ·  Dashed line = 75th-pct High-Vol cutoff  ·  "
            f"Copper = recurrent · Black = outside · Gray = missing"
        )
        self.fig.canvas.draw_idle()

    # Callbacks
    def _on_market(self, symbol):
        date_a = self.market.index[int(self.a_slider.val)]
        date_b = self.market.index[int(self.b_slider.val)]
        self.symbol = symbol
        self._load_market(date_a, date_b)

    def _on_measure_a(self, label):
        self.measure_a = label
        self._set_slider_active_style()
        self._recompute_distances(rescale_a=True, side="a")

    def _on_measure_b(self, label):
        self.measure_b = label
        self._set_slider_active_style()
        self._recompute_distances(rescale_b=True, side="b")

    def _on_thresh_mode(self, label):
        self.thresh_mode = label
        self._set_slider_active_style()
        if label == "Manual ε" and self._cached_D[0] is not None and self._cached_D[1] is not None:
            self._rescale_one_eps_slider(self.eps_a_slider, self._cached_D[0][0])
            self._rescale_one_eps_slider(self.eps_b_slider, self._cached_D[1][0])
        self._render_thresholds()

    def _on_embed(self, label):
        self.m = int(label)
        self._recompute_distances(rescale_a=True, rescale_b=True)

    def _on_width(self, val):
        if self._updating_sliders:
            return
        self.width = int(val)
        self._sync_chunk_sliders(int(self.a_slider.val), int(self.b_slider.val))
        rescale = self.thresh_mode != "Manual ε"
        self._recompute_distances(rescale_a=rescale, rescale_b=rescale)

    def _on_beta_a(self, val):
        self.beta_a = float(val)
        if self.measure_a == "β-div":
            self._recompute_distances(rescale_a=True, side="a")

    def _on_beta_b(self, val):
        self.beta_b = float(val)
        if self.measure_b == "β-div":
            self._recompute_distances(rescale_b=True, side="b")

    def _on_chunk_a(self, _val):
        if self._updating_sliders:
            return
        self._recompute_distances(side="a")

    def _on_chunk_b(self, _val):
        if self._updating_sliders:
            return
        self._recompute_distances(side="b")

    def _on_threshold_param(self, _val):
        if self._updating_sliders:
            return
        self._render_thresholds()

    def _on_key(self, event):
        key = event.key
        if key in ("left", "right", "shift+left", "shift+right"):
            step = 5 if "shift+" in key else 1
            delta = step if "right" in key else -step
            s = self.a_slider
            s.set_val(int(np.clip(int(s.val) + delta, s.valmin, s.valmax)))
        elif key in ("a", "d", "A", "D"):
            step = 5 if key in ("A", "D") else 1
            delta = step if key in ("d", "D") else -step
            s = self.b_slider
            s.set_val(int(np.clip(int(s.val) + delta, s.valmin, s.valmax)))


def main():
    history = load_history()
    with plt.rc_context({"keymap.back": [], "keymap.forward": []}):
        _viewer = RegimeRPComparator(history)
        plt.show()


if __name__ == "__main__":
    main()
