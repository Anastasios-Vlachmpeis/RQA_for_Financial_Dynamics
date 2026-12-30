"""Compare rolling recurrence plots of realized variance and log returns."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.widgets import RadioButtons, Slider
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recplay.recurrence import euclidean_distances
from recplay.rqa import line_lengths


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
WINDOWS = (21, 63, 126)
DEFAULT_EPSILON = np.log(1.5)
DATA = ROOT / "data/processed/european_indices/train.csv"


def load_history():
    if not DATA.is_file():
        raise SystemExit(f"Missing {DATA}. Export it from Research/Main/build_european_index_panel.ipynb.")
    panel = pd.read_csv(DATA, usecols=["Symbol", "date", "rv5", "daily_log_return"], parse_dates=["date"])
    panel["daily_log_return"] *= 100
    history = {}
    for symbol in MARKETS:
        series = panel.loc[panel.Symbol.eq(f".{symbol}")].set_index("date").sort_index()
        if len(series) < max(WINDOWS) or not series.index.is_unique:
            raise SystemExit(f"{symbol} needs at least {max(WINDOWS)} unique sessions in {DATA}.")
        history[symbol] = series
    return history


def rp_metrics(recurrent, valid):
    """Quantify the displayed RP, excluding missing pairs and self matches."""
    pairs = np.count_nonzero(valid) - np.count_nonzero(valid.diagonal())
    if not pairs:
        return (np.nan,) * 5
    off_diagonal = recurrent.copy()
    np.fill_diagonal(off_diagonal, False)
    diagonal, vertical = line_lengths(off_diagonal)
    points = 2 * diagonal.sum()
    if not points:
        return (0.0, np.nan, np.nan, np.nan, np.nan)
    long_diagonal = diagonal[diagonal >= 2]
    det = 2 * long_diagonal.sum() / points
    lam = vertical[vertical >= 2].sum() / points
    if not len(long_diagonal):
        return (points / pairs, det, lam, np.nan, np.nan)
    counts = np.bincount(long_diagonal)
    p = counts[counts > 0] / len(long_diagonal)
    entropy = 0.0 if len(p) == 1 else -(p * np.log(p)).sum()
    return (points / pairs, det, lam, entropy, long_diagonal.mean())


def recurrence_input(values, column):
    values = values.where(np.isfinite(values))
    return np.log(values.where(values.gt(0))) if column == "rv5" else values


class RecurrencePanel:
    def __init__(self, fig, history, column, label, distance_label, left):
        self.fig = fig
        self.column = column
        self.surface = fig.add_axes([left, 0.43, 0.185, 0.42], projection="3d")
        self.image = fig.add_axes([left + 0.213, 0.47, 0.166, 0.38])
        self.timeline = fig.add_axes([left + 0.03, 0.17, 0.349, 0.13])
        self.cmap = plt.get_cmap("copper").with_extremes(bad="#bdbdbd")
        self.distance_surface = None
        self.threshold_plane = Poly3DCollection([], facecolors="#4b8fc1", alpha=0.35)
        self.surface.add_collection3d(self.threshold_plane)
        self.surface.set(xlabel="Session i", ylabel="Session j", zlabel=distance_label)
        self.surface.set_title("3D distances · blue ε plane", fontsize=10)
        self.surface.view_init(elev=27, azim=-55)
        self.image.set(xlabel="Session i", ylabel="Session j", title="Binary RP")
        self.rp = self.image.imshow(
            np.zeros((1, 1)), cmap=self.cmap, origin="lower", vmin=0, vmax=1, interpolation="nearest",
        )
        fig.text(left + 0.19, 0.9, label, ha="center", fontsize=13, weight="bold")
        banner = fig.add_axes([left, 0.345, 0.379, 0.055], facecolor="#f4ebe3")
        banner.set_xticks([])
        banner.set_yticks([])
        for spine in banner.spines.values():
            spine.set_color("#d9bda7")
        self.metric_values = []
        for x, name in zip((0.1, 0.3, 0.5, 0.7, 0.9), ("RR", "DET", "LAM", "ENTR", "L")):
            banner.text(x, 0.72, name, ha="center", va="center", fontsize=9, weight="bold")
            self.metric_values.append(banner.text(x, 0.27, "", ha="center", va="center", fontsize=10))

        epsilon_max = DEFAULT_EPSILON * 2
        for frame in history.values():
            values = recurrence_input(frame[column], column)
            if values.notna().any():
                epsilon_max = max(epsilon_max, values.max() - values.min())
        epsilon_ax = fig.add_axes([left + 0.03, 0.09, 0.306, 0.029])
        self.epsilon_slider = Slider(epsilon_ax, "ε", 0, epsilon_max,
                                     valinit=DEFAULT_EPSILON, valfmt="%.3f")
        self.epsilon_slider.drawon = False
        self.epsilon_slider.on_changed(self.draw_threshold)
        self.line, = self.timeline.plot([], [], color="#78411d", linewidth=0.8)
        self.timeline.set_ylabel("Daily rv5" if column == "rv5" else "Log return (%)")
        self.span = Rectangle((0, 0), 0, 1, transform=self.timeline.get_xaxis_transform(),
                              facecolor="#e69146", alpha=0.35)
        self.timeline.add_patch(self.span)
        self.marker = self.timeline.axvline(0, color="#78411d", linewidth=1)

    def set_history(self, series):
        self.line.set_data(np.arange(len(series)), series.to_numpy())
        self.timeline.relim()
        self.timeline.autoscale_view(scalex=False)
        self.timeline.set_xlim(0, len(series) - 1)
        ticks = np.linspace(0, len(series) - 1, 7, dtype=int)
        self.timeline.set_xticks(ticks, series.index[ticks].strftime("%b %Y"), fontsize=8)

    def set_window(self, series, start, end, mesh, x, y):
        self.width = end - start + 1
        values = recurrence_input(series.iloc[start:end + 1], self.column).to_numpy()
        self.distances = euclidean_distances(values[:, None])
        self.valid_pairs = np.isfinite(self.distances)
        self.distance_top = np.max(self.distances, where=self.valid_pairs, initial=0)
        self.rp.set_extent((-0.5, self.width - 0.5, -0.5, self.width - 0.5))
        ticks = [0, self.width // 2, self.width - 1]
        labels = [i + 1 for i in ticks]
        self.image.set_xticks(ticks, labels)
        self.image.set_yticks(ticks, labels)
        self.span.set_x(start)
        self.span.set_width(end - start)
        self.marker.set_xdata([end, end])
        if self.distance_surface is not None:
            self.distance_surface.remove()
        self.distance_surface = self.surface.plot_surface(
            x, y, self.distances[np.ix_(mesh, mesh)], cmap=self.cmap, vmin=0,
            vmax=max(DEFAULT_EPSILON, self.distance_top), linewidth=0,
        )
        self.surface.set(xlim=(1, self.width), ylim=(1, self.width))
        self.draw_threshold(self.epsilon_slider.val, redraw=False)

    def draw_threshold(self, epsilon, *, redraw=True):
        recurrent = self.distances <= epsilon
        self.rp.set_data(np.ma.array(recurrent, mask=~self.valid_pairs))
        for text, value, fmt in zip(self.metric_values, rp_metrics(recurrent, self.valid_pairs),
                                    (".1%", ".1%", ".1%", ".3f", ".2f")):
            text.set_text(format(value, fmt) if np.isfinite(value) else "—")
        w = self.width
        self.threshold_plane.set_verts([[(1, 1, epsilon), (w, 1, epsilon),
                                         (w, w, epsilon), (1, w, epsilon)]])
        self.surface.set_zlim(0, max(DEFAULT_EPSILON * 1.15, self.distance_top, epsilon * 1.05))
        if redraw:
            self.fig.canvas.draw_idle()


class Viewer:
    def __init__(self, history):
        self.history = history
        self.symbol = next(iter(MARKETS))
        self.width = WINDOWS[0]
        self.fig = plt.figure(figsize=(15, 8))
        self.fig.canvas.manager.set_window_title("RecPlay · rv5 and log-return recurrence viewer")
        self.panels = (
            RecurrencePanel(self.fig, history, "rv5", "Realized variance (rv5)", "Log-rv5 distance", 0.16),
            RecurrencePanel(self.fig, history, "daily_log_return", "Daily log return", "Distance (pp)", 0.59),
        )
        self.fig.text(0.56, 0.945, "Copper = recurrent · black = outside ε · gray = missing",
                      ha="center", fontsize=9)
        self.fig.text(0.025, 0.13, "← / → step one session", fontsize=9)
        markets_ax = self.fig.add_axes([0.02, 0.46, 0.105, 0.42])
        markets_ax.set_title("Index", loc="left")
        self.markets = RadioButtons(markets_ax, tuple(MARKETS))
        windows_ax = self.fig.add_axes([0.02, 0.25, 0.105, 0.16])
        windows_ax.set_title("Window (sessions)", loc="left")
        self.windows = RadioButtons(windows_ax, tuple(map(str, WINDOWS)))
        slider_ax = self.fig.add_axes([0.19, 0.028, 0.736, 0.029])
        self.slider = Slider(slider_ax, "End date", self.width - 1, len(self.market) - 1,
                             valinit=len(self.market) - 1, valstep=1)
        self.slider.drawon = False
        self.title = self.fig.suptitle("")
        self.slider.on_changed(self._draw_window)
        self._set_history(self.market.index[-1])
        self.markets.on_clicked(self._select_market)
        self.windows.on_clicked(self._select_width)
        self.fig.canvas.mpl_connect("key_press_event", self._step)

    @property
    def market(self):
        return self.history[self.symbol]

    def _select_market(self, symbol):
        date = self.market.index[int(self.slider.val)]
        self.symbol = symbol
        self._set_history(date)

    def _set_history(self, date):
        market = self.market
        for panel in self.panels:
            panel.set_history(market[panel.column])
        self._set_slider(market.index.searchsorted(date, side="right") - 1)

    def _select_width(self, label):
        self.width = int(label)
        self._set_slider(int(self.slider.val))

    def _set_slider(self, end):
        slider = self.slider
        slider.valmin, slider.valmax = self.width - 1, len(self.market) - 1
        # A series of exactly W sessions still has one selectable complete window.
        slider.ax.set_xlim(slider.valmin, max(slider.valmin + 1, slider.valmax))
        slider.set_val(int(np.clip(end, slider.valmin, slider.valmax)))

    def _step(self, event):
        if event.key in ("left", "right"):
            end = int(self.slider.val) + (1 if event.key == "right" else -1)
            self.slider.set_val(int(np.clip(end, self.slider.valmin, self.slider.valmax)))

    def _draw_window(self, end):
        end = int(end)
        start = end - self.width + 1
        market = self.market
        # Sample only the 3D meshes; both binary RPs use full-resolution distances.
        mesh = np.linspace(0, self.width - 1, min(self.width, 36), dtype=int)
        x, y = np.meshgrid(mesh + 1, mesh + 1)
        for panel in self.panels:
            panel.set_window(market[panel.column], start, end, mesh, x, y)
        self.slider.valtext.set_text(f"{market.index[end]:%Y-%m-%d}")
        self.title.set_text(f"{self.symbol} · {MARKETS[self.symbol]} · W = {self.width} · "
                            f"{market.index[start]:%Y-%m-%d} to {market.index[end]:%Y-%m-%d}")
        self.fig.canvas.draw_idle()


def main():
    history = load_history()
    with plt.rc_context({"keymap.back": [], "keymap.forward": []}):
        viewer = Viewer(history)
        plt.show()


if __name__ == "__main__":
    main()
