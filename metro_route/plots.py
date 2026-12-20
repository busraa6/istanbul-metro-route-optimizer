"""README figures from results/.  python -m metro_route.plots --data data --out results --figures docs/figures"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import crowding as C  # noqa: E402
from . import optimize as O  # noqa: E402
from .network import build  # noqa: E402
from .route import Router  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#1baf7a", "#b4b4b4"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})
DAY_COLORS = {"weekday (Mon-Fri)": BLUE, "Saturday": ORANGE, "Sunday": AQUA}


def ridership(entries, platforms, fig_dir):
    """Hourly profile of the whole network and the busiest stations."""
    e = entries.copy()
    e["day"] = np.select([e.weekday < 5, e.weekday == 5], ["weekday (Mon-Fri)", "Saturday"], "Sunday")
    # Platforms of shared stations (M1A/M1B, B1/B1S) carry the same entries; count each station code once.
    e = e[~e.platform.str.match(r"^(M1B|B1S):")]
    per_day = e.groupby(["day", "weekday", "hour"]).passengers.sum().groupby(["day", "hour"]).mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for day, color in DAY_COLORS.items():
        s = per_day[day]
        ax.plot(s.index, s.values / 1000, color=color, lw=2, label=day)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_ylabel("entries per hour, thousands")
    ax.set_title("Rail entries by hour", loc="left")
    ax.legend(loc="upper left")
    wk = e[e.weekday < 5].groupby(["platform", "weekday"]).passengers.sum().groupby("platform").mean()
    grp = platforms.set_index("platform").group
    top = wk.groupby(wk.index.map(grp)).sum().sort_values().tail(12)
    ax = axes[1]
    ax.barh(top.index, top.values / 1000, color=BLUE, height=0.7)
    for y, v in enumerate(top.values):
        ax.text(v / 1000 + 1, y, f"{v / 1000:.0f}k", va="center", color=INK2, fontsize=9)
    ax.set_xlabel("entries per weekday, thousands")
    ax.set_title("Busiest stations (all lines)", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "ridership.png")
    plt.close(fig)


def budget(metrics, fig_dir):
    b = pd.DataFrame(metrics["budget"])
    slots = metrics["slots"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(slots))
    for k, (extra, color) in enumerate(zip(sorted(b.extra_minutes.unique()), [BLUE, ORANGE])):
        g = b[b.extra_minutes == extra].set_index("slot").loc[slots]
        for ax, col in zip(axes, ["share_with_less_crowded_route", "median_crowd_reduction_when_better"]):
            bars = ax.bar(x + (k - 0.5) * 0.38, 100 * g[col], 0.36, color=color, edgecolor="white", linewidth=1,
                          label=f"fastest + {extra:g} min")
            ax.bar_label(bars, fmt="%.0f", padding=2, color=INK2, fontsize=9)
    axes[0].set_title("Trips with a less crowded route", loc="left")
    axes[0].set_ylabel("% of trips")
    axes[1].set_title("Crowd exposure saved when there is one", loc="left")
    axes[1].set_ylabel("median reduction, %")
    for ax in axes:
        ax.set_xticks(x, [s.replace(" ", "\n") for s in slots])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    axes[0].legend(title="time budget", loc="upper left", ncols=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "budget.png")
    plt.close(fig)


def route_map(net, index, fig_dir, origin="Kadıköy", destination="Levent", extra=10.0,
              slot=("Monday 08:00", 0, 8)):
    """Network map with station crowding at one hour, and the fastest and least crowded route of one trip."""
    label, weekday, hour = slot
    R = Router(net, weekday, hour, C.for_hour(index, weekday, hour))
    A, B = net.groups[origin], net.groups[destination]
    fast = R.search(A, B, astar=True)
    best, _ = O.exact(R, A, B, fast.minutes + extra)
    p = net.platforms
    crowd = R.crowd
    v = np.array([crowd[k] for k in p.index])
    routes = [(fast.platforms, BLUE, "fastest", fast.minutes, fast.crowd),
              (best[3], ORANGE, f"least crowded within +{extra:g} min", best[0], best[1])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw={"width_ratios": [1.25, 1]})
    for k, ax in enumerate(axes):
        for r_ in net.rides.itertuples():
            a_, b_ = p.loc[r_._1], p.loc[r_.to]
            ax.plot([a_.lon, b_.lon], [a_.lat, b_.lat], color=GRAY, lw=1, zorder=1)
        sc = ax.scatter(p.lon, p.lat, c=v, s=(10 if k == 0 else 25) + 50 * np.clip(v, 0, 2), cmap="Blues",
                        vmin=0, vmax=1.5, edgecolor="white", linewidth=0.4, zorder=2)
        ax.set_aspect(1 / np.cos(np.radians(41.05)))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    full, zoom = axes
    full.set_xlim(p.lon.min() - 0.02, p.lon.max() + 0.02)
    full.set_ylim(p.lat.min() - 0.02, p.lat.max() + 0.02)
    full.set_title(f"Station crowding, {label}", loc="left")
    on_route = p.loc[[x for path, *_ in routes for x in path]]
    x0, x1, y0, y1 = on_route.lon.min(), on_route.lon.max(), on_route.lat.min(), on_route.lat.max()
    m = 0.025
    full.add_patch(plt.Rectangle((x0 - m, y0 - m), x1 - x0 + 2 * m, y1 - y0 + 2 * m, fill=False, ec=INK2, lw=1))
    zoom.set_xlim(x0 - m, x1 + m)
    zoom.set_ylim(y0 - m, y1 + m)
    for (path, color, name, mins, c), lw in zip(routes, (7, 2.8)):  # thin over thick, so shared track shows both
        q = p.loc[path]
        zoom.plot(q.lon, q.lat, color=color, lw=lw, solid_capstyle="round", zorder=3,
                  label=f"{name}: {mins:.0f} min, crowd exposure {c:.0f}")
        # Label where the route changes line.
        for i in range(1, len(path)):
            if p.line[path[i]] != p.line[path[i - 1]] and p.station[path[i]] not in (origin, destination):
                s = p.loc[path[i]]
                zoom.annotate(f"{s.station} ({s.line})", (s.lon, s.lat), xytext=(5, -10), textcoords="offset points",
                              fontsize=8, color=INK2, zorder=4)
    for name, offset, ha in ((origin, (-8, -4), "right"), (destination, (8, 4), "left")):
        q = p.loc[net.groups[name][0]]
        zoom.annotate(name, (q.lon, q.lat), xytext=offset, textcoords="offset points", fontsize=11, color=INK,
                      weight="bold", ha=ha, zorder=4)
    zoom.set_title(f"{origin} to {destination}", loc="left")
    zoom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02))
    cb = fig.colorbar(sc, ax=full, shrink=0.55, pad=0.02, location="bottom", aspect=30)
    cb.set_label("crowding index (1 = busiest 5% of station-hours)", color=INK2)
    cb.outline.set_visible(False)
    fig.savefig(fig_dir / "route_map.png")
    plt.close(fig)
    return fast, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="docs/figures")
    args = ap.parse_args()
    out, fig_dir = Path(args.out), Path(args.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)
    net, _ = build(Path(args.data))
    entries = pd.read_csv(out / "platform_entries.csv.gz")
    platforms = pd.read_csv(out / "platforms.csv")
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    ridership(entries, platforms, fig_dir)
    budget(metrics, fig_dir)
    index, _ = C.crowding_index(entries, net.platforms)
    fast, best = route_map(net, index, fig_dir)
    print(f"example: fastest {fast.minutes:.1f} min crowd {fast.crowd:.1f}; best {best[0]:.1f} min crowd {best[1]:.1f}")
    print(sorted(p.name for p in fig_dir.glob("*.png")))


if __name__ == "__main__":
    main()
