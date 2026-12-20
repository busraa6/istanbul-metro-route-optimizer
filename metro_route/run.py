"""Build the network, compute crowding, and run the routing experiments.

    python -m metro_route.run --data data --out results
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import crowding as C
from . import optimize as O
from .network import build, download
from .route import Router

# Times of the week used in the experiments: (label, weekday, hour)
SLOTS = [("Monday 08:00", 0, 8), ("Wednesday 13:00", 2, 13), ("Thursday 18:00", 3, 18), ("Saturday 15:00", 5, 15)]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--ridership", default="data/ridership.csv", help="output of python -m metro_route.ridership")
    ap.add_argument("--out", default="results")
    ap.add_argument("--pairs", type=int, default=500, help="random origin-destination pairs per time slot")
    ap.add_argument("--extra", type=float, nargs="+", default=[5.0, 10.0], help="time budgets: fastest + minutes")
    ap.add_argument("--bayes-pairs", type=int, default=100, help="pairs per slot also solved with Bayesian opt.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    download(Path(args.data))
    net, info = build(Path(args.data))
    p = net.platforms
    log(f"{p.line.nunique()} lines, {len(p)} platforms, {len(net.groups)} stations, {len(net.rides)} ride edges, "
        f"{len(net.transfers)} transfer edges")
    p.assign(group=pd.Series({m: g for g, ms in net.groups.items() for m in ms})).to_csv(
        out / "platforms.csv", index_label="platform")
    net.transfers.to_csv(out / "transfers.csv", index=False)

    rid = pd.read_csv(args.ridership, dtype={"line_name": str, "station_poi_desc_cd": str})
    rid_info = json.loads(Path(args.ridership).with_suffix(".json").read_text())
    matches = C.match_codes(net, rid)
    matches.to_csv(out / "station_codes.csv", index=False)
    total = rid.groupby(["line_name", "station_poi_desc_cd"]).passengers.sum()
    matched = matches.dropna(subset=["station"]).set_index(["line_name", "code"]).index
    share = total[total.index.isin(matched)].sum() / total.sum()
    log(f"station codes matched: {matches.station.notna().sum()} of {len(matches)}, {100 * share:.1f}% of entries")
    entries = C.platform_entries(net, rid, matches)
    entries.to_csv(out / "platform_entries.csv.gz", index=False)
    index, ref = C.crowding_index(entries, net.platforms)
    log(f"crowding reference (95th percentile of weekday daytime station-hours): {ref:.0f} entries per hour")

    rng = random.Random(args.seed)
    names = sorted(net.groups)
    pairs = [tuple(rng.sample(names, 2)) for _ in range(args.pairs)]
    rows, search_rows = [], []
    for label, weekday, hour in SLOTS:
        R = Router(net, weekday, hour, C.for_hour(index, weekday, hour))
        t_slot = time.time()
        for i, (a, b) in enumerate(pairs):
            A, B = net.groups[a], net.groups[b]
            t0 = time.perf_counter()
            dij = R.search(A, B)
            t1 = time.perf_counter()
            ast = R.search(A, B, astar=True)
            t2 = time.perf_counter()
            if dij is None:
                continue
            assert abs(dij.cost - ast.cost) < 1e-9, (a, b)
            search_rows.append({"slot": label, "pair": i, "dijkstra_expanded": dij.expanded,
                                "astar_expanded": ast.expanded, "dijkstra_ms": 1000 * (t1 - t0),
                                "astar_ms": 1000 * (t2 - t1)})
            for extra in args.extra:
                budget = dij.minutes + extra
                t3 = time.perf_counter()
                ex, n_routes = O.exact(R, A, B, budget)
                t4 = time.perf_counter()
                sw = O.sweep(R, A, B, budget)
                t5 = time.perf_counter()
                row = {"slot": label, "pair": i, "origin": a, "destination": b, "extra": extra,
                       "fastest_minutes": dij.minutes, "fastest_crowd": dij.crowd,
                       "fastest_transfers": dij.transfers,
                       "best_minutes": ex[0], "best_crowd": ex[1], "best_transfers": ex[2],
                       "routes_in_budget": n_routes,
                       "sweep_minutes": sw.minutes, "sweep_crowd": sw.crowd,
                       "exact_ms": 1000 * (t4 - t3), "sweep_ms": 1000 * (t5 - t4)}
                if i < args.bayes_pairs:
                    t6 = time.perf_counter()
                    bo = O.bayes(R, A, B, budget, seed=args.seed)
                    row.update({"bayes_minutes": bo.minutes if bo else np.nan,
                                "bayes_crowd": bo.crowd if bo else np.nan,
                                "bayes_ms": 1000 * (time.perf_counter() - t6)})
                rows.append(row)
        log(f"{label}: {len(pairs)} pairs in {time.time() - t_slot:.0f} s")
    res = pd.DataFrame(rows)
    res.to_csv(out / "routes.csv", index=False)
    srch = pd.DataFrame(search_rows)
    srch.to_csv(out / "search.csv", index=False)

    summary = []
    for (label, extra), g in res.groupby(["slot", "extra"], sort=False):
        better = g.best_crowd < g.fastest_crowd - 1e-9
        red = 1 - g.best_crowd / g.fastest_crowd.where(g.fastest_crowd > 0)
        bo = g.dropna(subset=["bayes_crowd"])
        summary.append({
            "slot": label, "extra_minutes": extra, "pairs": len(g),
            "share_with_less_crowded_route": float(better.mean()),
            "median_crowd_reduction_when_better": float(red[better].median()),
            "mean_crowd_reduction_all": float(red.fillna(0).mean()),
            "median_extra_minutes_when_better": float((g.best_minutes - g.fastest_minutes)[better].median()),
            "sweep_optimal_share": float((g.sweep_crowd <= g.best_crowd + 1e-9).mean()),
            "bayes_optimal_share": float((bo.bayes_crowd <= bo.best_crowd + 1e-9).mean()) if len(bo) else None,
            "bayes_pairs": len(bo),
            "median_exact_ms": float(g.exact_ms.median()), "median_sweep_ms": float(g.sweep_ms.median()),
            "median_bayes_ms": float(bo.bayes_ms.median()) if len(bo) else None,
        })
        log(f"{label} +{extra:g} min: {100 * better.mean():.0f}% of pairs have a less crowded route, "
            f"median reduction {100 * red[better].median():.0f}%, sweep optimal "
            f"{100 * summary[-1]['sweep_optimal_share']:.0f}%, Bayes optimal "
            f"{100 * (summary[-1]['bayes_optimal_share'] or 0):.0f}%")
    search = {"pairs": int(len(srch)),
              "mean_expanded": {"dijkstra": float(srch.dijkstra_expanded.mean()),
                                "astar": float(srch.astar_expanded.mean())},
              "median_ms": {"dijkstra": float(srch.dijkstra_ms.median()), "astar": float(srch.astar_ms.median())}}
    log(f"search: Dijkstra expands {search['mean_expanded']['dijkstra']:.0f} nodes on average, "
        f"A* {search['mean_expanded']['astar']:.0f}")
    metrics = {"network": {"lines": int(p.line.nunique()), "platforms": int(len(p)), "stations": len(net.groups),
                           "ride_edges": int(len(net.rides)), "transfer_edges": int(len(net.transfers)),
                           "estimated_lines": sorted(p[p.estimated].line.unique()), **info},
               "ridership": {**rid_info, "codes": int(len(matches)),
                             "codes_matched": int(matches.station.notna().sum()),
                             "entries_matched_share": float(share), "crowding_reference_per_hour": ref},
               "search": search, "budget": summary, "slots": [s[0] for s in SLOTS]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
