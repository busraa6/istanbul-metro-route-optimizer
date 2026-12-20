"""Plan a trip: fastest route and least crowded route within a time budget.

    python -m metro_route.plan Kadıköy Levent --day Monday --hour 8 --extra 10
"""

import argparse
import difflib
from pathlib import Path

import pandas as pd

from . import crowding as C
from . import optimize as O
from .network import build, fold
from .route import Router

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def find(net, query: str) -> str:
    """Station group whose platform names best match the query."""
    q = fold(query)
    names = {fold(p.split(":", 1)[1]): g for g, ps in net.groups.items() for p in ps}
    names.update({fold(g): g for g in net.groups})
    if q in names:
        return names[q]
    hits = [n for n in names if q in n] or difflib.get_close_matches(q, list(names), n=1, cutoff=0.5)
    if not hits:
        raise SystemExit(f"no station matches '{query}'")
    return names[min(hits, key=lambda s: (len(s), s))]


def describe(router, path, label, minutes, crowd, transfers):
    p = router.net.platforms
    print(f"\n{label}: {minutes:.0f} min, {transfers} transfer(s), crowd exposure {crowd:.1f}")
    legs, start = [], 0
    for i in range(1, len(path) + 1):
        if i == len(path) or p.line[path[i]] != p.line[path[start]]:
            legs.append((p.line[path[start]], p.station[path[start]], p.station[path[i - 1]], i - 1 - start))
            start = i
    for line, a, b, n in legs:
        if n:
            print(f"  {line:4s} {a} -> {b} ({n} stop{'s' if n > 1 else ''})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("origin")
    ap.add_argument("destination")
    ap.add_argument("--day", default="monday")
    ap.add_argument("--hour", type=int, default=8)
    ap.add_argument("--extra", type=float, default=10, help="minutes you accept on top of the fastest route")
    ap.add_argument("--data", default="data")
    ap.add_argument("--entries", default="results/platform_entries.csv.gz")
    args = ap.parse_args()
    net, _ = build(Path(args.data))
    weekday = DAYS.index(args.day.lower())
    index, _ = C.crowding_index(pd.read_csv(args.entries), net.platforms)
    R = Router(net, weekday, args.hour, C.for_hour(index, weekday, args.hour))
    a, b = find(net, args.origin), find(net, args.destination)
    print(f"{a} -> {b}, {args.day.capitalize()} {args.hour:02d}:00")
    fast = R.search(net.groups[a], net.groups[b], astar=True)
    if fast is None:
        raise SystemExit("no route at this hour")
    describe(R, fast.platforms, "Fastest", fast.minutes, fast.crowd, fast.transfers)
    best, _ = O.exact(R, net.groups[a], net.groups[b], fast.minutes + args.extra)
    if best[1] < fast.crowd - 1e-9:
        describe(R, best[3], f"Least crowded within +{args.extra:g} min", best[0], best[1], best[2])
        print(f"\n  {100 * (1 - best[1] / fast.crowd):.0f}% less crowd exposure for {best[0] - fast.minutes:.0f} "
              f"more minutes")
    else:
        print(f"\nNo less crowded route within +{args.extra:g} min.")


if __name__ == "__main__":
    main()
