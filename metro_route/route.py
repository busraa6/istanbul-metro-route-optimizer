"""Route search on the rail network: Dijkstra, A*, and the least crowded route within a time budget.

A route is a sequence of platforms. Its generalised cost is

    sum over rides      minutes * (1 + lam * crowding)
  + sum over boardings  walk minutes + half the headway of the line boarded
  + tau * number of transfers

With lam = tau = 0 the cost is the expected travel time. All edge costs are non-negative, so Dijkstra and A*
return the exact minimum. The A* heuristic is the straight-line distance to the destination divided by the
highest speed found on any edge of the network, which never overestimates the remaining cost.
"""

import heapq
import itertools
import math
from dataclasses import dataclass

import numpy as np

from .network import Network, haversine

DAYTYPES = {0: "weekday", 1: "weekday", 2: "weekday", 3: "weekday", 4: "weekday", 5: "saturday", 6: "sunday"}


@dataclass
class Route:
    platforms: list
    cost: float
    minutes: float
    crowd: float          # crowd-weighted ride minutes: sum of minutes * crowding
    transfers: int
    expanded: int         # nodes taken from the priority queue


class Router:
    """Routing for one weekday and hour; crowding is a dict platform -> crowding index."""

    def __init__(self, net: Network, weekday: int, hour: int, crowding: dict | None = None):
        self.net, self.weekday, self.hour = net, weekday, hour
        daytype = DAYTYPES[weekday]
        p = net.platforms
        self.line = p.line.to_dict()
        self.wait = {ln: net.headway(ln, daytype, hour) / 2 for ln in p.line.unique()}
        crowding = crowding or {}
        self.crowd = {k: crowding.get(k, 0.0) for k in p.index}
        # Adjacency: (to, minutes, crowd-minutes, is_transfer, walk)
        self.adj = {k: [] for k in p.index}
        for r in net.rides.itertuples():
            if math.isfinite(self.wait[self.line[r._1]]):
                c = 0.5 * (self.crowd[r._1] + self.crowd[r.to])
                self.adj[r._1].append((r.to, r.minutes, r.minutes * c, False, 0.0))
        for r in net.transfers.itertuples():
            self.adj[r._1].append((r.to, r.walk_minutes, 0.0, True, r.walk_minutes))
        self.lat, self.lon = p.lat.to_dict(), p.lon.to_dict()
        self.ids = list(p.index)
        self._lat, self._lon = p.lat.to_numpy(), p.lon.to_numpy()
        # Fastest straight-line speed over all edges (metres per cost-minute), for the A* heuristic.
        v = 0.0
        for u, edges in self.adj.items():
            for to, minutes, _, is_t, _ in edges:
                cost = minutes + (self.wait[self.line[to]] if is_t else 0.0)
                d = haversine(self.lat[u], self.lon[u], self.lat[to], self.lon[to])
                if cost > 0:
                    v = max(v, d / cost)
        self.v_max = v

    def edge_cost(self, to, minutes, crowd_min, is_transfer, lam, tau):
        if is_transfer:
            return minutes + self.wait[self.line[to]] + tau
        return minutes + lam * crowd_min

    def search(self, origin: list, goal: list, lam=0.0, tau=0.0, astar=False) -> Route | None:
        """Cheapest route from any platform in origin to any platform in goal."""
        goal_set = set(goal)
        hv = self.lower_bounds(goal) if astar else None

        def h(n):
            return hv[n] if astar else 0.0

        tie = itertools.count()
        best, prev, heap = {}, {}, []
        for o in origin:
            w = self.wait[self.line[o]]
            if math.isfinite(w):
                best[o], prev[o] = w, None
                heapq.heappush(heap, (w + h(o), next(tie), o))
        done, expanded = set(), 0
        while heap:
            _, _, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            expanded += 1
            if u in goal_set:
                return self._route(u, prev, best[u], lam, expanded)
            for to, minutes, crowd_min, is_t, _ in self.adj[u]:
                if to in done:
                    continue
                c = best[u] + self.edge_cost(to, minutes, crowd_min, is_t, lam, tau)
                if c < best.get(to, math.inf) - 1e-12:
                    best[to], prev[to] = c, u
                    heapq.heappush(heap, (c + h(to), next(tie), to))
        return None

    def lower_bounds(self, goal) -> dict:
        """Straight-line distance to the nearest goal platform divided by the fastest speed, for every platform."""
        g_lat = np.array([self.lat[x] for x in goal])
        g_lon = np.array([self.lon[x] for x in goal])
        d = haversine(self._lat[:, None], self._lon[:, None], g_lat[None, :], g_lon[None, :]).min(axis=1)
        return dict(zip(self.ids, d / self.v_max))

    def _route(self, end, prev, cost, lam, expanded):
        path = [end]
        while prev[path[-1]] is not None:
            path.append(prev[path[-1]])
        path.reverse()
        m, c, t = self.measure(path)
        return Route(path, cost, m, c, t, expanded)

    def measure(self, path):
        """Expected minutes (rides, walks and waits), crowd-weighted ride minutes, and transfers of a path."""
        minutes, crowd, transfers = self.wait[self.line[path[0]]], 0.0, 0
        for u, v in zip(path[:-1], path[1:]):
            edge = next(e for e in self.adj[u] if e[0] == v)
            if edge[3]:
                minutes += edge[1] + self.wait[self.line[v]]
                transfers += 1
            else:
                minutes += edge[1]
                crowd += edge[2]
        return minutes, crowd, transfers

    def simple_paths(self, origin, goal, max_minutes, limit=5000):
        """All loop-free routes from origin to goal with expected time <= max_minutes, by depth-first search.

        A branch is cut as soon as its time plus the straight-line lower bound exceeds the budget, so the search
        stays small for budgets close to the fastest time. Returns (minutes, crowd, transfers, path) tuples.
        """
        goal_set = set(goal)
        lb = self.lower_bounds(goal)

        def bound(n):
            return lb[n]

        out = []
        for o in origin:
            w = self.wait[self.line[o]]
            if not math.isfinite(w):
                continue
            stack = [(o, w, 0.0, 0, [o], {o})]
            while stack and len(out) < limit:
                u, t, c, k, path, seen = stack.pop()
                if u in goal_set:
                    out.append((t, c, k, path))
                    continue
                for to, minutes, crowd_min, is_t, _ in self.adj[u]:
                    if to in seen:
                        continue
                    nt = t + minutes + (self.wait[self.line[to]] if is_t else 0.0)
                    if nt + bound(to) > max_minutes + 1e-9:
                        continue
                    stack.append((to, nt, c + (0.0 if is_t else crowd_min), k + int(is_t), path + [to],
                                  seen | {to}))
        return out
