"""Istanbul rail network from IBB open data: GTFS timetable, rail station points and transfers.

Lines, station order, run times and headways come from the GTFS feed. Lines that the feed does not contain
(M11, T5, F4) are added from the rail station points with estimated run times (see `EXTRA_LINES`).
"""

import io
import json
import math
import re
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

GTFS = "https://data.ibb.gov.tr/dataset/121a9892-7945-419a-9b89-49f6083926df/resource/{}/download/{}.csv"
GTFS_FILES = {
    "routes": "36b554c7-cae0-4b7e-978f-fc6a43664e88",
    "trips": "dcee1700-e59f-4a5f-8009-f602045a4507",
    "stop_times": "ac646b83-3b6f-4ca2-afb4-9071ab44d9af",
    "stops": "d1f7c258-bbc1-406f-9ab2-7a7c1797c673",
    "frequencies": "a4c86ce6-64da-41e2-9584-5d83b5fb895c",
    "calendar": "c84ca913-29ac-4f15-87cd-076aef3dccd6",
}
STATIONS_URL = ("https://data.ibb.gov.tr/dataset/04ec9805-2483-46c7-914f-30c50857a846/resource/"
                "3dc8203f-3613-48a8-85e9-24fffb7821ad/download/rayli_sistem_istasyon_poi_verisi.geojson")

# GTFS route names -> line codes used in this project
LINE_CODES = {"Marmaray": "B1", "Marmaray1": "B1S", "Marmaray2": "B2"}
MODES = {"0": "tram", "1": "metro", "2": "rail", "6": "cable car", "7": "funicular"}
DAYTYPES = ("weekday", "saturday", "sunday")

# Lines missing from the GTFS feed: station order, and the project name in the station points file.
# Run times are estimated from straight-line distance (see `estimate_run_times`).
EXTRA_LINES = {
    "M11": ("metro", "M11 Halkalı - İstanbul Havalimanı - Gayrettepe Metro Hattı",
            ["Gayrettepe", "Kağıthane", "Hasdal", "Kemerburgaz", "Göktürk", "İhsaniye", "Yeni Havalimanı - 1",
             "Kargo Terminali", "Taşoluk", "Arnavutköy"]),
    "T5": ("tram", "T5 Eminönü - Alibeyköy Cep Otogarı Tramvay Hattı",
           ["Eminönü", "Küçükpazar", "Cibali", "Fener", "Balat", "Ayvansaray", "Feshane", "Eyüpsultan Teleferik",
            "Eyüpsultan Devlet Hastanesi", "Silahtarağa Mahallesi", "Üniversite", "Alibeyköy Merkez",
            "Alibeyköy Metro", "Alibeyköy Cep Otogarı"]),
    "F4": ("funicular", "F4 Boğaziçi Üniversitesi / Hisarüstü-Aşiyan Füniküler Hattı",
           ["Rumeli Hisarüstü", "Aşiyan"]),
}
DETOUR = 1.25  # track length / straight-line distance, for the estimated lines
MAX_KMH = 80  # a GTFS run time implying a faster straight-line speed is treated as an error and estimated instead
# M11 is much faster than the other lines; its run times are scaled to the published Gayrettepe - airport time.
M11_AIRPORT_MINUTES = 35
WALK_SPEED = 1.2  # m/s
TRANSFER_RADIUS = 400  # m: platforms of different lines closer than this are a transfer, unless excluded below
# Pairs closer than TRANSFER_RADIUS that are not an official transfer, and official transfers that are farther apart.
NOT_TRANSFERS = {
    ("M4:Kadıköy", "T3:Kadıköy İDO"), ("M4:Kadıköy", "T3:Çarşı"), ("M4:Kadıköy", "T3:Damga Sokak"),
    ("F1:Kabataş", "T1:Fındıklı - Mimar Sinan Ü."), ("M7:Karadeniz Mah.", "T4:Cumhuriyet Mahallesi"),
    ("B1:Sirkeci", "T1:Gülhane"), ("B1S:Sirkeci", "T1:Gülhane"), ("T5:Eyüpsultan Teleferik", "TF2:Piyerloti"),
}
EXTRA_TRANSFERS = set()


def fold(name: str) -> str:
    """Lowercase ASCII form of a Turkish station name, for matching."""
    name = name.replace("İ", "i").replace("I", "ı").lower().replace("ı", "i")
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", name).strip()


def haversine(lat1, lon1, lat2, lon2):
    """Distance in metres."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def download(data_dir: Path) -> Path:
    gtfs = data_dir / "gtfs"
    gtfs.mkdir(parents=True, exist_ok=True)
    for name, rid in GTFS_FILES.items():
        path = gtfs / f"{name}.csv"
        if not path.exists():
            urllib.request.urlretrieve(GTFS.format(rid, name), path)
    path = data_dir / "rail_stations.geojson"
    if not path.exists():
        urllib.request.urlretrieve(STATIONS_URL, path)
    return data_dir


def seconds(t: str) -> int:
    h, m, s = (int(x) for x in t.split(":"))
    return 3600 * h + 60 * m + s


@dataclass
class Network:
    """Platforms are (line, station name) pairs; edges are rides between consecutive platforms and transfers."""
    platforms: pd.DataFrame            # index platform id; columns line, mode, station, lat, lon, order, estimated
    rides: pd.DataFrame                # from, to, minutes, estimated
    transfers: pd.DataFrame            # from, to, walk_minutes, metres
    headways: pd.DataFrame             # line, daytype, hour, minutes
    groups: dict = field(default_factory=dict)  # station group name -> list of platform ids

    def headway(self, line: str, daytype: str, hour: int) -> float:
        """Minutes between trains; inf if the line does not run in that hour."""
        return self._hw.get((line, daytype, hour), math.inf)

    def __post_init__(self):
        self._hw = {(r.line, r.daytype, r.hour): r.minutes for r in self.headways.itertuples()}


def _read(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    for enc in ("utf-8", "cp1254"):
        try:
            return pd.read_csv(io.StringIO(raw.decode(enc)), dtype=str)
        except UnicodeDecodeError:
            continue
    raise ValueError(path)


def _gtfs_lines(gtfs: Path):
    """Ordered stations, run times and departures for every rail line in the GTFS feed."""
    routes, trips, stop_times, stops = (_read(gtfs / f"{n}.csv") for n in ("routes", "trips", "stop_times", "stops"))
    freqs, cal = _read(gtfs / "frequencies.csv"), _read(gtfs / "calendar.csv")
    rail = routes[routes.agency_id.isin(["11", "4"]) & routes.route_type.isin(list(MODES))].copy()
    rail["line"] = rail.route_short_name.map(lambda s: LINE_CODES.get(s, s))
    rail.loc[rail.agency_id == "4", "route_type"] = "2"  # Marmaray (TCDD) is suburban rail
    trips = trips.merge(rail[["route_id", "line", "route_type"]], on="route_id")
    st = stop_times[stop_times.trip_id.isin(trips.trip_id)].copy()
    st["seq"] = st.stop_sequence.astype(int)
    st["arr"], st["dep"] = st.arrival_time.map(seconds), st.departure_time.map(seconds)
    st = st.sort_values(["trip_id", "seq"])
    pattern = st.groupby("trip_id").stop_id.agg(tuple).rename("pattern")
    trips = trips.merge(pattern, left_on="trip_id", right_index=True)
    stops = stops.set_index("stop_id")

    # Day types of every service; services valid only before 2022 are ignored.
    cal = cal[cal.end_date >= "20221231"]
    days = {s: [d for d, col in zip(DAYTYPES, ("monday", "saturday", "sunday")) if r[col] == "1"]
            for s, r in cal.set_index("service_id").iterrows()}

    platforms, rides, departures = [], [], []
    for line, g in trips.groupby("line"):
        mode = MODES[g.route_type.iloc[0]]
        # Station order: the longest stop pattern in direction 0.
        d0 = g[g.direction_id == "0"] if (g.direction_id == "0").any() else g
        counts = d0.pattern.value_counts()
        best = max(counts.index, key=lambda p: (len(p), counts[p]))
        order = []
        for i, sid in enumerate(best):
            s = stops.loc[sid]
            order.append(s.stop_name.strip())
            platforms.append({"line": line, "mode": mode, "station": s.stop_name.strip(), "order": i,
                              "lat": float(s.stop_lat), "lon": float(s.stop_lon), "estimated": False})
        # Run times: median over all trips (both directions) of departure-to-departure time between neighbours.
        x = st[st.trip_id.isin(g.trip_id)].merge(stops[["stop_name"]], left_on="stop_id", right_index=True)
        x["name"] = x.stop_name.str.strip()
        x["next_name"] = x.groupby("trip_id").name.shift(-1)
        x["next_dep"] = x.groupby("trip_id").dep.shift(-1)
        x = x.dropna(subset=["next_name"])
        x["minutes"] = (x.next_dep - x.dep) / 60
        med = x.groupby(["name", "next_name"]).minutes.median()
        for a, b in zip(order[:-1], order[1:]):
            for u, v in ((a, b), (b, a)):
                m = med.get((u, v), med.get((v, u), np.nan))
                rides.append({"from": f"{line}:{u}", "to": f"{line}:{v}", "minutes": float(m), "estimated": False})
        # Departures from the first stop of each trip, for headways.
        first = st[st.trip_id.isin(g.trip_id)].groupby("trip_id").dep.min()
        timed = g[~g.trip_id.isin(freqs.trip_id)]
        for r in timed.itertuples():
            departures.append((line, r.direction_id, r.service_id, first[r.trip_id]))
        for r in freqs.merge(g[["trip_id", "direction_id", "service_id"]], on="trip_id").itertuples():
            for t in range(seconds(r.start_time), seconds(r.end_time), int(r.headway_secs)):
                departures.append((line, r.direction_id, r.service_id, t))

    dep = pd.DataFrame(departures, columns=["line", "direction", "service", "t"])
    rows = []
    for (line, direction, service), g in dep.groupby(["line", "direction", "service"]):
        for daytype in days.get(service, []):
            hours = (g.t // 3600) % 24
            for hour, n in hours.value_counts().items():
                rows.append((line, direction, daytype, int(hour), n))
    hw = pd.DataFrame(rows, columns=["line", "direction", "daytype", "hour", "n"])
    hw = hw.groupby(["line", "direction", "daytype", "hour"]).n.sum().reset_index()
    hw = hw.groupby(["line", "daytype", "hour"]).n.mean().reset_index()  # average of the two directions
    hw["minutes"] = 60 / hw.n
    return pd.DataFrame(platforms), pd.DataFrame(rides), hw[["line", "daytype", "hour", "minutes"]]


def _ride_km(platforms, rides):
    p = platforms.assign(pid=platforms.line + ":" + platforms.station).set_index("pid")
    r = rides.join(p[["lat", "lon", "mode"]], on="from").join(p[["lat", "lon"]], on="to", rsuffix="_to")
    return pd.Series(haversine(r.lat, r.lon, r.lat_to, r.lon_to) / 1000, index=rides.index), r["mode"]


def fix_run_times(platforms, rides):
    """Average speed of each mode, including stops, and estimated times for implausible GTFS run times."""
    km, mode = _ride_km(platforms, rides)
    bad = km / (rides.minutes / 60) > MAX_KMH
    ok = ~bad & ~rides.estimated
    speed = (km[ok].groupby(mode[ok]).sum() / (rides.minutes[ok].groupby(mode[ok]).sum() / 60)).to_dict()
    rides = rides.copy()
    rides.loc[bad, "minutes"] = (60 * DETOUR * km[bad] / mode[bad].map(speed)).round(2)
    rides.loc[bad, "estimated"] = True
    return rides, speed


def _extra_lines(stations_path: Path, platforms, rides, headways):
    feats = json.loads(stations_path.read_text(encoding="utf-8"))["features"]
    rides, speed = fix_run_times(platforms, rides)
    new_p, new_r, new_h = [], [], []
    for line, (mode, project, names) in EXTRA_LINES.items():
        pts = {f["properties"]["ISTASYON"].strip(): f["geometry"]["coordinates"]
               for f in feats if f["properties"]["PROJE_ADI"] == project}
        coords = [pts[n] for n in names]
        for i, (n, (lon, lat)) in enumerate(zip(names, coords)):
            new_p.append({"line": line, "mode": mode, "station": n, "order": i, "lat": lat, "lon": lon,
                          "estimated": True})
        for i in range(len(names) - 1):
            (lon1, lat1), (lon2, lat2) = coords[i], coords[i + 1]
            km = haversine(lat1, lon1, lat2, lon2) / 1000 * DETOUR
            minutes = round(60 * km / speed[mode], 2)
            for u, v in ((names[i], names[i + 1]), (names[i + 1], names[i])):
                new_r.append({"from": f"{line}:{u}", "to": f"{line}:{v}", "minutes": minutes, "estimated": True})
        if line == "M11":
            airport = names.index("Yeni Havalimanı - 1")
            rows = new_r[-2 * (len(names) - 1):]
            scale = M11_AIRPORT_MINUTES / sum(r["minutes"] for r in rows[: 2 * airport: 2])
            for r in rows:
                r["minutes"] = round(r["minutes"] * scale, 2)
        # Headway: median of the GTFS lines of the same mode at that day type and hour.
        modes = platforms.drop_duplicates("line").set_index("line")["mode"]
        same = headways[headways.line.map(modes) == ("rail" if line == "M11" else mode)]
        for (daytype, hour), m in same.groupby(["daytype", "hour"]).minutes.median().items():
            new_h.append({"line": line, "daytype": daytype, "hour": hour, "minutes": m})
    return (pd.concat([platforms, pd.DataFrame(new_p)], ignore_index=True),
            pd.concat([rides, pd.DataFrame(new_r)], ignore_index=True),
            pd.concat([headways, pd.DataFrame(new_h)], ignore_index=True), speed)


def _transfers(platforms):
    """Platforms of different lines within TRANSFER_RADIUS metres of each other."""
    p = platforms.reset_index(drop=True)
    d = haversine(p.lat.values[:, None], p.lon.values[:, None], p.lat.values[None, :], p.lon.values[None, :])
    rows = []
    for i, j in zip(*np.nonzero(d <= TRANSFER_RADIUS)):
        a, b = p.iloc[i], p.iloc[j]
        key = (f"{a.line}:{a.station}", f"{b.line}:{b.station}")
        if a.line == b.line or key in NOT_TRANSFERS or key[::-1] in NOT_TRANSFERS:
            continue
        rows.append({"from": key[0], "to": key[1], "metres": round(float(d[i, j]))})
    for u, v in EXTRA_TRANSFERS:
        pu, pv = p.set_index(p.line + ":" + p.station).loc[[u, v]].itertuples()
        m = round(float(haversine(pu.lat, pu.lon, pv.lat, pv.lon)))
        rows += [{"from": u, "to": v, "metres": m}, {"from": v, "to": u, "metres": m}]
    t = pd.DataFrame(rows)
    # Walking time between platforms: at least 2 minutes, more for platforms far apart.
    t["walk_minutes"] = np.maximum(2.0, 1.0 + t.metres / WALK_SPEED / 60).round(2)
    return t


def build(data_dir: Path) -> tuple[Network, dict]:
    data_dir = Path(data_dir)
    platforms, rides, headways = _gtfs_lines(data_dir / "gtfs")
    platforms, rides, headways, speed = _extra_lines(data_dir / "rail_stations.geojson", platforms, rides, headways)
    platforms.index = platforms.line + ":" + platforms.station
    transfers = _transfers(platforms)
    # Station groups: platforms connected by transfers form one station.
    parent = {p: p for p in platforms.index}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in transfers.itertuples():
        parent[find(r._1)] = find(r.to)
    groups = {}
    for p in platforms.index:
        groups.setdefault(find(p), []).append(p)
    # A station group is named after its shortest platform name; names used by several groups get the lines added.
    short = {k: min({platforms.loc[m, "station"] for m in v}, key=lambda s: (len(s), s)) for k, v in groups.items()}
    counts = pd.Series(list(short.values())).value_counts()
    named = {}
    for k, members in groups.items():
        name = short[k]
        if counts[name] > 1:
            name = f"{name} ({'/'.join(sorted({platforms.loc[m, 'line'] for m in members}))})"
        named[name] = members
    net = Network(platforms, rides, transfers, headways, named)
    return net, {"mode_speed_kmh": {k: round(v, 1) for k, v in speed.items()},
                 "estimated_rides": int(rides.estimated.sum())}
