"""Station crowding from ridership: entries per hour at each platform, matched from the IBB station codes.

The ridership data counts card validations when passengers enter a station, by line and station code
(for example "M2 / LEVENT GUNEY"). It does not say where passengers leave or which trains they ride, so the
crowding index here describes how busy a station is, not how full the trains are.
"""

import difflib
import re

import pandas as pd

from .network import Network, fold

# Ridership line names -> network line codes that use the same stations
LINES = {
    "M1": ["M1A", "M1B"], "MARMARAY": ["B1", "B1S"], "TCDD-HB": ["B2"], "TCDD-GH": ["M11"], "TUNEL": ["F2"],
    "M2": ["M2", "M2A"], "M3": ["M3", "M3A"], "M9": ["M9", "M3A"],
}
# Words in station codes that describe an entrance, not the station
NOISE = r"\b(kuzey|guney|dogu|bati|hol|giris|cikis|istasyonu|istasyon|mah|mahallesi|metro|m\d+[ab]?|t\d|f\d|\d+)\b"
# Station codes the string matching gets wrong or cannot match: (ridership line, code) -> station name.
# None marks stations on line extensions that the GTFS timetable does not contain.
OVERRIDES = {
    ("M1", "KARTALTEPE"): "Kocatepe", ("M1", "HAVAALANI"): "Atatürk Havalimanı",
    ("M1", "IDTM"): "DTM - İstanbul Fuar Merkezi",
    ("M2", "SEYRANTEPE 1 BATI"): "Seyrantepe", ("M2", "SEYRANTEPE 2 DOGU"): "Seyrantepe",
    ("M2", "SEYRANTEPE 3 STAD GIRISI"): "Seyrantepe", ("M2", "4 LEVENT 2 GUNEY"): "4. Levent",
    ("M2", "4 LEVENT KUZEY"): "4. Levent",
    ("M3", "TOPLU KONUTLAR"): None, ("M3", "KAYASEHIR MERKEZ"): None, ("M3", "ONURKENT"): None,
    ("M3", "SEHIR HASTANESI"): None,
    ("T1", "ATATURK OGRENCI YURDU"): "Cevizlibağ - AÖY",
    ("T5", "ALIBEYKOY"): "Alibeyköy Merkez",
    ("TCDD-GH", "HAVALIMANI  (TERMINAL 1)"): "Yeni Havalimanı - 1",
    ("MARMARAY", "FLORYA AQUA"): "Florya Akvaryum",
}
MIN_SCORE = 0.6


def _clean(code: str) -> str:
    return re.sub(r"\s+", " ", re.sub(NOISE, " ", fold(code))).strip()


def match_codes(net: Network, ridership: pd.DataFrame) -> pd.DataFrame:
    """One row per (line_name, station code) with the matched station name and a similarity score."""
    p = net.platforms
    rows = []
    for (line_name, code), _ in ridership.groupby(["line_name", "station_poi_desc_cd"]):
        lines = LINES.get(line_name, [line_name])
        cands = p[p.line.isin(lines)].station.unique()
        if (line_name, code) in OVERRIDES:
            name, score = OVERRIDES[(line_name, code)], 1.0
            assert name is None or name in set(cands), (line_name, code, name)
        elif len(cands) == 0:
            name, score = None, 0.0
        else:
            c = _clean(code)
            scored = [(difflib.SequenceMatcher(None, c, _clean(s)).ratio(), s) for s in cands]
            # A code that contains the whole station name (or the reverse) is a match regardless of length.
            scored += [(0.99, s) for s in cands if _clean(s) and (_clean(s) in c or c in _clean(s)) and c]
            score, name = max(scored)
            if score < MIN_SCORE:
                name = None
        rows.append({"line_name": line_name, "code": code, "station": name, "score": round(score, 3),
                     "lines": "|".join(lines)})
    return pd.DataFrame(rows)


def platform_entries(net: Network, ridership: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Mean entries per platform, weekday and hour. Codes matched to a station count for every line in `lines`."""
    m = matches.dropna(subset=["station"])
    r = ridership.merge(m, left_on=["line_name", "station_poi_desc_cd"], right_on=["line_name", "code"])
    r = r.assign(line=r["lines"].str.split("|")).explode("line")
    r["platform"] = r.line + ":" + r.station
    r = r[r.platform.isin(net.platforms.index)]
    return r.groupby(["platform", "weekday", "hour"])[["passengers", "transfer_passengers"]].sum().reset_index()


def crowding_index(entries: pd.DataFrame, platforms: pd.DataFrame | None = None, quantile=0.95):
    """Crowding index per (platform, weekday, hour): entries per hour divided by a reference level.

    The reference is the given quantile of all weekday platform-hours between 07:00 and 21:00, so an index of 1
    means a station as busy as the busiest 5% of weekday daytime station-hours. Platforms without ridership data
    get the median index of their line at that hour, or of the whole network for lines without any data
    (if `platforms` is given).
    """
    ref = entries[(entries.weekday < 5) & entries.hour.between(7, 20)].passengers.quantile(quantile)
    idx = {(r.platform, r.weekday, r.hour): r.passengers / ref for r in entries.itertuples()}
    if platforms is not None:
        e = entries.assign(line=entries.platform.str.split(":").str[0], index=entries.passengers / ref)
        med = e.groupby(["line", "weekday", "hour"])["index"].median().to_dict()
        med_all = e.groupby(["weekday", "hour"])["index"].median().to_dict()
        missing = sorted(set(platforms.index) - set(entries.platform))
        for (w, h), v_all in med_all.items():
            for pid in missing:
                idx[(pid, w, h)] = med.get((pid.split(":")[0], w, h), v_all)
    return idx, float(ref)


def for_hour(index: dict, weekday: int, hour: int) -> dict:
    return {p: v for (p, w, h), v in index.items() if w == weekday and h == hour}
