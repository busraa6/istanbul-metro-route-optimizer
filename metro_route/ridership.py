"""Mean rail passengers per station, weekday and hour from the IBB hourly public transport data.

    python -m metro_route.ridership --months 202402 --out data/ridership.csv

Each monthly file is 1.6 to 1.8 GB. It is downloaded (with resume, since the server drops long connections),
aggregated chunk by chunk, and deleted.
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

CATALOG = "https://data.ibb.gov.tr/api/3/action/package_show?id=hourly-public-transport-data-set"
COLUMNS = ["transition_date", "transition_hour", "road_type", "line_name", "station_poi_desc_cd",
           "transfer_type", "number_of_passenger"]


def month_urls() -> dict:
    with urllib.request.urlopen(CATALOG, timeout=60) as r:
        resources = json.load(r)["result"]["resources"]
    return {res["url"].rsplit("_", 1)[-1][:6]: res["url"] for res in resources}


def fetch(url: str, path: Path, log=print, tries=50):
    """Download url to path, resuming after dropped connections, until the size matches Content-Length."""
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
    for _ in range(tries):
        have = path.stat().st_size if path.exists() else 0
        if have >= size:
            return path
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "ab") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except (TimeoutError, OSError) as e:
            log(f"    connection dropped at {path.stat().st_size / 1e9:.2f} of {size / 1e9:.2f} GB ({e}), resuming")
    raise RuntimeError(f"could not download {url}")


def aggregate(months, raw_dir=Path("data/raw"), log=print) -> pd.DataFrame:
    """Mean daily passengers (and transfer passengers) per line code, station code, weekday and hour."""
    urls = month_urls()
    parts, dates, t0 = [], set(), time.time()
    raw_dir.mkdir(parents=True, exist_ok=True)
    for m in months:
        done = raw_dir / f"rail_{m}.csv.gz"  # per-month result, kept so a later failure needs no new download
        if done.exists():
            part = pd.read_csv(done, dtype={"transition_date": str, "transition_hour": str, "line_name": str,
                                            "station_poi_desc_cd": str})
            parts.append(part.set_index(["transition_date", "transition_hour", "line_name", "station_poi_desc_cd"]))
            dates.update((raw_dir / f"dates_{m}.txt").read_text().split())
            log(f"{m}: reusing {done}")
            continue
        n, month_parts, month_dates = 0, [], set()
        path = fetch(urls[m], raw_dir / f"hourly_transportation_{m}.csv", log)
        log(f"[{(time.time() - t0) / 60:5.1f} min] {m}: downloaded")
        with open(path, "rb") as stream:
            for ch in pd.read_csv(stream, usecols=COLUMNS, dtype=str, chunksize=1_000_000):
                n += len(ch)
                ch = ch[ch.transition_date.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)
                        & ch.transition_hour.str.fullmatch(r"\d{1,2}", na=False)]  # drops truncated rows
                month_dates.update(ch.transition_date.unique())
                ch = ch[ch.road_type == "RAYLI"]
                p = pd.to_numeric(ch.number_of_passenger, errors="coerce").fillna(0)
                ch = ch.assign(passengers=p, transfer_passengers=p.where(ch.transfer_type == "Aktarma", 0))
                month_parts.append(ch.groupby(["transition_date", "transition_hour", "line_name",
                                               "station_poi_desc_cd"])[["passengers", "transfer_passengers"]].sum())
        part = pd.concat(month_parts).groupby(level=[0, 1, 2, 3]).sum()
        part.reset_index().to_csv(done, index=False)
        (raw_dir / f"dates_{m}.txt").write_text("\n".join(sorted(month_dates)))
        parts.append(part)
        dates.update(month_dates)
        path.unlink()
        log(f"[{(time.time() - t0) / 60:5.1f} min] {m}: {n:,} rows")
    daily = pd.concat(parts).groupby(level=[0, 1, 2, 3]).sum().reset_index()
    daily["weekday"] = pd.to_datetime(daily.transition_date).dt.day_of_week  # Monday = 0
    daily["hour"] = daily.transition_hour.astype(int)
    n_days = pd.to_datetime(pd.Series(sorted(dates))).dt.day_of_week.value_counts()
    out = daily.groupby(["line_name", "station_poi_desc_cd", "weekday", "hour"])[
        ["passengers", "transfer_passengers"]].sum().reset_index()
    for c in ("passengers", "transfer_passengers"):
        out[c] = (out[c] / out.weekday.map(n_days)).round(2)  # days with no record count as zero
    out.attrs["days"] = {int(k): int(v) for k, v in n_days.sort_index().items()}
    out.attrs["first_day"], out.attrs["last_day"] = min(dates), max(dates)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", nargs="+", default=["202402"])
    ap.add_argument("--out", default="data/ridership.csv")
    args = ap.parse_args()
    out = aggregate(args.months)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    Path(args.out).with_suffix(".json").write_text(json.dumps(out.attrs, indent=1))
    print(out.attrs, len(out), "rows")


if __name__ == "__main__":
    main()
