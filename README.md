# Istanbul rail route optimizer

Route planning on Istanbul's rail network (metro, tram, Marmaray, funiculars and cable cars) that trades travel
time against station crowding. The network is built from the official IBB timetable (GTFS), crowding comes
from hourly Istanbulkart entries, and three solvers for the least crowded route within a time budget are
compared against the exact optimum.

- Original project: spring 2025, YZV 202E Optimization for Data Science, Istanbul Technical University, with
  Gonca Kaplan and Sude Dilay Tunç.
- Rebuilt: December 2026. The rebuild turns the notebook into a package, builds the network from the official
  timetable instead of scraped station lists, and evaluates the solvers on 1,600 random trips.
- **Data period: 2024.** Crowding comes from the ridership of **February 2024**, and the timetable is the IBB GTFS
  feed whose service calendars run from 31 December 2022 to 31 December 2024. All results describe the network
  and passenger flows of that period; lines opened later and changes in ridership since then are not reflected,
  and another month or year would give different crowding values and routes.

## Optimization and search techniques

| Technique | Where it is used |
|---|---|
| Graph modelling | Platforms (one line at one station) as nodes; ride, transfer and boarding edges carry time, crowding and headway-based waiting for the day type and hour |
| Dijkstra's algorithm (binary heap) | Exact shortest route under the generalised cost; reference for every other solver |
| A* search | Admissible and consistent heuristic (straight-line distance / fastest network speed), computed for all nodes at once with NumPy; same routes as Dijkstra with 24% fewer node expansions |
| Multi-objective scalarisation | One cost that combines minutes, crowding (weight λ) and transfers (penalty τ) |
| Resource-constrained shortest path | Least crowded route subject to a travel-time budget (fastest + 5 or + 10 minutes) |
| Branch and bound | Exact solver: depth-first enumeration of loop-free routes, pruning a branch when its time plus the A* lower bound exceeds the budget |
| Lagrangian relaxation (parametric λ sweep) | Relaxes the time constraint into the cost; reaches only routes on the convex hull of the time-crowding trade-off |
| Bayesian optimisation | Gaussian process search over (λ, τ) with a penalty for exceeding the budget; compared against the exact optimum |
| Pareto front | Routes not beaten on both time and crowding, used to explain where the λ sweep fails |
| Union-find | Groups platforms connected by transfers into stations, deterministically named |
| Experimental evaluation | 1,517 trips at four times of the week; optimality rate, relative gap and run time of each solver against the exact solution |

## Result in one paragraph

With February 2024 crowding, on a Monday at 08:00 the fastest route from Kadıköy to Levent takes 44 minutes through Ayrılık Çeşmesi, Marmaray
and Yenikapı. Accepting up to 10 more minutes, the least crowded route goes through Sirkeci, the T1 tram and the
historic Tünel funicular to Şişhane, avoiding Yenikapı: 51 minutes with 18% less crowd exposure. Over 400 random
trips at four times of the week, **69% of trips have a less crowded route within 10 extra minutes** (45 to 48%
within 5), and the median saving on those trips is 10 to 13% for about 7 extra minutes. The exact optimum is
cheap to compute on this network (median 3 to 10 ms per trip). A sweep over the crowding weight finds it for 73 to
85% of trips, and Bayesian optimisation of the cost weights for 63 to 85% at 100 to 400 times the cost. A* returns
the same routes as Dijkstra with 24% fewer node expansions.

![Fastest and least crowded route from Kadıköy to Levent, and station crowding on Monday at 08:00](docs/figures/route_map.png)

## Data

All data is open data of the Istanbul Metropolitan Municipality (IBB) from [data.ibb.gov.tr](https://data.ibb.gov.tr),
used under the IBB Open Data License. `metro_route.network.download` fetches the network files and
`metro_route.ridership` the ridership; the raw files are not stored in this repository.

| Source | Used for |
|---|---|
| [Public Transport GTFS Data](https://data.ibb.gov.tr/dataset/public-transport-gtfs-data), service period 2023 - 2024 | lines, station order and coordinates, run times between stations (median over all trips), trains per hour for weekdays, Saturdays and Sundays |
| [Rail System Station Points](https://data.ibb.gov.tr/dataset/rayli-sistem-istasyon-noktalari-verisi) | coordinates of M11, T5 and F4, which the GTFS feed does not contain |
| [Rail Systems Transfer Information](https://data.ibb.gov.tr/dataset/rayli-sistemlere-ait-aktarma-bilgileri) | check of the transfer list |
| [Hourly Public Transport Data Set](https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set), February 2024 | entries per station code and hour (29 days, 3.1 to 3.2 million rail entries per weekday) |

**Network.** 26 lines, 288 platforms (a platform is one line at one station), 236 stations and 64 transfers.
Marmaray appears as B1 (Gebze - Halkalı) and B1S (the short service Söğütlüçeşme - Zeytinburnu); B2 is Halkalı -
Bahçeşehir. Line extensions that are not in the GTFS feed, such as M4 to Sabiha Gökçen and M3 to Kayaşehir, are
not part of the network.

- **Run times** come from the timetable. Three M7 segments whose timetabled time implies more than 80 km/h in a
  straight line are replaced by a distance-based estimate. M11, T5 and F4 have estimated run times: straight-line
  distance times 1.25 at the average speed of their mode in the timetable, with M11 scaled to its published
  Gayrettepe - airport time of 35 minutes.
- **Transfers** connect platforms of different lines within 400 m of each other, minus eight pairs that are close
  but not official transfers (for example Sirkeci Marmaray - Gülhane tram). Walking time is one minute plus the
  distance at 1.2 m/s, at least two minutes.
- **Waiting** at the first station and at every transfer is half the headway of the line boarded, for the day type
  and hour of the trip.

**Ridership.** The hourly data gives Istanbulkart entries per line, station code (often one code per entrance)
and hour. 314 of 337 rail station codes, carrying 98% of all entries, are matched to a platform by name, with
12 codes fixed by hand. Most unmatched codes belong to lines or extensions outside the network, such as the new Sirkeci - Kazlıçeşme line; two small T1 codes could not be identified. Entries are averaged per
weekday and hour over the days of the month. Platforms without data get the median of their line at that hour.
Other monthly files checked (November and December 2023, May 2024) end before the end of the month and contain
about twice as many entries per day as February, so they were not used.

![Rail entries by hour and the busiest stations](docs/figures/ridership.png)

## Method

**Crowding index.** Entries per hour at a platform, divided by 2,971, the 95th percentile of all weekday station-hours
between 07:00 and 21:00. An index of 1 means a station as busy as the busiest 5% of daytime station-hours. A ride
between two stations gets the mean index of its two ends. The data records where passengers enter, not where they
leave or which trains they take, so this measures how busy stations are rather than how full trains are.

**Cost of a route.**

```text
cost = Σ rides      minutes · (1 + λ · crowding)
     + Σ boardings  walking minutes + headway / 2
     + τ · transfers
```

With λ = τ = 0 the cost is the expected travel time. **Crowd exposure** of a route is Σ minutes · crowding over
its rides, in crowd-weighted minutes. All edge costs are non-negative, so Dijkstra's algorithm gives the exact
cheapest route. **A\*** uses the straight-line distance to the nearest destination platform divided by the fastest
speed found on any edge of the network (72 km/h). This never overestimates the remaining cost, so A* returns
the same routes as Dijkstra.

**Least crowded route within a time budget.** Among all routes whose expected time is at most the fastest time
plus 5 or 10 minutes, find the one with the least crowd exposure. This is a resource-constrained shortest path
problem. Three solvers are compared:

| Solver | How |
|---|---|
| exact | depth-first enumeration of every loop-free route within the budget, cutting a branch as soon as its time plus the A* lower bound exceeds the budget |
| λ sweep | A* with cost time + λ · crowd exposure for 14 values of λ from 0 to 32, best route within the budget |
| Bayesian optimisation | 20 evaluations (5 random, 15 guided) of (λ, τ), each one A* search, minimising crowd exposure + 100 · minutes over budget |

The λ sweep is the parametric (Lagrangian) approach: it can only find routes on the convex hull of the time -
crowding trade-off, so it misses optimal routes that lie inside the hull. Bayesian optimisation searches the same
weights with a learned model of the objective, but a route is a step function of the weights, which gives the
model little to learn from.

**Experiment.** 400 random pairs of stations, at four times of the week: Monday 08:00, Wednesday 13:00, Thursday
18:00 and Saturday 15:00. Pairs with no service at that hour (for example the cable cars outside their hours) are
skipped, leaving 353 to 392 trips per slot (1,517 in total). Bayesian optimisation is run on the first 100 pairs
of each slot (90 to 98 trips with service).

## Results

All numbers below use the February 2024 ridership and the 2023 - 2024 timetable. The fastest route takes a median of 58 minutes with 2.0 transfers on average.

| Time | Budget | Trips with a less crowded route | Median saving on those trips | Median extra minutes | λ sweep optimal | Bayesian opt. optimal |
|---|---|---|---|---|---|---|
| Monday 08:00 | +5 min | 46% | 8.2% | 4.1 | 85% | 85% |
| Monday 08:00 | +10 min | 69% | 11.0% | 7.3 | 75% | 71% |
| Wednesday 13:00 | +5 min | 46% | 8.4% | 3.6 | 85% | 81% |
| Wednesday 13:00 | +10 min | 69% | 10.3% | 7.2 | 76% | 68% |
| Thursday 18:00 | +5 min | 45% | 10.4% | 3.7 | 80% | 79% |
| Thursday 18:00 | +10 min | 69% | 13.2% | 6.9 | 73% | 63% |
| Saturday 15:00 | +5 min | 48% | 8.8% | 3.6 | 85% | 78% |
| Saturday 15:00 | +10 min | 69% | 10.0% | 6.7 | 78% | 69% |

"Optimal" means the solver found a route with the same crowd exposure as the exact optimum.

![Share of trips with a less crowded route, and the saving](docs/figures/budget.png)

- **The trade-off is real but moderate.** With 10 extra minutes, more than two in three trips can avoid some
  crowding, and a quarter of those save 20% or more. The evening peak gives the largest savings.
- **Less crowding usually means more transfers.** 87% of the less crowded routes within +10 minutes have more
  transfers than the fastest route (1.2 more on average), because they leave a busy trunk line such as
  Marmaray through Yenikapı or M2 through Şişli for smaller lines. Crowding on transfer platforms is not counted,
  so a rider who dislikes transfers would set τ above zero.
- **Exact is cheap here, with a tail.** Within +10 minutes there are a median of 12 loop-free routes per trip (at
  most 142), and enumeration takes a median of 9 ms; the 95th percentile is 0.6 s and the slowest trip took 23 s.
  The λ sweep takes about 5 ms for every trip and misses the optimum for one trip in four; its average excess over
  the optimum is 1%, its worst 35%. Bayesian optimisation takes about 1 s per trip and finds the optimum less
  often than the sweep (68% against 75% within +10 minutes, average excess 4%). On this network the exact method
  is the right choice, with the sweep as a fast fallback for trips where enumeration takes too long.

**Dijkstra and A\*.** Over 1,517 searches A* expands 115 nodes on average against 152 for Dijkstra (24% fewer)
and returns the same cost every time. On a graph of 288 nodes, computing the heuristic costs about as much as the
expansions it saves: both take a median of 0.3 ms per search.

## Changes from the original project

| Original (spring 2025) | Rebuild (December 2026) |
|---|---|
| Station order scraped from metro.istanbul and marmaray.istanbul | Lines, station order, run times and headways from the official GTFS feed; M11, T5 and F4 from IBB station coordinates |
| 2 minutes between stations, 5 minutes per transfer | Timetabled run times; transfers with walking time from the platform distance and waiting time from the headway at that hour |
| Transfers from station-name similarity, corrected by hand | Transfers from platform distance, checked against the official transfer list |
| Passenger totals per day and six time bands | Mean entries per platform for every weekday and hour |
| A* with a cost combining passenger counts, transfers and route length; Bayesian optimisation of the weights | One cost in minutes, A* with an admissible heuristic, least crowded route within a time budget solved exactly and compared with a λ sweep and Bayesian optimisation |
| Interactive notebook widget | Command-line planner and a reproducible experiment script |

## Reproduce

```bash
pip install -r requirements.txt
python -m metro_route.ridership --months 202402 --out data/ridership.csv   # 1.6 GB download, a few minutes
python -m metro_route.run --data data --out results                         # downloads the network files, about 35 min
python -m metro_route.plots --data data --out results --figures docs/figures
```

`run.py` spends most of its time in Bayesian optimisation; `--bayes-pairs 0` skips it and finishes in a few
minutes. Everything runs on a CPU.

To plan a trip:

```text
$ python -m metro_route.plan Kadıköy Levent --day monday --hour 8 --extra 10
Kadıköy -> Levent, Monday 08:00

Fastest: 44 min, 2 transfer(s), crowd exposure 39.8
  M4   Kadıköy -> Ayrılık Çeşmesi (1 stop)
  B1S  Ayrılıkçeşme -> Yenikapı (3 stops)
  M2   Yenikapı -> Levent (8 stops)

Least crowded within +10 min: 51 min, 4 transfer(s), crowd exposure 32.5
  M4   Kadıköy -> Ayrılık Çeşmesi (1 stop)
  B1S  Ayrılıkçeşme -> Sirkeci (2 stops)
  T1   Sirkeci -> Karaköy (2 stops)
  F2   Karaköy -> Beyoğlu (1 stop)
  M2   Şişhane -> Levent (5 stops)

  18% less crowd exposure for 7 more minutes
```

### Repository layout

```text
metro_route/
  network.py       GTFS and station points to platforms, rides, transfers and headways
  ridership.py     download and aggregation of the hourly ridership data
  crowding.py      station code matching and the crowding index
  route.py         Dijkstra, A*, route measures and route enumeration
  optimize.py      least crowded route within a budget: exact, λ sweep, Bayesian optimisation
  run.py           experiments
  plan.py          command-line trip planner
  plots.py         figures
results/           metrics.json, routes.csv (every trip and solver), search.csv, platforms.csv, transfers.csv,
                   station_codes.csv (ridership code matching), platform_entries.csv.gz, run log
docs/figures/      figures in this README
```

## Authors

[Büşra Şahin](https://github.com/busraa6), [Gonca Kaplan](https://github.com/itu-itis23-kaplang22) and
[Sude Dilay Tunç](https://github.com/sudilay). The original
project was the term project of YZV 202E at Istanbul Technical University (spring 2025); the rebuild was done in
December 2026.

## License

Code: MIT, see [LICENSE](LICENSE). Data in `results/` is derived from IBB open data (IBB Open Data License).
