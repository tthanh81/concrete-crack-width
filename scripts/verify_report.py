"""Check the published RQ1-RQ3 summaries using saved CSVs only (Python 3.10+)."""
import csv
from collections import Counter, defaultdict
from itertools import pairwise
from math import ceil, floor, isclose
from pathlib import Path
from statistics import fmean

DATA = Path(__file__).resolve().parents[1] / "results" / "analysis"
DAYS = (0, 2, 4, 7, 14, 28)
EPS = 0.25
THRESHOLD = 25400 / 6400 * EPS
YOUNG = ("CMd_0.23_2mths", "CMd_0.28_2mths")
OLD = ("CMd_0.23_20mths", "CMd_0.28_20mths")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def paired_cost():
    seen, reduced = set(), Counter()
    faster = stopped = stopped_faster = 0
    for row in rows("rq1_pairs.csv"):
        key = row["Profile"]
        check(key not in seen, f"Duplicate pair: {key}")
        seen.add(key)
        for variant in ("L", "LC"):
            check(0 <= float(row["gap_" + variant + "_pixels"]) <= EPS, key)
        calls = int(row["calls_L"]) - int(row["calls_LC"])
        chords = int(row["chords_L"]) - int(row["chords_LC"])
        fast = float(row["seconds_LC"]) < float(row["seconds_L"])
        faster += fast
        if calls > 0:
            check(chords > 0 and fast, key)
            reduced[row["order"]] += 1
        else:
            check(calls == chords == 0, key)
        if row["calls_L"] == "1":
            stopped += 1
            stopped_faster += fast
    check((len(seen), faster, stopped, stopped_faster) == (72, 65, 20, 13), "RQ1 totals")
    check(reduced == {"L-LC": 24, "LC-L": 23}, f"RQ1 by order: {reduced}")
    print("RQ1: 47/72 pairs used fewer calls and chords, 25 tied. LC was faster in 65.")


def trajectories():
    series = defaultdict(dict)
    for row in rows("trajectories.csv"):
        key = row["Series"], int(row["Image_CSV"]), row["Gridline"]
        day = int(row["day"])
        lo, mid, hi = (float(row[f]) for f in ("L_um", "width_um", "U_um"))
        check(day not in series[key], f"Duplicate: {key}, day {day}")
        check(0 < lo <= hi and hi - lo <= THRESHOLD + 1e-9, key)
        check(isclose(mid, (lo + hi) / 2, abs_tol=1e-9, rel_tol=0), key)
        series[key][day] = lo, mid, hi
    check(len(series) == 2095, "Unexpected cohort size")
    images = defaultdict(list)
    narrower = wider = lower_mid = beyond = rebound = 0
    for key, points in series.items():
        check(tuple(sorted(points)) == DAYS, key)
        a, w0, b = points[0]
        c, w28, d = points[28]
        narrower += d < a
        wider += c > b
        lower_mid += w28 < w0
        if w0 - w28 > THRESHOLD:
            beyond += 1
            rebound += any(points[y][1] - points[x][1] > THRESHOLD for x, y in pairwise(DAYS))
        # Bound each ratio before averaging. The baseline is positive.
        images[key[:2]].append((100 * (1 - d/a), 100 * (1 - w28/w0), 100 * (1 - c/b)))
    totals = lower_mid, narrower, wider, len(series) - narrower - wider, beyond, rebound
    check(totals == (1807, 1804, 285, 6, 1803, 1689), f"RQ2: {totals}")
    print("RQ2: 1804 narrower, 285 wider, 6 overlapping. Rebound above threshold: 1689/1803.")
    return images


def means(records):
    return tuple(map(fmean, zip(*records)))


def leave_one_out(images):
    check(len(images) == 34, "Unexpected image count")
    image_means = {k: means(v) for k, v in images.items()}
    ambiguous = []
    for unit in ("Gridline", "Image"):
        for omit in [None, *images]:
            groups = defaultdict(list)
            for key, records in images.items():
                if key != omit:
                    groups[key[0]].extend(records if unit == "Gridline" else [image_means[key]])
            avg = {g: means(v) for g, v in groups.items()}
            check(min(avg[g][0] for g in YOUNG) > max(avg[g][2] for g in OLD), (unit, omit))
            x, y = (avg[g] for g in YOUNG)
            low, high = y[0] - x[2], y[2] - x[0]
            if low <= 0:
                # Round outwards to preserve enclosure, as in the report.
                ambiguous.append((unit, omit, floor(low*100)/100, ceil(high*100)/100))
    check(ambiguous == [("Gridline", (YOUNG[0], 7), -0.15, 1.14)], f"RQ3: {ambiguous}")
    print("RQ3: both age groups separated for all 34 omissions and both weighting rules.")
    print("Only unresolved 2-month ranking (unit, omitted image, CCR gap in pp):", ambiguous[0])


if __name__ == "__main__":
    paired_cost()
    leave_one_out(trajectories())
