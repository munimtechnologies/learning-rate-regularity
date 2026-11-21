# evidence1.py - what Lee et al.'s published tables already say about the rescaling question.
# MV2 of Munim, Inc.; made with AI agents working in his name. Apache-2.0. Standard library only.
#
# Input: Table 1 (dataset characteristics) and Table 2 (iAFM fits on short pairs, L <= 10, and long pairs,
# L > 10, fitted separately) of Lee et al., "Revisiting the Regularity of Student Learning Rate: Sensitivity to
# Which Observations Are Included", L@S '26, arXiv:2605.01690v2 (CC BY 4.0), transcribed by hand.
# Usage: python evidence1.py --out-dir out   (writes out/evidence1.md and out/evidence1.csv)

import argparse
import csv
import os

H = 0.0005  # Table 2 values are printed to 3 decimals
Z75 = 0.674  # same constant as PLAN-2b's R_est

# dataset: (sigma_theta_short, sigma_theta_long, sigma_delta_short, sigma_delta_long, delta_short, delta_long)
TABLE2 = {
    "ds99": (0.638, 0.758, 0.103, 0.014, 0.204, 0.080),
    "ds392": (0.674, 0.439, 0.095, 0.013, 0.284, 0.127),
    "ds406": (0.327, 0.301, 0.040, 0.012, 0.157, 0.013),
    "ds447": (0.685, 0.689, 0.104, 0.030, 0.109, 0.081),
    "ds564": (0.768, 0.665, 0.037, 0.004, 0.011, 0.003),
    "ds565": (0.608, 0.785, 0.047, 0.026, 0.145, 0.055),
    "ds566": (0.654, 0.610, 0.016, 0.005, 0.142, -0.001),
    "ds567": (0.689, 0.785, 0.051, 0.040, 0.125, 0.002),
    "ds1007": (1.212, 1.513, 0.114, 0.039, 0.266, 0.077),
}

# dataset: (observations, percent of observations in pairs longer than 10). "<1%" is stored as None.
TABLE1 = {
    "ds531": (117297, 97), "ds1935": (8601, 80), "ds564": (66342, 80), "ds566": (63907, 82),
    "ds447": (92067, 79), "ds99": (17419, 73), "ds253": (14875, 89), "ds392": (41602, 59),
    "ds308": (4152, 77), "ds1007": (5063, 95), "ds1943": (136336, 72), "ds406": (440235, 70),
    "ds563": (55407, 79), "ds565": (57948, 71), "ds1387": (3910, 19), "ds104": (6019, 54),
    "ds562": (48404, 52), "ds567": (45955, 12), "ds1980": (6592, 35), "ds445": (4275, 38),
    "ds394": (5773, 24), "ds1330": (38938, None), "ds372": (7128, 17), "ds1899": (4930, 0),
    "ds271": (1103, 0), "ds115": (16270, 0),
}


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return None
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def ratios(row):
    """WDI = SD ratio short/long, MR = mean-slope ratio short/long, EWD = WDI / MR (PLAN-2b's names)."""
    _, _, ss, sl, ds, dl = row
    wdi = ss / sl
    mr = ds / dl if dl != 0 else None
    ewd = None
    if dl > 0 and ds > 0:
        ewd = (ss * dl) / (sl * ds)
    return wdi, mr, ewd


def ewd_interval(row, h=H):
    """Range of EWD over all values that round to the printed ones. EWD rises with sd_short and delta_long
    and falls with sd_long and delta_short when all four are positive. None if a bound is not positive."""
    _, _, ss, sl, ds, dl = row
    if min(ss, sl, ds, dl) - h <= 0:
        return None
    lo = (ss - h) * (dl - h) / ((sl + h) * (ds + h))
    hi = (ss + h) * (dl + h) / ((sl - h) * (ds - h))
    return lo, hi


def classify(interval, excess=1.2):
    if interval is None:
        return "undefined"
    lo, hi = interval
    if lo >= excess:
        return "excess"
    if hi < 1.0:
        return "below-rescaling"
    return "indeterminate"


def r_est(delta, sd, z=Z75):
    """PLAN-2b's 75th/25th-percentile speed ratio; None when the 25th-percentile slope is not positive."""
    lo = delta - z * sd
    if lo <= 0:
        return None
    return (delta + z * sd) / lo


def obs_share():
    """Observation-weighted share of observations in pairs longer than 10, over all 26 datasets,
    with bounds from the whole-percent rounding (0% rows are exact: no pairs over 10)."""
    tot = sum(n for n, _ in TABLE1.values())
    point = lo = hi = 0.0
    for n, pct in TABLE1.values():
        if pct is None:  # printed "<1%"
            point += n * 0.005
            hi += n * 0.01
        elif pct == 0:
            pass
        else:
            point += n * pct / 100.0
            lo += n * (pct - 0.5) / 100.0
            hi += n * (pct + 0.5) / 100.0
    return point / tot, lo / tot, hi / tot


def summary():
    rows = []
    for name, row in TABLE2.items():
        wdi, mr, ewd = ratios(row)
        iv = ewd_interval(row)
        rows.append({
            "dataset": name,
            "pct_obs_long": TABLE1[name][1],
            "sd_short": row[2], "sd_long": row[3], "delta_short": row[4], "delta_long": row[5],
            "wdi": wdi, "mr": mr, "ewd": ewd,
            "ewd_lo": iv[0] if iv else None, "ewd_hi": iv[1] if iv else None,
            "class": classify(iv),
            "r_short": r_est(row[4], row[2]), "r_long": r_est(row[5], row[3]),
        })
    pct = [0.5 if p is None else p for _, p in TABLE1.values()]
    s = {
        "rows": rows,
        "median_wdi": median([r["wdi"] for r in rows]),
        "median_mr": median([r["mr"] for r in rows]),
        "median_ewd": median([r["ewd"] for r in rows if r["ewd"] is not None]),
        "n_excess": sum(r["class"] == "excess" for r in rows),
        "n_below": sum(r["class"] == "below-rescaling" for r in rows),
        "n_undefined": sum(r["class"] == "undefined" for r in rows),
        "median_sd_short": median([r["sd_short"] for r in rows]),
        "median_sd_long": median([r["sd_long"] for r in rows]),
        "median_delta_short": median([r["delta_short"] for r in rows]),
        "median_delta_long": median([r["delta_long"] for r in rows]),
        "n_flat_long": sum(r["delta_long"] <= 0.013 for r in rows),
        "median_pct_obs_long": median(pct),
        "n_majority_long": sum(p >= 50 for p in pct),
        "obs_share": obs_share(),
    }
    return s


def fmt(x, nd=3):
    return "-" if x is None else ("%." + str(nd) + "f") % x


def write(out_dir):
    s = summary()
    os.makedirs(out_dir, exist_ok=True)
    cols = ["dataset", "pct_obs_long", "sd_short", "sd_long", "delta_short", "delta_long", "wdi", "mr", "ewd",
            "ewd_lo", "ewd_hi", "class", "r_short", "r_long"]
    with open(os.path.join(out_dir, "evidence1.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in s["rows"]:
            w.writerow([r[c] if not isinstance(r[c], float) else round(r[c], 5) for c in cols])
    p, lo, hi = s["obs_share"]
    lines = [
        "# evidence1: Lee et al.'s short and long pairs, split into rescaling and excess",
        "",
        "Source: Lee et al., arXiv:2605.01690v2, Tables 1 and 2 (CC BY 4.0). Short = pairs with at most 10",
        "opportunities, long = more than 10, fitted separately. EWD = (SD ratio) / (mean-slope ratio); 1 = rescaling.",
        "",
        "| dataset | % obs long | SD short | SD long | mean short | mean long | WDI | MR | EWD | EWD range | class | R short | R long |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in s["rows"]:
        rng = "-" if r["ewd_lo"] is None else "%s-%s" % (fmt(r["ewd_lo"], 2), fmt(r["ewd_hi"], 2))
        lines.append("| %s | %s | %.3f | %.3f | %.3f | %.3f | %s | %s | %s | %s | %s | %s | %s |" % (
            r["dataset"], r["pct_obs_long"], r["sd_short"], r["sd_long"], r["delta_short"], r["delta_long"],
            fmt(r["wdi"], 2), fmt(r["mr"], 2), fmt(r["ewd"], 2), rng, r["class"], fmt(r["r_short"], 2),
            fmt(r["r_long"], 2)))
    lines += [
        "",
        "- median WDI %.3f, median MR %.3f, median EWD %.3f (over %d defined)" % (
            s["median_wdi"], s["median_mr"], s["median_ewd"], 9 - s["n_undefined"]),
        "- EWD classes robust to rounding: %d excess (>= 1.2), %d below rescaling (< 1), %d undefined" % (
            s["n_excess"], s["n_below"], s["n_undefined"]),
        "- medians: SD short %.3f, SD long %.3f, mean short %.3f, mean long %.3f; mean long <= 0.013 in %d of 9" % (
            s["median_sd_short"], s["median_sd_long"], s["median_delta_short"], s["median_delta_long"],
            s["n_flat_long"]),
        "- Table 1 (26 datasets): median %% of observations in pairs > 10 = %.1f; >= 50%% in %d datasets;" % (
            s["median_pct_obs_long"], s["n_majority_long"]),
        "  observation-weighted %.4f (rounding bounds %.4f-%.4f)" % (p, lo, hi),
    ]
    with open(os.path.join(out_dir, "evidence1.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="out")
    a = ap.parse_args()
    write(a.out_dir)
