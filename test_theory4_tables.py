"""Checks every number in results/theory/THEORY-4-TABLES.md against the job output files theory4.csv and
theory4.md (written by theory4.py in the compute job lrr-theory4-v1).

Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
Made with AI agents working in the name of MV2 of Munim, Inc. Standard library only.
"""
import csv
import math
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
Z75 = 0.6744897501960817


def _find(name):
    for cand in (os.path.join(HERE, "results", "theory", name), os.path.join(HERE, name)):
        if os.path.exists(cand):
            return cand
    for root, _, files in os.walk(HERE):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError(name)


def load_csv():
    with open(_find("theory4.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("c", "intercept", "expected_length", "lam", "R_ls", "e_ls", "R_logit", "e_logit", "dtheta_logit"):
            r[k] = float(r[k])
    return rows


def load_table4():
    """Section 4 of theory4.md: {(rule, method): (R, e, mean_slope, theta_sd, sign)}."""
    with open(_find("theory4.md"), encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    start = [i for i, l in enumerate(lines) if l.startswith("## 4.")][0]
    out = {}
    for l in lines[start:]:
        cells = [c.strip() for c in l.strip().strip("|").split("|")]
        if len(cells) == 7 and cells[1] in ("ls", "logit"):
            out[(cells[0], cells[1])] = (float(cells[2]), float(cells[3]), float(cells[4]), float(cells[5]),
                                         int(cells[6]))
    return out


def load_table(section):
    with open(_find("theory4.md"), encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    start = [i for i, l in enumerate(lines) if l.startswith("## %d." % section)][0]
    rows = []
    for l in lines[start + 1:]:
        if l.startswith("## "):
            break
        if l.startswith("|") and not l.startswith("|---") and not l.startswith("| X") and not l.startswith("| x"):
            rows.append([c.strip() for c in l.strip().strip("|").split("|")])
    return rows


class TestSection1HandValues(unittest.TestCase):
    def test_S_eta_and_reversal(self):
        t1 = {r[0]: r for r in load_table(1)}
        self.assertEqual(t1["0.50"][1:3], ["0.7837", "-0.2375"])
        self.assertEqual(t1["1.25"][1:3], ["0.5565", "-0.5477"])
        self.assertEqual(t1["3.00"][1:3], ["0.2775", "-1.0763"])
        self.assertEqual(t1["2.69"][3], "-0.001")

    def test_channels(self):
        t2 = {r[0]: r for r in load_table(2)}
        self.assertEqual(t2["1.250"][1:], ["0.7647", "-0.5618"])
        self.assertEqual(t2["3.000"][1:], ["3.6031", "-0.6412"])


class TestSection2Lambda(unittest.TestCase):
    def test_lambda_ranges(self):
        rows = load_csv()
        want = {"run3_25": (0.149, 0.321), "run3_200": (0.149, 0.461), "bkt15": (0.067, 0.267),
                "level80": (0.673, 0.931)}
        for rule, (lo, hi) in want.items():
            lams = [r["lam"] for r in rows if r["rule"] == rule]
            self.assertEqual(len(lams), 15, rule)
            self.assertAlmostEqual(round(min(lams), 3), lo, places=6, msg=rule)
            self.assertAlmostEqual(round(max(lams), 3), hi, places=6, msg=rule)

    def test_level80_exponent_near_one(self):
        es = [r["e_ls"] for r in load_csv() if r["rule"] == "level80"] + \
             [r["e_logit"] for r in load_csv() if r["rule"] == "level80"]
        self.assertEqual(len(es), 30)
        self.assertAlmostEqual(round(min(es), 2), 0.98, places=6)
        self.assertAlmostEqual(round(max(es), 2), 1.04, places=6)


class TestSection3Twofold(unittest.TestCase):
    def test_threshold(self):
        self.assertAlmostEqual(math.log(1.14) / math.log(2.0), 0.189, places=3)

    def test_counts_of_cells_at_or_below_threshold(self):
        thr = math.log(1.14) / math.log(2.0)
        rows = load_csv()
        want = {"run3_25": 4, "run3_200": 4, "bkt15": 2, "fixed15": 9, "fixed25": 12}
        for rule, n in want.items():
            hits = [r for r in rows if r["rule"] == rule and r["e_ls"] <= thr]
            self.assertEqual(len(hits), n, rule)
            if rule in ("run3_25", "run3_200", "bkt15"):
                self.assertTrue(all(r["c"] >= 0.15 for r in hits), rule)

    def test_true_ratio_behind_114(self):
        t4 = load_table4()
        want = {("first5", "ls"): 1.18, ("first10", "ls"): 1.26, ("fixed15", "ls"): 1.41,
                ("fixed15", "logit"): 1.37, ("run3_15", "ls"): 1.25, ("run3_15", "logit"): 1.24,
                ("bkt15", "ls"): 1.24, ("bkt15", "logit"): 1.22}
        es = {("first5", "ls"): 0.785, ("first10", "ls"): 0.564, ("fixed15", "ls"): 0.384,
              ("fixed15", "logit"): 0.415, ("run3_15", "ls"): 0.581, ("run3_15", "logit"): 0.617,
              ("bkt15", "ls"): 0.620, ("bkt15", "logit"): 0.652}
        for key, ratio in want.items():
            e = t4[key][1]
            self.assertAlmostEqual(e, es[key], places=6, msg=str(key))
            self.assertAlmostEqual(round(1.14 ** (1.0 / e), 2), ratio, places=6, msg=str(key))


class TestSection4PriorKnowledge(unittest.TestCase):
    def test_implied_ratios_and_signs(self):
        t4 = load_table4()
        want = {("fixed15", "ls"): (0.0984, 0.0000, 1.00), ("fixed15", "logit"): (0.0998, 0.0032, 1.04),
                ("run3_15", "ls"): (0.1150, 0.0124, 1.16), ("run3_15", "logit"): (0.1168, 0.0153, 1.19),
                ("bkt15", "ls"): (0.1193, 0.0147, 1.18), ("bkt15", "logit"): (0.1206, 0.0172, 1.21)}
        for key, (m, sd, ratio) in want.items():
            _, _, mm, ss, sign = t4[key]
            self.assertAlmostEqual(mm, m, places=6, msg=str(key))
            self.assertAlmostEqual(ss, sd, places=6, msg=str(key))
            implied = (mm + Z75 * ss) / (mm - Z75 * ss)
            self.assertAlmostEqual(round(implied, 2), ratio, places=6, msg=str(key))
            if key != ("fixed15", "ls"):
                self.assertEqual(sign, 1, str(key))


if __name__ == "__main__":
    unittest.main()
