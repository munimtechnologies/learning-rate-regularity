# Tests for evidence1.py. Every expected number below was worked out by hand before the code ran.
# MV2 of Munim, Inc.; made with AI agents working in his name. Apache-2.0.

import os
import tempfile
import unittest

import evidence1 as e


class TestTranscription(unittest.TestCase):
    def test_table_sizes(self):
        self.assertEqual(len(e.TABLE2), 9)
        self.assertEqual(len(e.TABLE1), 26)
        for name in e.TABLE2:
            self.assertIn(name, e.TABLE1)

    def test_total_observations(self):
        self.assertEqual(sum(n for n, _ in e.TABLE1.values()), 1310548)

    def test_median_sd_ratio_matches_lee_text(self):
        # Lee et al. write that the median short-minus-long percent difference in the slope SD is +233%.
        s = e.summary()
        self.assertAlmostEqual(s["median_wdi"], 0.040 / 0.012, places=6)
        self.assertAlmostEqual(round((s["median_wdi"] - 1) * 100), 233)


class TestRatios(unittest.TestCase):
    def test_hand_ewd(self):
        hand = {"ds99": 2.88515, "ds392": 3.26788, "ds406": 0.27601, "ds447": 2.57615, "ds564": 2.52273,
                "ds565": 0.68568, "ds567": 0.02040, "ds1007": 0.84616}
        for name, v in hand.items():
            self.assertAlmostEqual(e.ratios(e.TABLE2[name])[2], v, delta=2e-5, msg=name)
        self.assertIsNone(e.ratios(e.TABLE2["ds566"])[2])

    def test_hand_intervals(self):
        lo, hi = e.ewd_interval(e.TABLE2["ds564"])
        self.assertAlmostEqual(lo, 1.76329, delta=2e-5)
        self.assertAlmostEqual(hi, 3.57143, delta=2e-5)
        self.assertAlmostEqual(e.ewd_interval(e.TABLE2["ds99"])[0], 2.74808, delta=2e-5)
        self.assertAlmostEqual(e.ewd_interval(e.TABLE2["ds392"])[0], 3.11248, delta=2e-5)
        self.assertAlmostEqual(e.ewd_interval(e.TABLE2["ds447"])[0], 2.49472, delta=2e-5)
        self.assertAlmostEqual(e.ewd_interval(e.TABLE2["ds406"])[1], 0.30379, delta=2e-5)
        self.assertAlmostEqual(e.ewd_interval(e.TABLE2["ds565"])[1], 0.71545, delta=2e-5)
        self.assertAlmostEqual(e.ewd_interval(e.TABLE2["ds567"])[1], 0.02618, delta=2e-5)
        self.assertAlmostEqual(e.ewd_interval(e.TABLE2["ds1007"])[1], 0.86813, delta=2e-5)
        self.assertIsNone(e.ewd_interval(e.TABLE2["ds566"]))

    def test_other_range_ends_in_the_note(self):
        hand = {"ds99": (1, 3.03276), "ds392": (1, 3.43597), "ds447": (1, 2.66086), "ds406": (0, 0.25079),
                "ds565": (0, 0.65727), "ds567": (0, 0.014903), "ds1007": (0, 0.82483)}
        for name, (i, v) in hand.items():
            self.assertAlmostEqual(e.ewd_interval(e.TABLE2[name])[i], v, delta=2e-5, msg=name)

    def test_interval_brackets_point(self):
        for name, row in e.TABLE2.items():
            iv = e.ewd_interval(row)
            if iv is None:
                continue
            self.assertLess(iv[0], e.ratios(row)[2])
            self.assertGreater(iv[1], e.ratios(row)[2])

    def test_classes(self):
        s = e.summary()
        cls = {r["dataset"]: r["class"] for r in s["rows"]}
        for name in ("ds99", "ds392", "ds447", "ds564"):
            self.assertEqual(cls[name], "excess", name)
        for name in ("ds406", "ds565", "ds567", "ds1007"):
            self.assertEqual(cls[name], "below-rescaling", name)
        self.assertEqual(cls["ds566"], "undefined")
        self.assertEqual((s["n_excess"], s["n_below"], s["n_undefined"]), (4, 4, 1))

    def test_medians(self):
        s = e.summary()
        self.assertAlmostEqual(s["median_mr"], 0.145 / 0.055, places=6)  # ds565, 2.63636
        self.assertAlmostEqual(s["median_ewd"], (0.84616 + 2.52273) / 2, delta=2e-5)  # 1.68445
        self.assertAlmostEqual(s["median_sd_short"], 0.051)
        self.assertAlmostEqual(s["median_sd_long"], 0.014)
        self.assertAlmostEqual(s["median_delta_short"], 0.145)
        self.assertAlmostEqual(s["median_delta_long"], 0.055)
        self.assertEqual(s["n_flat_long"], 4)

    def test_r_est(self):
        self.assertAlmostEqual(e.r_est(0.204, 0.103), 2.03170, delta=5e-5)
        self.assertAlmostEqual(e.r_est(0.080, 0.014), 1.26744, delta=5e-5)
        self.assertAlmostEqual(e.r_est(0.284, 0.095), 1.58217, delta=5e-5)
        self.assertAlmostEqual(e.r_est(0.127, 0.013), 1.14821, delta=5e-5)
        self.assertAlmostEqual(e.r_est(0.109, 0.104), 4.60353, delta=5e-5)
        self.assertAlmostEqual(e.r_est(0.081, 0.030), 1.66535, delta=5e-5)
        self.assertAlmostEqual(e.r_est(0.266, 0.114), 1.81237, delta=5e-5)
        self.assertAlmostEqual(e.r_est(0.077, 0.039), 2.03664, delta=5e-5)
        self.assertAlmostEqual(e.r_est(0.145, 0.047), 1.55908, delta=5e-5)
        self.assertAlmostEqual(e.r_est(0.055, 0.026), 1.93521, delta=5e-5)
        self.assertAlmostEqual(e.r_est(0.157, 0.040), 1.41464, delta=5e-5)
        self.assertAlmostEqual(e.r_est(0.013, 0.012), 4.29316, delta=5e-4)
        self.assertIsNone(e.r_est(0.011, 0.037))
        self.assertIsNone(e.r_est(0.002, 0.040))
        self.assertIsNone(e.r_est(-0.001, 0.005))


class TestTable1(unittest.TestCase):
    def test_share(self):
        p, lo, hi = e.obs_share()
        self.assertAlmostEqual(p, 890018.39 / 1310548, delta=1e-6)  # 0.67912
        self.assertAlmostEqual(lo, 883577.165 / 1310548, delta=1e-6)  # 0.67420
        self.assertAlmostEqual(hi, 896459.615 / 1310548, delta=1e-6)  # 0.68403

    def test_median_and_count(self):
        s = e.summary()
        self.assertAlmostEqual(s["median_pct_obs_long"], 64.5)
        self.assertEqual(s["n_majority_long"], 16)


class TestWrite(unittest.TestCase):
    def test_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            e.write(d)
            for f in ("evidence1.md", "evidence1.csv"):
                self.assertTrue(os.path.getsize(os.path.join(d, f)) > 200, f)
            with open(os.path.join(d, "evidence1.csv")) as f:
                self.assertEqual(len(f.read().strip().splitlines()), 10)


if __name__ == "__main__":
    unittest.main()
