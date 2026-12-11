"""T2 / T3: physiology block, interpolation, CDF / CRPS, paired comparison, substitution expectations, T3 contract."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rxphys.contract.jab import TARGET_ORDER  # noqa: E402
from rxphys.tasks import conditions as C  # noqa: E402
from rxphys.tasks import physio as P  # noqa: E402
from rxphys.tasks import scoring as S  # noqa: E402
from rxphys.tasks import t2 as T2  # noqa: E402
from rxphys.tasks import t3 as T3  # noqa: E402


def block(median=80.0, lo=5.0, hi=5.0):
    return {t: {"median": [median] * 10, "lower_interval_width": [lo] * 10, "upper_interval_width": [hi] * 10} for t in TARGET_ORDER}


def t2rec(b=None, sid="s1"):
    return {"sample_id": sid, "prediction_schema_version": T2.T2_SCHEMA, "task": "T2", "model_id": "m", "setting": "causal",
            "prediction": {"physiology": b or block()}}


class PhysioTest(unittest.TestCase):
    def test_block_and_interpolation(self):
        T2.validate_t2_record(t2rec())
        bad = block()
        bad["heart_rate"]["lower_interval_width"][0] = -1
        with self.assertRaises(T2.T2ContractError):
            T2.validate_t2_record(t2rec(bad))
        b = block()
        b["heart_rate"]["median"] = [float(h * 10) for h in P.GRID]          # linear in time
        fc = P.canonical_block(b)
        self.assertAlmostEqual(P.interpolate(fc["heart_rate"], 2.5)[1], 25.0)
        rows = P.measurement_rows("s1", "st", {"heart_rate": [(2.5, 25.0)]}, fc)
        self.assertEqual(rows[0]["interval_covered"], 1)
        self.assertEqual(rows[0]["lead_time_bin"], "(2,4]")

    def test_inverse_cdf_round_trip_and_crps(self):
        for u in (0.03, 0.1, 0.3, 0.5, 0.77, 0.95):
            x = S.inverse_quantile_cdf(u, 60.0, 70.0, 85.0)
            self.assertAlmostEqual(S.quantile_cdf(x, 60.0, 70.0, 85.0), u, places=6)
        rng = np.random.default_rng(0)                              # samples drawn from the CDF score like the CDF itself
        X = S.inverse_quantile_cdf(rng.uniform(size=(4000, 1)), 60.0, 70.0, 85.0)
        self.assertAlmostEqual(float(S.fair_crps_samples(X, np.array([75.0]))[0]), S.crps_quantiles(75.0, 60.0, 70.0, 85.0), delta=0.15)

    def test_paired_identical_is_zero(self):
        rows = [{"sample_id": f"s{i}", "stay_key": f"st{i % 7}", "target_id": t, "wis": 1.0 + i % 3} for i in range(40) for t in TARGET_ORDER[:3]]
        out = P.paired(rows, rows, None, replicates=50)["overall"]
        self.assertAlmostEqual(out["relative_gain"], 0.0)
        better = [{**r, "wis": r["wis"] * 0.5} for r in rows]
        self.assertAlmostEqual(P.paired(better, rows, None, replicates=50)["overall"]["relative_gain"], 0.5)


class SubstitutionTest(unittest.TestCase):
    def test_expected_delta(self):
        vaso = "vasopressor_inotrope"
        self.assertEqual(T2.expected_delta({"removed": [[vaso, "start"]], "added": []}, "blood_pressure.mean"), -1)
        self.assertEqual(T2.expected_delta({"removed": [], "added": [[vaso, "start"]]}, "blood_pressure.mean"), 1)
        self.assertEqual(T2.expected_delta({"removed": [[vaso, "up"]], "added": [[vaso, "down"]]}, "blood_pressure.mean"), -1)
        self.assertEqual(T2.expected_delta({"removed": [[vaso, "up"]], "added": [["anticoagulant", "up"]]}, "heart_rate"), 0)
        self.assertEqual(T2.expected_delta({"removed": [], "added": [["insulin", "start"]]}, "blood_glucose"), -1)

    def test_variants(self):
        decs = [{"time_hours": 0.4, "members": [{"medication": "norepinephrine", "identity": "N", "drug_class": "vasopressor_inotrope", "action": "up"}]}]
        ex = {c: {"medication": c, "identity": c.upper(), "drug_class": c} for c in (C.VASO, C.INSULIN, C.ANTICOAG)}
        vs = {v["kind"]: v for v in C.substitutions("s1", decs, {"vasopressor_inotrope"}, ex)}
        self.assertEqual(set(vs), {"delete", "shift", "flip", "irrelevant", "insert_insulin"})     # no vaso insert: vaso running
        self.assertEqual(vs["flip"]["future_decisions"][0]["members"][0]["action"], "down")
        self.assertEqual(vs["shift"]["future_decisions"][0]["time_hours"], 1.4)
        self.assertEqual(vs["delete"]["future_decisions"], [])
        self.assertEqual(vs["irrelevant"]["future_decisions"][0]["members"][0]["drug_class"], C.ANTICOAG)


class T3Test(unittest.TestCase):
    def rollout(self, S=4):
        trajs = []
        for s in range(S):
            trajs.append({"decisions": [{"t_min": 20.0 + s, "members": [{"medication": "norepinephrine", "identity": "N",
                                                                        "drug_class": "vasopressor_inotrope", "action": "up"}]}] if s % 2 == 0 else [],
                          "exit_min": None, "physiology": {t: [70.0 + s] * 10 for t in TARGET_ORDER}})
        return {"sample_id": "s1", "prediction_schema_version": T3.T3_SCHEMA, "task": "T3", "model_id": "m", "mode": "rollout",
                "prediction": {"trajectories": trajs}}

    def test_contract_and_canonical(self):
        rec = self.rollout()
        T3.validate_t3_record(rec)
        c = T3.canonical_rollout(rec, None)
        self.assertEqual(c["S"], 4)
        self.assertAlmostEqual(c["forecast"]["heart_rate"]["knots"][3]["q50"], 71.5)
        t1 = T3.first_decision_as_t1(c)
        self.assertAlmostEqual(t1["candidates"][0][1], 1.0)             # both decisions share one signature
        self.assertGreater(t1["timing"][1], t1["timing"][0])            # 20–21 min → the 15–30 min bin
        bad = self.rollout()
        bad["prediction"]["trajectories"][0]["decisions"][0]["t_min"] = 400
        with self.assertRaises(T3.T3ContractError):
            T3.validate_t3_record(bad)

    def test_count_crps(self):
        self.assertAlmostEqual(T3._count_crps([2, 2, 2], 2), 0.0)
        self.assertAlmostEqual(T3._count_crps([0, 0], 3), 3.0)


class SupportTest(unittest.TestCase):
    def test_support_of(self):
        from rxphys.tasks.t2 import support_of
        prop = {"vasopressor_inotrope|start": 0.3, "insulin|start": 0.01}
        self.assertIsNone(support_of({"added": [], "removed": [["insulin", "start"]]}, prop))
        self.assertEqual(support_of({"added": [["vasopressor_inotrope", "start"]], "removed": []}, prop), 0.3)
        self.assertEqual(support_of({"added": [["vasopressor_inotrope", "start"], ["insulin", "start"]], "removed": []}, prop), 0.01)
        self.assertEqual(support_of({"added": [["anticoagulant", "start"]], "removed": []}, prop), 0.0)


class PooledTest(unittest.TestCase):
    def test_pooled_response_is_causal_and_additive(self):
        from rxphys.models.baselines import PooledPhysiology
        from rxphys.contract.jab import TARGET_ORDER
        bins = {"(0,0.25]": 0.0, "(0.25,0.5]": 0.0, "(0.5,1]": 0.0, "(1,2]": 0.0, "(2,4]": 0.0, "(4,6]": 0.0}
        fit = {"residual_quantiles": {t: {b: [-1.0, 0.0, 1.0] for b in bins} for t in TARGET_ORDER},
               "value_quantiles": {t: [0.0, 1.0, 2.0] for t in TARGET_ORDER}}
        pooled = {"effects": {"vasopressor_inotrope|start": {"blood_pressure.mean": {b: 5.0 for b in bins}}}}
        env = PooledPhysiology(fit, pooled)
        inp = {"current_physiology": [{"target_id": "blood_pressure.mean", "value": 70.0}]}
        base = env.quantiles(inp)["blood_pressure.mean"]
        got = env.quantiles_given(inp, [{"time_hours": 1.0, "members": [{"drug_class": "vasopressor_inotrope", "action": "start"}]}])["blood_pressure.mean"]
        diff = (got - base)[:, 1]
        self.assertTrue(all(abs(d) < 1e-9 for d in diff[:4]))          # knots 0, .25, .5, 1 h: not after the decision
        self.assertTrue(all(abs(d - 5.0) < 1e-9 for d in diff[4:]))    # 1.5 h onwards: + the pooled response


if __name__ == "__main__":
    unittest.main()
