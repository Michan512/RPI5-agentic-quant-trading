"""D2 design stage: small synthetic data only, no network."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import french_style
from research.design_round import nn_tilt as nt
from tests.test_french import block, zipped


def synthetic(start="1927-01", end="1982-12", seed=1):
    index = pd.period_range(start, end, freq="M", name="month")
    rng = np.random.default_rng(seed)
    market = pd.Series(rng.normal(0.008, 0.04, len(index)), index=index)
    assets = pd.DataFrame({a: market + rng.normal(0, 0.03, len(index)) for a in nt.ASSETS}, index=index)
    return assets, market


class Features(unittest.TestCase):
    def test_later_data_does_not_change_features(self):
        assets, market = synthetic(end="1935-12")
        cross, state = nt.features(assets, market)
        t = 60
        assets2, market2 = assets.copy(), market.copy()
        assets2.iloc[t + 1:] += 0.2
        market2.iloc[t + 1:] -= 0.1
        cross2, state2 = nt.features(assets2, market2)
        np.testing.assert_allclose(cross[:t + 1], cross2[:t + 1], equal_nan=True)
        np.testing.assert_allclose(state[:t + 1], state2[:t + 1], equal_nan=True)
        self.assertFalse(np.allclose(cross[t + 1], cross2[t + 1]))

    def test_twelve_months_of_history_needed(self):
        cross, state = nt.features(*synthetic(end="1929-12"))
        self.assertTrue(np.isnan(cross[10]).all())
        self.assertFalse(np.isnan(cross[11]).any())
        self.assertFalse(np.isnan(state[11]).any())

    def test_relative_return_and_beta(self):
        assets, market = synthetic(end="1929-12")
        cross, _ = nt.features(assets, market)
        t = 20
        window = assets.iloc[t - 11:t + 1]
        rel = (1 + window).prod() - (1 + market.iloc[t - 11:t + 1]).prod()
        np.testing.assert_allclose(cross[t, :, 3], (rel - rel.mean()) / rel.std(ddof=0))
        beta = window.apply(lambda s: s.cov(market.iloc[t - 11:t + 1])) / market.iloc[t - 11:t + 1].var()
        np.testing.assert_allclose(cross[t, :, 5], (beta - beta.mean()) / beta.std(ddof=0))

    def test_target_is_next_month_standardised(self):
        assets, _ = synthetic(end="1928-12")
        y = nt.targets(assets)
        nxt = assets.iloc[5]
        np.testing.assert_allclose(y[4], (nxt - nxt.mean()) / nxt.std(ddof=0))
        np.testing.assert_allclose(y[4].mean(), 0, atol=1e-12)
        self.assertTrue(np.isnan(y[-1]).all())


class Splits(unittest.TestCase):
    def test_split_by_target_month(self):
        panel = nt.Panel(*synthetic())
        dec79 = panel.index.get_loc(pd.Period("1979-12", "M"))
        train, select = panel.rows(nt.TRAIN), panel.rows(nt.SELECT)
        self.assertFalse(train[dec79].any())
        self.assertTrue(select[dec79].all())
        self.assertTrue(train[dec79 - 1].all())
        first = panel.index.get_loc(pd.Period("1928-12", "M"))
        self.assertTrue(train[first].all())
        self.assertFalse(train[first - 1].any())

    def test_state_scaler_uses_training_rows_only(self):
        assets, market = synthetic()
        later = market.copy()
        later[later.index >= pd.Period("1980-01", "M")] *= 3
        a = nt.Panel(assets, market).training(nt.TRAIN)[2]
        b = nt.Panel(assets, later).training(nt.TRAIN)[2]
        np.testing.assert_allclose(a[0], b[0])
        np.testing.assert_allclose(a[1], b[1])


class Models(unittest.TestCase):
    def test_ridge_matches_lstsq(self):
        rng = np.random.default_rng(0)
        X, y, alpha = rng.normal(size=(50, 4)), rng.normal(size=50), 3.0
        coef, intercept = nt.ridge_fit(X, y, alpha)
        A = np.vstack([np.column_stack([np.ones(50), X]),
                       np.column_stack([np.zeros(4), np.sqrt(alpha) * np.eye(4)])])
        sol = np.linalg.lstsq(A, np.concatenate([y, np.zeros(4)]), rcond=None)[0]
        np.testing.assert_allclose(intercept, sol[0])
        np.testing.assert_allclose(coef, sol[1:])

    def test_gradients_by_finite_differences(self):
        rng = np.random.default_rng(0)
        params = nt.init_params([np.random.default_rng(s) for s in (0, 1)], 3, hidden=(4, 3), dtype=np.float64)
        for k in params:
            if k.startswith("b"):
                params[k] += rng.normal(0, 0.1, params[k].shape)
        X, y = rng.normal(size=(2, 7, 3)), rng.normal(size=(2, 7))
        _, grads = nt.mlp_gradients(params, X, y)
        h = 1e-6
        for k, p in params.items():
            for i in np.ndindex(p.shape):
                old = p[i]
                p[i] = old + h
                up = nt.mlp_gradients(params, X, y)[0].sum()
                p[i] = old - h
                down = nt.mlp_gradients(params, X, y)[0].sum()
                p[i] = old
                self.assertAlmostEqual((up - down) / (2 * h), grads[k][i], places=5, msg=f"{k}{i}")

    def test_weight_decay_on_weights_only(self):
        params = {"W0": np.full((1, 2, 2), 2.0), "b0": np.full((1, 1, 2), 2.0)}
        zero = {k: np.zeros_like(v) for k, v in params.items()}
        nt.adam_step(params, zero, nt.adam_init(params), weight_decay=1.0, lr=0.1)
        np.testing.assert_allclose(params["W0"], 1.8)
        np.testing.assert_allclose(params["b0"], 2.0)

    def test_training_is_seeded_and_learns(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 3))
        y = X[:, 0]
        a = nt.mlp_fit(X, y, 0.01, seeds=(0, 1), epochs=60, batch=32)
        b = nt.mlp_fit(X, y, 0.01, seeds=(0, 1), epochs=60, batch=32)
        np.testing.assert_array_equal(a["W0"], b["W0"])
        self.assertGreater(np.corrcoef(nt.mlp_predict(a, X), y)[0, 1], 0.9)


def scores_for(*orders):
    """(1, months, assets): in each month the listed assets rank first, in that order."""
    out = np.zeros((1, len(orders), len(nt.ASSETS)))
    for t, order in enumerate(orders):
        for rank, a in enumerate(order):
            out[0, t, a] = 100 - rank
    return out


def held(scores, t):
    return set(np.flatnonzero(nt.replayed_holdings(scores, t)[0]))


class Portfolio(unittest.TestCase):
    def test_buffer(self):
        s = scores_for([0, 1, 2, 3], [4, 0, 1, 2, 5, 3], [4, 0, 1, 2, 5, 6, 3])
        self.assertEqual(held(s, 0), {0, 1, 2, 3})
        self.assertEqual(held(s, 1), {0, 1, 2, 3})      # asset 3 is 6th: kept
        self.assertEqual(held(s, 2), {0, 1, 2, 4})      # 7th: replaced by the best not held

    def test_replay_covers_eleven_formation_months(self):
        start = [0, 1, 2, 3]
        later = [4, 5, 0, 1, 2, 3]                      # 0-3 rank 3rd..6th: keep 0..3
        s = scores_for(start, *[later] * 11)
        self.assertEqual(held(s, 10), {0, 1, 2, 3})     # month 0 still in the window
        self.assertEqual(held(s, 11), {4, 5, 0, 1})     # replayed from flat at month 1

    def test_missing_scores_are_not_held(self):
        s = np.full((1, 1, len(nt.ASSETS)), np.nan)
        s[0, 0, :2] = [1.0, 2.0]
        self.assertEqual(held(s, 0), {0, 1})

    def test_simulate_costs_and_drift(self):
        w = np.array([[[0.5, 0.5], [0.5, 0.5]]])
        r = np.array([[0.10, -0.10], [0.0, 0.0]])
        ret, turnover = nt.simulate(w, r, 10.0)
        self.assertAlmostEqual(ret[0, 0], -0.001)
        self.assertAlmostEqual(turnover[0, 0], 0.5)
        self.assertAlmostEqual(turnover[0, 1], 0.05)    # 0.55 / 0.45 back to 0.5 / 0.5
        self.assertAlmostEqual(ret[0, 1], -0.0001)

    def test_random_null_is_deterministic(self):
        a, b = nt.null_scores(20, n=5), nt.null_scores(20, n=5)
        np.testing.assert_array_equal(a, b)
        w = nt.held_weights(a, range(19))
        np.testing.assert_array_equal(w, nt.held_weights(b, range(19)))
        np.testing.assert_allclose(w.sum(axis=2), 1.0)
        np.testing.assert_array_equal((w[:, :, :-1] > 0).sum(axis=2), 4)


def passing_stats():
    def both(v):
        return {w: v for w in nt.WINDOWS}
    return {
        "cagr": {"nn": both(0.14), "linear": both(0.13), "baseline": both(0.11), "static": both(0.11),
                 "market": both(0.10)},
        "gross": {"nn": both(0.15), "linear": both(0.14)},
        "double": {"nn": both(0.135), "linear": both(0.125)},
        "null95": both(0.12),
        "drawdown": {"nn": -0.3, "linear": -0.3, "market": -0.45},
        "turnover": {"nn": 2.0, "linear": 2.0},
    }


def pick(stats):
    return nt.candidate({m: nt.kill_tests(stats, m) for m in nt.MODELS})


class KillTests(unittest.TestCase):
    def test_nn_then_linear_then_none(self):
        s = passing_stats()
        self.assertEqual(pick(s), "nn")
        s["cagr"]["linear"]["1998-2005"] = 0.137        # NN edge below 0.5%: only (ii) fails
        self.assertEqual(pick(s), "linear")
        self.assertFalse(nt.kill_tests(s, "nn")["ii"])
        s["turnover"]["linear"] = 3.1
        self.assertIsNone(pick(s))

    def test_each_test_can_kill_both(self):
        def cut(key, value):
            def change(s):
                for m in nt.MODELS:
                    s[key][m] = value if not isinstance(s[key][m], dict) else {**s[key][m], "1990-1997": value}
            return change
        for label, change in {"gross": cut("gross", 0.11), "double": cut("double", 0.09),
                              "market": cut("cagr", 0.09), "drawdown": cut("drawdown", -0.5),
                              "turnover": cut("turnover", 3.5)}.items():
            s = passing_stats()
            change(s)
            self.assertIsNone(pick(s), label)


class StyleLoader(unittest.TestCase):
    NAMES = ["SMALL LoBM", "ME1 BM2", "SMALL HiBM", "BIG LoBM", "ME2 BM2", "BIG HiBM"]

    def test_trims_and_weights_small_by_last_months_cap(self):
        months = ["200511", "200512", "200601"]

        def rows(*values):
            return [(m, list(values)) for m in months]

        text = "A test file.\r\n\r\n" + "".join([
            block("Average Value Weighted Returns -- Monthly", self.NAMES, rows(1, 2, 3, 4, 5, 6)),
            block("Average Equal Weighted Returns -- Monthly", self.NAMES, rows(50, 50, 50, 50, 50, 50)),
            block("Number of Firms in Portfolios", self.NAMES, rows(1, 2, 3, 1, 1, 1)),
            block("Average Market Cap", self.NAMES, rows(10, 10, 10, 10, 10, 10)),
        ])
        fetch = {french_style.STYLE_ZIP: zipped(text)}.__getitem__
        with tempfile.TemporaryDirectory() as tmp:
            french_style.download(Path(tmp), fetch=fetch)
            for name in french_style.BLOCKS:
                self.assertNotIn("2006", (Path(tmp) / name).read_text())
            out = french_style.style_returns(Path(tmp))
        self.assertEqual(out.index.max(), pd.Period("2005-12", "M"))
        self.assertTrue(np.isnan(out["IWM"].iloc[0]))
        self.assertAlmostEqual(out["IWM"].iloc[1], (0.01 * 1 + 0.02 * 2 + 0.03 * 3) / 6)
        self.assertEqual(list(out.iloc[1][["IWF", "IWD", "IJS"]].round(4)), [0.04, 0.06, 0.03])


if __name__ == "__main__":
    unittest.main()
