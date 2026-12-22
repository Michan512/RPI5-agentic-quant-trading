"""Ken French loader: synthetic in-memory zips only, no network."""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import french
from shared.universe import SECTOR_ETFS

NAMES = list(french.SECTOR_MAP) + ["Other"]


def zipped(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("data.CSV", text)
    return buf.getvalue()


def block(title, names, rows):
    head = "," + ",".join(f"{n:<6}" for n in names)
    body = [f"{m}," + ",".join(f"{v:8.2f}" for v in values) for m, values in rows]
    return "\r\n".join([f"  {title}", head, *body, "", ""])


def fetcher(months, returns, firms, size, market, rf):
    """A fake download of both zips from {month: {industry: value}} tables (percent for returns)."""
    def rows(table):
        return [(m, [table[m].get(n, 1.0) for n in NAMES]) for m in months]

    industry = "This file was made for a test.\r\n\r\n" + "".join([
        block("Average Value Weighted Returns -- Monthly", NAMES, rows(returns)),
        block("Average Equal Weighted Returns -- Monthly", NAMES, [(m, [50.0] * len(NAMES)) for m in months]),
        block("Number of Firms in Portfolios", NAMES, rows(firms)),
        block("Average Firm Size", NAMES, rows(size)),
    ])
    factors = ("This file was made for a test.\r\n\r\n,Mkt-RF,SMB,HML,RF\r\n"
               + "".join(f"{m},{market[m] - rf:.4f},0.00,0.00,{rf:.4f}\r\n" for m in months)
               + "\r\n Annual Factors: January-December \r\n,Mkt-RF,SMB,HML,RF\r\n1927,   1.0,1.0,1.0,1.0\r\n")
    blobs = {french.INDUSTRY_ZIP: zipped(industry), french.FACTOR_ZIP: zipped(factors)}
    return blobs.__getitem__


def flat(months, value):
    return {m: {n: value for n in NAMES} for m in months}


class Parser(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_blocks_missing_codes_and_cut_off(self):
        months = ["192606", "192607", "192608", "200512", "200601"]
        returns = flat(months, 2.0)
        returns["192607"]["Agric"] = -99.99
        returns["192608"]["Food"] = -999
        french.download(self.dest, fetcher(months, returns, flat(months, 3), flat(months, 7.5),
                                           {m: 1.5 for m in months}, 0.25))
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), sorted(french.FILES))
        for name in french.FILES:
            saved = pd.read_csv(self.dest / name, dtype={"month": str})
            self.assertEqual(list(saved["month"]), ["1926-07", "1926-08", "2005-12"], name)
        r = pd.read_csv(self.dest / "industry_returns.csv", index_col="month")
        self.assertTrue(np.isnan(r.loc["1926-07", "Agric"]))
        self.assertTrue(np.isnan(r.loc["1926-08", "Food"]))
        self.assertAlmostEqual(r.loc["1926-08", "Agric"], 0.02)           # value weighted, not equal
        self.assertAlmostEqual(pd.read_csv(self.dest / "industry_size.csv")["Food"].iloc[0], 7.5)
        self.assertAlmostEqual(french.market_returns(self.dest).loc[pd.Period("1926-07", "M")], 0.015)
        self.assertAlmostEqual(french.rf(self.dest).loc[pd.Period("2005-12", "M")], 0.0025)
        self.assertEqual(french.sector_returns(self.dest).index.max(), pd.Period("2005-12", "M"))

        def no_fetch(_):
            raise AssertionError("downloaded again")
        french.download(self.dest, no_fetch)

    def test_mapping_covers_the_nine_sectors(self):
        self.assertEqual(len(french.SECTOR_MAP), 48)
        self.assertEqual(set(french.SECTOR_MAP.values()), set(SECTOR_ETFS))
        self.assertNotIn("Other", french.SECTOR_MAP)

    def test_weights_are_last_months_cap(self):
        months = ["192607", "192608", "192609"]
        returns, firms, size = flat(months, 0.0), flat(months, 1), flat(months, 10)
        returns["192608"].update(Banks=10.0, Insur=0.0, RlEst=-99.99, Fin=0.0)
        firms["192607"].update(Banks=3, Insur=1, Fin=1)
        size["192607"].update(Banks=20, Insur=20, Fin=20)
        firms["192608"].update(Banks=1, Insur=100)                        # same month: must not be used
        french.download(self.dest, fetcher(months, returns, firms, size, {m: 0.0 for m in months}, 0.0))
        s = french.sector_returns(self.dest)
        self.assertEqual(list(s.columns), list(SECTOR_ETFS))
        self.assertTrue(s.iloc[0].isna().all())                           # no earlier cap
        banks = french.SECTOR_MAP["Banks"]
        self.assertAlmostEqual(s.loc[pd.Period("1926-08", "M"), banks], 0.10 * 60 / 100)

    def _check(self, market_shift):
        months = [p.strftime("%Y%m") for p in pd.period_range("1926-07", "1935-12", freq="M")]
        rng = np.random.default_rng(0)
        common = {m: round(float(x), 2) for m, x in zip(months, rng.normal(1.0, 5.0, len(months)))}
        returns = {m: {n: common[m] for n in NAMES} for m in months}
        market = {m: common[m] + market_shift(i) for i, m in enumerate(months)}
        french.download(self.dest, fetcher(months, returns, flat(months, 2), flat(months, 5), market, 0.0))
        return french.check_sectors(self.dest)

    def test_check_passes(self):
        c = self._check(lambda i: 0.0)
        self.assertTrue(c["ok"], c)
        self.assertGreater(c["corr"], 0.999)

    def test_check_fails_on_mean_gap(self):
        c = self._check(lambda i: 0.1)                    # 1.2%/yr with perfect correlation
        self.assertGreater(c["corr"], 0.999)
        self.assertAlmostEqual(c["mean_gap"], -0.012, places=4)
        self.assertFalse(c["ok"])

    def test_check_fails_on_correlation(self):
        c = self._check(lambda i: 3.0 if i % 2 else -3.0)
        self.assertLess(c["corr"], 0.99)
        self.assertFalse(c["ok"])

    def test_timing_test_reports_both(self):
        self._check(lambda i: 0.0)
        t = french.timing_test(self.dest)
        self.assertEqual(set(t), {"corr_prev_month", "corr_same_month"})


if __name__ == "__main__":
    unittest.main()
