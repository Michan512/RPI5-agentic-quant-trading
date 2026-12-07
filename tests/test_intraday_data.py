import gzip
import json
from pathlib import Path
import tempfile
import types
import unittest

import pandas as pd

from deploy.fetch_minute_bars import COLUMNS as DL_COLUMNS, fetch_all, load_symbols, rank_with_alpaca
from research.data.loader import HoldoutAccessError
from research.data.minute import available_symbols, load_minute
from research.intraday.universe import _avg_dollar_volume, members_as_of


class TestUniverse(unittest.TestCase):
    def test_members_as_of_undoes_later_changes_newest_first(self):
        current = ["AAPL", "MSFT", "NVDA", "BRK.B", "M"]
        changes = [
            # Before as_of -> ignored
            {"date": "2014-05-01", "added": "AAPL", "removed": "OLD1"},
            # Equal to as_of -> not strictly AFTER as_of -> ignored
            {"date": "2016-01-04", "added": "MSFT", "removed": "OLD2"},
            # After as_of: newest-first ensures M (added in 2022, removed in 2020) is restored
            {"date": "2020-01-01", "added": "TSLA", "removed": "M"},
            {"date": "2022-03-01", "added": "M", "removed": "ABC"},
            {"date": "2018-06-01", "added": "NVDA", "removed": "WMT"},
        ]
        got = members_as_of(current, changes, as_of="2016-01-04")
        self.assertEqual(got, ["AAPL", "ABC", "BRK-B", "M", "MSFT", "WMT"])

    def test_avg_dollar_volume_threshold_and_calculation(self):
        ok_df = pd.DataFrame({"Close": [10.0] * 200, "Volume": [100] * 200})
        self.assertAlmostEqual(_avg_dollar_volume(ok_df), 1000.0)

        short_df = pd.DataFrame({"Close": [10.0] * 199, "Volume": [100] * 199})
        self.assertIsNone(_avg_dollar_volume(short_df))

        self.assertIsNone(_avg_dollar_volume(pd.DataFrame()))


class _StubClient:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple[str, int]] = []

    def get_stock_bars(self, req):
        sym = req.symbol_or_symbols
        year = req.start.year
        self.calls.append((sym, year))
        df = self.handler(sym, year, len([c for c in self.calls if c == (sym, year)]))
        return types.SimpleNamespace(df=df)


def _alpaca_df(symbol: str, timestamps_utc: list[str]) -> pd.DataFrame:
    ts = pd.to_datetime(timestamps_utc, utc=True)
    idx = pd.MultiIndex.from_arrays([[symbol] * len(ts), ts], names=["symbol", "timestamp"])
    return pd.DataFrame(
        {
            "open": [100.0] * len(ts),
            "high": [101.0] * len(ts),
            "low": [99.0] * len(ts),
            "close": [100.5] * len(ts),
            "volume": [1000] * len(ts),
            "trade_count": [10] * len(ts),
            "vwap": [100.2] * len(ts),
        },
        index=idx,
    )


class TestFetchMinuteBars(unittest.TestCase):
    def test_fetch_all_resume_retries_missing_and_errors(self):
        def handler(sym, year, attempt):
            if (sym, year) == ("SPY", 2017):
                if attempt < 3:
                    raise RuntimeError("rate limit")
                return _alpaca_df(sym, ["2017-01-03T14:30:00Z", "2017-01-03T14:31:00Z"])
            if (sym, year) == ("AAPL", 2016):
                return pd.DataFrame()
            if (sym, year) == ("AAPL", 2017):
                raise RuntimeError("boom")
            raise AssertionError(f"unexpected call {(sym, year)}")

        client = _StubClient(handler)
        sleeps: list[float] = []

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            # Pre-populate SPY/2016.csv.gz to verify resume skips it
            spy_dir = out_dir / "SPY"
            spy_dir.mkdir(parents=True)
            existing = spy_dir / "2016.csv.gz"
            with gzip.open(existing, "wt", encoding="utf-8") as f:
                f.write(",".join(DL_COLUMNS) + "\n2016-01-04T14:30:00Z,1,1,1,1,1,1,1\n")

            summary = fetch_all(
                client,
                symbols=["SPY", "AAPL"],
                years=[2016, 2017],
                out_dir=out_dir,
                sleep=sleeps.append,
            )

            self.assertEqual(summary["written"], 1)
            self.assertEqual(summary["skipped"], 1)
            self.assertEqual(summary["rows"], 2)
            self.assertNotIn(("SPY", 2016), client.calls)

            written_df = pd.read_csv(spy_dir / "2017.csv.gz", compression="gzip")
            self.assertEqual(list(written_df.columns), DL_COLUMNS)
            self.assertEqual(len(written_df), 2)

            missing = json.loads((out_dir / "missing.json").read_text(encoding="utf-8"))
            self.assertEqual(missing, {"AAPL": [2016]})

            errors = json.loads((out_dir / "errors.json").read_text(encoding="utf-8"))
            self.assertIn("AAPL", errors)
            self.assertIn("2017", errors["AAPL"])
            self.assertIn("RuntimeError: boom", errors["AAPL"]["2017"])

            # Verify both retry waits and 0.35s pacing were invoked
            self.assertEqual(sleeps, [10, 30, 0.35, 0.35, 10, 30, 90, 0.35])


    def test_reused_ticker_guard_stops_after_first_empty_year(self):
        # EMC pattern: data in 2016, acquired (2017 empty), symbol reissued later (2019 has data).
        def handler(sym, year, attempt):
            if year == 2016:
                return _alpaca_df(sym, ["2016-01-04T14:30:00Z"])
            if year == 2017:
                return pd.DataFrame()
            if year == 2019:
                return _alpaca_df(sym, ["2019-01-03T14:30:00Z"])
            raise AssertionError(f"unexpected call {(sym, year)}")

        client = _StubClient(handler)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            summary = fetch_all(client, symbols=["EMC"], years=[2016, 2017, 2018, 2019],
                                out_dir=out_dir, sleep=lambda s: None)
            self.assertEqual(client.calls, [("EMC", 2016), ("EMC", 2017)])
            self.assertEqual(summary["written"], 1)
            self.assertFalse((out_dir / "EMC" / "2019.csv.gz").exists())
            self.assertEqual(json.loads((out_dir / "missing.json").read_text(encoding="utf-8")),
                             {"EMC": [2017]})

            # Resume: the guard also holds when the data year was already on disk.
            client2 = _StubClient(handler)
            fetch_all(client2, symbols=["EMC"], years=[2016, 2017, 2018, 2019],
                      out_dir=out_dir, sleep=lambda s: None)
            self.assertEqual(client2.calls, [("EMC", 2017)])

class _DailyStub:
    """Daily bars: SPY has a full 2015; the others only January 2016 (as if Alpaca starts in 2016)."""

    def __init__(self, volumes: dict[str, float], has_2015: bool):
        self.volumes, self.has_2015, self.requests = volumes, has_2015, []

    def get_stock_bars(self, req):
        syms = req.symbol_or_symbols if isinstance(req.symbol_or_symbols, list) else [req.symbol_or_symbols]
        self.requests.append((tuple(syms), req.start.year))
        days = pd.bdate_range(req.start.replace(tzinfo=None), req.end.replace(tzinfo=None), inclusive="left")
        if req.start.year == 2015 and not self.has_2015:
            days = days[:0]
        frames = []
        for sym in syms:
            if sym not in self.volumes:
                continue                      # e.g. no data for a delisted name
            idx = pd.MultiIndex.from_arrays([[sym] * len(days), days.tz_localize("UTC")],
                                            names=["symbol", "timestamp"])
            frames.append(pd.DataFrame({"close": 10.0, "volume": self.volumes[sym]}, index=idx))
        return types.SimpleNamespace(df=pd.concat(frames) if frames else pd.DataFrame())


class TestRankWithAlpaca(unittest.TestCase):
    UNIVERSE = {"as_of": "2016-01-04", "etfs": ["SPY"], "candidates": ["AAA", "BRK-B", "CCC", "GONE"],
                "stocks": [{"ticker_2016": "AAA", "ticker_now": "AAA"}], "missing": {"count": 1}}

    def test_ranks_on_january_2016_when_alpaca_has_no_2015(self):
        stub = _DailyStub({"SPY": 1e6, "AAA": 1e3, "BRK.B": 5e3, "CCC": 2e3}, has_2015=False)
        out = rank_with_alpaca(stub, self.UNIVERSE, sleep=lambda s: None)
        self.assertIn("January 2016", out["rank_window"])
        self.assertEqual([x["ticker_now"] for x in out["stocks"]], ["BRK-B", "CCC", "AAA"])
        self.assertEqual(out["missing"]["tickers"], ["GONE"])
        self.assertEqual(out["ranked_by"], "alpaca")
        self.assertEqual(out["yahoo_top"], ["AAA"])
        self.assertEqual(load_symbols(data=out), ["SPY", "BRK.B", "CCC", "AAA"])

    def test_uses_2015_when_available(self):
        stub = _DailyStub({"SPY": 1e6, "AAA": 9e3, "BRK.B": 5e3, "CCC": 2e3}, has_2015=True)
        out = rank_with_alpaca(stub, self.UNIVERSE, sleep=lambda s: None)
        self.assertEqual(out["rank_window"], "2015")
        self.assertEqual(out["stocks"][0]["ticker_now"], "AAA")
        self.assertTrue(all(year == 2015 for _, year in stub.requests))


    def test_symbol_missing_from_batch_is_asked_for_alone(self):
        class _BatchDrops(_DailyStub):
            # Multi-symbol requests leave out CCC; a single-symbol request returns it (the DOW case).
            def get_stock_bars(self, req):
                syms = req.symbol_or_symbols if isinstance(req.symbol_or_symbols, list) else [req.symbol_or_symbols]
                if len(syms) > 1:
                    saved = self.volumes.pop("CCC", None)
                    try:
                        return super().get_stock_bars(req)
                    finally:
                        if saved is not None:
                            self.volumes["CCC"] = saved
                return super().get_stock_bars(req)

        stub = _BatchDrops({"SPY": 1e6, "AAA": 1e3, "BRK.B": 5e3, "CCC": 2e3}, has_2015=False)
        out = rank_with_alpaca(stub, self.UNIVERSE, sleep=lambda s: None)
        self.assertEqual([x["ticker_now"] for x in out["stocks"]], ["BRK-B", "CCC", "AAA"])
        self.assertEqual(out["missing"]["tickers"], ["GONE"])

class TestLoadMinute(unittest.TestCase):
    def _write_year(self, root: Path, symbol: str, year: int, timestamps_utc: list[str]) -> None:
        sym_dir = root / symbol
        sym_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame({
            "timestamp": timestamps_utc,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 500,
            "trade_count": 5,
            "vwap": 100.2,
        })
        df.to_csv(sym_dir / f"{year}.csv.gz", index=False, compression="gzip")

    def test_session_filter_dst_holdout_and_dot_ticker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 2020-03-06 (Fri, EST UTC-5): 09:29=14:29Z, 09:30=14:30Z, 15:59=20:59Z, 16:00=21:00Z
            # 2020-03-07 (Sat): 10:00=15:00Z (dropped)
            # 2020-03-09 (Mon, EDT UTC-4): 09:29=13:29Z, 09:30=13:30Z, 15:59=19:59Z, 16:00=20:00Z
            self._write_year(
                root,
                "SPY",
                2020,
                [
                    "2020-03-06T14:29:00Z",
                    "2020-03-06T14:30:00Z",
                    "2020-03-06T20:59:00Z",
                    "2020-03-06T21:00:00Z",
                    "2020-03-07T15:00:00Z",
                    "2020-03-09T13:29:00Z",
                    "2020-03-09T13:30:00Z",
                    "2020-03-09T19:59:00Z",
                    "2020-03-09T20:00:00Z",
                ],
            )
            self._write_year(root, "SPY", 2024, ["2024-01-02T14:30:00Z"])
            self._write_year(root, "BRK.B", 2020, ["2020-03-06T14:30:00Z"])

            self.assertEqual(available_symbols(root), ["BRK.B", "SPY"])

            df = load_minute("SPY", "2020-03-06", "2024-12-31", minute_dir=root)
            self.assertEqual(str(df.index.tz), "America/New_York")
            self.assertEqual(
                [t.strftime("%Y-%m-%d %H:%M") for t in df.index],
                [
                    "2020-03-06 09:30",
                    "2020-03-06 15:59",
                    "2020-03-09 09:30",
                    "2020-03-09 15:59",
                ],
            )

            with self.assertRaises(HoldoutAccessError):
                load_minute("SPY", "2020-03-06", "2024-12-31", include_holdout=True, minute_dir=root)

            code = (
                "from research.data.minute import load_minute\n"
                "df = load_minute('SPY', '2020-03-06', '2024-12-31', "
                "include_holdout=True, minute_dir=root)"
            )
            ns = {"__name__": "research.gates.fake_gate", "root": root}
            exec(compile(code, "research/gates/fake_gate.py", "exec"), ns)
            self.assertEqual(len(ns["df"]), 5)
            self.assertEqual(ns["df"].index[-1].strftime("%Y-%m-%d %H:%M"), "2024-01-02 09:30")

            brk = load_minute("BRK-B", "2020-03-06", "2020-03-06", minute_dir=root)
            self.assertEqual(len(brk), 1)

            with self.assertRaises(FileNotFoundError):
                load_minute("NOPE", "2020-03-06", "2020-03-06", minute_dir=root)


if __name__ == "__main__":
    unittest.main()

    def test_files_after_a_gap_year_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_year(root, "EMC", 2016, ["2016-03-01T15:00:00Z"])
            self._write_year(root, "EMC", 2019, ["2019-03-01T15:00:00Z"])   # reissued ticker
            self._write_year(root, "PXD", 2016, ["2016-03-01T15:00:00Z"])
            self._write_year(root, "PXD", 2017, ["2017-03-01T15:00:00Z"])
            (root / "missing.json").write_text(json.dumps({"EMC": [2017, 2018], "PXD": [2025]}),
                                               encoding="utf-8")
            emc = load_minute("EMC", "2016-01-01", "2023-12-31", minute_dir=root)
            self.assertEqual(list(emc.index.year.unique()), [2016])
            pxd = load_minute("PXD", "2016-01-01", "2023-12-31", minute_dir=root)
            self.assertEqual(list(pxd.index.year.unique()), [2016, 2017])
            # No missing.json -> every file is read.
            (root / "missing.json").unlink()
            emc_all = load_minute("EMC", "2016-01-01", "2023-12-31", minute_dir=root)
            self.assertEqual(list(emc_all.index.year.unique()), [2016, 2019])
