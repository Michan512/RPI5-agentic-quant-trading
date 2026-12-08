from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from deploy.fetch_in_play import (
    DAILY_COLUMNS,
    MIN_MONTH_VOLUME,
    PACE_SECONDS,
    _call,
    build_request,
    compute_eligible,
    compute_top,
    in_quiet_window,
    load_daily,
    open_fetch_list,
    stage_daily,
    stage_open,
    stage_quotes,
    stage_sweep,
)


def _stub_build_request(kind, symbols, start, end, *, timeframe=None, adjustment=None):
    end_utc = end.astimezone(timezone.utc) if end.tzinfo else end.replace(tzinfo=timezone.utc)
    if end_utc > datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc):
        raise ValueError("end after 2024-01-01")
    return types.SimpleNamespace(
        kind=kind,
        symbol_or_symbols=symbols,
        start=start,
        end=end,
        timeframe=timeframe,
        adjustment=adjustment,
        feed="SIP",
        asof="-",
    )


def _make_daily(
    symbol: str,
    dates: list[str],
    *,
    close: float | list[float] = 20.0,
    adj_close: float | list[float] = 20.0,
    adj_high: float | list[float] = 21.0,
    adj_low: float | list[float] = 19.0,
    adj_volume: float | list[float] = 2_000_000.0,
) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame(
        {
            "symbol": [symbol] * n,
            "date": pd.to_datetime(dates),
            "open": close,
            "high": adj_high,
            "low": adj_low,
            "close": close,
            "volume": adj_volume,
            "trade_count": [100.0] * n,
            "vwap": close,
            "adj_open": adj_close,
            "adj_high": adj_high,
            "adj_low": adj_low,
            "adj_close": adj_close,
            "adj_volume": adj_volume,
        }
    )


class TestComputeEligible(unittest.TestCase):
    def test_causal_day_d_and_later_do_not_affect_days_le_d(self):
        dates = pd.bdate_range("2020-01-02", periods=22).strftime("%Y-%m-%d").tolist()
        df1 = _make_daily("AAA", dates)
        elig1 = compute_eligible(df1)

        df2 = df1.copy()
        d_idx = 16
        # Change OHLCV on day D (keeping factor_D = close_D / adj_close_D = 1.0) and later
        df2.loc[d_idx:, ["open", "high", "low", "close", "adj_open", "adj_high", "adj_low", "adj_close"]] = 50.0
        df2.loc[d_idx:, ["volume", "adj_volume"]] = 9_999_999.0
        elig2 = compute_eligible(df2)

        pd.testing.assert_frame_equal(elig1.iloc[: d_idx + 1], elig2.iloc[: d_idx + 1])

    def test_four_to_one_split_inside_window_matches_hand_calculation(self):
        # 16 trading days: days 0..14 pre-split (raw close=40, adj_close=10 -> factor=4),
        # day 15 post 4:1 split (raw close=10, adj_close=10 -> factor=1).
        dates = pd.bdate_range("2020-01-02", periods=16).strftime("%Y-%m-%d").tolist()
        closes = [40.0] * 15 + [10.0]
        adj_closes = [10.0] * 16
        # Day 0: adj_high=10.5, adj_low=9.5, adj_close=10.0 (TR=NaN)
        # Days 1..14: adj_high=11.0, adj_low=9.0, prev_adj_close=10.0 -> TR = 2.0 each
        adj_highs = [10.5] + [11.0] * 15
        adj_lows = [9.5] + [9.0] * 15
        adj_vols = [1_500_000.0] * 16

        df = _make_daily(
            "SPL",
            dates,
            close=closes,
            adj_close=adj_closes,
            adj_high=adj_highs,
            adj_low=adj_lows,
            adj_volume=adj_vols,
        )
        elig = compute_eligible(df)

        # Row 14 only has 13 non-NaN TRs (row 0 TR is NaN), so atr is NaN and eligible is False
        self.assertTrue(pd.isna(elig.loc[14, "atr"]))
        self.assertFalse(bool(elig.loc[14, "eligible"]))

        # Row 15 has 14 non-NaN TRs (rows 1..14, each TR=2.0), factor_15 = 10/10 = 1.0
        self.assertAlmostEqual(elig.loc[15, "factor"], 1.0)
        self.assertAlmostEqual(elig.loc[15, "avg_volume"], 1_500_000.0)
        self.assertAlmostEqual(elig.loc[15, "atr"], 2.0)
        self.assertTrue(bool(elig.loc[15, "eligible"]))

        # open_fetch_list should include row 15 and its 14 preceding rows (rows 1..15, not row 0)
        fetch = open_fetch_list(elig)
        expected_dates = [pd.Timestamp(d).date() for d in dates[1:16]]
        self.assertEqual(sorted(fetch.keys()), expected_dates)

    def test_gap_over_30_days_restarts_segment_and_history(self):
        seg0_dates = pd.bdate_range("2020-01-02", periods=16).strftime("%Y-%m-%d").tolist()
        seg1_dates = pd.bdate_range("2020-03-02", periods=16).strftime("%Y-%m-%d").tolist()
        df = _make_daily("GAP", seg0_dates + seg1_dates)
        elig = compute_eligible(df)

        self.assertTrue((elig.iloc[:16]["seg"] == 0).all())
        self.assertTrue((elig.iloc[16:]["seg"] == 1).all())
        # In seg 1, first 15 rows (indices 16..30) lack 14 non-NaN TRs -> ineligible
        self.assertFalse(elig.iloc[16:31]["eligible"].any())
        # Index 31 (16th row of seg 1) has 14 non-NaN TRs -> eligible
        self.assertTrue(bool(elig.loc[31, "eligible"]))


class TestSeveralSymbols(unittest.TestCase):
    """Positional mix-ups between symbols can't show with one symbol."""

    def _daily(self):
        dates = pd.bdate_range("2020-01-02", periods=40).strftime("%Y-%m-%d").tolist()
        quiet_then_busy = [100_000.0] * 20 + [5_000_000.0] * 20
        return dates, pd.concat([
            _make_daily("ZZZ", dates),
            _make_daily("AAA", dates[5:], adj_volume=1_000.0),          # never eligible
            _make_daily("MMM", dates, adj_volume=quiet_then_busy),
        ], ignore_index=True)

    def test_each_symbol_equals_its_own_calculation(self):
        _, daily = self._daily()
        together = compute_eligible(daily)
        for sym in ("AAA", "MMM", "ZZZ"):
            alone = compute_eligible(daily[daily["symbol"] == sym])
            pd.testing.assert_frame_equal(together[together["symbol"] == sym].reset_index(drop=True), alone)

    def test_fetch_list_by_brute_force(self):
        _, daily = self._daily()
        elig = compute_eligible(daily)
        want = set()
        for (sym, _), g in elig.groupby(["symbol", "seg"]):
            g = g.sort_values("date").reset_index(drop=True)
            for i in range(len(g)):
                if g["eligible"].iloc[i:i + 15].any():
                    want.add((g["date"][i].date(), sym))
        got = {(d, s) for d, syms in open_fetch_list(elig).items() for s in syms}
        self.assertEqual(got, want)
        self.assertNotIn("AAA", {s for _, s in got})
        self.assertTrue(0 < sum(s == "MMM" for _, s in got) < sum(s == "ZZZ" for _, s in got))

    def test_ticker_na_survives_the_csv(self):
        dates, _ = self._daily()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "daily").mkdir()
            df = _make_daily("NA", dates)
            df["date"] = df["date"].dt.strftime("%Y-%m-%d")
            df.to_csv(Path(tmp) / "daily" / "000.csv.gz", index=False, compression="gzip")
            self.assertEqual(set(load_daily(Path(tmp))["symbol"]), {"NA"})


class TestComputeTop(unittest.TestCase):
    def test_ranking_ties_filters_missing_bars_and_causality(self):
        # 20 trading days; rows 15..19 are eligible for all symbols
        dates = pd.bdate_range("2020-01-02", periods=20).strftime("%Y-%m-%d").tolist()
        syms = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        daily = pd.concat([_make_daily(s, dates) for s in syms], ignore_index=True)
        elig = compute_eligible(daily)

        # Build opening bars for days 0..19
        # Days 0..14: volume = 100 for all (mean over days 1..14 = 100)
        # On day 15:
        #   AAA: vol=300, open=10 -> rvol=3.0 (tie with BBB)
        #   BBB: vol=300, open=10 -> rvol=3.0 (tie with AAA -> AAA rank 1, BBB rank 2)
        #   CCC: vol=500, open=5.0 -> raw_open == 5.0 -> DROPPED (must be > 5)
        #   DDD: vol=50,  open=10 -> rvol=0.5 -> DROPPED (must be >= 1)
        #   EEE: missing opening bar on day 15 -> DROPPED on day 15, counted as 0 in day 16 avg!
        open_rows = []
        for i, d in enumerate(dates):
            for s in syms:
                if i < 15:
                    open_rows.append({"symbol": s, "date": d, "open": 10.0, "volume": 100.0})
                elif i == 15:
                    if s == "AAA":
                        open_rows.append({"symbol": s, "date": d, "open": 10.0, "volume": 300.0})
                    elif s == "BBB":
                        open_rows.append({"symbol": s, "date": d, "open": 10.0, "volume": 300.0})
                    elif s == "CCC":
                        open_rows.append({"symbol": s, "date": d, "open": 5.0, "volume": 500.0})
                    elif s == "DDD":
                        open_rows.append({"symbol": s, "date": d, "open": 10.0, "volume": 50.0})
                    # EEE missing on day 15
                elif i == 16:
                    if s == "EEE":
                        # Previous 14 rows for day 16 are days 2..15: 13 rows of 100 + 1 row of 0 = 1300/14
                        open_rows.append({"symbol": s, "date": d, "open": 10.0, "volume": 130.0})

        opens = pd.DataFrame(open_rows)
        top = compute_top(elig, opens, top_n=50)

        day15 = top[top["date"] == pd.Timestamp(dates[15])].reset_index(drop=True)
        self.assertEqual(day15["symbol"].tolist(), ["AAA", "BBB"])
        self.assertEqual(day15["rank"].tolist(), [1, 2])
        self.assertAlmostEqual(day15.loc[0, "rvol"], 3.0)

        day16_eee = top[(top["date"] == pd.Timestamp(dates[16])) & (top["symbol"] == "EEE")]
        self.assertEqual(len(day16_eee), 1)
        self.assertAlmostEqual(day16_eee.iloc[0]["rvol"], 130.0 / (1300.0 / 14.0))

        # Causality: changing opening volume on day 16+ does not change day 15
        opens2 = opens.copy()
        opens2.loc[opens2["date"] == dates[16], "volume"] = 999_999.0
        top2 = compute_top(elig, opens2, top_n=50)
        day15_2 = top2[top2["date"] == pd.Timestamp(dates[15])].reset_index(drop=True)
        pd.testing.assert_frame_equal(day15, day15_2)


class TestStageDaily(unittest.TestCase):
    def test_drops_zero_volume_and_resumes_without_client_calls(self):
        class _StubDailyClient:
            def __init__(self):
                self.calls = 0

            def get_stock_bars(self, req):
                self.calls += 1
                ts = pd.to_datetime(["2020-01-02T05:00:00Z", "2020-01-03T05:00:00Z"], utc=True)
                idx = pd.MultiIndex.from_arrays([["AAA", "AAA"], ts], names=["symbol", "timestamp"])
                if req.adjustment == "RAW":
                    df = pd.DataFrame(
                        {
                            "open": [10.0, 11.0],
                            "high": [10.5, 11.5],
                            "low": [9.5, 10.5],
                            "close": [10.2, 11.2],
                            "volume": [0.0, 5000.0],
                            "trade_count": [0.0, 50.0],
                            "vwap": [10.0, 11.1],
                        },
                        index=idx,
                    )
                else:
                    df = pd.DataFrame(
                        {
                            "open": [10.0, 11.0],
                            "high": [10.5, 11.5],
                            "low": [9.5, 10.5],
                            "close": [10.2, 11.2],
                            "volume": [0.0, 5000.0],
                        },
                        index=idx,
                    )
                return types.SimpleNamespace(df=df)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "symbols.json").write_text(
                json.dumps({"swept": 1, "with_data": 1, "kept": ["AAA"]}),
                encoding="utf-8",
            )
            client = _StubDailyClient()
            with patch("deploy.fetch_in_play.build_request", side_effect=_stub_build_request):
                res1 = stage_daily(client, out_dir, sleep=lambda _: None)
            self.assertEqual(client.calls, 2)
            self.assertEqual(res1["written"], 1)
            self.assertEqual(res1["rows"], 1)

            df = pd.read_csv(out_dir / "daily" / "000.csv.gz", compression="gzip")
            self.assertEqual(list(df.columns), DAILY_COLUMNS)
            self.assertEqual(len(df), 1)
            self.assertEqual(df.loc[0, "date"], "2020-01-03")

            client2 = _StubDailyClient()
            with patch("deploy.fetch_in_play.build_request", side_effect=_stub_build_request):
                res2 = stage_daily(client2, out_dir, sleep=lambda _: None)
            self.assertEqual(client2.calls, 0)
            self.assertEqual(res2["skipped"], 1)


class TestStageOpen(unittest.TestCase):
    def test_utc_times_january_est_and_july_edt_and_only_0930_kept(self):
        jan_dates = pd.bdate_range("2020-01-02", periods=16).strftime("%Y-%m-%d").tolist()
        jul_dates = pd.bdate_range("2020-07-01", periods=16).strftime("%Y-%m-%d").tolist()
        daily = _make_daily("AAA", jan_dates + jul_dates)

        class _StubOpenClient:
            def __init__(self):
                self.requests = []

            def get_stock_bars(self, req):
                self.requests.append((req.start, req.end))
                # Return 09:30 NY and 09:35 NY bars for the requested day
                t0 = pd.Timestamp(req.start)
                t1 = t0 + pd.Timedelta(minutes=5)
                idx = pd.MultiIndex.from_arrays([["AAA", "AAA"], [t0, t1]], names=["symbol", "timestamp"])
                df = pd.DataFrame(
                    {
                        "open": [10.0, 10.5],
                        "high": [10.2, 10.7],
                        "low": [9.9, 10.4],
                        "close": [10.1, 10.6],
                        "volume": [1000.0, 2000.0],
                        "trade_count": [10.0, 20.0],
                        "vwap": [10.05, 10.55],
                    },
                    index=idx,
                )
                return types.SimpleNamespace(df=df)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            daily_dir = out_dir / "daily"
            daily_dir.mkdir(parents=True)
            daily_to_save = daily.copy()
            daily_to_save["date"] = daily_to_save["date"].dt.strftime("%Y-%m-%d")
            daily_to_save.to_csv(daily_dir / "000.csv.gz", index=False, compression="gzip")

            client = _StubOpenClient()
            with patch("deploy.fetch_in_play.build_request", side_effect=_stub_build_request):
                stage_open(client, out_dir, sleep=lambda _: None)

            jan_reqs = [(s, e) for s, e in client.requests if s.month == 1]
            jul_reqs = [(s, e) for s, e in client.requests if s.month == 7]
            self.assertTrue(len(jan_reqs) > 0 and len(jul_reqs) > 0)
            # January (EST = UTC-5): 09:30 NY = 14:30 UTC
            self.assertTrue(all(s.hour == 14 and s.minute == 30 for s, _ in jan_reqs))
            # July (EDT = UTC-4): 09:30 NY = 13:30 UTC
            self.assertTrue(all(s.hour == 13 and s.minute == 30 for s, _ in jul_reqs))

            jan_df = pd.read_csv(out_dir / "open" / "2020-01.csv.gz", compression="gzip")
            self.assertEqual(len(jan_df), len(jan_reqs))
            self.assertTrue((jan_df["volume"] == 1000.0).all())


class TestRequestGuardAndQuietWindow(unittest.TestCase):
    def test_build_request_refuses_end_after_2024_01_01(self):
        with self.assertRaises(ValueError):
            build_request(
                "bars",
                ["SPY"],
                datetime(2023, 1, 1, tzinfo=timezone.utc),
                datetime(2024, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
                timeframe="Day",
                adjustment="RAW",
            )
        with self.assertRaises(ValueError):
            build_request(
                "quotes",
                "SPY",
                datetime(2023, 12, 31, tzinfo=timezone.utc),
                datetime(2024, 1, 2, tzinfo=timezone.utc),
            )

    def test_quiet_window_boundaries_and_call_waits(self):
        self.assertFalse(in_quiet_window(datetime(2020, 1, 2, 8, 34, 59)))
        self.assertTrue(in_quiet_window(datetime(2020, 1, 2, 8, 35, 0)))
        self.assertTrue(in_quiet_window(datetime(2020, 1, 2, 9, 14, 59)))
        self.assertFalse(in_quiet_window(datetime(2020, 1, 2, 9, 15, 0)))

        times = iter([
            datetime(2020, 1, 2, 8, 35, 0),
            datetime(2020, 1, 2, 9, 14, 59),
            datetime(2020, 1, 2, 9, 15, 0),
        ])
        sleeps = []
        called = []
        res = _call(lambda: (called.append(True), "ok")[1], sleep=sleeps.append, now=lambda: next(times))
        self.assertEqual(res, "ok")
        self.assertEqual(called, [True])
        self.assertEqual(sleeps, [60, 60, PACE_SECONDS])


class TestStageQuotesAndSweep(unittest.TestCase):
    def test_stage_quotes_half_spread_invalid_ignored_and_window(self):
        class _StubQuoteClient:
            def __init__(self):
                self.windows = []

            def get_stock_quotes(self, req):
                self.windows.append((req.start, req.end))
                if req.symbol_or_symbols == "NONE":
                    return types.SimpleNamespace(df=pd.DataFrame())
                # 2020-01-15 09:36 NY = 14:36:00Z; window is [14:35:50Z, 14:36:00Z)
                ts = pd.to_datetime(
                    [
                        "2020-01-15T14:35:49Z",  # before window -> ignored
                        "2020-01-15T14:35:50Z",  # valid: bid=99.95, ask=100.05 -> spread/mid = 0.1/100 * 1e4 = 10 bps -> half=5 bps
                        "2020-01-15T14:35:55Z",  # valid: bid=99.90, ask=100.10 -> spread/mid = 0.2/100 * 1e4 = 20 bps -> half=10 bps
                        "2020-01-15T14:35:56Z",  # invalid bid=0 -> ignored
                        "2020-01-15T14:35:57Z",  # invalid ask<=bid -> ignored
                        "2020-01-15T14:36:00Z",  # at entry (end exclusive) -> ignored
                    ],
                    utc=True,
                )
                idx = pd.MultiIndex.from_arrays([["AAA"] * len(ts), ts], names=["symbol", "timestamp"])
                df = pd.DataFrame(
                    {
                        "bid_price": [100.0, 99.95, 99.90, 0.0, 100.1, 100.0],
                        "ask_price": [100.1, 100.05, 100.10, 100.1, 100.0, 100.1],
                    },
                    index=idx,
                )
                return types.SimpleNamespace(df=df)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            picks = out_dir / "picks.csv"
            picks.write_text(
                "trial,date,symbol,entry_time\n"
                "1,2020-01-15,AAA,09:36\n"
                "2,2020-01-15,NONE,09:36\n",
                encoding="utf-8",
            )
            client = _StubQuoteClient()
            with patch("deploy.fetch_in_play.build_request", side_effect=_stub_build_request):
                stage_quotes(client, out_dir, picks, sleep=lambda _: None)

            self.assertEqual(
                client.windows[0],
                (datetime(2020, 1, 15, 14, 35, 50, tzinfo=timezone.utc), datetime(2020, 1, 15, 14, 36, 0, tzinfo=timezone.utc)),
            )
            qdf = pd.read_csv(out_dir / "quotes.csv")
            self.assertEqual(len(qdf), 2)
            row_aaa = qdf[qdf["symbol"] == "AAA"].iloc[0]
            self.assertEqual(int(row_aaa["n_quotes"]), 2)
            self.assertAlmostEqual(float(row_aaa["median_half_spread_bps"]), 7.5)
            row_none = qdf[qdf["symbol"] == "NONE"].iloc[0]
            self.assertEqual(int(row_none["n_quotes"]), 0)
            self.assertTrue(pd.isna(row_none["median_half_spread_bps"]))

    def test_stage_sweep_prefilter_with_patched_candidates(self):
        class _StubSweepClient:
            def get_stock_bars(self, req):
                ts = pd.to_datetime(["2020-01-31T05:00:00Z", "2020-02-28T05:00:00Z"], utc=True)
                idx = pd.MultiIndex.from_arrays(
                    [["AAA", "AAA", "BBB", "BBB"], [ts[0], ts[1], ts[0], ts[1]]],
                    names=["symbol", "timestamp"],
                )
                df = pd.DataFrame(
                    {"volume": [MIN_MONTH_VOLUME + 1.0, 100.0, MIN_MONTH_VOLUME - 1.0, 50.0]},
                    index=idx,
                )
                return types.SimpleNamespace(df=df)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with patch("deploy.fetch_in_play._sweep_candidates", return_value=["AAA", "BBB", "CCC"]), \
                 patch("deploy.fetch_in_play.build_request", side_effect=_stub_build_request):
                summary = stage_sweep(_StubSweepClient(), out_dir, sleep=lambda _: None)

            self.assertEqual(summary["swept"], 3)
            self.assertEqual(summary["with_data"], 2)
            self.assertEqual(summary["kept"], ["AAA"])
            disk = json.loads((out_dir / "symbols.json").read_text(encoding="utf-8"))
            self.assertEqual(disk, summary)


if __name__ == "__main__":
    unittest.main()
