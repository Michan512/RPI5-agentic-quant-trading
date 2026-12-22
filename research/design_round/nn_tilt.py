"""
D2 design stage: neural style/sector tilt (research/design_round/PLAN.md, section D2; it wins over this file).

9 sector portfolios + 4 style portfolios (Ken French, to 2005-12), scored monthly by an MLP ensemble, a
ridge "linear twin" and a 12-month relative-return baseline; 60% market + 40% in the top 4 (buffer: top 6).
numpy only. A design set: nothing here enters `results`, the screen or the gates, and the 2007-2023 run is
not implemented here.

Usage (from the repo root):
    python -m research.design_round.nn_tilt [--log]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import french, french_style
from research.sector_design import metrics
from research.trials.log import _source_hash, log_trial_record, read_trials
from shared.universe import SECTOR_ETFS

HERE = Path(__file__).resolve().parent
OUT = HERE / "nn_tilt_design.md"
MODEL_OUT = HERE / "nn_tilt_model.npz"

ASSETS = tuple(SECTOR_ETFS) + french_style.COLUMNS
CROSS = ("rel_1m", "rel_3m", "rel_6m", "rel_12m", "vol_12m", "beta_12m")
STATE = ("mkt_12m", "mkt_drawdown", "mkt_vol", "dispersion")

TRAIN = ("1929-01", "1979-12")          # all by TARGET month
SELECT = ("1980-01", "1989-12")
DESIGN_FIT = ("1929-01", "1989-12")
FINAL_FIT = ("1929-01", "2005-12")
WINDOWS = {"1990-1997": ("1990-01", "1997-12"), "1998-2005": ("1998-01", "2005-12")}
SPAN = ("1990-01", "2005-12")
END = pd.Period("2005-12", "M")

GRID = (0.01, 0.1, 1.0)                 # weight decay; ridge alpha = value x n_train
SEEDS = tuple(range(20))
HIDDEN = (16, 16)
LR, BETA1, BETA2, EPS = 1e-3, 0.9, 0.999, 1e-8
EPOCHS, BATCH = 200, 256

TOP_N, KEEP_RANK, REPLAY = 4, 6, 11
MARKET_WEIGHT, PICK_WEIGHT = 0.60, 0.10
COST_BP, STRESS_BP = 6.0, 12.0
FEE_SECTOR, FEE_STYLE = 0.001, 0.002    # per year; market pays the sector fee
MAX_TURNOVER = 3.0                      # one-way per year
MIN_EDGE = 0.005                        # NN over linear twin
NULL_N, NULL_SEED = 1000, 0

MODELS = ("nn", "linear")
LABELS = {"nn": "NN", "linear": "Linear twin", "baseline": "Baseline (12m rel.)",
          "static": "Static mix", "market": "Market"}


# --- data --------------------------------------------------------------------------------------

def load_data() -> tuple[pd.DataFrame, pd.Series]:
    french.download()
    french_style.download()
    assets = pd.concat([french.sector_returns(), french_style.style_returns()], axis=1)[list(ASSETS)]
    market = french.market_returns()
    start, stop = max(assets.index.min(), market.index.min()), min(assets.index.max(), market.index.max())
    index = pd.period_range(start, stop, freq="M", name="month")
    assets, market = assets.reindex(index), market.reindex(index)
    assert index.max() <= END, "data after 2005-12"
    return assets, market


# --- features and target -----------------------------------------------------------------------

def _compound(frame, k: int):
    return np.expm1(np.log1p(frame).rolling(k, min_periods=k).sum())


def _zscore(x: np.ndarray) -> np.ndarray:
    """Across assets (axis 1), ignoring NaN; population std."""
    valid = ~np.isnan(x)
    n = np.maximum(valid.sum(axis=1, keepdims=True), 1)
    mean = np.where(valid, x, 0.0).sum(axis=1, keepdims=True) / n
    std = np.sqrt(np.where(valid, (x - mean) ** 2, 0.0).sum(axis=1, keepdims=True) / n)
    return (x - mean) / np.where(std > 0, std, np.nan)


def features(assets: pd.DataFrame, market: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(cross (months, assets, 6), already z-scored; state (months, 4), raw). Row t uses months <= t."""
    raw = [_compound(assets, k).sub(_compound(market, k), axis=0) for k in (1, 3, 6, 12)]
    raw.append(assets.rolling(12, min_periods=12).std())
    var = market.rolling(12, min_periods=12).var()
    raw.append(pd.DataFrame({c: assets[c].rolling(12, min_periods=12).cov(market) / var for c in assets}))
    stack = np.stack([f.to_numpy(dtype=float) for f in raw], axis=2)
    stack = np.where(np.isnan(stack).any(axis=2, keepdims=True), np.nan, stack)
    cross = np.stack([_zscore(stack[:, :, j]) for j in range(stack.shape[2])], axis=2)

    level = (1 + market).cumprod()
    total = _compound(assets, 12)
    state = pd.DataFrame({
        "mkt_12m": _compound(market, 12),
        "mkt_drawdown": level / level.rolling(12, min_periods=12).max() - 1,
        "mkt_vol": market.rolling(12, min_periods=12).std(),
        "dispersion": total.std(axis=1, ddof=0).where(total.notna().sum(axis=1) > 1),
    })
    return cross, state.to_numpy(dtype=float)


def targets(assets: pd.DataFrame) -> np.ndarray:
    """Row t: month t+1's return, cross-sectionally standardised that month (last row NaN)."""
    nxt = assets.shift(-1).to_numpy(dtype=float)
    return _zscore(nxt)


def split_rows(index: pd.PeriodIndex, span: tuple[str, str]) -> np.ndarray:
    """Which feature months t have their TARGET month t+1 inside the span."""
    target = index + 1
    return np.asarray((target >= pd.Period(span[0], "M")) & (target <= pd.Period(span[1], "M")))


class Panel:
    def __init__(self, assets: pd.DataFrame, market: pd.Series):
        self.assets, self.market, self.index = assets, market, assets.index
        self.cross, self.state = features(assets, market)
        self.y = targets(assets)
        self.ok = ~np.isnan(self.cross).any(axis=2) & ~np.isnan(self.state).any(axis=1)[:, None]

    def rows(self, span) -> np.ndarray:
        """Mask (months, assets) of the training / scoring rows of a span."""
        return split_rows(self.index, span)[:, None] & self.ok & ~np.isnan(self.y)

    def inputs(self, scaler) -> np.ndarray:
        mean, std = scaler
        state = (self.state - mean) / std
        state = np.broadcast_to(state[:, None, :], self.cross.shape[:2] + (state.shape[1],))
        return np.concatenate([self.cross, state], axis=2)

    def training(self, span):
        """(X, y, scaler): market-state scaler fitted on these rows only."""
        mask = self.rows(span)
        rows = np.broadcast_to(self.state[:, None, :], self.cross.shape[:2] + (self.state.shape[1],))[mask]
        std = rows.std(axis=0)
        scaler = (rows.mean(axis=0), np.where(std > 0, std, 1.0))
        return self.inputs(scaler)[mask], self.y[mask], scaler


# --- models ------------------------------------------------------------------------------------

def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Closed form; the intercept is not penalised."""
    xm, ym = X.mean(axis=0), y.mean()
    Xc = X - xm
    coef = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return coef, float(ym - xm @ coef)


def init_params(rngs: list, n_in: int, hidden=HIDDEN, dtype=np.float32) -> dict:
    """He initialisation; leading axis = seed."""
    sizes = (n_in, *hidden, 1)
    params = {}
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        params[f"W{i}"] = np.stack([r.standard_normal((a, b)) * np.sqrt(2.0 / a) for r in rngs]).astype(dtype)
        params[f"b{i}"] = np.zeros((len(rngs), 1, b), dtype=dtype)
    return params


def _forward(params: dict, X: np.ndarray) -> list:
    """Activations per layer, for X (seeds, rows, n_in) or (rows, n_in)."""
    acts = [X]
    n = len(params) // 2
    for i in range(n):
        z = np.matmul(acts[-1], params[f"W{i}"]) + params[f"b{i}"]
        acts.append(np.maximum(z, 0) if i < n - 1 else z)
    return acts


def mlp_gradients(params: dict, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    """(MSE per seed, gradients). X (seeds, rows, n_in), y (seeds, rows)."""
    acts = _forward(params, X)
    err = acts[-1] - y[:, :, None]
    loss = (err ** 2).mean(axis=(1, 2))
    delta = err * (2.0 / y.shape[1])
    grads = {}
    for i in reversed(range(len(params) // 2)):
        grads[f"W{i}"] = np.matmul(acts[i].transpose(0, 2, 1), delta)
        grads[f"b{i}"] = delta.sum(axis=1, keepdims=True)
        if i:
            delta = np.matmul(delta, params[f"W{i}"].transpose(0, 2, 1)) * (acts[i] > 0)
    return loss, grads


def adam_init(params: dict) -> dict:
    return {"t": 0, "m": {k: np.zeros_like(v) for k, v in params.items()},
            "v": {k: np.zeros_like(v) for k, v in params.items()}}


def adam_step(params: dict, grads: dict, opt: dict, weight_decay: float, lr: float = LR) -> None:
    """In place. Decoupled weight decay (AdamW) on the weights only, never the biases."""
    opt["t"] += 1
    c1, c2 = 1 - BETA1 ** opt["t"], 1 - BETA2 ** opt["t"]
    for k, p in params.items():
        g, m, v = grads[k], opt["m"][k], opt["v"][k]
        m *= BETA1
        m += (1 - BETA1) * g
        v *= BETA2
        v += (1 - BETA2) * g * g
        if k.startswith("W") and weight_decay:
            p *= 1 - lr * weight_decay
        p -= lr * (m / c1) / (np.sqrt(v / c2) + EPS)


def mlp_fit(X: np.ndarray, y: np.ndarray, weight_decay: float, seeds=SEEDS, epochs: int = EPOCHS,
            batch: int = BATCH) -> dict:
    """All seeds trained side by side; seed s drives its own initialisation and shuffles."""
    X, y = X.astype(np.float32), y.astype(np.float32)
    rngs = [np.random.default_rng(s) for s in seeds]
    params = init_params(rngs, X.shape[1])
    opt = adam_init(params)
    for _ in range(epochs):
        order = np.stack([r.permutation(len(X)) for r in rngs])
        for a in range(0, len(X), batch):
            take = order[:, a:a + batch]
            _, grads = mlp_gradients(params, X[take], y[take])
            adam_step(params, grads, opt, weight_decay)
    return params


def mlp_predict(params: dict, X: np.ndarray) -> np.ndarray:
    """Mean prediction of the seeds, for X (rows, n_in)."""
    X = X.astype(params["W0"].dtype)
    return _forward(params, np.broadcast_to(X, (len(params["W0"]),) + X.shape))[-1][:, :, 0].mean(axis=0)


def grid_scores(panel: Panel, scaler, predict) -> np.ndarray:
    """(months, assets) scores; NaN where the inputs are missing."""
    out = np.full(panel.ok.shape, np.nan)
    out[panel.ok] = predict(panel.inputs(scaler)[panel.ok])
    return out


def fit_scores(panel: Panel, span, kind: str, strength: float, **mlp_args) -> tuple[np.ndarray, dict]:
    """Fit on the span's rows, then score every month. `strength` = weight decay or alpha / n_train."""
    X, y, scaler = panel.training(span)
    if kind == "linear":
        coef, intercept = ridge_fit(X, y, strength * len(y))
        model = {"coef": coef, "intercept": intercept, "alpha": strength * len(y)}
        predict = lambda Z: Z @ coef + intercept
    else:
        model = {"params": mlp_fit(X, y, strength, **mlp_args)}
        predict = lambda Z: mlp_predict(model["params"], Z)
    model["scaler"] = scaler
    return grid_scores(panel, scaler, predict), model


def mean_ic(scores: np.ndarray, panel: Panel, span) -> float:
    """Mean monthly Spearman rank correlation of score and target over a span."""
    mask = panel.rows(span) & ~np.isnan(scores)
    ics = []
    for t in np.flatnonzero(mask.any(axis=1)):
        m = mask[t]
        if m.sum() < 3:
            continue
        a = pd.Series(scores[t, m]).rank().to_numpy()
        b = pd.Series(panel.y[t, m]).rank().to_numpy()
        if a.std() > 0 and b.std() > 0:
            ics.append(np.corrcoef(a, b)[0, 1])
    return float(np.mean(ics)) if ics else float("nan")


def select_strength(panel: Panel, kind: str, **mlp_args) -> tuple[float, np.ndarray, dict]:
    """(chosen grid value, its scores from the 1929-1979 fit, {value: selection IC}). Tie -> first."""
    ics, scores = {}, {}
    for value in GRID:
        scores[value], _ = fit_scores(panel, TRAIN, kind, value, **mlp_args)
        ics[value] = mean_ic(scores[value], panel, SELECT)
    best = max(GRID, key=lambda v: ics[v])
    return best, scores[best], ics


# --- portfolio ---------------------------------------------------------------------------------

def hold_step(held: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """One formation month for K portfolios at once: held (K, assets) bool, scores (K, assets).
    Keep what still ranks in the top 6, fill up to 4 with the best-ranked not held. NaN = not eligible."""
    valid = ~np.isnan(scores)
    order = np.argsort(np.where(valid, -scores, np.inf), axis=1, kind="stable")    # ties: column order
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(order.shape[1]), order.shape), axis=1)
    keep = held & valid & (rank < KEEP_RANK)
    free = np.take_along_axis(valid & ~keep, order, axis=1)
    room = TOP_N - keep.sum(axis=1, keepdims=True)
    add = np.zeros_like(keep)
    np.put_along_axis(add, order, free & (np.cumsum(free, axis=1) <= room), axis=1)
    return keep | add


def replayed_holdings(scores: np.ndarray, t: int) -> np.ndarray:
    """Holdings at the end of month row t, replayed from flat over the last 11 formation months
    (or as many as exist). scores (K, months, assets)."""
    held = np.zeros((scores.shape[0], scores.shape[2]), dtype=bool)
    for s in range(max(0, t - REPLAY + 1), t + 1):
        held = hold_step(held, scores[:, s, :])
    return held


def held_weights(scores: np.ndarray, rows: range) -> np.ndarray:
    """(K, len(rows), assets + market) target weights set at the end of each month row in `rows`."""
    out = np.zeros((scores.shape[0], len(rows), scores.shape[2] + 1))
    for i, t in enumerate(rows):
        out[:, i, :-1] = replayed_holdings(scores, t) * PICK_WEIGHT
        out[:, i, -1] = MARKET_WEIGHT
    return out


def static_weights(n_months: int) -> np.ndarray:
    n = len(ASSETS)
    row = np.append(np.full(n, (1 - MARKET_WEIGHT) / n), MARKET_WEIGHT)
    return np.tile(row, (1, n_months, 1))


def simulate(weights: np.ndarray, returns: np.ndarray, cost_bp: float) -> tuple[np.ndarray, np.ndarray]:
    """(net monthly returns, one-way turnover), both (K, months), starting from cash. weights[:, i]
    are the targets traded before month i; returns (months, columns) are net of fees."""
    drifted = np.zeros((weights.shape[0], weights.shape[2]))
    ret = np.empty(weights.shape[:2])
    turnover = np.empty(weights.shape[:2])
    for i in range(weights.shape[1]):
        target = weights[:, i]
        traded = np.abs(target - drifted).sum(axis=1)
        gross = target @ returns[i]
        ret[:, i] = (1 - traded * cost_bp / 1e4) * (1 + gross) - 1
        turnover[:, i] = 0.5 * traded
        drifted = target * (1 + returns[i]) / (1 + gross)[:, None]
    return ret, turnover


def net_of_fees(assets: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    out = assets.copy()
    for c in out:
        out[c] -= (FEE_STYLE if c in french_style.COLUMNS else FEE_SECTOR) / 12
    out["MKT"] = market - FEE_SECTOR / 12
    return out


def null_scores(n_months: int, n: int = NULL_N, seed: int = NULL_SEED) -> np.ndarray:
    return np.random.default_rng(seed).random((n, n_months, len(ASSETS)))


# --- evaluation --------------------------------------------------------------------------------

def _window(index: pd.PeriodIndex, span) -> np.ndarray:
    return np.asarray((index >= pd.Period(span[0], "M")) & (index <= pd.Period(span[1], "M")))


def evaluate_portfolios(panel: Panel, scores: dict) -> dict:
    """Stats of every portfolio. `scores`: nn, linear, baseline as (months, assets)."""
    held_months = panel.index[_window(panel.index, SPAN)]
    first = panel.index.get_loc(held_months[0])
    rows = range(first - 1, first - 1 + len(held_months))             # formation month = held month - 1
    frame = net_of_fees(panel.assets, panel.market).loc[held_months]
    assert not frame.isna().any().any(), "missing returns in the design span"
    returns = frame.to_numpy()

    weights = {name: held_weights(s[None], rows) for name, s in scores.items()}
    weights["static"] = static_weights(len(rows))

    res = {"cagr": {}, "gross": {}, "double": {}, "drawdown": {}, "turnover": {}, "table": {}}

    def windows_cagr(r):
        return {w: metrics(pd.Series(r[_window(held_months, s)], index=held_months[_window(held_months, s)]))["cagr"]
                for w, s in WINDOWS.items()}

    for name, w in weights.items():
        net, turnover = simulate(w, returns, COST_BP)
        full = metrics(pd.DataFrame({"ret": net[0], "turnover": turnover[0]}, index=held_months))
        res["cagr"][name] = windows_cagr(net[0])
        res["gross"][name] = windows_cagr(simulate(w, returns, 0.0)[0][0])
        res["double"][name] = windows_cagr(simulate(w, returns, STRESS_BP)[0][0])
        res["drawdown"][name] = full["max_drawdown"]
        res["turnover"][name] = full["turnover_one_way_per_year"]
        res["table"][name] = full["cagr"]

    market = panel.market.loc[held_months]                            # raw market: no fee, no cost
    full = metrics(market)
    res["cagr"]["market"] = windows_cagr(market.to_numpy())
    res["drawdown"]["market"] = full["max_drawdown"]
    res["turnover"]["market"] = 0.0
    res["table"]["market"] = full["cagr"]

    null = held_weights(null_scores(len(panel.index)), rows)
    gross = simulate(null, returns, 0.0)[0]
    res["null95"] = {w: float(np.percentile(
        np.prod(1 + gross[:, _window(held_months, s)], axis=1) ** (12 / _window(held_months, s).sum()) - 1, 95))
        for w, s in WINDOWS.items()}
    return res


def kill_tests(stats: dict, model: str) -> dict:
    """{"i": bool, ...}; tests (i)-(vi) need both windows. (ii) applies to the NN only."""
    cagr, market = stats["cagr"], stats["cagr"]["market"]
    every = lambda f: bool(all(f(w) for w in WINDOWS))
    out = {"i": every(lambda w: cagr[model][w] > market[w])}
    if model == "nn":
        out["ii"] = every(lambda w: cagr["nn"][w] - cagr["linear"][w] >= MIN_EDGE)
    out["iii"] = every(lambda w: cagr[model][w] > cagr["baseline"][w])
    out["iv"] = every(lambda w: stats["gross"][model][w] > stats["null95"][w])
    out["v"] = every(lambda w: cagr[model][w] > cagr["static"][w])
    out["vi"] = every(lambda w: stats["double"][model][w] > market[w])
    out["vii"] = bool(stats["drawdown"][model] >= stats["drawdown"]["market"])
    out["viii"] = bool(stats["turnover"][model] <= MAX_TURNOVER)
    return out


def candidate(tests: dict) -> str | None:
    """The NN if it passes (i)-(viii), else the linear twin if it passes its tests, else None."""
    return next((m for m in MODELS if all(tests[m].values())), None)


# --- run ---------------------------------------------------------------------------------------

def design() -> dict:
    panel = Panel(*load_data())
    chosen, sel_scores, sel_ics, scores, ic = {}, {}, {}, {}, {}
    for kind in MODELS:
        chosen[kind], sel_scores[kind], sel_ics[kind] = select_strength(panel, kind)
        scores[kind], _ = fit_scores(panel, DESIGN_FIT, kind, chosen[kind])
    baseline = np.where(panel.ok, panel.cross[:, :, CROSS.index("rel_12m")], np.nan)
    sel_scores["baseline"] = scores["baseline"] = baseline
    for name in scores:
        ic[name] = {"1980-1989 (selection)": mean_ic(sel_scores[name], panel, SELECT),
                    **{w: mean_ic(scores[name], panel, s) for w, s in WINDOWS.items()}}
    stats = evaluate_portfolios(panel, scores)
    tests = {m: kill_tests(stats, m) for m in MODELS}

    _, nn = fit_scores(panel, FINAL_FIT, "nn", chosen["nn"])
    _, linear = fit_scores(panel, FINAL_FIT, "linear", chosen["linear"])
    frozen = {**nn["params"], "weight_decay": chosen["nn"], "ridge_coef": linear["coef"],
              "ridge_intercept": linear["intercept"], "ridge_alpha": linear["alpha"],
              "ridge_alpha_over_n": chosen["linear"], "state_mean": nn["scaler"][0], "state_std": nn["scaler"][1],
              "assets": np.array(ASSETS), "features": np.array(CROSS + STATE), "seeds": np.array(SEEDS)}
    return {"chosen": chosen, "sel_ics": sel_ics, "ic": ic, "stats": stats, "tests": tests,
            "candidate": candidate(tests), "frozen": frozen}


def to_markdown(res: dict) -> str:
    stats = res["stats"]
    lines = ["# D2 design stage: neural style/sector tilt (Ken French data to 2005-12)", "",
             "Plan: [PLAN.md](PLAN.md), section D2 (fixed before results). **A design set**: nothing here enters "
             "`results`, the screen or the gates. Ken French portfolios include delisted firms; they are not the ETFs.",
             "", "## Selection on 1980-1989 (models fitted on 1929-1979)", "",
             "| Strength (weight decay; ridge alpha / n) | " + " | ".join(f"{v:g}" for v in GRID) + " | chosen |",
             "|---|" + "---:|" * (len(GRID) + 1)]
    for m in MODELS:
        lines.append(f"| {LABELS[m]} IC | " + " | ".join(f"{res['sel_ics'][m][v]:+.4f}" for v in GRID)
                     + f" | {res['chosen'][m]:g} |")
    columns = list(res["ic"]["nn"])
    lines += ["", "## Mean monthly rank correlation (IC)", "",
              "1990-2005: models refitted on 1929-1989 and frozen.", "",
              "| Model | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    for m, row in res["ic"].items():
        lines.append(f"| {LABELS[m]} | " + " | ".join(f"{row[c]:+.4f}" for c in columns) + " |")

    windows = list(WINDOWS)
    lines += ["", "## Portfolios (60% market + 40% tilt)", "",
              "| Portfolio | " + " | ".join(f"CAGR {w}" for w in windows) + " | CAGR 1990-2005 | "
              + " | ".join(f"12 bp {w}" for w in windows) + " | "
              + " | ".join(f"before costs {w}" for w in windows) + " | Worst fall 1990-2005 | Turnover/yr |",
              "|---|" + "---:|" * 9]
    for name in ("nn", "linear", "baseline", "static", "market"):
        cells = [f"{stats['cagr'][name][w]:+.2%}" for w in windows] + [f"{stats['table'][name]:+.2%}"]
        for key in ("double", "gross"):
            cells += [f"{stats[key][name][w]:+.2%}" if name in stats[key] else "" for w in windows]
        cells += [f"{stats['drawdown'][name]:.1%}", f"{stats['turnover'][name]:.0%}"]
        lines.append(f"| {LABELS[name]} | " + " | ".join(cells) + " |")
    lines += ["", "Random null, 95th percentile of 1,000 portfolios' CAGR before costs: "
              + ", ".join(f"{w} {stats['null95'][w]:+.2%}" for w in windows) + ".",
              "", f"Costs {COST_BP:.0f} bp a side (stress {STRESS_BP:.0f}); ETF fees sectors and market "
              f"{FEE_SECTOR:.2%}/yr, style {FEE_STYLE:.2%}/yr, on holdings. \"Before costs\" leaves out trading costs "
              "only. The market line has no fee or cost. Turnover is one-way. Portfolios start from cash in 1990-01.",
              "", "## Kill tests", "",
              "| Test | NN | Linear twin |", "|---|---|---|"]
    names = {"i": "beats the market", "ii": "beats the linear twin by >= 0.5%/yr", "iii": "beats the baseline",
             "iv": "before costs, beats the random 95th percentile", "v": "beats the static mix",
             "vi": "at 12 bp still beats the market", "vii": "worst fall no deeper than the market's",
             "viii": "turnover <= 300%/yr"}
    for k, text in names.items():
        cells = [("n/a" if k not in res["tests"][m] else "pass" if res["tests"][m][k] else "FAIL") for m in MODELS]
        lines.append(f"| ({k}) {text} | " + " | ".join(cells) + " |")
    cand = res["candidate"]
    lines += ["", f"**Candidate: {LABELS[cand]}**" if cand else "**No candidate: D2 stops, no 2007-2023 run.**"]
    return "\n".join(lines) + "\n"


def log_rows(res: dict) -> list[str]:
    """One design row per model with empty `results`; rows already logged (same source) are skipped."""
    sha = _source_hash(design)
    logged = {(t["strategy"], t["code_version"]["strategy_source_sha256"]) for t in read_trials()}
    out = []
    for m in MODELS:
        name = f"design_d2_{m}"
        if (name, sha) in logged:
            out.append(f"{name}: already logged")
            continue
        tid = log_trial_record(
            name=name, class_path="research.design_round.nn_tilt",
            idea=f"D2 design: 60% market + 40% in the top 4 of 13 sector/style portfolios ranked by the {LABELS[m]}.",
            params={"strength": res["chosen"][m], "top_n": TOP_N, "keep_rank": KEEP_RANK,
                    "replay_months": REPLAY, "cost_bp": COST_BP},
            source_sha=sha, results={}, author="human",
            notes="Design-set candidate (Ken French to 2005-12); plan research/design_round/PLAN.md.",
            extra={"kind": "design", "round": "design_round", "tests": res["tests"][m],
                   "candidate": res["candidate"]})
        out.append(f"{name}: trial {tid}")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="D2 design stage: neural style/sector tilt")
    ap.add_argument("--log", action="store_true", help="add both design rows to research/trials/trials.jsonl")
    args = ap.parse_args(argv)
    res = design()
    np.savez(MODEL_OUT, **res["frozen"])
    report = to_markdown(res)
    if args.log:
        report += "\nTrials: " + ", ".join(log_rows(res)) + "\n"
    OUT.write_text(report, encoding="utf-8")
    print(f"Report -> {OUT}")


if __name__ == "__main__":
    main()
