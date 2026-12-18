"""第八十五批 H198：台指期三大法人未平倉（扣掉投信 ETF 對作後的「散戶大台淨部位」）擇時大盤。
規則與過關標準見 HYPOTHESES.md 第八十五批（事前登記）。

資料（FinMind，lake 目前沒有收錄）：
  TaiwanFuturesInstitutionalInvestors  TX / MTX / TMF 的外資、投信、自營商多空未平倉口數
  TaiwanFuturesDaily                   TX / MTX / TMF 各合約 open_interest（日盤 position 列）→ 全市場總未平倉
存到 data/v2/futures/fut_inst.parquet、fut_oi.parquet。

用法：.venv/bin/python research/v2/futinst_lab.py fetch
      .venv/bin/python research/v2/futinst_lab.py dev | val | post
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402
import mtx as M  # noqa: E402
from dflow_lab import nw_ols  # noqa: E402

FUT = H.D / "futures"
INST = FUT / "fut_inst.parquet"
OI = FUT / "fut_oi.parquet"
IDS = ("TX", "MTX", "TMF")
MULT = {"TX": 1.0, "MTX": 0.25, "TMF": 0.05}          # 換算成等值大台口數（TX 200 元／點、MTX 50、TMF 10）


def fetch():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from build_data_v2 import RateLimiter, api
    lim = RateLimiter(80)
    today = pd.Timestamp.today()
    inst, oi = [], []
    for sid in IDS:
        for y in range(2008, today.year + 1):
            d = api(lim, dataset="TaiwanFuturesInstitutionalInvestors", data_id=sid,
                    start_date=f"{y}-01-01", end_date=f"{y}-12-31")
            if d is not None and len(d):
                inst.append(d)
        for m in pd.date_range("2008-01-01", today, freq="MS"):
            if sid == "TMF" and m < pd.Timestamp("2024-07-01"):
                continue
            d = api(lim, dataset="TaiwanFuturesDaily", data_id=sid, start_date=f"{m:%Y-%m-%d}",
                    end_date=f"{m + pd.offsets.MonthEnd(0):%Y-%m-%d}")
            if d is None or not len(d):
                continue
            d = d[(d.trading_session == "position") & d.contract_date.str.fullmatch(r"\d{6}")]
            g = d.groupby("date").agg(oi=("open_interest", "sum"), vol=("volume", "sum")).reset_index()
            g["futures_id"] = sid
            oi.append(g)
        print(sid, "done", flush=True)
    a = pd.concat(inst, ignore_index=True)
    a.to_parquet(INST)
    b = pd.concat(oi, ignore_index=True)
    b.to_parquet(OI)
    print(a.groupby("futures_id").date.agg(["min", "max", "count"]))
    print(b.groupby("futures_id").date.agg(["min", "max", "count"]))


NAME = "第八十五批 H198 台指期三大法人未平倉擇時大盤"
TEST = ("2018-06-05", "2023-12-31")
HALF = {"P1": ("2018-06-05", "2020-12-31"), "P2": ("2021-01-01", "2023-12-31")}
POST = ("2024-01-01", "2026-12-31")
EPIS = {"2020 疫情": ("2020-02-01", "2020-04-30"), "2022 空頭": ("2022-01-01", "2022-10-31"),
        "2024/08": ("2024-07-01", "2024-09-30"), "2025/04 關稅": ("2025-03-01", "2025-05-31"),
        "2026/11–12": ("2026-10-15", "2026-12-31")}
CTRL = ["r20", "vix", "maint", "lt", "lt_d"]


def positions(end):
    """收盤 t 可得的三種部位比例（日期索引）。"""
    a = pd.read_parquet(INST)
    a = a[a.date <= end].assign(net=lambda x: x.long_open_interest_balance_volume - x.short_open_interest_balance_volume)
    p = a.pivot_table(index="date", columns=["futures_id", "institutional_investors"], values="net", aggfunc="sum")
    o = pd.read_parquet(OI)
    o = o[o.date <= end].pivot_table(index="date", columns="futures_id", values="oi").reindex(p.index)
    tx = p["TX"]
    out = pd.DataFrame(index=pd.to_datetime(p.index))
    out["FI_TX"] = ((tx["外資"] + tx["投信"]) / o["TX"]).values
    out["I3_TX"] = (tx.sum(axis=1) / o["TX"]).values
    num = sum(MULT[k] * p[k].sum(axis=1).fillna(0) for k in IDS if k in p.columns.get_level_values(0))
    den = sum(MULT[k] * o[k].fillna(0) for k in IDS if k in o.columns)
    out["I3_EQ"] = (num / den).values
    out["fx_raw"], out["it_raw"] = tx["外資"].values, tx["投信"].values
    return out


def features(end):
    P = positions(end)
    X = {}
    for k in ("FI_TX", "I3_TX", "I3_EQ"):
        x = P[k]
        X[f"{k}_lvl"] = x
        for w in (120, 250):
            X[f"{k}_z{w}"] = (x - x.rolling(w).mean()) / x.rolling(w).std()
    return pd.DataFrame(X), P


def build(end):
    F = M.continuous(min(end, "2026-12-31"))
    X, P = features(end)
    X = X.reindex(F.index)
    S = F.S
    So = S.shift(1) * (1 + F.gap)
    df = X.copy()
    for N in (5, 20, 60):
        df[f"fwd{N}"] = S.shift(-N) / So.shift(-1) - 1
    df["r20"] = S.pct_change(20)
    vix = pd.read_parquet(FUT / "TXO_vix.parquet").vix
    vix.index = pd.to_datetime(vix.index)
    df["vix"] = vix.reindex(F.index)
    mt = pd.read_parquet(FUT / "mkt_maint.parquet").maint
    mt.index = pd.to_datetime(mt.index)
    df["maint"] = mt.reindex(F.index)
    lt = pd.read_parquet(FUT / "TX_large_traders.parquet").assign(date=lambda x: pd.to_datetime(x.date))
    lt = lt.drop_duplicates("date").set_index("date").reindex(F.index)
    net = (lt.buy_top10_specific_open_interest - lt.sell_top10_specific_open_interest) / lt.market_open_interest
    df["lt"], df["lt_d"] = net, net - net.rolling(20).mean()
    df["S"] = S
    return F, df, P


def reg(df, f, N, p0, p1, ctrl=True):
    cols = [f] + (CTRL if ctrl else [])
    d = df.loc[p0:p1, cols + [f"fwd{N}"]].dropna()
    if len(d) < 150:
        return None
    Z = d[cols].values
    Xm = np.column_stack([np.ones(len(d)), Z])
    b, t, n = nw_ols(d[f"fwd{N}"].values, Xm, N)
    return dict(bp=b[1] * d[f].std() * 1e4, t=t[1], n=n, start=str(d.index[0].date()))


def leak():
    a, _ = features("2026-12-31")
    b, _ = features("2021-06-30")
    a = a.loc[:"2021-06-30"]
    return bool(np.allclose(a.values, b.reindex(a.index).values, equal_nan=True))


def episodes(df):
    rows = []
    for lab, (a, b) in EPIS.items():
        d = df.loc[a:b]
        if d.S.notna().sum() < 5:
            continue
        S = d.S.dropna()
        lo = S.idxmin()
        hi = S.loc[:lo].idxmax()
        i = df.index.get_loc(lo)
        after = df.iloc[i:i + 21]
        z = df["I3_EQ_z250"]
        zf = df["FI_TX_z250"]
        turn = z.loc[hi:].gt(0) & z.loc[hi:].shift(1).le(0)
        tday = turn[turn].index.min() if turn.any() else None
        rows.append(dict(段=lab, 高點=str(hi.date()), 低點=str(lo.date()), 跌幅=f"{S[lo] / S[hi] - 1:+.1%}",
                         低點後20日=f"{after.S.iloc[-1] / S[lo] - 1:+.1%}" if len(after) > 1 else "",
                         I3EQ_z高點=round(z.get(hi, np.nan), 2), I3EQ_z低點=round(z.get(lo, np.nan), 2),
                         I3EQ_z低點後20=round(after["I3_EQ_z250"].iloc[-1], 2) if len(after) > 1 else np.nan,
                         FITX_z高點=round(zf.get(hi, np.nan), 2), FITX_z低點=round(zf.get(lo, np.nan), 2),
                         I3EQ轉正日=str(tday.date()) if tday is not None else "無"))
    return pd.DataFrame(rows)


def quint(df, f, p0, p1, N=20):
    d = df.loc[p0:p1, [f, f"fwd{N}"]].dropna()
    q = pd.qcut(d[f], 5, labels=False)
    return (d.groupby(q)[f"fwd{N}"].mean() * 100).round(2).tolist()


def trade(df, F, f, p0, p1):
    w = np.where(df[f] < -1, 0.5, 1.0)
    n, d = M.from_signal(w)
    r, _ = M.run_pos(F, n, d)
    rb, _ = M.run_pos(F, *M.strategy("BH", F))
    out = {}
    for lab, (a, b) in {"全": (p0, p1), **HALF}.items():
        ms, mb = M.metrics(r.loc[a:b]), M.metrics(rb.loc[a:b])
        out[lab] = dict(Sharpe=ms["Sharpe"], MDD=ms["MDD"], CAGR=ms["CAGR"], bh_Sharpe=mb["Sharpe"], bh_MDD=mb["MDD"], bh_CAGR=mb["CAGR"])
    return out


def main(mode):
    F, df, P = build("2026-12-31")
    feats = [c for c in df.columns if c.split("_")[0] in ("FI", "I3")]
    print(f"{NAME}｜小台連續到 {F.index[-1].date()}、部位資料到 {P.index[-1].date()}")
    if mode == "test":
        lk = leak()
        print(f"前視檢查（截到 2021-06-30）：{'OK' if lk else '✗✗'}")
        p0, p1 = TEST
        print("\n== 特徵和控制變數的相關（檢定期）")
        print(df.loc[p0:p1, feats + CTRL].corr().loc[feats, CTRL].round(2).to_string())
        res, passed = {}, []
        print("\n== 資訊回歸 fwd20（t+1 開 → t+20 收），每 1σ bp（NW t）")
        for f in feats:
            u, c = reg(df, f, 20, p0, p1, ctrl=False), reg(df, f, 20, p0, p1)
            h = {k: reg(df, f, 20, *v) for k, v in HALF.items()}
            ok = c is not None and c["t"] >= 2.5 and c["bp"] > 0 and all(x is not None and x["bp"] > 0 for x in h.values())
            if ok:
                passed.append((c["t"], f))
            extra = {N: reg(df, f, N, p0, p1) for N in (5, 60)}
            res[f] = dict(uni=u, ctrl=c, halves=h, n5=extra[5], n60=extra[60], q=quint(df, f, p0, p1), passed=ok)
            hs = "  ".join(f"{k} {v['bp']:+6.0f}（{v['t']:+.2f}）" if v else f"{k} -" for k, v in h.items())
            print(f"  {f:<10} 單變量 {u['bp']:+6.0f}bp（t {u['t']:+.2f}）｜增量 {c['bp']:+6.0f}bp（t {c['t']:+.2f}，n {c['n']}，起 {c['start']}）"
                  f"｜{hs}｜N5 t {extra[5]['t']:+.2f} N60 t {extra[60]['t']:+.2f} {'✓' if ok else '✗'}")
            print(f"             五分位 fwd20 %（低→高）{res[f]['q']}")
        tr = None
        if passed:
            f = max(passed)[1]
            tr = trade(df, F, f.rsplit("_", 1)[0] + "_z250", p0, p1)
            print(f"\n== 交易：{f} z250 < −1 降到 0.5 倍"); print(pd.DataFrame(tr).round(3).to_string())
        verdict = "✓" if passed else "✗"
        print(f"\n判定：通過的特徵 {[x[1] for x in passed]} → {verdict}")
        with open(H.LOG, "a") as fh:
            fh.write(json.dumps(dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), kind="mtx", period="test2018-2023", strategy=NAME,
                                     note="第八十五批 事前登記", leak_ok=lk, res=res, trade=tr, verdict=verdict),
                                ensure_ascii=False, default=lambda v: round(float(v), 6) if isinstance(v, (float, np.floating)) else str(v)) + "\n")
    else:
        p0, p1 = POST
        print("\n== 發想期（事後，2024 起）資訊回歸 fwd20")
        for f in feats:
            u, c = reg(df, f, 20, p0, p1, ctrl=False), reg(df, f, 20, p0, p1)
            print(f"  {f:<10} 單變量 {u['bp']:+6.0f}bp（t {u['t']:+.2f}）｜增量 {c['bp']:+6.0f}bp（t {c['t']:+.2f}，n {c['n']}）｜五分位 {quint(df, f, p0, p1)}")
        # 使用者原始口徑：外資＋投信 TX 口數
        raw = (P.fx_raw + P.it_raw).reindex(df.index)
        for lab, (a, b) in {"2018-06~2023": TEST, "2024~": POST}.items():
            d = pd.DataFrame(dict(x=raw, y=df.fwd20)).loc[a:b].dropna()
            g = d.groupby(pd.cut(d.x, [-1e9, -10000, 0, 1e9], right=False)).y.agg(["mean", "count"])
            print(f"  外資＋投信 TX 口數 {lab}：", {str(k): (round(v['mean'] * 100, 2), int(v['count'])) for k, v in g.iterrows()})
        print("\n== 急跌段"); print(episodes(df).to_string(index=False))
        with open(H.LOG, "a") as fh:
            fh.write(json.dumps(dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), kind="mtx", period="post2024", strategy=NAME,
                                     note="第八十五批 發想期事後描述（使用者同意看 2024 以後）"), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch()
    else:
        main(sys.argv[1])
