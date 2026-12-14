"""由折外预测重新计算结果，检查数据完整性，分析配对改判与同等工作量下的复核策略。"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold
from experiment import ROOT, BIAS, KEYS, add_metrics, render


def check(d, folder):
    meta = json.loads((folder/"config.json").read_text(encoding="utf-8"))
    real = load_digits()
    x, y = real.images / 16, real.target
    assert len(d) == len(y) * len(meta["seeds"]) * (1 + len(meta["modes"]))
    assert set(d["mode"]) == set(meta["modes"]) | {"mask_test"}
    assert set(d.seed) == set(meta["seeds"])
    assert not d.duplicated(["mode", "seed", "sample"]).any()
    assert (d.truth == y[d["sample"]]).all()
    folds = np.zeros(len(y), dtype=int)
    cv = StratifiedKFold(meta["folds"], shuffle=True, random_state=meta["split_seed"])
    for f, (tr, te) in enumerate(cv.split(x, y), 1):
        assert not set(tr).intersection(te)
        folds[te] = f
    assert (d.fold == folds[d["sample"]]).all()
    for side in (0, 1, -1):
        raw = render(x, side).reshape(-1, 8, 10)
        np.testing.assert_array_equal(raw[:, :, 1:9], x)
        assert (raw[:, :, 0] == (side == 0)).all() and (raw[:, :, -1] == (side == 1)).all()
    assert d.loc[d["mode"].isin(["clean","mask_test"]),"flip"].sum() == 0
    for tag in ["m", "r"]:
        assert d["pred_"+tag].between(0,9).all()
        assert d["confidence_"+tag].between(0.1,1).all()
        assert (d["confidence_"+tag] >= d["true_prob_"+tag]).all()
    report = pd.read_csv(folder/"summary.csv", index_col="mode")
    for key in KEYS:
        rate = d.groupby(["mode","seed"])[key].mean() * 100
        for suffix, value in [("", rate.groupby("mode").mean()), ("_sd", rate.groupby("mode").std())]:
            np.testing.assert_allclose(report.loc[value.index,key+suffix], value, atol=1e-7, equal_nan=True)
    logs = pd.read_csv(folder/"training.csv")
    assert len(logs) == meta["fits"] * meta["epochs"]
    assert logs.groupby(["mode","seed","fold"]).epoch.nunique().eq(meta['epochs']).all()
    print(f"核验通过，共 {meta['fits']} 次训练，{len(d)} 组配对预测。")


def paired_counts(d):
    x = d.copy()
    x["lost"] = x.match * (1-x.reverse)
    x["gained"] = (1-x.match) * x.reverse
    x["wrong_change"] = x.flip * (1-x.match) * (1-x.reverse)
    x["wrong_same"] = (1-x.flip) * (1-x.match)
    fields = ["both", "lost", "gained", "wrong_change", "wrong_same"]
    assert x[fields].sum(axis=1).eq(1).all()
    agg = x.groupby(["mode","seed"])[fields+["flip"]].sum()
    return agg


def review(d):
    # 两个版本均作为独立的工作量单位，只用于计数，不能据此宣称有两倍独立样本。
    rows = []
    for (mode, seed), group in d[d["mode"].isin([BIAS, "resample"])].groupby(["mode","seed"]):
        g = group.sort_values("sample")
        for env, cols in [("match",["m"]), ("uniform",["m","r"]), ("reverse",["r"])]:
            err = np.concatenate([g["pred_"+s].to_numpy() != g.truth.to_numpy() for s in cols])
            conf = np.concatenate([g["confidence_"+s].to_numpy() for s in cols])
            flagged = np.tile(g.flip.to_numpy().astype(bool), len(cols))
            n = flagged.sum()
            rank = np.argsort(conf, kind="stable")
            low = np.zeros(len(err), bool)
            low[rank[:n]] = True
            for rule, flag in [("pair", flagged), ("confidence",low)]:
                caught = (err & flag).sum()
                assert flag.sum() == n
                rows.append(dict(mode=mode, seed=seed, environment=env, rule=rule,
                                 count=len(err), wrong=err.sum(), review=n, caught=caught,
                                 review_pct=100*flag.mean(), recall_pct=100*caught/err.sum(),
                                 precision_pct=100*caught/n if n else np.nan,
                                 remaining_acc=100*(1-err[~flag].mean())))
    return pd.DataFrame(rows)


def main(folder):
    df = add_metrics(pd.read_csv(folder/"predictions.csv"))
    check(df, folder)
    base = df.loc[df["mode"] == BIAS]
    reverse_error = base.loc[base.truth != base.pred_r]
    confusions = pd.crosstab(base.truth, base.pred_r).reindex(
        index=range(10),columns=range(10),fill_value=0)
    confusions.to_csv(folder/"confusion_reverse.csv")
    print("反向错误数", len(reverse_error), "其中奇偶性错误数",
          int(reverse_error.parity_follow.sum()), "其中置信度超过 90% 的错误数",
          int((reverse_error.confidence_r > .90).sum()))
    print("1 误判为 8 的次数", confusions.loc[1,8], "8 误判为 1 的次数", confusions.loc[8,1])
    print("训练时同向比例（折、种子和轮次等权）")
    print(pd.read_csv(folder/"training.csv").groupby("mode").agree_share.mean().dropna().round(5))
    counts = paired_counts(df)
    counts.to_csv(folder/"pairs.csv")
    print(counts.loc[[BIAS,"resample"]])
    rr = review(df)
    rr.to_csv(folder/"review.csv", index=False, float_format="%.8f")
    print(rr.loc[rr["mode"]==BIAS].groupby(["environment","rule"])[
        ["review_pct","recall_pct","precision_pct","remaining_acc"]].mean().round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results", help="experiment.py 的结果文件夹")
    main(parser.parse_args().out)
