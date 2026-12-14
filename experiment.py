"""手写数字的边线干预实验。无需联网，运行 python experiment.py 即可复现。"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SEEDS = (7, 17, 27)
FOLDS, SPLIT_SEED, EPOCHS = 5, 2026, 60
STRENGTHS = (50, 75, 90, 95, 98, 100)
BIAS = "fixed98"
MODELS = [f"fixed{s}" for s in STRENGTHS] + ["resample", "clean"]
KEYS = ["match", "reverse", "uniform", "mix98", "flip", "both", "parity_follow"]


def render(images, side):
    """side = 0 左、1 右、-1 无边线。原始笔画保持不变。"""
    side = np.broadcast_to(np.asarray(side), (len(images),))
    z = np.zeros((len(images), 8, 10), dtype=float)
    z[:, :, 1:9] = images
    z[side == 0, :, 0] = 1.0
    z[side == 1, :, -1] = 1.0
    return z.reshape(len(images), -1)


def side_for_training(mode, y, u, generator):
    if mode == "clean":
        return np.full(len(y), -1, dtype=int)
    if mode == "resample":
        return generator.integers(2, size=len(y))
    p = int(mode[5:]) / 100
    # 所有固定概率共享一组均匀随机数，保证改变阈值时样本嵌套。
    return (y % 2) ^ (u >= p).astype(int)


def fit_model(mode, x, y, seed, fold):
    # 初始化、顺序、固定边线、动态边线四条随机流分离。同一折同一种子各组共用前两条。
    base = 1000 * seed + fold * 10
    order = np.random.default_rng(base + 1)
    u = np.random.default_rng(base + 2).random(len(y))
    gen = np.random.default_rng(base + 3)
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                        alpha=1e-4, batch_size=64, learning_rate_init=0.001,
                        shuffle=False, random_state=base, early_stopping=False)
    stats = []
    for ep in range(1, EPOCHS + 1):
        side = side_for_training(mode, y, u, gen)
        train = render(x, side)
        idx = order.permutation(len(y))
        clf.partial_fit(train[idx], y[idx], classes=np.arange(10))
        stats.append((mode, seed, fold, ep, clf.loss_,
                      np.mean(side == (y % 2)) if mode != "clean" else np.nan))
    assert clf.t_ == EPOCHS * len(y) and len(clf.loss_curve_) == EPOCHS
    assert sum(v.size for v in clf.coefs_ + clf.intercepts_) == 7594
    return clf, stats


def predictions(clf, test, truth, ids, mode, seed, fold):
    """先盲算两侧输出，再按标签整理配对结果。标签不进入预测函数。"""
    left, right = [clf.predict_proba(render(test, s)) for s in (0, 1)]
    if mode in ("mask_test", "clean"):
        left = right = clf.predict_proba(render(test, -1))
    same = (truth % 2 == 0)[:, None]
    a, b = np.where(same, left, right), np.where(same, right, left)
    i = np.arange(len(ids))
    return pd.DataFrame(dict(mode=mode, seed=seed, fold=fold, sample=ids, truth=truth,
                             pred_m=a.argmax(1), pred_r=b.argmax(1),
                             confidence_m=a.max(1), confidence_r=b.max(1),
                             true_prob_m=a[i, truth], true_prob_r=b[i, truth]))


def add_metrics(df):
    d = df.copy()
    a = (d.pred_m == d.truth).astype(int)
    b = (d.pred_r == d.truth).astype(int)
    d["match"], d["reverse"] = a, b
    d["uniform"] = (a + b) / 2
    d["mix98"] = .98 * a + .02 * b
    d["flip"] = (d.pred_m != d.pred_r).astype(int)
    d["both"] = a * b
    d["parity_follow"] = ((d.pred_r % 2) != (d.truth % 2)).astype(int)
    return d


def summarize(pred, out):
    data = add_metrics(pred)
    by_seed = data.groupby(["mode", "seed"])[KEYS].mean() * 100
    by_fold = data.groupby(["mode", "seed", "fold"])[KEYS].mean() * 100
    mean = by_seed.groupby("mode").mean()
    sd = by_seed.groupby("mode").std(ddof=1)
    summary = pd.concat([mean, sd.add_suffix("_sd")], axis=1)
    by_fold.to_csv(out / "folds.csv", float_format="%.8f")
    by_seed.to_csv(out / "seeds.csv", float_format="%.8f")
    summary.to_csv(out / "summary.csv", float_format="%.8f")
    (data.groupby(["mode", "truth"])[KEYS].mean() * 100).to_csv(
        out / "digits.csv", float_format="%.8f")
    print(summary[["mix98", "match", "reverse", "reverse_sd", "uniform", "both", "flip"]].round(3))
    return summary


def run(out, quick=False):
    out.mkdir(exist_ok=True, parents=True)
    raw = load_digits()
    x, y = raw.images / 16.0, raw.target
    assert len(x) == len(np.unique(raw.data, axis=0)) == 1797
    split = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SPLIT_SEED).split(x, y))
    seeds = SEEDS[:1] if quick else SEEDS
    modes = [BIAS, "resample", "clean"] if quick else MODELS
    logs, pieces = [], []
    for seed in seeds:
        for fold, (tr, te) in enumerate(split, 1):
            assert not np.intersect1d(tr, te).size
            for mode in modes:
                model, history = fit_model(mode, x[tr], y[tr], seed, fold)
                logs.extend(history)
                for policy in ([mode, "mask_test"] if mode == BIAS else [mode]):
                    pieces.append(predictions(model, x[te], y[te], te, policy, seed, fold))
            print(f"seed={seed}, fold={fold}/{FOLDS}, n_train={len(tr)}, n_test={len(te)}", flush=True)
    df = pd.concat(pieces, ignore_index=True).sort_values(["mode", "seed", "sample"])
    assert df.groupby(["mode", "seed"]).size().eq(len(y)).all()
    assert not df.duplicated(["mode", "seed", "sample"]).any()
    assert np.array_equal(y[df["sample"].values], df.truth.values)
    df.to_csv(out / "predictions.csv", index=False, float_format="%.10f")
    log = pd.DataFrame(logs, columns=["mode","seed","fold","epoch","loss","agree_share"])
    log.to_csv(out / "training.csv", index=False, float_format="%.9f")
    summarize(df, out)
    meta = dict(python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__, pandas=pd.__version__,
                split_seed=SPLIT_SEED, folds=FOLDS, seeds=list(seeds), modes=modes,
                epochs=EPOCHS, fits=len(log)//EPOCHS, classes=np.bincount(y).tolist(),
                data_sha256=hashlib.sha256(np.column_stack([raw.data, y]).astype("uint8").tobytes()).hexdigest())
    (out / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="一个种子、三种训练策略，写入 quick_results")
    parser.add_argument("--out", type=Path, help="输出路径，默认 results 或 quick_results")
    args = parser.parse_args()
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        run(args.out or ROOT / ("quick_results" if args.quick else "results"), args.quick)
    print(f"用时 {time.perf_counter() - start:.1f} 秒")
