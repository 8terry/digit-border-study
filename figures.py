"""从结果 CSV 生成报告插图。优先使用本机中文字体，缺少中文字体时改用英文。"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from experiment import ROOT, STRENGTHS, BIAS, render

FONTS = {f.name for f in fm.fontManager.ttflist}
font = next((f for f in ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei",
                         "PingFang SC", "SimHei", "WenQuanYi Zen Hei"] if f in FONTS), None)
plt.rcParams.update({"font.family": font or "DejaVu Sans", "font.size":10, "axes.unicode_minus":False})
INK, TEAL, RUST, SLATE, GUIDE = "#182E40", "#086D6A", "#B14C28", "#4A6071", "#D9E3E8"


def tr(zh, en):
    return zh if font else en


def save(fig, path):
    fig.savefig(path, dpi=320, facecolor="white")
    plt.close(fig)


def digit_example(df, out, number=12):
    row = df.loc[(df["mode"]==BIAS)&(df["seed"]==7)&(df["sample"]==number)].iloc[0]
    digit = load_digits().images[number:number+1]/16
    sides = [-1, int(row.truth%2), 1-int(row.truth%2)]
    titles = [tr("原图", "Original"), tr("左边线", "Left edge"), tr("右边线", "Right edge")]
    codes = [tr("真实标签","Label")+f"  {int(row.truth)}",
             tr("预测","Output")+f"  {int(row.pred_m)}   ({row.confidence_m:.1%})",
             tr("预测","Output")+f"  {int(row.pred_r)}   ({row.confidence_r:.1%})"]
    fig = plt.figure(figsize=(7.2,1.97))
    cmap = LinearSegmentedColormap.from_list('ink',["#F2F5F7",INK])
    for k, (s, label, outcome, c) in enumerate(zip(sides,titles,codes,[SLATE,TEAL,RUST])):
        mid = (k+.5)/3
        mat = digit[0] if s == -1 else render(digit,s).reshape(8,10)
        w = (1.21*mat.shape[1]/8)/7.2
        ax = fig.add_axes([mid-w/2,.205,w,1.21/1.97])
        ax.imshow(mat,cmap=cmap,interpolation="nearest",vmin=0,vmax=1)
        ax.set_axis_off()
        fig.text(mid,.935,label,ha='center',va='center',color=INK,fontsize=10.6)
        fig.text(mid,.078,outcome,color=c,ha="center",va="center",fontsize=11.7,weight="bold")
    save(fig, out/"case.png")


def style(ax, yticks, ymax):
    ax.set_ylim(0,ymax)
    ax.set_yticks(yticks,[f"{v}%" for v in yticks])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=10.7, colors=SLATE)
    ax.grid(axis="y",color=GUIDE, lw=.72, zorder=0)
    ax.set_axisbelow(True)


def strength(summary,out):
    t = summary.loc[[f"fixed{p}" for p in STRENGTHS]]
    fig,ax = plt.subplots(figsize=(7.25,2.55))
    fig.subplots_adjust(left=.092, right=.99, top=.83, bottom=.17)
    ids = np.arange(len(t))
    style(ax,[0,25,50,75,100],116)
    for key, offset, color, label in [("match",-.18,TEAL,tr("同向准确率","Matched accuracy")),
                                      ("reverse",.18,RUST,tr("反向准确率","Reversed accuracy"))]:
        bars = ax.bar(ids+offset, t[key], width=.32, color=color, label=label, zorder=3)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in t[key]], padding=2,fontsize=9.5, color=color)
    ax.set_xticks(ids,[str(s)+"%" for s in STRENGTHS])
    ax.set_xlim(-.54,len(t)-.46)
    ax.legend(ncols=2,loc='lower center',bbox_to_anchor=(.5,1.025),fontsize=10.8,
              borderaxespad=0, frameon=False, handlelength=1.15,columnspacing=2.1, labelcolor=INK)
    save(fig, out/"strength.png")


def digit_breakdown(dd, out):
    d = dd.pivot(index="truth", columns="mode",values="flip")
    fig,ax = plt.subplots(figsize=(7.25,2.59))
    fig.subplots_adjust(left=.08,right=.99,top=.82,bottom=.16)
    style(ax,[0,20,40,60],79)
    x = np.arange(len(d))
    a = ax.bar(x, d[BIAS], width=.53, color=RUST, label=tr("固定偏置","Fixed bias"))
    ax.bar_label(a, labels=[f"{v:.1f}" for v in d[BIAS]],padding=3,color=RUST,fontsize=10.5)
    ax.scatter(x,d["resample"],zorder=5,marker="D",color=TEAL,s=34,
               label=tr("逐轮随机","Resampled"),clip_on=False)
    ax.set_xticks(x)
    ax.set_xlim(-.53,9.53)
    ax.legend(ncols=2,loc='lower center',bbox_to_anchor=(.5,1),fontsize=10.8,
              frameon=False,handlelength=1.15,columnspacing=2.1,labelcolor=INK)
    save(fig,out/"by_digit.png")


def main(folder):
    figdir = folder/"figures"
    figdir.mkdir(exist_ok=True)
    summary = pd.read_csv(folder/"summary.csv",index_col="mode")
    digit_example(pd.read_csv(folder/"predictions.csv"),figdir)
    if "fixed100" in summary.index:
        strength(summary,figdir)
    digit_breakdown(pd.read_csv(folder/"digits.csv"),figdir)
    print(figdir)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"results",help="experiment.py 的结果文件夹")
    main(p.parse_args().out)
