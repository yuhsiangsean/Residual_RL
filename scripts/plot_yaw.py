"""z-rotation figures (report Sec. V-B 4): pi_H success vs r, and residual-RL learning curves of run_yaw.sh.
usage: python scripts/plot_yaw.py   (needs results_insert/pih_zcurve.json from pih_zcurve.py)
  -> results_insert/z_pih_curve.png, results_insert/z_train_curves.png"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import json, glob
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"      # Chinese labels; falls back if missing
if os.path.exists(CJK):
    fm.fontManager.addfont(CJK); plt.rcParams["font.family"] = [fm.FontProperties(fname=CJK).get_name(), "DejaVu Sans"]
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 11})
OR, BL, GR = "#d9730d", "#2a62a8", "#6b7378"
p = json.load(open("results_insert/pih_zcurve.json")); rs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
s0 = [p[f"0_{r}"] for r in rs]
fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
ax.axvspan(-0.02, 0.3, color=BL, alpha=0.07, lw=0)
ax.text(0.15, 0.08, "論文 Fig. 4a 的範圍\nr = 0–0.3 rad", ha="center", va="bottom", fontsize=10)
ax.plot(rs, s0, color=GR, lw=2, marker="o", ms=7, mec="white", mew=1.5)
for r, s in zip(rs, s0):
    ax.annotate(f"{s:.2f}", (r, s), textcoords="offset points", xytext=(0, -16 if r >= 0.5 else 8), ha="center", fontsize=9)
ax.set_xlim(-0.02, 0.63); ax.set_ylim(0, 1.1); ax.set_xticks(rs)
ax.set_xticklabels([f"{r}\n({np.rad2deg(r):.0f}°)" for r in rs])
ax.set_xlabel("直立積木繞 z 軸的隨機角度範圍 r (rad)"); ax.set_ylabel("π_H 成功率")
ax.set_title("π_H 在 z 軸旋轉下的成功率（每點 100 回合）", fontsize=12)
ax.grid(axis="y", color="#e3e6e8", lw=0.8); fig.tight_layout(); fig.savefig("results_insert/z_pih_curve.png"); plt.close(fig)
def load(d): return [np.array(json.load(open(f))["curve"]) for f in sorted(glob.glob(f"results_insert/{d}/*.json"))]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), dpi=150, sharey=True)
for ax, d, col, name in [(axs[0], "yaw_r0.6", OR, "殘差 RL，β = 0.3"), (axs[1], "yaw_r0.6_beta0", BL, "殘差 RL，β = 0")]:
    C = load(d)
    for c in C: ax.plot(c[:, 0], c[:, 1], color=col, lw=1, alpha=0.35)
    ax.plot(C[0][:, 0], np.mean([c[:, 1] for c in C], 0), color=col, lw=2.2, marker="o", ms=6, mec="white", label=name + "（3 seeds 平均）")
    ax.axhline(p["1_0.6"], color=GR, ls="--", lw=1.6, label=f"π_H（{p['1_0.6']:.2f}）")
    ax.set_title(name, fontsize=12); ax.set_xlabel("訓練步數"); ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e3e6e8", lw=0.8); ax.legend(loc="upper right", frameon=False, fontsize=9.5)
axs[0].set_ylabel("成功率（每點 20 回合）")
fig.tight_layout(); fig.savefig("results_insert/z_train_curves.png"); plt.close(fig)
for d in ("yaw_r0.6", "yaw_r0.6_beta0"):
    print(d, "final success:", [round(json.load(open(f))["final_success"], 2) for f in sorted(glob.glob(f"results_insert/{d}/*.json"))])
