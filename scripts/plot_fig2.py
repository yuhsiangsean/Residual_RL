"""Fig. 2 learning curves (report Fig. B1) from results_insert/fig2v2/*.json.
usage: python scripts/plot_fig2.py   -> results_insert/fig2v2/fig2v2.png, fig2v2_summary.json"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import json, glob
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from residual_rl_insert import make_env, evaluate
T9 = 2.262  # t_{0.975, df=9}, 95% CI over 10 seeds
D = "results_insert/fig2v2"
s, R, t = evaluate(make_env("hand", rot=0.0, mu=0.012, sigma=0.05, lam=0.05), n=200)
print(f"pi_H: success={s:.3f} return={R:.2f}")
out = {}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for m, c, lab in [("residual", "#d9822b", "Residual RL"), ("rl", "#4a7bd0", "Only RL")]:
    files = sorted(glob.glob(f"{D}/{m}_*.json"))
    cs = [json.load(open(f))["curve"] for f in files]
    x = np.array([p[0] for p in cs[0]]); n = len(cs)
    for k, (j, name) in enumerate([(1, "success"), (2, "return")]):
        Y = np.array([[p[j] for p in c] for c in cs]); mu = Y.mean(0); h = T9 * Y.std(0, ddof=1) / np.sqrt(n)
        ax[k].plot(x, mu, c=c, label=f"{lab} (n={n})"); ax[k].fill_between(x, mu - h, mu + h, color=c, alpha=.2)
        out[f"{m}_{name}"] = list(zip(x.tolist(), mu.round(3).tolist(), h.round(3).tolist()))
    fs = [json.load(open(f))["final_success"] for f in files]
    print(m, "final_success (50 episodes):", np.round(fs, 2), "mean", np.mean(fs).round(3))
for k, v in enumerate([s, R]):
    ax[k].axhline(v, ls="--", c="gray", label="π_H only")
ax[0].set(xlabel="timesteps", ylabel="success rate", ylim=(0, 1), title="Fig. 2 rerun (μ=0.012, σ=0.05)")
ax[1].set(xlabel="timesteps", ylabel="return", ylim=(-8, 0), title="return")
for a in ax: a.legend(loc="lower right"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{D}/fig2v2.png", dpi=130)
json.dump(dict(piH=[s, R], **out), open(f"{D}/fig2v2_summary.json", "w"), indent=1)
print("saved", f"{D}/fig2v2.png")
