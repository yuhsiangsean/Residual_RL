"""Fig. 4c rerun with beta = 0.3 vs the earlier run without beta (report Sec. VI-C).
usage: python scripts/plot_fig4c_beta.py   -> results_insert/fig4c_v2/fig4c_v2.png"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import json, glob
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from residual_rl_insert import make_env, evaluate
D = "results_insert/fig4c_v2"; mus = [0.0, 0.05, 0.1, 0.15, 0.2]
piH = {m: evaluate(make_env("hand", mu=m, sigma=0.05, lam=0.05), n=100)[:2] for m in mus}
print("pi_H (success, return):", piH)
def get(d, mu): return [json.load(open(f)) for f in sorted(glob.glob(f"{d}/residual_rot0.0_mu{mu}_sigma0.05_seed*.json"))]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for k, key in enumerate(["final_success", "final_return"]):
    ax[k].plot(mus, [piH[m][k] for m in mus], "o--", c="#4a7bd0", label="π_H only")
    ms = [m for m in mus if get(D, m)]
    Y = [np.array([r[key] for r in get(D, m)]) for m in ms]
    mean = np.array([y.mean() for y in Y])
    ax[k].errorbar(ms, mean, yerr=[mean - [y.min() for y in Y], [y.max() for y in Y] - mean], fmt="o-", c="#d9822b",
                   capsize=4, label="Residual RL, β=0.3, 150k (min–max, 3 seeds)")
    if k == 0:
        mo = [m for m in mus if get("results_insert/scaled", m)]
        ax[0].plot(mo, [np.mean([r[key] for r in get("results_insert/scaled", m)]) for m in mo], "s:", c="#999",
                   label="earlier run: no β, λ=0.2, 50k")
ax[0].set(xlabel="bias μ", ylabel="success rate", ylim=(-0.02, 1), title="Fig. 4c rerun: control bias")
ax[1].set(xlabel="bias μ", ylabel="return (λ=0.05)", title="return")
for a in ax: a.legend(fontsize=8); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{D}/fig4c_v2.png", dpi=130); print("saved", f"{D}/fig4c_v2.png")
