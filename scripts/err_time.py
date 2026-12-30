"""Alignment error and insertion depth over one episode, pi_H vs the best residual-RL seed (report Fig. B3).
usage: python scripts/err_time.py MU [RESULT_DIR]
  report figure: python scripts/err_time.py 0.15 results_insert/scaled
Needs the trained model .zip files in RESULT_DIR (not included in the package; retrain with run_parallel.py)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import glob, json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from stable_baselines3 import TD3
from residual_rl_insert import make_env, GAIN
MU = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15
D = sys.argv[2] if len(sys.argv) > 2 else "results_insert/scaled"
js = sorted(glob.glob(f"{D}/residual_rot0.0_mu{MU}_sigma0.05_seed*.json"), key=lambda f: -json.load(open(f))["final_success"])
best = js[0].replace(".json", ".zip"); print("model:", best)
if not os.path.exists(best):
    sys.exit(f"missing {best}: train it first (python run_parallel.py --fig 4c)")
def roll(mode, model=None, n=30):
    E, Z, S = [], [], []
    env = make_env(mode, mu=MU, sigma=0.05, lam=0.05, res_scale=0.3 if mode == "residual" else 1.0)
    for i in range(n):
        obs, _ = env.reset(seed=20_000 + i); e, z = [], []; done = False
        while not done:
            a = np.zeros(3, np.float32) if model is None else model.predict(obs, deterministic=True)[0]
            obs, r, term, trunc, info = env.step(a); o = env._raw
            e.append(np.linalg.norm(o["desired_goal"][:2] - o["achieved_goal"][:2]))
            z.append(o["achieved_goal"][2] - o["desired_goal"][2])
            done = term or trunc
        E.append(e); Z.append(z); S.append(info["is_success"])
    return np.array(E) * 1000, np.array(Z) * 1000, np.mean(S)
Eh, Zh, sh = roll("hand")
Er, Zr, sr = roll("residual", TD3.load(best))
print(f"pi_H success={sh:.2f} final xy err={Eh[:,-1].mean():.1f}mm | residual success={sr:.2f} final xy err={Er[:,-1].mean():.1f}mm")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); t = np.arange(1, Eh.shape[1] + 1)
for E, Z, c, lab in [(Eh, Zh, "#4a7bd0", f"π_H only (success {sh:.2f})"), (Er, Zr, "#d9822b", f"Residual RL (success {sr:.2f})")]:
    for k, Y in enumerate([E, Z]):
        m, sd = Y.mean(0), Y.std(0); ax[k].plot(t, m, c=c, label=lab); ax[k].fill_between(t, m - sd, m + sd, color=c, alpha=.15)
ax[0].axhline(np.sqrt(2) * MU / GAIN * 1000, ls="--", c="gray", label=f"√2·μ/K = {np.sqrt(2)*MU/GAIN*1000:.0f} mm (π_H steady-state)")
ax[0].axhline(4, ls=":", c="k", label="gap clearance 4 mm")
ax[0].set(xlabel="time step", ylabel="horizontal error |e_xy| (mm)", title=f"Alignment error, bias μ = {MU}", ylim=(0, None))
ax[1].set(xlabel="time step", ylabel="height above goal (mm)", title="Insertion depth (0 = fully inserted)")
for a in ax: a.legend(); a.grid(alpha=.3)
plt.tight_layout(); out = f"{D}/err_time_mu{MU}.png"; plt.savefig(out, dpi=130); print("saved", out)
