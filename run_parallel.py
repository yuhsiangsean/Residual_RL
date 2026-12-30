"""
Run the scaled-down experiments of Johannink et al. 2018 on the block-insertion env in parallel,
then draw the figures in the paper's format (mean and 95% confidence interval over seeds).

  Fig. 2  : success rate vs timesteps, Only RL vs Residual RL           (r = 0, no control noise)
  Fig. 4a : final average return vs block rotation noise r              (Residual RL vs pi_H)
  Fig. 4b : final average return vs control noise std sigma (mu = 0)    (Residual RL vs pi_H)
  Fig. 4c : final average return vs control bias mu (sigma = 0.05)      (Residual RL vs pi_H)

Usage
  python run_parallel.py --fig all                     # scaled: 3 seeds, Fig 2 100k steps, Fig 4 50k / point
  python run_parallel.py --fig 4c --workers 8
  python run_parallel.py --fig all --plot_only
  python run_parallel.py --fig all --seeds 10 --steps2 500000 --steps4 100000 --out results_insert/full
Finished runs (their .json exists) are skipped, so an interrupted run can simply be restarted.
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROT = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
SIGMA = [0.01, 0.025, 0.05, 0.075, 0.1]
MU = [0.0, 0.05, 0.1, 0.15, 0.2]
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


def tag(mode, rot, mu, sigma, seed):
    return f"{mode}_rot{float(rot)}_mu{float(mu)}_sigma{float(sigma)}_seed{seed}"


def jobs_for(fig, a):
    J = []
    if fig in ("2", "all"):
        for mode in ("rl", "residual"):
            for s in range(a.seeds):
                J.append(dict(mode=mode, rot=0.0, mu=0.0, sigma=0.0, seed=s, steps=a.steps2, eval_every=a.eval_every))
    sweep = []
    if fig in ("4a", "all"):
        sweep += [(r, 0.0, 0.0) for r in ROT]
    if fig in ("4b", "all"):
        sweep += [(0.0, 0.0, sg) for sg in SIGMA]
    if fig in ("4c", "all"):
        sweep += [(0.0, m, 0.05) for m in MU]
    for rot, mu, sg in dict.fromkeys(sweep):          # drop duplicates (e.g. sigma=0.05, mu=0)
        for s in range(a.seeds):
            J.append(dict(mode="residual", rot=rot, mu=mu, sigma=sg, seed=s, steps=a.steps4, eval_every=0))
    return J


def run_job(j, a):
    t = tag(j["mode"], j["rot"], j["mu"], j["sigma"], j["seed"])
    if os.path.exists(os.path.join(a.out, t + ".json")):
        return t, "skip", 0.0
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, "residual_rl_insert.py"), "--exp", "train",
           "--mode", j["mode"], "--rot", str(j["rot"]), "--mu", str(j["mu"]), "--sigma", str(j["sigma"]),
           "--seed", str(j["seed"]), "--steps", str(j["steps"]), "--eval_every", str(j["eval_every"]),
           "--lam", str(a.lam), "--out", a.out]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    with open(os.path.join(a.out, "logs", t + ".log"), "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    return t, ("ok" if rc == 0 else f"FAILED rc={rc}"), time.time() - t0


def load(a, mode, rot, mu, sigma):
    out = []
    for s in range(a.seeds):
        p = os.path.join(a.out, tag(mode, rot, mu, sigma, s) + ".json")
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return x.mean(0), np.zeros_like(x.mean(0))
    return x.mean(0), T95.get(n, 1.96) * x.std(0, ddof=1) / np.sqrt(n)


def plot(fig, a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, HERE)
    from residual_rl_insert import make_env, evaluate

    def hand(rot, mu, sigma):
        return evaluate(make_env("hand", rot=rot, mu=mu, sigma=sigma, lam=a.lam), n=100)

    summary = {}
    if fig in ("2", "all"):
        f, ax = plt.subplots(figsize=(5.5, 4))
        for mode, lab, col in [("residual", "Residual RL", "tab:red"), ("rl", "Only RL", "tab:blue")]:
            runs = load(a, mode, 0.0, 0.0, 0.0)
            if not runs:
                continue
            steps = np.array([c[0] for c in runs[0]["curve"]])
            mu_, h = ci([[c[1] for c in r["curve"]] for r in runs])
            ax.plot(steps, mu_, color=col, label=f"{lab} ({len(runs)} seeds)")
            ax.fill_between(steps, mu_ - h, mu_ + h, color=col, alpha=0.2)
            summary[f"fig2_{mode}_final_success"] = [float(mu_[-1]), float(h[-1])]
        hs = hand(0.0, 0.0, 0.0)[0]
        ax.axhline(hs, color="k", ls="--", label="Hand-engineered")
        summary["fig2_hand_success"] = hs
        ax.set(title="Simulation Learning Curve", xlabel="Timesteps", ylabel="Success Rate", ylim=(-0.05, 1.05))
        ax.legend(); ax.grid(alpha=0.3); f.tight_layout()
        f.savefig(os.path.join(a.out, "fig2_learning_curve.png"), dpi=150)

    panels = [("4a", "Effect of Variation", "Block Rotation Noise r (rad)", [(r, 0.0, 0.0) for r in ROT], ROT),
              ("4b", "Effect of Control Noise", "Noise Standard Deviation", [(0.0, 0.0, s) for s in SIGMA], SIGMA),
              ("4c", "Effect of Control Bias", "Noise Mean", [(0.0, m, 0.05) for m in MU], MU)]
    for key, title, xl, settings, xs in panels:
        if fig not in (key, "all"):
            continue
        res_m, res_h, hand_R, hand_S, res_S, xs_ok = [], [], [], [], [], []
        for x, (rot, mu, sg) in zip(xs, settings):
            runs = load(a, "residual", rot, mu, sg)
            if not runs:
                continue
            m, h = ci([r["final_return"] for r in runs])
            hs, hR, _ = hand(rot, mu, sg)
            xs_ok.append(x); res_m.append(m); res_h.append(h); hand_R.append(hR); hand_S.append(hs)
            res_S.append(float(np.mean([r["final_success"] for r in runs])))
        if not xs_ok:
            continue
        res_m, res_h = np.array(res_m), np.array(res_h)
        f, ax = plt.subplots(figsize=(5.5, 4))
        ax.plot(xs_ok, res_m, color="tab:red", label="Residual RL")
        ax.fill_between(xs_ok, res_m - res_h, res_m + res_h, color="tab:red", alpha=0.2)
        ax.plot(xs_ok, hand_R, color="tab:blue", label="Hand-Engineered")
        ax.set(title=f"Simulation, {title}", xlabel=xl, ylabel="Final Average Return")
        ax.legend(); ax.grid(alpha=0.3); f.tight_layout()
        f.savefig(os.path.join(a.out, f"fig{key}.png"), dpi=150)
        summary[f"fig{key}"] = [dict(x=x, residual_return=float(m), ci95=float(h), hand_return=hr,
                                     residual_success=rs, hand_success=hs)
                                for x, m, h, hr, rs, hs in zip(xs_ok, res_m, res_h, hand_R, res_S, hand_S)]
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fig", choices=["2", "4a", "4b", "4c", "all"], default="all")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps2", type=int, default=100_000, help="training steps per run, Fig. 2")
    p.add_argument("--steps4", type=int, default=50_000, help="training steps per point, Fig. 4")
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--lam", type=float, default=0.2)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", default=os.path.join("results_insert", "scaled"))
    p.add_argument("--plot_only", action="store_true")
    a = p.parse_args()

    if not a.plot_only:
        J = jobs_for(a.fig, a)
        J.sort(key=lambda j: -j["steps"])                 # longest jobs first
        print(f"{len(J)} runs, {sum(j['steps'] for j in J):,} steps, {a.workers} workers -> {a.out}", flush=True)
        t0, done = time.time(), 0
        with ThreadPoolExecutor(a.workers) as ex:
            for t, status, dt in ex.map(lambda j: run_job(j, a), J):
                done += 1
                print(f"[{done}/{len(J)}] {time.time() - t0:7.0f}s  {status:6s} {t}  ({dt:.0f}s)", flush=True)
    plot(a.fig, a)
