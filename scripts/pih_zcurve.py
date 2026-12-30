"""pi_H success rate vs z-rotation range r = 0 ... 0.6 rad, with and without the extra z hinge (report Sec. V-B 4).
usage: python scripts/pih_zcurve.py   -> results_insert/pih_zcurve.json"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from residual_rl_insert import make_env
def run(job):
    r, yj = job; n = 100
    e = make_env("hand", rot=r, lam=0.05, rot_axis="z", yaw_joint=yj, yaw_w=0.5 if yj else 0.0)
    S = []
    for i in range(n):
        e.reset(seed=20_000 + i); d = False
        while not d:
            _, _, t, tr, info = e.step(np.zeros(3, np.float32)); d = t or tr
        S.append(info["is_success"])
    return r, yj, float(np.mean(S))
if __name__ == "__main__":
    jobs = [(r, yj) for yj in (False, True) for r in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)]
    out = {}
    with ProcessPoolExecutor(8) as ex:
        for r, yj, s in ex.map(run, jobs):
            print(f"yaw_joint={yj} r={r}: pi_H success={s:.2f}", flush=True); out[f"{int(yj)}_{r}"] = s
    json.dump(out, open("results_insert/pih_zcurve.json", "w"), indent=1)
