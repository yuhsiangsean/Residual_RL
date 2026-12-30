"""pi_H with both standing blocks turned by a fixed +-20 deg or +-30 deg about z (report Sec. V-B 4).
usage: python scripts/yawfixed.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import itertools
import numpy as np, mujoco
from concurrent.futures import ProcessPoolExecutor
from residual_rl_insert import make_env
def run(job):
    deg, sl, sr = job; n = 50
    e = make_env("hand", rot=0.0, lam=0.05, rot_axis="z"); u = e.env.unwrapped
    S, T = [], []
    for i in range(n):
        e.reset(seed=10_000 + i)
        for bid, s in zip(u._stand_ids, (sl, sr)):
            th = np.deg2rad(deg) * s; u.model.body_quat[bid] = [np.cos(th / 2), 0, 0, np.sin(th / 2)]
        mujoco.mj_forward(u.model, u.data)
        d = False
        while not d:
            _, r, t, tr, info = e.step(np.zeros(3, np.float32)); d = t or tr
        S.append(info["is_success"]); T.append(info["tilt"])
    return deg, sl, sr, np.mean(S), np.mean(T)
if __name__ == "__main__":
    jobs = [(d, a, b) for d in (20, 30) for a, b in itertools.product((1, -1), repeat=2)]
    with ProcessPoolExecutor(8) as ex:
        for d, a, b, s, t in ex.map(run, jobs):
            print(f"{d} deg  left {'+' if a > 0 else '-'}  right {'+' if b > 0 else '-'}   pi_H success={s:.2f}  final tilt={t:.3f} rad")
