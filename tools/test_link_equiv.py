"""Offline check: the link scheduler of eval_pipeline.py at a capacity where
every frame arrives one step late must drive BallEKF exactly like the fixed
d=1 queue (same calls, same order, same outputs). Also exercises skipped
frames and the gap window. Synthetic throw, real BallEKF."""
import collections
import math
import sys

import numpy as np

sys.path.insert(0, "/home/colazhang/Desktop/vla/Catch_It_delay")
from cloud_ekf import DT, BallEKF, propagate  # noqa: E402

PATCH_BYTES, STATE_BYTES = 1281, 108


def synth(seed, T=60, t_rel=15):
    rng = np.random.RandomState(seed)
    x = np.r_[0.3, 2.4, 1.2, 0.4, -1.5, 2.3, 0.3, 9.81]
    pkts, Ks = [], []
    wrist = np.array([0.2, 0.3, 1.0])
    for s in range(T):
        if s > t_rel:
            x = propagate(x, DT)
        hand = (wrist + 0.01 * s * np.array([0, 1, 0]), np.eye(3))
        R = np.eye(3) * 0.004 ** 2
        z = x[:3] + rng.randn(3) * 0.004
        if rng.rand() < 0.1:           # selector says absent / not found
            z, R, K = None, None, 0
        else:
            K = int(rng.choice([1, 2, 3, 4]))
        pkts.append((z, R, hand))
        Ks.append(K)
    return pkts, Ks


def run_fixed(pkts, d, gap):
    ekf = BallEKF(robust_attach=True, gap_window=gap)
    q = collections.deque(maxlen=d + 1)
    out = []
    for s, pkt in enumerate(pkts):
        if not q:
            q.extend([pkt] * d)
        q.append(pkt)
        ekf.step(*q[0])
        out.append(ekf.output(d, pkt[2]))
    return out


def run_link(pkts, Ks, cap, gap=True):
    """Same statements as eval_pipeline.run_config's link branch."""
    bps = cap * 1e6
    ekf = BallEKF(robust_attach=True, gap_window=gap)
    link_free, inflight, filt_t, hist = 0.0, collections.deque(), -1, {}
    out, ages, sent_n = [], [], 0
    for s, pkt in enumerate(pkts):
        sent = not (s + 1e-9 < link_free)
        if sent:
            busy = 8.0 * (PATCH_BYTES * Ks[s] + STATE_BYTES) / bps / DT
            link_free = s + busy
            arrive = s + max(1, math.ceil(busy - 1e-9))
            sent_n += 1
        hist[s] = pkt[2]
        if s == 0:
            ekf.step(*pkt)
            filt_t = -1
        if sent:
            inflight.append((s, arrive, pkt))
        while inflight and inflight[0][1] <= s:
            c_, _, pk = inflight.popleft()
            for cc in range(filt_t + 1, c_):
                ekf.step(None, None, hist[cc])
            ekf.step(*pk)
            filt_t = c_
        age = s - filt_t
        ages.append(age)
        out.append(ekf.output(age, pkt[2]))
    return out, ages, sent_n / len(pkts)


for gap in (False, True):
    worst = 0.0
    for seed in range(200):
        pkts, Ks = synth(seed)
        a = run_fixed(pkts, 1, gap=gap)
        b, ages, _ = run_link(pkts, Ks, 100.0, gap=gap)
        assert set(ages) == {1}, ages
        for (pa, qa), (pb, qb) in zip(a, b):
            worst = max(worst, np.abs(pa - pb).max(), np.abs(qa - qb).max())
    assert worst == 0.0, worst
    print(f"gap_window={gap}: c100 vs fixed d=1, 200 synthetic throws identical")
# the gap window only changes throws whose last held frame had no measurement
nd = sum(any(np.abs(pa - pb).max() > 0 for (pa, _), (pb, _) in
             zip(run_fixed(*synth(s)[:1], 1, gap=False), run_link(*synth(s), 100.0, gap=True)[0]))
         for s in range(200))
print(f"gap window on vs off: {nd}/200 synthetic throws differ (10% random missing frames)")

# full frame at 10 Mb/s: every 6th frame, 6..11 steps old
pkts, _ = synth(0)
_, ages, frac = run_link(pkts, [196] * len(pkts), 10.0)
print("full frame @10 Mb/s: sent fraction %.3f, ages %s" % (frac, sorted(set(ages))))
_, ages, frac = run_link(pkts, [196] * len(pkts), 50.0)
print("full frame @50 Mb/s: sent fraction %.3f, ages %s" % (frac, sorted(set(ages))))
