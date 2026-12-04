"""奇门局检验。

[1] 无规则检验: 按"局" (阴阳遁 + 局数 + 时辰干支, 共约 90 种) 把历史开奖分组,
    看号码分布是否随局变化 (置换检验)。如果无关, 任何取数规则都不可能跑赢随机。
[2] 最优规则上限: 逐期只用此前数据, 统计"同一局下各号码开出的频率"来预测 (相当于让数据自己学出最好的取数规则)。
[3] 预注册规则回测: qimen.py 中写定的宫分取数规则。
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from . import qimen
from .models import load, matrices

START = 300
RNG = np.random.default_rng(20261204)


def _chi(M: np.ndarray, g: np.ndarray, G: int) -> float:
    T = np.zeros((G, M.shape[1]))
    np.add.at(T, g, M)
    E = T.sum(1, keepdims=True) * T.sum(0, keepdims=True) / T.sum()
    return float(((T - E) ** 2 / np.where(E > 0, E, 1)).sum())


def perm_test(M, g, n=2000):
    G = g.max() + 1
    obs = _chi(M, g, G)
    null = np.array([_chi(M, RNG.permutation(g), G) for _ in range(n)])
    return {"chi": obs, "null_mean": float(null.mean()), "p": float((1 + (null >= obs).sum()) / (n + 1))}


def run():
    df = load()
    R, B = matrices(df)
    C = [qimen.chart(d) for d in df.date]
    keys = {
        "完整局 (遁+局数+时干支)": [c["key"] for c in C],
        "阴阳遁 + 局数": [f"{'阳' if c['yang'] else '阴'}{c['ju']}" for c in C],
        "值符星": [c["zhifu"] for c in C],
        "值使门": [c["zhishi"] for c in C],
    }
    out = {"n": len(df), "n_keys": len(set(keys["完整局 (遁+局数+时干支)"])), "groups": []}
    for name, k in keys.items():
        u = {x: i for i, x in enumerate(sorted(set(k)))}
        g = np.array([u[x] for x in k])
        out["groups"].append({"name": name, "k": len(u), "red": perm_test(R.astype(float), g),
                              "blue": perm_test(B.astype(float), g)})

    # [2] 同局频率预测 (逐期, 只用此前数据)
    full = keys["完整局 (遁+局数+时干支)"]
    cr, cb, cnt = {}, {}, {}
    ll_r, ll_b, top6, bot10, b1 = [], [], [], [], []
    u_r = 6 / 33
    llu = lambda y, p: -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    for t in range(len(df)):
        k = full[t]
        if t >= START:
            n = cnt.get(k, 0)
            pr = (cr.get(k, np.zeros(33)) + 30 * u_r) / (n + 30)
            pb = (cb.get(k, np.zeros(16)) + 30 / 16) / (n + 30)
            pb = pb / pb.sum()
            ll_r.append(llu(R[t], np.full(33, u_r)) - llu(R[t], np.clip(pr, 1e-6, 1 - 1e-6)))
            ll_b.append(np.log(pb[B[t].argmax()] * 16))
            o = np.argsort(-pr)
            top6.append(R[t][o[:6]].sum()); bot10.append(R[t][o[-10:]].sum())
            b1.append(int(np.argmax(pb) == B[t].argmax()))
        cr[k] = cr.get(k, np.zeros(33)) + R[t]
        cb[k] = cb.get(k, np.zeros(16)) + B[t]
        cnt[k] = cnt.get(k, 0) + 1
    ll_r, ll_b = np.array(ll_r), np.array(ll_b)
    out["learned"] = {
        "n": len(ll_r),
        "red_gain_pct": float(ll_r.mean() / llu(np.r_[np.ones(6), np.zeros(27)], np.full(33, u_r)) * 100),
        "red_p": float(stats.ttest_1samp(ll_r, 0, alternative="greater").pvalue),
        "blue_gain": float(ll_b.mean()), "blue_p": float(stats.ttest_1samp(ll_b, 0, alternative="greater").pvalue),
        "top6": float(np.mean(top6)), "bot10": float(np.mean(bot10)), "b1": float(np.mean(b1)),
    }

    # [3] 预注册规则
    pos, neg, bh, bn = [], [], [], []
    for t in range(START, len(df)):
        c = C[t]
        rr, bb = qimen.numbers(c, 33), qimen.numbers(c, 16)
        y, b = set(np.flatnonzero(R[t]) + 1), int(B[t].argmax()) + 1
        pos.append(len(y & set(rr[:6]))); neg.append(len(y & set(rr[-10:])))
        bh.append(int(bb[0] == b)); bn.append(int(b in bb[-5:]))
    pos, neg, bh, bn = map(np.array, (pos, neg, bh, bn))
    out["rule"] = {
        "n": len(pos),
        "pos": float(pos.mean()), "pos_p": float(stats.ttest_1samp(pos, 36 / 33, alternative="greater").pvalue),
        "neg": float(neg.mean()), "neg_p": float(stats.ttest_1samp(neg, 60 / 33, alternative="less").pvalue),
        "blue": float(bh.mean()), "blue_p": float(stats.binomtest(int(bh.sum()), len(bh), 1 / 16, alternative="greater").pvalue),
        "blue_neg": float(bn.mean()),
    }
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(run(), ensure_ascii=False, indent=1))
