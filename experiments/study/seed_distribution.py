# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""How many seeds a pair needs (#136): the per-arm distribution of held-out q over many seeds, and
how the A_c interval and the preregistered outcome behave as the number of seeds per arm grows.

    python seed_distribution.py REMEASURE_JSON --bound U --evo evo_haiku --bon bon_haiku [--out OUT.json]

For each arm:
- mean, sd, and 1 vs 2 Gaussian components by BIC (EM), with the two modes' means and gap.

For each n from 3 to the number of runs:
- n runs per arm are drawn without replacement, B times;
- each draw gets the Welch 95% interval for A_c = mean q(evo) - mean q(bon) and the
  preregistered outcome (margin 0.05: WIN, TIE or INCONCLUSIVE; see analyze_phase2b.py);
- reported: the median half-width and the fraction of draws with a decisive outcome.

n_needed is the smallest n at which at least 80% of draws are decisive.
"""
import argparse
import json
import math
import random
import statistics as S
from pathlib import Path

from openevolve_bedrock.remeasure import welch

M = 0.05


def outcome(d, ci):
    if ci is None:
        return "INCONCLUSIVE"
    if ci[0] > 0 and d >= M:
        return "WIN"
    if -M <= ci[0] and ci[1] <= M:
        return "TIE"
    return "INCONCLUSIVE"


def _normal_logpdf(x, mu, var):
    return -0.5 * (math.log(2 * math.pi * var) + (x - mu) ** 2 / var)


def mixture(xs, iters=500, floor=None):
    """1 vs 2 Gaussian components by BIC. Returns the BIC of each fit and the two-component fit."""
    n = len(xs)
    floor = floor or max(1e-6, (S.pstdev(xs) * 0.05) ** 2)
    mu1, var1 = S.mean(xs), max(S.pvariance(xs), floor)
    ll1 = sum(_normal_logpdf(x, mu1, var1) for x in xs)
    bic1 = 2 * math.log(n) - 2 * ll1
    s = sorted(xs)
    best = None
    for cut in range(1, n):                        # every split of the sorted values as a start
        lo, hi = s[:cut], s[cut:]
        w, mu, var = [len(lo) / n, len(hi) / n], [S.mean(lo), S.mean(hi)], \
            [max(S.pvariance(lo), floor), max(S.pvariance(hi), floor)]
        ll = None
        for _ in range(iters):
            r = []
            for x in xs:
                p = [w[k] * math.exp(_normal_logpdf(x, mu[k], var[k])) for k in (0, 1)]
                t = sum(p) or 1e-300
                r.append([p[0] / t, p[1] / t])
            nk = [sum(ri[k] for ri in r) for k in (0, 1)]
            if min(nk) < 1e-9:
                break
            w = [nk[k] / n for k in (0, 1)]
            mu = [sum(ri[k] * x for ri, x in zip(r, xs)) / nk[k] for k in (0, 1)]
            var = [max(sum(ri[k] * (x - mu[k]) ** 2 for ri, x in zip(r, xs)) / nk[k], floor) for k in (0, 1)]
            new = sum(math.log(sum(w[k] * math.exp(_normal_logpdf(x, mu[k], var[k])) for k in (0, 1)) or 1e-300)
                      for x in xs)
            if ll is not None and abs(new - ll) < 1e-10:
                ll = new
                break
            ll = new
        if ll is not None and (best is None or ll > best[0]):
            best = (ll, w, mu, var)
    if best is None:
        return {"bic1": bic1, "bic2": None, "components": 1}
    ll2, w, mu, var = best
    bic2 = 5 * math.log(n) - 2 * ll2
    order = sorted((0, 1), key=lambda k: mu[k])
    return {"bic1": bic1, "bic2": bic2, "components": 2 if bic2 < bic1 else 1,
            "modes": [{"w": w[k], "mean": mu[k], "sd": math.sqrt(var[k])} for k in order],
            "gap": mu[order[1]] - mu[order[0]]}


def curve(q_evo, q_bon, draws=2000, seed=0):
    rng = random.Random(seed)
    rows = []
    for n in range(3, min(len(q_evo), len(q_bon)) + 1):
        hw, decisive, kinds = [], 0, {"WIN": 0, "TIE": 0, "INCONCLUSIVE": 0}
        for _ in range(draws):
            d, ci = welch(rng.sample(q_evo, n), rng.sample(q_bon, n))
            o = outcome(d, ci)
            kinds[o] += 1
            decisive += o != "INCONCLUSIVE"
            if ci is not None:
                hw.append((ci[1] - ci[0]) / 2)
        rows.append({"n": n, "median_half_width": S.median(hw) if hw else None,
                     "p_decisive": decisive / draws, "outcomes": {k: v / draws for k, v in kinds.items()}})
    need = next((r["n"] for r in rows if r["p_decisive"] >= 0.8), None)
    return rows, need


def analyze(rm, U, evo, bon, draws=2000):
    q = {arm: [(p["mean"] or 0.0) / U for p in rm["programs"].values() if p.get("arm") == arm]   # rejected: q = 0
         for arm in (evo, bon)}
    arms = {arm: {"runs": len(v), "q": v, "mean": S.mean(v), "sd": S.stdev(v) if len(v) > 1 else None,
                  **mixture(v)} for arm, v in q.items()}
    d, ci = welch(q[evo], q[bon])
    rows, need = curve(q[evo], q[bon], draws)
    return {"bound": U, "arms": arms, "A_c": d, "ci95": ci, "outcome": outcome(d, ci), "by_n": rows, "n_needed": need}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("remeasure")
    ap.add_argument("--bound", type=float, required=True)
    ap.add_argument("--evo", required=True)
    ap.add_argument("--bon", required=True)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = analyze(json.loads(Path(a.remeasure).read_text()), a.bound, a.evo, a.bon, a.draws)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    for arm, s in res["arms"].items():
        modes = "; ".join(f"{m['mean']:.3f} (w {m['w']:.2f})" for m in s.get("modes", [])) if s["components"] == 2 else "-"
        print(f"{arm}: n {s['runs']}, mean {s['mean']:.3f}, sd {s['sd']:.3f}, components {s['components']} {modes}")
    print(f"A_c {res['A_c']:+.3f} ci95 {res['ci95'][0]:+.3f}..{res['ci95'][1]:+.3f} -> {res['outcome']}")
    for r in res["by_n"]:
        print(f"  n {r['n']:2d}: half-width {r['median_half_width']:.3f}, decisive {r['p_decisive']:.2f}")
    print("n_needed (>= 80% decisive):", res["n_needed"])


if __name__ == "__main__":
    main()
