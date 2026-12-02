"""Vector-level statistics for the linear-equivalent selection contrasts.

The neighbourhood studies sample 24 parameter vectors per operating point and
run two paired starts per vector. Starts within a vector are not independent,
so every test here uses the vector as the sampling unit:

  * per-vector maintained single-candidate count (0, 1 or 2 of 2 starts) for
    each arm, and the paired per-vector difference between linear-equivalent
    arms (AS vs AE; slow E vs slow ASC);
  * exact two-sided sign test over vectors with a nonzero difference;
  * percentile cluster-bootstrap 95% interval (resampling vectors, 20000
    draws, fixed seed) for the difference in maintained proportion;
  * the same vector-level treatment for paired confirmation-time differences.

Reads stored readouts only; writes figures/data/selection_statistics/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import binomtest

DATA = ROOT/"figures/data"
OUT = DATA/"selection_statistics"
KEYS = [("P2", 0.5), ("P2", 2.0), ("P3", 0.5), ("P3", 2.0)]
DRAWS, SEED = 20000, 2026102810


def final_readouts(path, arm_column):
    r = pd.read_csv(path)
    r = r[(r.group == "neighborhood") & (r.high == .8) & (r.dwell == 10) & (r.observation == "NICD")]
    r = r.sort_values("horizon").drop_duplicates("name", keep="last")
    return r.rename(columns={arm_column: "arm"})


def per_vector(r, arm):
    q = r[r.arm == arm]
    return q.groupby(["point", "bias", "parameter_id"]).agg(maintained=("maintained_single", "sum"),
                                                            starts=("maintained_single", "size"),
                                                            time=("confirmation_time", "median"))


def bootstrap(diff, rng):
    idx = rng.integers(0, len(diff), (DRAWS, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def compare(a, b, label_a, label_b, contrast, rng):
    rows, vectors = [], []
    for point, bias in KEYS:
        x = a.loc[(point, bias)]; y = b.loc[(point, bias)]
        x, y = x.align(y, join="inner", axis=0)
        if len(x) != 24 or not (x.starts == 2).all() or not (y.starts == 2).all():
            raise RuntimeError(f"incomplete pairing {contrast} {point} {bias}")
        d = (x.maintained - y.maintained).to_numpy(float)/2
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        p = binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
        lo, hi = bootstrap(d, rng)
        rows.append(dict(contrast=contrast, point=point, bias=bias, arm_a=label_a, arm_b=label_b, vectors=len(d),
                         maintained_a=int(x.maintained.sum()), maintained_b=int(y.maintained.sum()),
                         proportion_a=float(x.maintained.sum()/48), proportion_b=float(y.maintained.sum()/48),
                         difference=float(d.mean()), ci_low=float(lo), ci_high=float(hi),
                         vectors_a_better=pos, vectors_b_better=neg, vectors_tied=int((d == 0).sum()),
                         sign_test_p=float(p)))
        vectors.append(pd.DataFrame(dict(contrast=contrast, point=point, bias=bias, parameter_id=x.index,
                                         maintained_a=x.maintained.to_numpy(), maintained_b=y.maintained.to_numpy(),
                                         difference=d)))
    return rows, vectors


def timing(rng):
    pv = pd.read_csv(DATA/"joint_turnover_robustness/paired_vectors.csv")
    rows = []
    for (point, bias, contrast), g in pv.groupby(["point", "bias", "contrast"]):
        d = g.median_time_difference.dropna().to_numpy(float)
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        p = binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
        if len(d) >= 2:
            idx = rng.integers(0, len(d), (DRAWS, len(d)))
            lo, hi = np.percentile(np.median(d[idx], axis=1), [2.5, 97.5])
        else:
            lo = hi = np.nan
        rows.append(dict(point=point, bias=bias, contrast=contrast, vectors_with_both_timed=len(d),
                         vectors=int(len(g)), median_difference=float(np.median(d)) if len(d) else np.nan,
                         ci_low=float(lo), ci_high=float(hi), positive=pos, negative=neg, sign_test_p=float(p)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    espl = final_readouts(DATA/"espl_robustness/verified_readouts.csv", "model")
    joint = final_readouts(DATA/"joint_turnover_robustness/verified_readouts.csv", "arm")
    rows1, vec1 = compare(per_vector(espl, "AS"), per_vector(espl, "AE"), "ASC only", "E only", "AS_vs_AE", rng)
    rows2, vec2 = compare(per_vector(joint, "slow_E"), per_vector(joint, "slow_S"), "slow E + ASC", "E + slow ASC",
                          "slowE_vs_slowS", rng)
    maint = pd.DataFrame(rows1 + rows2); maint.to_csv(OUT/"maintenance_pairs.csv", index=False)
    pd.concat(vec1 + vec2).to_csv(OUT/"maintenance_vectors.csv", index=False)
    tim = timing(rng); tim.to_csv(OUT/"timing_pairs.csv", index=False)
    (OUT/"summary.json").write_text(json.dumps(dict(
        sampling_unit="parameter vector (24 per operating point); two paired starts nested within each vector",
        tests="exact two-sided sign test over vectors with nonzero paired difference; percentile cluster bootstrap over vectors",
        draws=DRAWS, seed=SEED, maintenance=rows1 + rows2, timing=tim.to_dict(orient="records")), indent=2) + "\n", encoding="utf8")
    print(maint[["contrast", "point", "bias", "maintained_a", "maintained_b", "difference", "ci_low", "ci_high",
                 "vectors_a_better", "vectors_b_better", "sign_test_p"]].to_string(index=False))
    print(tim.to_string(index=False))


if __name__ == "__main__":
    main()
