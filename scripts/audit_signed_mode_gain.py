"""Recompute the proposed K-block positivity partition from the original sample.

Run from the repository root: python scripts/audit_signed_mode_gain.py
No stored equilibria, gains or eigenvalues are used in the calculation.
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from control.state_space import G_exact
from control.graph_io import coupling_decomposition, stationary_margin
from model.fixed_point import homogeneous_fixed_point
from model.jacobian import jacobian_block
from model.params import NotchDeltaParams


def main():
    output = ROOT / "output" / "signed_mode_gain_audit"
    output.mkdir(parents=True, exist_ok=True)
    signature = np.array([1., -1., -1., 1.])
    signs = [np.array((1., *s)) for s in itertools.product((-1., 1.), repeat=3)]
    off = ~np.eye(4, dtype=bool)
    names = [f.name for f in fields(NotchDeltaParams)]
    rows = []
    max_graph_error = 0.
    max_margin_error = 0.
    with (ROOT / "figures/data/global_sample_parameters.csv").open(newline="") as stream:
        for raw in csv.DictReader(stream):
            p = NotchDeltaParams(**{name: float(raw[name]) for name in names})
            fp = homogeneous_fixed_point(p)
            J = jacobian_block(-3., fp, p)
            transformed = signature[:, None] * J * signature[None, :]
            condition = p.k_cis >= 3. * max(p.f_D, p.f_N)
            feasible = any(np.all((s[:, None] * J * s[None, :])[off] >= 0.) for s in signs)
            assert condition == feasible
            assert condition == bool(np.all(transformed[off] >= 0.))
            poles = np.linalg.eigvals(J)
            unstable = bool(np.max(poles.real) > 1.e-9)
            gain = G_exact(J)
            mismatch = unstable != (gain > 1.)
            if condition:
                assert not mismatch
            local, B, C = coupling_decomposition(fp, p)
            max_graph_error = max(max_graph_error, float(np.max(np.abs(J - (local - 3. * B @ C)))))
            expected = np.linalg.det(local) * stationary_margin(-3., fp, p)
            max_margin_error = max(max_margin_error, float(abs(np.linalg.det(J) - expected) / max(abs(expected), abs(np.linalg.det(J)), 1.e-15)))
            positive = poles[poles.real > 1.e-9]
            rows.append(dict(sample_id=int(raw["sample_id"]), sign_similar_to_Metzler=condition,
                             K_unstable=unstable, gain_mismatch=mismatch, G_minus3=gain,
                             spectral_abscissa=float(np.max(poles.real)),
                             n_RHP=len(positive), n_complex_RHP=int(np.sum(abs(positive.imag) > 1.e-8)),
                             v1_solver_failed=raw["v1_classification"] == "no_positive_fixed_point"))
    groups = {}
    for flag, label in [(True, "sign_similar_to_Metzler"), (False, "not_sign_similar_to_Metzler")]:
        selected = [r for r in rows if r["sign_similar_to_Metzler"] == flag]
        groups[label] = dict(n=len(selected), K_unstable=sum(r["K_unstable"] for r in selected),
                             gain_mismatch=sum(r["gain_mismatch"] for r in selected))
    misses = [r for r in rows if r["gain_mismatch"]]
    report = dict(mu=-3., groups=groups, mismatches=misses,
                  mismatch_v1_solver_failures=sum(r["v1_solver_failed"] for r in misses),
                  mismatch_complex_pairs=sum(r["n_complex_RHP"] == 2 for r in misses),
                  mismatch_two_positive_real_poles=sum(r["n_complex_RHP"] == 0 for r in misses),
                  max_graph_decomposition_error=max_graph_error,
                  max_relative_stationary_determinant_error=max_margin_error,
                  note="Mode-block sign similarity is not a test of Arcak's cell input-output monotonicity assumptions.")
    with (output / "samples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
