"""Reproducibility check: 100 training steps of the poster circuit (8 qubits x 4 layers, ring, L1 selector, 32 features, pi/6,
fold 0, seed 0) must give exactly the validation/test AUCs logged by the 5,940-run campaign (cloud_repo, family
p2_scale_k32_main, fold 0, seed 0, pi/6). If this fails, this machine or package set does not reproduce the campaign."""
import sys
from qecg.run import run_unit

EXPECTED_FEATURES = ["aVR_t_amp", "III_q_depth", "V2_q_depth", "V6_q_duration", "II_r_amp"]
EXPECTED_VAL = [0.9043093, 0.9348634, 0.9373137, 0.9404914]     # campaign trace, steps 25/50/75/100
EXPECTED_TEST = [0.9051637, 0.9351177, 0.9379461, 0.9416544]


def main():
    u = dict(model="vqc", selector="l1", n_qubits=8, L=4, loading="sequential", entangler="ring", steps=100, batch=1000,
             lr=0.01, seed=0, fold=0, budget=None, n_train=None, k=32, exp="test", unit_id="test")
    r = run_unit(u)
    ok = r["features"][:5] == EXPECTED_FEATURES and r["n_train"] == 10476 and r["n_val"] == 1496
    ok &= all(abs(a - b) < 1e-6 for a, b in zip(r["trace"]["val"], EXPECTED_VAL))
    ok &= all(abs(a - b) < 1e-6 for a, b in zip(r["trace"]["test"], EXPECTED_TEST))
    print("REPRODUCED: matches the campaign to 1e-6" if ok else f"MISMATCH: {r['features'][:5]} {r['trace']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
