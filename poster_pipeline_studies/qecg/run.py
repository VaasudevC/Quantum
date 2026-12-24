"""Run the experiments in configs/experiments.json and append one JSON line per finished unit.

    python -m qecg.run                       # everything, all CPU cores
    python -m qecg.run --exp layers          # one experiment
    python -m qecg.run --workers 8           # choose the number of parallel workers
    python -m qecg.run --quick               # smoke test: fold 0, seed 0, L1 selector, 60 steps (a few minutes)
    python -m qecg.run --list                # show how many units each experiment has and how many are done

A "unit" is one model trained on one fold with one seed. Each unit has an id made from its settings, so a unit that is
already in results/ is skipped: the run can be stopped and restarted at any time and never repeats work.
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, base64, hashlib, itertools, json, platform, socket, sys, time, traceback, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCALE = np.pi / 6


def units(cfg, only=None):
    out = []
    for exp in cfg["experiments"]:
        if only and exp["name"] not in only:
            continue
        for block in exp["blocks"]:
            keys = list(block["grid"])
            for vals in itertools.product(*[block["grid"][k] for k in keys]):
                u = dict(cfg["defaults"]); u.update(block.get("fixed", {})); u.update(dict(zip(keys, vals)))
                if u["model"] == "vqc" and u["loading"] == "sequential" and "k" not in block.get("fixed", {}) and "k" not in block["grid"]:
                    u["k"] = 8 * u["L"]
                if u["model"] in ("lr", "lr2", "xgb"):
                    u["seed"] = 0            # deterministic models: one run per fold
                u = {k: u[k] for k in sorted(u)}
                u["exp"] = exp["name"]
                u["unit_id"] = hashlib.sha1(json.dumps({k: v for k, v in u.items() if k != "exp"}, sort_keys=True).encode()).hexdigest()[:16]
                out.append(u)
    seen, uniq = set(), []
    for u in out:                                    # the same unit may be listed by two experiments: run it once
        if u["unit_id"] not in seen:
            seen.add(u["unit_id"]); uniq.append(u)
    return uniq


def done_ids(res_dir: Path):
    ids = set()
    for p in res_dir.glob("rows_*.jsonl"):
        for line in p.read_bytes().splitlines():
            try:
                ids.add(json.loads(line)["unit_id"])
            except Exception:
                pass
    return ids


def b64(a):
    return base64.b64encode(np.asarray(a, dtype=np.float32).tobytes()).decode()


def shuffled_labels(y, tr, va, u):
    """Negative control: permute the labels of the training+validation rows only (test labels stay true).
    Any AUC clearly above 0.5 on the test set would mean leakage."""
    if not u.get("shuffle_labels"):
        return y
    y = y.copy(); idx = np.concatenate([tr, va])
    y[idx] = y[idx][np.random.default_rng(777 + 10 * u["fold"] + u["seed"]).permutation(len(idx))]
    return y


def run_unit(u):
    from sklearn.metrics import roc_auc_score
    from qecg import data as D, selectors as S, models as M
    t0 = time.time()
    X, y, g, feats = D.load()
    tr, va, te = D.fold_split(u["fold"])
    if u.get("n_train"):
        tr, va = D.small_n_rows(u["fold"], u["n_train"], u.get("subset_seed", 0))
    y = shuffled_labels(y, tr, va, u)
    Z = D.standardize(X, tr)
    sel = S.fit(u["selector"], Z, y, tr, va, u["fold"], SCALE, tag="shuffled" if u.get("shuffle_labels") else None)
    k = u["k"]; F = sel.transform(Z, k)
    row = dict(unit_id=u["unit_id"], unit=u, features=sel.names(feats, k), n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)))
    if u["model"] in ("vqc", "pm_quad", "lr_adam"):
        T = np.tanh(F)
        if u["model"] == "vqc":
            m = M.VQC(k, SCALE, u["n_qubits"], u["L"], u["loading"], u["entangler"])
        elif u["model"] == "pm_quad":
            m = M.QuadAdam(k, M.pm_rank(k, u["budget"]))
        else:
            m = M.LinearAdam(k)
        r = M.train_traced(m, T[tr], y[tr], T[va], y[va], T[te], y[te], u["steps"], u["batch"], u["lr"], u["seed"] + u["fold"])
        s = m.proba(T[te], r["best_params"])
        row.update(n_params=m.n_params, val_auc=r["best_val"], best_step=r["best_step"], test_auc=float(roc_auc_score(y[te], s)),
                   trace=dict(steps=r["trace_steps"], val=[round(v, 6) for v in r["trace_val"]], test=[round(v, 6) for v in r["trace_test"]]),
                   params=[float(v) for v in r["best_params"]], test_scores=b64(s))
    else:
        trall = np.concatenate([tr, va])
        r = M.fit_sklearn(u["model"], F[trall], y[trall], g[trall], F[te])
        row.update(cv_auc=r["cv_auc"], hp=r["hp"], test_auc=float(roc_auc_score(y[te], r["test_scores"])), test_scores=b64(r["test_scores"]))
    if sel.info:
        row["selector_info"] = {k_: v for k_, v in sel.info.items() if k_ != "stability"}
    row.update(te_hash=hashlib.sha1(np.asarray(te).tobytes()).hexdigest()[:12], host=socket.gethostname(),
               python=platform.python_version(), numpy=np.__version__, wall_s=round(time.time() - t0, 1),
               finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    return row


def _prepare(selector, fold, n_train, subset_seed=0):
    """Fit one selector on one fold's inner-training rows and cache it (runs before training so workers never repeat it)."""
    from qecg import data as D, selectors as S
    X, y, g, feats = D.load()
    tr, va, te = D.fold_split(fold)
    if n_train:
        tr, va = D.small_n_rows(fold, n_train, subset_seed)
    S.fit(selector, D.standardize(X, tr), y, tr, va, fold, SCALE)
    return selector, fold


def _worker(u, res_dir):
    try:
        row = run_unit(u)
    except Exception:
        return u["unit_id"], traceback.format_exc()
    p = Path(res_dir) / f"rows_{os.environ.get('QECG_TAG', '')}{socket.gethostname()}_{os.getpid()}.jsonl"
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n"); f.flush(); os.fsync(f.fileno())
    return u["unit_id"], None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "experiments.json"))
    ap.add_argument("--exp", nargs="*"); ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--list", action="store_true")
    ap.add_argument("--results", default=None)
    ap.add_argument("--shard", default=None, help="I/N: run only the units whose id falls in share I of N (0-based), "
                    "so N machines can split one experiment list without overlap")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text())
    U = units(cfg, a.exp)
    if a.quick:   # smoke test: fold 0, seed 0, quantum circuits with the L1 selector only, 60 steps
        U = [dict(u, steps=60, unit_id=u["unit_id"] + "_quick") for u in U
             if u["fold"] == 0 and u["seed"] == 0 and u["model"] == "vqc" and u["selector"] == "l1"]
    if a.shard:
        si, sn = (int(v) for v in a.shard.split("/"))
        U = [u for u in U if int(u["unit_id"][:8], 16) % sn == si]
    res_dir = Path(a.results or (ROOT / "results" / ("quick" if a.quick else "runs"))); res_dir.mkdir(parents=True, exist_ok=True)
    done = done_ids(res_dir)
    todo = [u for u in U if u["unit_id"] not in done]
    if a.list:
        from collections import Counter
        tot, left = Counter(u["exp"] for u in U), Counter(u["exp"] for u in todo)
        for e in tot:
            print(f"{e:14s} {tot[e] - left[e]:5d} done / {tot[e]:5d}")
        return 0
    # slow units first so the last hour is not one long job
    todo.sort(key=lambda u: -(u["model"] == "vqc") * (2 ** u.get("n_qubits", 8)) * u.get("L", 1) * u.get("steps", 1))
    print(f"{len(todo)} units to run ({len(U) - len(todo)} already done) with {a.workers} workers -> {res_dir}", flush=True)
    failed = 0; t0 = time.time()
    combos = sorted({(u["selector"], u["fold"], u.get("n_train") or 0, u.get("subset_seed", 0)) for u in todo if not u.get("shuffle_labels")}, key=lambda c: c[0] != "consensus_tuned")
    if combos:
        print(f"preparing {len(combos)} feature selections (cached for later runs)", flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            for f in as_completed([ex.submit(_prepare, *c) for c in combos]):
                f.result()
        print(f"[{time.strftime('%H:%M:%S')}] selections ready", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_worker, u, str(res_dir)) for u in todo]
        for i, f in enumerate(as_completed(futs), 1):
            uid, err = f.result()
            if err:
                failed += 1
                with open(res_dir / f"FAILED_{os.environ.get('QECG_TAG', '')}{socket.gethostname()}.log", "a") as fh:
                    fh.write(f"{time.strftime('%F %T')} {uid}\n{err}\n")
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} done, {failed} failed, ~{el / i * (len(todo) - i) / 60:.0f} min left", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
