"""Run the two studies. Finished units are skipped, so you can stop and restart at any time.

    python -m pilot.run --quick                        1-2 minute check of every model
    python -m pilot.run --study localiser --workers 4  all patients, five heads: the "any ECG" model
    python -m pilot.run --study small --workers 4      50 to 300 patients, quantum against classical
    python -m pilot.run --study small --draws 0        only the first patient group of each fold
    python -m pilot.run --study small --shard 0/2      half of the work (another machine runs 1/2)
    add --list to see progress instead of running
"""
from __future__ import annotations
import argparse, json, os, socket, sys, time, traceback
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")                      # one core per worker; must be set before numpy loads
from concurrent.futures import ProcessPoolExecutor, as_completed
from pilot import data as D, models as M

RES = D.ROOT / "results"
LOCALISER_MODELS = ("vqc_lead", "lr", "lr2", "xgb", "rf_all", "xgb_all")
KEYS = ("task", "half", "fold", "draw", "n", "model")


def units(study="small", half="pilot", tasks=None, models=None, sizes=None, folds=None, draws=None):
    """All units of a study, ordered so that every fold gets its first patient group before any gets a second."""
    if study == "localiser":
        tasks, models, sizes, draws = tasks or D.TASKS, models or LOCALISER_MODELS, (D.ALL,), (0,)
    else:
        tasks, models, sizes = tasks or D.SMALL_TASKS, models or M.CLASSICAL + M.QUANTUM, sizes or D.SIZES
    draws = range(D.N_DRAWS) if draws is None else draws; folds = range(D.N_FOLDS) if folds is None else folds
    return [dict(zip(KEYS, (t, half, f, d, n, m))) for d in draws for f in folds for n in sizes for t in tasks for m in models]


def uid(u):
    return "|".join(str(u[k]) for k in KEYS)


def load(folder):
    rows = {}
    for p in sorted((RES / folder).glob("rows_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                               # a half-written last line after a crash
            rows[uid(r)] = r
    return list(rows.values())


def one(u):
    t = time.time()
    try:
        return {**u, **M.fit(u["model"], u["task"], u["half"], u["fold"], u["draw"], u["n"]), "wall_s": round(time.time() - t, 1)}
    except Exception:
        return {**u, "error": traceback.format_exc()}


def run(todo, folder, workers=2, say=print):
    """Returns the number of failed units."""
    if any(u["half"] == "vault" for u in todo) and not (D.ROOT / "CONFIRM.json").exists():
        raise SystemExit("The vault is locked. Write the final test in CONFIRM.json first (see PLAN.md).")
    out = RES / folder; out.mkdir(parents=True, exist_ok=True)
    done = {uid(r) for r in load(folder)}; todo = [u for u in todo if uid(u) not in done]
    say(f"{len(done)} finished before, {len(todo)} to do, {workers} workers")
    t0 = time.time(); bad = 0; tag = f"{os.environ.get('PILOT_TAG', '')}{socket.gethostname()}"
    with ProcessPoolExecutor(workers) as ex, open(out / f"rows_{tag}.jsonl", "a", encoding="utf-8") as fh:
        for i, fu in enumerate(as_completed([ex.submit(one, u) for u in todo]), 1):
            r = fu.result()
            if "error" in r:
                bad += 1
                with open(out / f"FAILED_{tag}.log", "a", encoding="utf-8") as e:
                    e.write(uid(r) + "\n" + r["error"] + "\n")
            else:
                fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 20 == 0 or i == len(todo):
                el = time.time() - t0; say(f"{i}/{len(todo)} done, {bad} failed, {el / 60:.1f} min, about {el / i * (len(todo) - i) / 60:.0f} min left")
    return bad


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--study", choices=("small", "localiser"), default="small"); a.add_argument("--half", choices=("pilot", "vault"), default="pilot")
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1)); a.add_argument("--shard", help="I/N")
    a.add_argument("--quick", action="store_true"); a.add_argument("--list", action="store_true")
    a.add_argument("--tasks", nargs="+", choices=D.TASKS); a.add_argument("--models", nargs="+", choices=M.CLASSICAL + M.QUANTUM)
    for k in ("sizes", "folds", "draws"):
        a.add_argument("--" + k, nargs="+", type=int)
    a = a.parse_args(); kw = {k: getattr(a, k) for k in ("tasks", "models", "sizes", "folds", "draws")}
    if a.quick:
        kw.update(tasks=["anterior"], sizes=[50], folds=[0], draws=[0])
    U = units("small" if a.quick else a.study, a.half, **kw); folder = "quick" if a.quick else a.study + ("_vault" if a.half == "vault" else "")
    if a.shard:                                        # whole comparisons stay together: same group, same machine
        i, n = map(int, a.shard.split("/")); cells = {}
        U = [u for u in U if cells.setdefault((u["task"], u["fold"], u["draw"], u["n"]), len(cells)) % n == i]
    if a.list:
        d = {uid(r) for r in load(folder)}; print(f"{sum(uid(u) in d for u in U)}/{len(U)} finished"); return
    sys.exit(1 if run(U, folder, a.workers, lambda s: print(s, flush=True)) else 0)


if __name__ == "__main__":
    main()
