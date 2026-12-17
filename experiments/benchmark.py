"""Compare AtoMosaic with 'place at random, then filter'. Writes docs/benchmark.md.

Both methods use the same rule check and the same symmetry code, so only the way
of finding candidates differs. Each run is a separate process, so that peak
memory is its own.
"""
import json
import platform
import resource
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase.spacegroup import crystal

from atomosaic import Builder, Region
from atomosaic.symmetry import SiteSymmetry

TARGET, LIMIT = 100, 60.0
CASES = {
    "loose: 12 Y, 3 V_O, 6 H, vacancies not adjacent": (12, 0.5, False),
    "medium: 12 Y not adjacent, 3 V_O, 6 H": (12, 0.5, True),
    "strict: 18 Y not adjacent, 9 V_O": (18, 0, True),
    "very strict: 22 Y not adjacent, 11 V_O": (22, 0, True),
    "impossible: 26 Y not adjacent, 13 V_O": (26, 0, True),
}


def recipe(count, hydration, separate):
    bulk = crystal(["Ba", "Zr", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)], spacegroup=221, cellpar=[4.2] * 3 + [90] * 3)
    b = Builder(bulk).surface((0, 0, 1), top="BaO", planes=12, repeat_xy=(5, 4))
    b.substitute("Zr", "Y", count=count, region=Region.layers("Zr", [1, 2, 3])).compensate(hydration=hydration)
    b.exclude_neighbors("V_O", "V_O")
    return b.exclude_neighbors("Y", "Y") if separate else b


def filtering(b, seed):
    """Random sites for every species; keep the arrangement only if all rules hold."""
    dopants, native, _ = b._numbers()
    problem = b._problem(dopants, native)
    symmetry, rng = SiteSymmetry(b.parent, problem), np.random.default_rng(seed)
    need = {"Y": dopants[0], **native}
    pools = {s: np.array(sorted(problem.eligible[s])) for s, n in need.items() if n}
    found, tried, end = set(), 0, time.monotonic() + LIMIT
    while len(found) < TARGET and time.monotonic() < end:
        tried += 1
        picked = frozenset((s, int(i)) for s, p in pools.items() for i in rng.choice(p, need[s], replace=False))
        if not problem.violations(picked):
            found.add(symmetry.images(picked)[0].tobytes())
    return len(found), f"{tried} tried", "complete" if len(found) == TARGET else "time limit"


def solving(b, seed):
    plan = b.validate()
    if plan.status != "feasible":
        return 0, plan.status, "proved impossible" if plan.status == "infeasible" else "unknown"
    pool = b.generate(TARGET, seed=seed, time_limit=LIMIT)
    return len(pool), f"{pool.duplicates} duplicates", pool.stopped


def main():
    rows = []
    for name in CASES:
        for method in ("filtering", "solving"):
            runs = [json.loads(subprocess.run([sys.executable, __file__, name, method, str(seed)], capture_output=True,
                                              text=True, check=True).stdout) for seed in (1, 2, 3)]
            runs.sort(key=lambda r: r["time"])
            r = runs[1]
            label = "random, then filter" if method == "filtering" else "AtoMosaic"
            found = sorted(x["found"] for x in runs)
            rows.append(f"| {name} | {label} | {found[0] if found[0] == found[-1] else f'{found[0]}-{found[-1]}'} | {r['time']:.2f} | "
                        f"{max(x['memory'] for x in runs):.0f} | {r['stopped']} ({r['detail']}) |")
            print(rows[-1], flush=True)
    text = f"""# Benchmark

Goal: {TARGET} symmetry-distinct structures on a 600-atom BaZrO3(001) slab, Y in the first three Zr layers,
at most {LIMIT:.0f} s per run. Median time of three seeds. Made by `experiments/benchmark.py` on {platform.machine()} {platform.system()},
Python {platform.python_version()}, OR-Tools {version('ortools')}.

| Rules | Method | Structures | Time (s) | Peak memory (MB) | Stopped because (median run) |
|---|---|---|---|---|---|
""" + "\n".join(rows) + """

Both methods share the same rule check and symmetry code. "Random, then filter" is our own baseline; other
packages were not timed. AtoMosaic times also include the first feasibility check and placing the O-H bonds, which
the baseline skips; this is most of the time in the two cases with H. Peak memory includes Python and all imported libraries.
"""
    (Path(__file__).parents[1] / "docs" / "benchmark.md").write_text(text)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        b = recipe(*CASES[sys.argv[1]])
        start = time.perf_counter()
        found, detail, stopped = (filtering if sys.argv[2] == "filtering" else solving)(b, int(sys.argv[3]))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)
        print(json.dumps({"found": found, "time": time.perf_counter() - start, "memory": peak, "detail": detail, "stopped": stopped}))
