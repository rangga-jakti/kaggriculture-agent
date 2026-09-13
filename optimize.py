"""
Evolutionary search for main.py's tunable economic-model constants,
against the REAL kaggle_environments simulator, optimizing for WIN RATE
vs starter (that's what the ladder rating rewards, not coin margin).

IMPORTANT: kaggle_environments' env.run(["path.py", ...]) reads the agent
file fresh from disk every call — it does NOT share Python's module cache,
so monkeypatching an already-imported module has zero effect on what
env.run() actually executes. Each candidate parameter set is therefore
materialized as a real .py file on disk (via string substitution of the
module-level constants) and run by path.
"""

import random
import re
import time
from pathlib import Path
from kaggle_environments import make

SOURCE = Path("main.py").read_text()
CANDIDATE_PATH = Path("/tmp/candidate.py")

PARAM_SPEC = {
    # name: (type, min, max)
    "TARGET_CREW": (int, 4, 18),
    "CASH_BUFFER": (int, 50, 600),
    "SUSTAINABLE_TILES_PER_UNIT": (int, 3, 9),
    "SEED_TARGET_CAP": (int, 10, 80),
    "LAND_CASH_MULT": (float, 1.5, 6.0),
    "LAND_RESERVE_MULT": (float, 1.0, 4.0),
}

DEFAULTS = {}
for name in PARAM_SPEC:
    m = re.search(rf"^{name}\s*=\s*([0-9.]+)", SOURCE, re.MULTILINE)
    if not m:
        raise RuntimeError(f"Couldn't find default for {name} in main.py")
    typ = PARAM_SPEC[name][0]
    DEFAULTS[name] = typ(m.group(1))


def materialize(params):
    src = SOURCE
    for name, val in params.items():
        src = re.sub(rf"^{name}\s*=\s*[0-9.]+.*$", f"{name} = {val}", src, count=1, flags=re.MULTILINE)
    CANDIDATE_PATH.write_text(src)


def run_episode(seed, episode_steps=720):
    env = make("kaggriculture", configuration={"episodeSteps": episode_steps, "seed": seed}, debug=False)
    env.run([str(CANDIDATE_PATH), "starter"])
    last = env.steps[-1]
    if last[0].status != "DONE":
        return None
    m0, m1 = last[0].reward, last[1].reward
    return (1 if m0 > m1 else (0.5 if m0 == m1 else 0.0)), m0


def fitness(params, seeds):
    materialize(params)
    wins, banks = [], []
    for seed in seeds:
        result = run_episode(seed)
        if result is None:
            wins.append(0.0)
            banks.append(0)
        else:
            w, bank = result
            wins.append(w)
            banks.append(bank)
    return sum(wins) / len(wins), sum(banks) / len(banks)


def random_params(rng):
    p = {}
    for name, (typ, lo, hi) in PARAM_SPEC.items():
        p[name] = rng.randint(lo, hi) if typ is int else round(rng.uniform(lo, hi), 2)
    return p


def mutate(params, rng, sigma=0.3):
    new_p = dict(params)
    for name, (typ, lo, hi) in PARAM_SPEC.items():
        val = new_p[name]
        new_val = max(lo, min(hi, val * (1.0 + rng.gauss(0, sigma))))
        new_p[name] = int(round(new_val)) if typ is int else round(new_val, 2)
    return new_p


def evolve(generations=6, population=10, survivors=3, seeds_per_eval=3, base_seed=42):
    rng = random.Random(base_seed)
    pop = [dict(DEFAULTS)] + [random_params(rng) for _ in range(population - 1)]

    for gen in range(generations):
        eval_seeds = [rng.randint(1, 100000) for _ in range(seeds_per_eval)]
        scored = []
        t_gen = time.time()
        for i, p in enumerate(pop):
            win_rate, avg_bank = fitness(p, eval_seeds)
            scored.append((p, win_rate, avg_bank))
            print(f"  gen{gen} [{i+1}/{len(pop)}] win_rate={win_rate:.2f} avg_bank={avg_bank:.0f} {p}")
        scored.sort(key=lambda t: (t[1], t[2]), reverse=True)
        best, best_win, best_bank = scored[0]
        print(f"=== gen {gen} ({time.time()-t_gen:.0f}s) BEST: win_rate={best_win:.2f} "
              f"avg_bank={best_bank:.0f} {best} ===\n")

        survivors_list = [p for p, _, _ in scored[:survivors]]
        new_pop = list(survivors_list)
        while len(new_pop) < population:
            parent = rng.choice(survivors_list)
            new_pop.append(mutate(parent, rng))
        pop = new_pop

    return scored[0]


if __name__ == "__main__":
    best, win_rate, avg_bank = evolve()
    print("=" * 60)
    print(f"BEST: win_rate={win_rate:.2f} avg_bank={avg_bank:.0f}")
    for k, v in best.items():
        print(f"  {k} = {v}")
    print("\nDefaults were:")
    for k, v in DEFAULTS.items():
        print(f"  {k} = {v}")
