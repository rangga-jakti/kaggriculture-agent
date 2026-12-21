# Building a Farming-Economy Agent for Kaggle's Kaggriculture Competition

**TL;DR:** I built an autonomous agent for [Kaggriculture](https://www.kaggle.com/competitions/kaggriculture), a
2-player Kaggle simulation competition where an agent manages a virtual farm - planting crops, hiring
labor, trading on a dynamic market, and expanding land - over a 720-turn (30-day) season, competing
head-to-head against another agent for the highest final bank balance. This write-up documents the
actual engineering process: a wrong first guess that had to be thrown out, four production bugs found
only through rigorous testing against the real simulator, a pivot to analyzing ~55,000 real ladder
matches to replace assumptions with data, a near-bankruptcy caused by over-eager optimization, an
evolutionary parameter search - and a methodology bug *in that optimizer* that I only caught by
comparing results against the live leaderboard. The honest throughline: measurable iteration beats a
single clever idea, and every optimizer is only as good as the opponent you evaluate it against.

**Final rating:** 1,843.6 on the last submission (v8), best 1,875.6 (v7), across 8 submissions.

## The problem

Kaggriculture ([rules](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/kaggriculture/AGENTS.md)):
two farmers, each with their own 10×10 grid (unlocked one quadrant at a time), start with $3,000 and
compete over 30 in-game days (720 turns, 24 turns/day) to end with the higher bank balance. Each turn
an agent controls a farmer and any hired hands: move, water, harvest, feed/care for animals, and submit
market orders (buy seed, sell produce, hire labor, buy land). The market is *shared* between both
players - one player's selling pressure moves the price the other player sees.

Final scoring is **win/loss/tie only** - a skill-rating system where beating a highly-rated opponent
gains more than beating a weak one, and *margin doesn't matter at all*. That last detail turned out to
matter a lot (see the optimizer section below).

## Phase 0 - the wrong start

My first pass at an agent was written from the competition's public description alone, without the
exact observation/action schema. I built a simplified mock simulator to test the strategy logic
against, got what looked like sensible results, and only then discovered the real environment is
fundamentally different: a literal grid the farmer and hands *move around on*, not an abstract
resource-allocation problem. Every line of that first version was thrown out. Lesson: when a
simulator's exact API isn't in front of you, get it before writing strategy code, not after -
`pip install kaggle-environments` and reading the actual source
(`kaggle_environments/envs/kaggriculture/kaggriculture.py`) took a few minutes and would have saved
the entire first iteration.

## Phase 1 - rebuilding against the real environment, and four real bugs

With the actual engine installed locally, I could run real episodes (`env.run(["main.py", "starter"])`)
and actually verify behavior instead of assuming it. This surfaced four bugs that would have been
invisible without that testing loop:

1. **Seed never got bought.** The crop-selection logic only considered *which* crop to plant after
   already holding seed for it - so on day 0, with zero seed, the agent never figured out what to buy.
2. **The same animal got purchased repeatedly.** The "do we already own this animal?" check looked at
   the shed and carried inventory, but once an animal is placed on a pasture and producing, it
   disappears from both - so the agent kept re-buying a $400 cow every ~7 turns while the existing one
   starved from lack of attention.
3. **Harvesting immediately destroyed most of the potential yield.** One-time crops (wheat, carrot,
   melon) start at `yield_units=1` the instant they're planted - harvesting the moment that's true
   nets one unit instead of waiting for `max_yield_day` and getting up to six. An agent that harvests
   as soon as it's legal torches its own seed investment.
4. **Overplanting turned tiles into weeds.** Planting every empty tile the moment seed was available,
   with no regard for whether the crew could actually water all of them daily, meant a third of the
   farm silently died two days later. Fix: cap concurrent plantings to what the crew size can sustain
   (`units × tiles-per-unit`), and gate land purchases on actually having the labor to work the land
   already owned.

None of these would show up from reading the rules - only from running real episodes and staring at
what the agent actually did turn by turn.

## Phase 2 - a hard rule about a scoring quirk

Reading the Evaluation tab properly (not skimming it) surfaced something that reshaped priorities: an
unhandled exception on *any* turn - not just the initial validation episode - flips the match to an
`ERROR` status, which is almost certainly an instant loss. I confirmed this by reading the engine's
`core.py` directly rather than assuming. The fix was a single top-level `try/except` around the whole
`agent()` function, falling back to a safe no-op turn on any unexpected failure rather than ending the
match. Validated by deliberately feeding the agent garbage input and confirming it degrades gracefully
instead of crashing. This is a one-line, boring-looking fix that matters more than most of the economic
logic in the agent, precisely because the scoring model makes *any* single crash catastrophic in a way
a slightly-suboptimal economic decision never is.

## Phase 3 - replacing assumptions with data

After several iterations of hand-tuned heuristics, I found a public dataset
([`kaggriculture-episodes`](https://www.kaggle.com/datasets/georgymamarin/kaggriculture-episodes)) with
~55,000 real ladder episodes, refreshed daily, including per-seat behavioral features extracted from
every replay. Analyzing it in pandas overturned several assumptions the heuristic agent had been built
on:

| Finding | What I'd assumed instead |
|---|---|
| **WHEAT** is the dominant crop in 98.8% of episodes, regardless of price (wheat: $25-51/unit vs melon: $250-293/unit) | A revenue-per-day×price metric, which always favored the much pricier melon |
| Winning bots run crews of ~11-15 hired hands | A cap of 1-2 hires/day |
| Buying land by day 4-7 correlates with a 0.49 win rate; day 8+ or never correlates with 0.12-0.19 | Land purchases gated behind "current land is nearly full" |
| `elbow_day` (day the bank first crosses 10% of its final value) of 13-15 correlates with *higher* win rates (0.59-0.64) than 10 (0.44) | An instinct to optimize for early cash flow |

The wheat finding in particular only made sense once I understood *why*: wheat's 4-day cycle and $10
seed cost let a large crew cycle it continuously, and many fast cheap cycles compound faster than a few
slow expensive ones - a fact a static price-times-yield metric can't see, because it doesn't model
throughput at all.

## Phase 4 - a near-bankruptcy, and what it taught me about sequencing

Implementing the data's implications literally (hire aggressively, buy land early, plant wheat) very
nearly bankrupted the agent in the first rewrite: hiring 12 hands and buying land on day 0, before a
single dollar of revenue existed, burned almost the entire starting bankroll on labor that had nowhere
to work (only one quadrant was unlocked) and land that ate the cash reserve needed to re-hire the next
day (hired hands aren't persistent - they're released and re-hired every single day, at a Fibonacci
cost that resets daily). The fix wasn't a bigger cash buffer; it was making the *interaction* between
these expenses explicit:

- Cap hire targets to what currently-unlocked land can actually put to work.
- Require enough cash to survive the ~4-day gap between buying land and that land's first harvest,
  not just the ticket price.
- Buy seed in quantities that match crew size, not a small fixed batch that starves half the crew of
  work.

This is the part of the project I'd flag as the most transferable lesson: a policy that's individually
correct in each of several interacting decisions (hire, buy land, buy seed) can still be *jointly*
catastrophic if none of them account for what the others need next. The fix was making the reserve for
tomorrow's recurring costs an explicit, calculated quantity, not a fixed guess.

## Phase 5 - an evolutionary optimizer, and a bug in the optimizer itself

To tune the resulting six-parameter economic model (crew target, cash buffer, land-purchase
thresholds, etc.) I wrote a small (μ, λ) evolution strategy (`optimize.py`) that runs real episodes
against `kaggle_environments` - not a hand-built approximation - and selects for **win rate**, since
that's what the competition's rating system actually rewards (a $500 win counts exactly the same as a
$50,000 one). One non-obvious implementation detail: `kaggle_environments.make().run(["path.py", ...])`
reads the agent file **fresh from disk** on every call - it does not share Python's module cache, so
monkey-patching an already-imported module has *zero* effect on what actually runs. Candidates had to
be materialized as real files via string substitution and run by path.

This found a reasonable-looking parameter set, and I shipped it. It came in below where I expected on
the live leaderboard - worse, in fact, than the version it replaced. The reason took a second pass to
find: **the optimizer's fitness function evaluated every candidate against a static, non-adaptive
baseline bot.** Beating a weak, low-variance opponent doesn't require a high-ceiling, higher-variance
strategy - it just requires not losing token efficiency - so the search had converged on a
small, conservative crew size that was locally optimal *against that one weak opponent* and never once
got to see the benefit of scaling further. Re-running the search with the fitness function measuring
win rate against a copy of the current live version instead (a much better proxy for "an opponent that
also wants to win") found a meaningfully larger, higher-ceiling crew size that won 6 games out of 8
against both the old parameter set and an even-larger one - and confirmed, on independent seeds never
used during the search, that it hadn't just overfit to search noise.

The general lesson: an optimizer is only as good as the opponent it's evaluated against. Optimizing
against whatever's convenient to test against, rather than something that resembles what you'll
actually face, will happily hand you a confidently-wrong answer.

## Phase 6 - six files, zero of them run

Partway through this process I was given six Jupyter notebooks purporting to be top-ranked
competitors' solutions. Every one of them - including two with entirely neutral, official-sounding
names - turned out to contain the actual "solution" as an opaque, multi-hundred-kilobyte
base64/base85-encoded blob, wrapped in an unusually large amount of pseudo-rigorous verification
theater (nested SHA-256 checksums, statistical-sounding jargon) but with no way to review what the
decoded payload actually did before running it. I didn't decode or execute any of them. Whatever they
actually contained, "trust this and run it because the surrounding prose sounds sufficiently
technical" isn't a standard worth lowering for a leaderboard position, and the uniform pattern across
all six files - including the ones with the least suspicious names - was itself the strongest signal
that something was off.

## Results, honestly

- 30/30 local wins against the competition's public `starter` baseline, 0 crashes across every version
  from v5 onward.
- The self-play-tuned crew size (v8) measurably beat its predecessor (v7) in a fair, simultaneous
  live-leaderboard comparison - a real, verified improvement.
- Absolute leaderboard rank fell over the course of the project (roughly #5,850 → #7,970 out of
  several thousand teams), most likely because the whole competitive field kept improving faster than
  a single part-time iteration pace could match over the month-plus the competition had already been
  running - not because the changes were individually wrong.
- The architecture - a reactive, tier-priority job-assignment system - has a ceiling. Getting from
  "clearly outperforms itself two versions ago" to genuinely top-tier would need a different kind of
  system (real lookahead/search, or a learned policy), not another round of parameter tuning. That's
  an honest engineering conclusion, not a failure to find the right constant.

## Stack

Python, `kaggle_environments` (the actual competition engine, run locally rather than assumed),
pandas for the real-episode-data analysis, a from-scratch (μ,λ) evolution strategy for parameter
search, and the Kaggle API/CLI for submission and rating tracking.

## Repo structure

```
main.py       - the submitted agent (single file, per Kaggle's submission requirement)
analyze.py    - analysis of the public kaggriculture-episodes dataset (pandas)
optimize.py   - evolutionary parameter search against the real simulator
CHANGELOG.md  - full version history (v1 → v8) with the reasoning behind each change
```

## Running it

```bash
pip install -r requirements.txt

# Play a local game against the public baseline
python -c "
from kaggle_environments import make
env = make('kaggriculture', debug=True)
env.run(['main.py', 'starter'])
print(env.steps[-1][0].reward, env.steps[-1][1].reward)
"

# Re-run the parameter search
python optimize.py
```

## More detail

Full version-by-version technical log (v1 → v8, every bug and the reasoning behind every fix) is in
[CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE)

