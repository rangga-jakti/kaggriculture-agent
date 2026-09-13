"""
Kaggriculture agent — built directly against the real observation/action
schema (kaggle-environments >= 1.32). Tested locally with:

    from kaggle_environments import make
    env = make("kaggriculture", debug=True)
    env.run(["main.py", "starter"])

Design: every turn we (1) scan the whole farm into a flat job list
(water/harvest/feed/etc, each with a position and a priority tier), then
(2) greedily assign the farmer and each hired hand to the best unclaimed
job by priority-tier first, distance second, and either move one step
toward it or execute the action if already standing there. Market orders
(sell/buy/hire/land) are decided separately and capped at
maxMarketOrdersPerTurn entries.

This is a *reactive* agent (no lookahead/planning) — it always does the
locally-best available thing. That's intentionally the ceiling of
complexity for v1: get something that never starves a plant/animal and
makes obviously-correct economic choices, verify it beats "starter" and
"random" locally, THEN layer in smarter crop/animal selection or
opponent-aware timing once you have replay data to tell you where it's
actually losing value.
"""

import math

CROPS = {
    "WHEAT":      {"seed": 10,  "first_yield_day": 2,  "max_yield_day": 4,  "interval": 0, "max_yield": 6, "ongoing": False},
    "CARROT":     {"seed": 20,  "first_yield_day": 2,  "max_yield_day": 3,  "interval": 0, "max_yield": 4, "ongoing": False},
    "TOMATO":     {"seed": 50,  "first_yield_day": 8,  "max_yield_day": 8,  "interval": 1, "max_yield": 4, "ongoing": True},
    "STRAWBERRY": {"seed": 100, "first_yield_day": 10, "max_yield_day": 10, "interval": 2, "max_yield": 4, "ongoing": True},
    "MELON":      {"seed": 80,  "first_yield_day": 10, "max_yield_day": 12, "interval": 0, "max_yield": 6, "ongoing": False},
}

ANIMALS = {
    "GOOSE": {"cost": 300, "structure": "COOP",    "first_yield_day": 4, "interval": 1, "max_held": 4, "product": "EGG"},
    "COW":   {"cost": 400, "structure": "PASTURE", "first_yield_day": 8, "interval": 2, "max_held": 6, "product": "MILK"},
    "SHEEP": {"cost": 500, "structure": "PASTURE", "first_yield_day": 6, "interval": 3, "max_held": 6, "product": "WOOL"},
}

LAND_ORDER = ["NE", "SW", "SE"]
LAND_PRICES = [1000, 2000, 4000]

# Rough per-day yield-per-tile figures from the README's Object Types
# table, used only to rank crops against each other. Actual expected
# revenue is this times the *live* market price from `obs["market"]`,
# never a hardcoded price.
CROP_YIELD_PER_DAY = {"WHEAT": 0.80, "CARROT": 0.75, "TOMATO": 0.33, "STRAWBERRY": 0.24, "MELON": 0.55}
ANIMAL_YIELD_PER_DAY = {"GOOSE": 1.00, "COW": 0.50, "SHEEP": 0.33}


# n-th hire of the day costs fib(n) coins (fib(0)=1, fib(1)=1, fib(2)=2,
# ... fib(13)=377 — see kaggle_environments source, _hire_cost/_fib).
# Hiring a crew of 12 in one day costs well under 1,000 total, trivial
# against a starting $3,000+ bankroll. Real ladder data: winning bots
# average peak_crew ~11-15 and ~9 hires/day sustained — far more than a
# small fixed cap would ever reach.
def _fib(n):
    a, b = 1, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _fib_sum(n):
    """Total cost to hire n hands in one day (sum of fib(0..n-1))."""
    total, a, b = 0, 1, 1
    for _ in range(n):
        total += a
        a, b = b, a + b
    return total


TARGET_CREW = 11

CASH_BUFFER = 442

# Tunable knobs for the optimizer (optimize.py monkeypatches these
# module attributes directly before running episodes).
SUSTAINABLE_TILES_PER_UNIT = 5
SEED_TARGET_CAP = 26
LAND_CASH_MULT = 6.0
LAND_RESERVE_MULT = 3.91


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def step_toward(cur, target):
    cx, cy = cur
    tx, ty = target
    dx, dy = tx - cx, ty - cy
    if dx == 0 and dy == 0:
        return None
    if abs(dx) >= abs(dy):
        return "EAST" if dx > 0 else "WEST"
    return "SOUTH" if dy > 0 else "NORTH"


def shed_tiles(board_size):
    half = board_size // 2
    return [(half - 1, half - 1), (half, half - 1), (half - 1, half), (half, half)]


def opponent_supply_signals(farms, player_idx, day=0):
    """Read the opponent's fully-public board to estimate what they're
    about to flood the (shared) market with. Returns
    (crop_counts, animal_counts, soon_to_dump) — crop_counts/animal_counts
    are {name: count} of the opponent's currently-growing plants/animals;
    soon_to_dump is the set of crops where the opponent has plants within
    ~2 days of maturity (one-time crops) or already actively producing
    (ongoing crops) — i.e. crops whose price is likely to crash soon from
    their selling, so we should sell our own stock of them now rather
    than hold."""
    opp_idx = 1 - player_idx
    if opp_idx < 0 or opp_idx >= len(farms):
        return {}, {}, set()
    tiles = farms[opp_idx].get("tiles", [])
    crop_counts, animal_counts, soon_to_dump = {}, {}, set()
    for row in tiles:
        for tile in row:
            if not isinstance(tile, dict):
                continue
            if tile.get("kind") == "PLANT":
                c = tile.get("crop")
                if not c:
                    continue
                crop_counts[c] = crop_counts.get(c, 0) + 1
                cd = CROPS.get(c, {})
                if cd.get("ongoing"):
                    if tile.get("yield_units", 0) > 0:
                        soon_to_dump.add(c)
                else:
                    age = day - tile.get("planted_day", day)
                    if age >= max(0, cd.get("max_yield_day", 0) - 2):
                        soon_to_dump.add(c)
            elif tile.get("kind") in ("COOP", "PASTURE"):
                a = tile.get("animal")
                if a:
                    animal_counts[a] = animal_counts.get(a, 0) + 1
    return crop_counts, animal_counts, soon_to_dump


def best_crop(seeds, prices, cash, opponent_crop_counts=None):
    """Rank crops the agent currently holds seed for (fallback: rank all
    affordable crops so we know what to buy next).

    opponent_crop_counts: {crop: count} of the opponent's currently-
    growing plants (visible directly in obs["farms"][opponent_idx] — the
    whole board is public). Market price is shared between both players,
    so a crop the opponent is already farming heavily is headed for a
    supply glut right around when both of you harvest — discount it
    accordingly rather than piling into the same commodity.

    WHEAT is the hard default: analysis of ~55,000 real ladder episodes
    shows it's the dominant crop in 98.8% of games, regardless of its
    market price relative to other crops (wheat sells for $25-51 vs
    melon's $250-293 — a huge structural gap that price-chasing would
    always resolve toward melon, yet wheat still wins). The reason isn't
    price, it's cycle speed: wheat matures in 4 days vs melon's 12, so a
    farm built around wheat gets its first harvest revenue 3x sooner,
    which is what actually funds early-game scaling (hiring, land). A
    revenue-per-day score that ignores this made an earlier version of
    this agent choose melon, then run out of cash waiting 12 days for a
    first harvest while it was still paying for the crew and land it had
    just bought. Only fall back to the scored alternatives when wheat
    genuinely isn't viable (opponent has heavily saturated it).
    """
    opponent_crop_counts = opponent_crop_counts or {}
    wheat_opp_count = opponent_crop_counts.get("WHEAT", 0)
    if wheat_opp_count < 15:  # opponent hasn't cornered the wheat market
        return "WHEAT"

    best, best_score = None, -math.inf
    for crop, cd in CROPS.items():
        price = prices.get(crop, 0)
        base_score = CROP_YIELD_PER_DAY[crop] * price
        opp_count = opponent_crop_counts.get(crop, 0)
        glut_discount = max(0.5, 1.0 - 0.05 * opp_count)  # floor at 50% off
        score = base_score * glut_discount
        if score > best_score:
            best_score, best = score, crop
    return best


def best_affordable_animal(prices, cash, turns_remaining_days, opponent_animal_counts=None):
    opponent_animal_counts = opponent_animal_counts or {}
    best, best_score = None, -math.inf
    for animal, ad in ANIMALS.items():
        if ad["cost"] > cash - CASH_BUFFER:
            continue
        price = prices.get(ad["product"], 0)
        rate = ANIMAL_YIELD_PER_DAY[animal]
        net_per_day = rate * price - 1  # rough: ~1 wheat-equivalent feed cost/day
        if net_per_day <= 0:
            continue
        payback_days = ad["cost"] / net_per_day
        if payback_days > turns_remaining_days:
            continue
        opp_count = opponent_animal_counts.get(animal, 0)
        glut_discount = max(0.6, 1.0 - 0.1 * opp_count)
        score = net_per_day * glut_discount
        if score > best_score:
            best_score, best = score, animal
    return best


def agent(obs):
    try:
        return _agent_impl(obs)
    except Exception:
        # An unhandled exception on ANY turn (not just the initial
        # validation episode) marks the whole match ERROR, which is very
        # likely an instant loss on the ladder — losing 1 of 720 turns to
        # a bad edge case is infinitely better than losing the entire
        # match to a crash. Fall back to the safest possible no-op and
        # let the next turn's call try the real logic again (most bugs
        # are triggered by a specific transient board state, not a
        # permanent one).
        try:
            player = obs.get("player", 0)
            n_hands = len(obs.get("farms", [{}] * (player + 1))[player].get("hands", []))
        except Exception:
            n_hands = 0
        return {"farmer": ["PASS"], "hands": [["PASS"] for _ in range(n_hands)], "market": []}


def _agent_impl(obs):
    farms = obs.get("farms", [])
    player = obs.get("player", 0)
    if not farms or player >= len(farms):
        return {"farmer": ["PASS"], "hands": [], "market": []}

    farm = farms[player]
    private = obs.get("private", {}) or {}
    market = obs.get("market", {}) or {}
    day = obs.get("day", 0)
    board_size = len(farm["tiles"])

    prices = market.get("prices", {})
    seeds = private.get("seeds", {})
    shed = private.get("shed", {})
    inventories = private.get("inventories", [{}])
    cash = farm["money"]

    turns_remaining = obs.get("step_remaining", None)
    episode_steps = 720
    turns_remaining_days = max(1, (episode_steps - obs.get("step", 0)) // 24)

    tiles = farm["tiles"]
    opponent_crop_counts, opponent_animal_counts, opponent_soon_to_dump = opponent_supply_signals(farms, player, day)

    # ---------- units ----------
    units = [("farmer", tuple(farm["farmer"]), inventories[0] if inventories else {})]
    for i, hpos in enumerate(farm.get("hands", [])):
        inv = inventories[i + 1] if i + 1 < len(inventories) else {}
        units.append((f"hand{i}", tuple(hpos), inv))

    # ---------- job pool from board scan ----------
    # tiers: lower number = higher priority
    TIER_FEED = 0
    TIER_WATER = 1
    TIER_HARVEST_ANIMAL = 2
    TIER_HARVEST_CROP = 2
    TIER_PLACE_ANIMAL = 2   # capital already spent buying it; get it producing ASAP
    TIER_PICKUP_ANIMAL = 2
    TIER_CARE = 3
    TIER_BUILD_STRUCT = 3
    TIER_COLLECT_FERT = 4
    TIER_FERTILIZE = 5
    TIER_PICKUP_FERT = 5
    TIER_DIG = 6
    TIER_PLANT = 7

    jobs = []  # each: (tier, pos, action_list)

    # Always know which crop we'd *like* to be planting, whether or not we
    # currently hold seed for it — this is what drives BUY_SEED, not just
    # what to do with seed already in hand.
    plant_crop = best_crop(seeds, prices, cash, opponent_crop_counts)

    empty_tiles = []
    empty_structures = []  # (pos, kind)
    owned_animal_species = set()  # animals already alive on our farm
    live_plant_count = 0
    fertilizable_plants = []  # (pos, value_score) — growing plants worth fertilizing

    for y in range(board_size):
        row = tiles[y]
        for x in range(board_size):
            tile = row[x]
            pos = (x, y)
            if isinstance(tile, dict) and tile.get("kind") == "PLANT":
                live_plant_count += 1

    # A unit can water/harvest roughly one tile per turn plus travel time.
    # Planting more tiles than the farmer + hands can visit every single
    # day is actively harmful: unwatered plants become unrecoverable weeds
    # after 2 missed days, which torches the seed cost for nothing. Keep
    # concurrent plantings within what the current labor force can
    # sustain, and only plant more once some has been harvested/freed.
    plant_capacity = len(units) * SUSTAINABLE_TILES_PER_UNIT

    for y in range(board_size):
        row = tiles[y]
        for x in range(board_size):
            tile = row[x]
            pos = (x, y)
            if tile is None:
                empty_tiles.append(pos)
                if plant_crop and seeds.get(plant_crop, 0) > 0 and live_plant_count < plant_capacity:
                    jobs.append((TIER_PLANT, pos, ["PLANT", plant_crop]))
                    live_plant_count += 1  # reserve so we don't over-queue this turn
            elif tile == "LOCKED":
                continue
            elif isinstance(tile, dict):
                kind = tile.get("kind")
                if kind == "WEED":
                    jobs.append((TIER_DIG, pos, ["DIG"]))
                elif kind == "PLANT":
                    if not tile.get("watered_today"):
                        jobs.append((TIER_WATER, pos, ["WATER"]))
                    cd = CROPS.get(tile.get("crop"), {})
                    if cd.get("ongoing"):
                        # Ongoing crops (tomato/strawberry): collect every
                        # scheduled production promptly — held yield is
                        # capped, and prompt harvest doesn't destroy the
                        # plant.
                        if tile.get("yield_units", 0) > 0:
                            jobs.append((TIER_HARVEST_CROP, pos, ["HARVEST"]))
                    else:
                        # One-time crops (wheat/carrot/melon): HARVEST
                        # removes the plant and yield_units starts at 1
                        # immediately on planting, so harvesting too early
                        # torches almost the entire potential yield
                        # (up to max_yield at max_yield_day). Wait for
                        # full maturity before cashing out.
                        age = day - tile.get("planted_day", day)
                        if tile.get("yield_units", 0) > 0 and age >= cd.get("max_yield_day", 0):
                            jobs.append((TIER_HARVEST_CROP, pos, ["HARVEST"]))
                    # Fertilizing only helps while the plant can still gain
                    # from it: one-time crops stop benefiting once they've
                    # hit max_yield_day (yield is done growing), ongoing
                    # crops always benefit since every scheduled
                    # production can be doubled. Skip if already covered
                    # for today (fertilized_until_day >= day).
                    age = day - tile.get("planted_day", day)
                    still_growing = cd.get("ongoing") or age < cd.get("max_yield_day", 0)
                    already_covered = tile.get("fertilized_until_day", -1) >= day
                    if still_growing and not already_covered and cd:
                        value = CROP_YIELD_PER_DAY.get(tile.get("crop"), 0) * prices.get(tile.get("crop"), 0)
                        fertilizable_plants.append((pos, value))
                elif kind in ("COOP", "PASTURE"):
                    animal = tile.get("animal")
                    if animal:
                        owned_animal_species.add(animal)
                        if not tile.get("fed_today"):
                            jobs.append((TIER_FEED, pos, ["FEED"]))
                        else:
                            if tile.get("yield_units", 0) > 0:
                                jobs.append((TIER_HARVEST_ANIMAL, pos, ["HARVEST"]))
                        if not tile.get("cared_today"):
                            jobs.append((TIER_CARE, pos, ["CARE"]))
                        if tile.get("fertilizer_available"):
                            jobs.append((TIER_COLLECT_FERT, pos, ["COLLECT_FERTILIZER"]))
                    else:
                        empty_structures.append((pos, kind))

    # ---------- unified job pool: board jobs + carry-tasks ----------
    # Every job is (tier, kind, target, action, unit_lock):
    #   kind: "tile" -> target is (x,y); "shed" -> target is None, nearest
    #     shed tile is resolved per-unit at scoring/movement time.
    #   unit_lock: None -> any unit can take it; a unit name -> only that
    #     unit can (it's the one physically carrying the item).
    #
    # This used to be two separate systems: board jobs went through
    # tier-based scoring, but "carry" tasks (place a bought animal,
    # fertilize, go fetch something from the shed) were force-assigned to
    # a unit *before* that scoring ran. The bug that caused: a unit
    # carrying fertilizer would get sent off to fertilize a field even
    # while an animal was starving to death two tiles away, because the
    # fertilize task never had to compete against FEED for that unit's
    # turn. Unifying them means FEED (tier 0) always wins over FERTILIZE
    # (tier 5) for any unit, carrying or not.
    unified_jobs = [(tier, "tile", pos, action, None) for tier, pos, action in jobs]

    for name, pos, inv in units:
        carried_animal = next((s for s in ANIMALS if inv.get(s, 0) > 0), None)
        if carried_animal:
            needed_structure = ANIMALS[carried_animal]["structure"]
            matches = [p for p, k in empty_structures if k == needed_structure]
            if matches:
                target = min(matches, key=lambda p: manhattan(pos, p))
                unified_jobs.append((TIER_PLACE_ANIMAL, "tile", target, ["PLACE", carried_animal], name))
            elif empty_tiles:
                target = min(empty_tiles, key=lambda p: manhattan(pos, p))
                build_op = "BUILD_COOP" if needed_structure == "COOP" else "BUILD_PASTURE"
                unified_jobs.append((TIER_BUILD_STRUCT, "tile", target, [build_op], name))
        elif inv.get("FERTILIZER", 0) > 0 and fertilizable_plants:
            target, _ = max(fertilizable_plants, key=lambda pv: pv[1] - 0.05 * manhattan(pos, pv[0]))
            unified_jobs.append((TIER_FERTILIZE, "tile", target, ["FERTILIZE"], name))
            fertilizable_plants = [pv for pv in fertilizable_plants if pv[0] != target]

    # Fetch tasks: any unit not already carrying the relevant item can go
    # get one — these are generic (unit_lock=None) so they compete on the
    # same tier/distance basis as everything else, and simply won't be
    # picked by a unit that's needed more urgently elsewhere this turn.
    shed_animal = next((s for s in ANIMALS if shed.get(s, 0) > 0), None)
    if shed_animal:
        unified_jobs.append((TIER_PICKUP_ANIMAL, "shed", None, ["PICKUP", shed_animal, 1], None))

    FERTILIZER_RESERVE = 12
    if shed.get("FERTILIZER", 0) > 0 and fertilizable_plants:
        batch = min(shed["FERTILIZER"], len(fertilizable_plants), 5)
        unified_jobs.append((TIER_PICKUP_FERT, "shed", None, ["PICKUP", "FERTILIZER", batch], None))

    def resolve_target(unit_pos, kind, target):
        if kind == "shed":
            return min(shed_tiles(board_size), key=lambda s: manhattan(unit_pos, s))
        return target

    def job_distance(unit_pos, kind, target):
        if kind == "shed":
            return min(manhattan(unit_pos, s) for s in shed_tiles(board_size))
        return manhattan(unit_pos, target)

    # ---------- assign jobs to units ----------
    claimed = set()
    farmer_op = ["PASS"]
    hand_ops = []

    for name, pos, inv in units:
        best_idx, best_score, best_kind, best_target, best_action = None, -math.inf, None, None, None
        for idx, (tier, kind, target, action, unit_lock) in enumerate(unified_jobs):
            if idx in claimed:
                continue
            if unit_lock is not None and unit_lock != name:
                continue
            dist = job_distance(pos, kind, target)
            score = -tier * 1000 - dist
            if score > best_score:
                best_score = score
                best_idx, best_kind, best_target, best_action = idx, kind, target, action

        if best_idx is None:
            op = ["PASS"]
        else:
            claimed.add(best_idx)
            resolved = resolve_target(pos, best_kind, best_target)
            if pos == resolved:
                op = best_action
            else:
                direction = step_toward(pos, resolved)
                op = [direction] if direction else ["PASS"]

        if name == "farmer":
            farmer_op = op
        else:
            hand_ops.append(op)

    # ---------- market orders ----------
    market_orders = []
    MAX_ORDERS = 10

    # sell everything currently in the shed (spread across items; each
    # SELL order can carry the full quantity, orders are cheap here).
    # Only PRODUCTS are sellable — animals purchased but not yet placed
    # may also be sitting in the shed, and must NOT be swept up here.
    SELLABLE_PRODUCTS = {"WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON", "EGG", "MILK", "WOOL"}
    sellable = [(item, qty) for item, qty in shed.items() if item in SELLABLE_PRODUCTS and qty > 0]
    # Preempt the opponent's dump: if they have crops close to maturity
    # (or already-producing ongoing crops), that item's price is about to
    # fall from their selling — sell our own stock of it first, ahead of
    # the crash, instead of holding for a slightly better price that's
    # about to disappear.
    sellable.sort(key=lambda iq: (iq[0] not in opponent_soon_to_dump, -iq[1] * prices.get(iq[0], 0)))
    for item, qty in sellable:
        if len(market_orders) >= MAX_ORDERS - 2:  # keep room for buy/hire/land
            break
        market_orders.append(["SELL", item, qty])
    # fertilizer: keep a reserve for FERTILIZE use (see the carried-
    # fertilizer logic above); only sell genuine surplus beyond that.
    fert_in_shed = shed.get("FERTILIZER", 0)
    if fert_in_shed > FERTILIZER_RESERVE and len(market_orders) < MAX_ORDERS - 2:
        market_orders.append(["SELL", "FERTILIZER", fert_in_shed - FERTILIZER_RESERVE])

    # HIRE: real ladder data (~55k episodes analyzed) shows winning bots
    # run a crew of ~11-15, averaging ~9 hires/day sustained — a fixed
    # cap of 1-2/day (the old logic) was the single biggest throughput
    # bottleneck in this agent by a wide margin. Since hire cost is
    # Fibonacci per day and resets every day, so growing the crew is
    # cheap relative to the season's cash flow — hire aggressively every
    # day up to that target while affordable, spending multiple HIRE
    # orders in the same turn since the engine processes each one in
    # sequence rather than only the first.
    #
    # BUT: pace it against how much land is actually unlocked. A hand
    # with no tile to work is dead weight — the first version of this
    # fix hired straight to 12 on day 0 while still holding only 1
    # quadrant (25 tiles), burned nearly the whole starting bankroll on
    # wages before any crop had produced a cent, and the crew collapsed
    # a few days later when it couldn't afford to re-hire. Cap the
    # target to roughly what the currently-unlocked land can put to work
    # (SUSTAINABLE_TILES_PER_UNIT tiles/unit), and let it grow toward
    # TARGET_CREW as BUY_LAND unlocks more quadrants.
    quadrants_unlocked = len(farm.get("unlocked_quadrants", ["NW"]))
    max_useful_crew = max(3, quadrants_unlocked * 25 // SUSTAINABLE_TILES_PER_UNIT)
    effective_target_crew = min(TARGET_CREW, max_useful_crew)

    hires_today = farm.get("hires_today", 0)
    current_crew = len(farm.get("hands", []))
    projected_cash = cash
    while (current_crew < effective_target_crew and len(market_orders) < MAX_ORDERS
           and projected_cash - _fib(hires_today) >= CASH_BUFFER):
        market_orders.append(["HIRE"])
        projected_cash -= _fib(hires_today)
        hires_today += 1
        current_crew += 1

    # actively buy fertilizer when a high-value target justifies it: the
    # bonus is +1 unit/day for up to 3 days on a crop that's still in its
    # growth window, so buying pays off whenever ~3x the crop's per-unit
    # value comfortably covers the fertilizer's current price. For cheap
    # crops (wheat/carrot) this rarely clears; for melon/strawberry it
    # usually does.
    if fertilizable_plants and len(market_orders) < MAX_ORDERS:
        best_target_value = max(v for _, v in fertilizable_plants)
        fert_price = prices.get("FERTILIZER", 100)
        have_fert = shed.get("FERTILIZER", 0) + sum(iv.get("FERTILIZER", 0) for _, _, iv in units)
        needed = min(len(fertilizable_plants), 5) - have_fert
        if needed > 0 and best_target_value * 3 > fert_price * 1.5 and cash - fert_price * needed >= CASH_BUFFER:
            market_orders.append(["BUY_PRODUCT", "FERTILIZER", needed])

    # Keep enough seed on hand for the whole crew to stay busy, not just
    # a fixed tiny batch. A batch of 3 was calibrated for the old
    # small-crew version of this agent — with a crew of 9-12 and wheat's
    # 4-day cycle, buying only 3 at a time meant most of the crew had
    # nothing to plant and sat idle most of the day, which is exactly
    # why an earlier version of this fix kept oscillating near-broke
    # instead of compounding: the land and labor were there, the seed
    # supply wasn't.
    if plant_crop:
        have_seed = seeds.get(plant_crop, 0)
        seed_target = min(plant_capacity, SEED_TARGET_CAP)
        need = seed_target - have_seed
        if need > 0:
            seed_cost = CROPS[plant_crop]["seed"]
            affordable_qty = max(0, int((cash - CASH_BUFFER) // seed_cost)) if seed_cost > 0 else 0
            buy_qty = min(need, affordable_qty, 20)
            if buy_qty > 0 and len(market_orders) < MAX_ORDERS:
                market_orders.append(["BUY_SEED", plant_crop, buy_qty])

    # opportunistically buy one animal if it pays for itself before season end
    if len(market_orders) < MAX_ORDERS and sum(shed.values()) < 95:
        animal_choice = best_affordable_animal(prices, cash, turns_remaining_days, opponent_animal_counts)
        # Don't buy a second animal of a species we already own — check
        # everywhere an animal could be: already placed & alive on the
        # farm, sitting bought-but-unplaced in the shed, or being carried
        # by a unit en route to being placed. Missing the "already placed"
        # case here was the original bug: it kept re-buying a $400 cow
        # every ~7 turns because a placed, living, producing cow is
        # invisible to shed/inventory checks alone.
        already_owned = bool(animal_choice) and (
            animal_choice in owned_animal_species
            or shed.get(animal_choice, 0) > 0
            or any(inv.get(animal_choice, 0) > 0 for _, _, inv in units)
        )
        if animal_choice and not already_owned and day >= 2:
            hire_reserve = _fib_sum(effective_target_crew)
            if cash - ANIMALS[animal_choice]["cost"] - CASH_BUFFER - hire_reserve > 200:
                market_orders.append(["BUY_ANIMAL", animal_choice, 1])

    # Buy land whenever affordable: real ladder data shows first_land_day
    # of 4-7 is the norm among winners (win rate 0.49) vs day 8+ or never
    # (win rate 0.12-0.19). But a one-time purchase like land must not
    # crowd out tomorrow's recurring hire cost — an earlier version of
    # this fix bought land the moment it was marginally affordable and
    # then couldn't re-hire the crew the next day, which collapsed
    # production faster than the extra land could ever pay back. Keep a
    # reserve equal to what it costs to rebuild today's crew size before
    # letting a land purchase through.
    if len(market_orders) < MAX_ORDERS:
        n_extra_unlocked = len(farm.get("unlocked_quadrants", ["NW"])) - 1
        if 0 <= n_extra_unlocked < len(LAND_PRICES):
            land_cost = LAND_PRICES[n_extra_unlocked]
            operating_reserve = _fib_sum(effective_target_crew) + CASH_BUFFER
            # Require a full extra operating_reserve left over *after*
            # paying for land, not just a thin margin — a purchase that
            # only barely clears the hire budget still starves seed
            # buying the same turn, which stops production just as
            # surely as failing to re-hire does. Also never spend more
            # than a third of current cash on one land purchase: newly
            # bought land takes ~4 days (one wheat cycle) before it
            # contributes any revenue, so the purchase needs to survive
            # that gap without crowding out daily operating costs.
            if cash - land_cost - LAND_RESERVE_MULT * operating_reserve > 0 and cash >= LAND_CASH_MULT * land_cost:
                market_orders.append(["BUY_LAND"])

    return {"farmer": farmer_op, "hands": hand_ops, "market": market_orders}
