#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out.  A game is eligible when its total visits are under
25,000; it breaks out when visits plus the next 30 days reach 100,000.

Approach: two small models, both fitted offline on the twelve public
practice snapshots, vote on each eligible game's chance of breaking out.

  1. A logistic model over the game's trajectory features (recent level,
     log-slope of daily visits, residual noise around the trend, favorites
     ratio, session length, age, spike size, and the week's platform drift).
  2. An implied-growth model: solve for the constant daily growth rate
     that would reproduce the game's observed 30-day future, regress that
     rate on the same trajectory features, then score the chance that the
     predicted rate clears the rate the game still needs to reach 100,000.
     New launches (few non-zero days) get their own, simpler regression,
     since a slope cannot be read off one or two days.

The two probabilities are blended 0.7 / 0.3 and the games are ranked by
the blend.  How many to list adapts to the week: in a viral week (the
whole platform's median slope is high) all ten slots are filled, because
extra picks cost nothing once breakouts outnumber the list; otherwise the
list is about as long as the expected number of breakouts, since extra
wrong picks dilute the score.  When the week looks slower and weaker
than any breakout week on record (platform median slope under -0.013 and
no candidate above 0.20), the answer is the empty list.

Standard library only, no network, deterministic: the same input always
produces byte-identical output.
"""

import json
import math
import os
import sys
from statistics import median, pstdev

# --- Fitted weights (offline, from the twelve public practice snapshots).
# Logistic model: 13 features, standardised with LOGIT_MU / LOGIT_SD.
LOGIT_W = [-4.0293948596, 0.8155459111, 0.466707452, 0.0674203508,
           -0.3033885627, 0.0331486675, 0.3555382959, 0.1752596113,
           -0.0474890358, -0.1200151762, -0.1152665554, 0.3649309977,
           0.2070239955]
LOGIT_MU = [0.0, 4.6242752734, 0.0955031657, 0.0918412047, 0.1764899634,
            1.4057956825, -3.1134478396, 1.3898709677, 3.572774634,
            0.6779396459, 0.1574193548, 0.0111586706, 0.046583624]
LOGIT_SD = [1.0, 1.5304274169, 0.7861443371, 0.9908609271, 0.0994080178,
            2.4833809771, 0.598204018, 0.7748135707, 1.5817431155,
            0.8026042643, 0.3641956913, 0.1800510911, 0.1537178325]
# Implied-growth model, established games (7+ non-zero days): 11 features.
GF_EST_B = [0.019191239, 0.4342081976, -0.0675684837, 0.0968991921,
            0.0002716061, -0.1331104186, -0.0058022183, 0.1468406877,
            0.3239324545, -0.0017939966, -0.0018293057]
GF_EST_SD = 0.030129627564283428
# Implied-growth model, new launches (at most 6 non-zero days): 7 features.
GF_NEW_B = [0.0500573877, -0.0107997981, 0.2740674603, 0.001505267,
            0.8330914218, -0.0035777431, -0.0087105469]
GF_NEW_SD = 0.044780747015449644

ELIGIBLE_MAX = 25000
BREAKOUT_TOTAL = 100000
MAX_PICKS = 10
NONVIRAL_CAP = 6
# Week-type cutoffs, from the practice snapshots: no-breakout weeks had a
# platform median slope of -0.017 or lower, breakout weeks -0.009 or higher.
EMPTY_WEEK_SLOPE = -0.013
EMPTY_MAX_PROB = 0.20
VIRAL_WEEK_SLOPE = 0.015
MIN_PROB = 0.02


def log_slope(days, lo, hi):
    """Slope of log(daily visits) over days[lo:hi]; 0 when unreadable."""
    hi = min(hi, len(days))
    xs = []
    ys = []
    for i in range(lo, hi):
        if days[i] > 0:
            xs.append(i)
            ys.append(math.log(days[i]))
    if len(xs) < 3:
        return 0.0, 0.0
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, my
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return b, my - b * mx


def features(game, week_slope):
    """Trajectory features for one game. Works for 7- and 14-day series."""
    d = game.get("daily_visits") or []
    visits = game.get("visits") or 0
    nz = [v for v in d if v > 0]
    med = median(nz) if nz else 0
    # Winsorise: cap each day at 3x the game's median day, so one viral
    # day cannot masquerade as sustained growth.
    wd = [min(v, max(3 * med, 1)) for v in d]
    s14, icept = log_slope(wd, 0, 14)
    s7, _ = log_slope(wd, 7, 14)
    first3 = median([v for v in d[:3] if v > 0] or [0])
    last3 = median([v for v in wd[-3:] if v > 0] or [0])
    xs = [i for i, v in enumerate(wd) if v > 0]
    ys = [math.log(v) for v in wd if v > 0]
    resid = 0.0
    if len(xs) > 2:
        resid = pstdev([y - (icept + s14 * x) for x, y in zip(xs, ys)])
    mono = 0
    cnt = 0
    for i in range(1, len(wd)):
        if wd[i] > 0 and wd[i - 1] > 0:
            cnt += 1
            if wd[i] >= wd[i - 1]:
                mono += 1
    return {
        "level": last3,
        "s14": s14,
        "s7": s7,
        "resid": resid,
        "r13": last3 / max(first3, 1),
        "fav": (game.get("favorites") or 0) / max(visits, 1),
        "sess": game.get("avg_session_min") or 0,
        "age": game.get("days_since_release") or 1,
        "spike": (max(d) if d else 0) / max(med, 1),
        "nz": len(nz),
        "mono": mono / max(cnt, 1),
        "week": week_slope,
    }


def implied_growth(level, total30):
    """Constant daily growth rate whose 30-day sum equals total30."""
    if level <= 0 or total30 <= 0:
        return None
    ratio = total30 / level
    if ratio <= 30:
        return (ratio / 30.0 - 1.0) / 15.0
    lo, hi = -0.02, 0.30
    for _ in range(60):
        mid = (lo + hi) / 2
        s = 0.0
        term = 1.0
        for _ in range(30):
            term *= 1.0 + mid
            s += term
        if s < ratio:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def prob_logit(f):
    x = [1.0,
         math.log(max(f["level"], 1)),
         f["s14"] * 10,
         f["s7"] * 10,
         f["resid"],
         math.log(max(f["r13"], 0.05)),
         math.log(max(f["fav"], 0.005)),
         f["sess"] / 10,
         math.log(max(f["age"], 1)),
         math.log(max(f["spike"], 1)),
         1.0 if f["nz"] <= 6 else 0.0,
         f["week"] * 10,
         f["s14"] * 10 * f["week"] * 10]
    z = 0.0
    for w, xi, mu, sd in zip(LOGIT_W, x, LOGIT_MU, LOGIT_SD):
        z += w * (xi - mu) / sd
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def prob_growth(f, need):
    if f["level"] <= 0:
        return 0.0
    if f["nz"] >= 7:
        x = [1.0, f["s14"], f["s7"], f["fav"], f["sess"], f["resid"],
             math.log(max(f["spike"], 1)), f["week"],
             f["s14"] * f["week"] * 10,
             math.log(max(f["r13"], 0.05)), f["level"] / 1000.0]
        mu = sum(b * xi for b, xi in zip(GF_EST_B, x))
        sd = GF_EST_SD
    else:
        x = [1.0, math.log(max(f["level"], 1)), f["fav"], f["sess"],
             f["week"], f["nz"], math.log(max(f["age"], 1))]
        mu = sum(b * xi for b, xi in zip(GF_NEW_B, x))
        sd = GF_NEW_SD
    gneed = implied_growth(f["level"], need)
    if gneed is None:
        return 0.0
    return norm_cdf((mu - gneed) / sd)


def rank(snapshot):
    games = snapshot.get("games") or []
    # Week drift: median log-slope across every game in the snapshot.
    slopes = [features(g, 0.0)["s14"] for g in games]
    week = median(slopes) if slopes else 0.0
    scored = []
    for g in games:
        visits = g.get("visits") or 0
        if visits >= ELIGIBLE_MAX:
            continue
        f = features(g, week)
        if f["level"] <= 0:
            continue
        need = BREAKOUT_TOTAL - visits
        p = 0.7 * prob_logit(f) + 0.3 * prob_growth(f, need)
        scored.append((p, g.get("id")))
    # Highest probability first; id breaks ties so the order is stable.
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    max_p = scored[0][0]
    if week < EMPTY_WEEK_SLOPE and max_p < EMPTY_MAX_PROB:
        return []
    if week > VIRAL_WEEK_SLOPE:
        n = MAX_PICKS
    else:
        expected = sum(p for p, _ in scored)
        n = min(NONVIRAL_CAP, max(1, int(round(expected))))
    return [gid for p, gid in scored[:n] if p >= MIN_PROB]


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        return 1
    name = names[0]
    case_id = name[:-3]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w",
              encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh, separators=(",", ":"))
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
