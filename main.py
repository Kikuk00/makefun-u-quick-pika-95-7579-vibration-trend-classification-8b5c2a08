#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series (JSON: {"timestamps": [...],
"values": [...]}) from a .in file in MAKEFUN_INPUT_DIR (default /input) and
writes {"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Standard library only; deterministic; no network, no
state, no randomness.

Method (all in log10 amplitude, where multiplicative changes are additive):
  1. Separate low "floor" readings logged during inactive periods from
     active readings: the lowest large gap in the sorted log values, with
     time-structure tests (a low cluster is floor when active readings
     surround it in time, or when it is a leading/trailing cluster that is
     far below, very tight, and much sparser than the active readings).
  2. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, means insufficient_data (glitches still count as readings).
  3. Flag isolated sensor glitches against their time neighbours (they are
     excluded from fits but kept for counting and timestamps).
  4. Block medians over ~7-day windows average out daily/weekly cycles and
     noise.  A sequential scan compares each block with the level and
     variability of the blocks before it; the first sustained departure
     from that baseline is the change.  Its post-departure shape decides
     the label: returns toward baseline -> spike_recovery; keeps climbing
     -> sustained_rise; settles at a new plateau -> step_stable.
  5. Onset is refined from a running-median-smoothed series around the
     departure block by a two-level L1 split (pre-change level vs first
     post-change level); the onset is the midpoint of the two readings
     straddling the split.
  6. A detected change must be confirmed (>=6 readings spanning >=10 days
     before onset, >=7 spanning >=14 days after); otherwise the answer is
     insufficient_data.  With no confirmed change, rule C is checked: a
     clear upward departure of only 2-5 elevated readings at the very end,
     whose tail is shorter than 7 days, is also insufficient_data
     (a decaying restart transient, a return to an earlier high regime or
     a lone glitch never triggers it).
  7. Otherwise no_change.
"""

import json
import math
import os
import sys
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tunables (all in dex = log10 units) ---------------------------------
FLOOR_GAP = 0.30        # min log gap that can separate floor from active
FLOOR_GAP_LO = 0.15     # fallback gap (only when the low cluster overlaps
                        # the active readings in time)
LEAD_RATIO = 0.15       # leading/trailing low cluster must be <15% of active
LEAD_IQR = 0.10         # ... and tight in log space
LEAD_DENSITY = 0.7      # ... and sparser than the active readings
GLITCH_FLOOR = 0.20     # min log deviation for a glitch
GLITCH_K = 5.0          # ... or this many robust sigmas of the neighbours
MIN_DEPART = 0.05       # min departure (dex) above baseline to count
RISE_MIN = 0.12         # min late-vs-start climb (dex) for sustained_rise
RECOVERY_MIN = 0.5      # fraction of the peak recovered for spike_recovery
TAIL_MIN = 0.06         # min elevation (dex) for a rule-C tail reading
SPIKE_MIN_READINGS = 3  # a genuine spike needs this many elevated readings
SPIKE_MIN_DAYS = 2.0    # ... spanning this many days


def _pct(sorted_vals, q):
    """Quantile of an already sorted list (linear interpolation)."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _mad(vals, centre):
    if not vals:
        return 0.0
    return median([abs(x - centre) for x in vals])


def _log(v):
    return math.log10(v) if v > 0 else -12.0


# --- floor / active separation -------------------------------------------
def _floor_cut(lv):
    """Lowest index cut of the sorted log values at a large gap, or None."""
    n = len(lv)
    order = sorted(range(n), key=lambda i: lv[i])
    slog = [lv[i] for i in order]
    for gap_min in (FLOOR_GAP, FLOOR_GAP_LO):
        for i in range(n - 1):
            if i + 1 < 2 or n - (i + 1) < 2:
                continue
            if slog[i + 1] - slog[i] >= gap_min:
                return order, i, gap_min
    return None, None, None


def active_indices(t, lv):
    """Return indices of active readings (floor readings removed)."""
    n = len(t)
    order, cut, gap_min = _floor_cut(lv)
    if cut is None:
        return list(range(n))
    low = order[: cut + 1]
    low_set = set(low)
    high = [i for i in range(n) if i not in low_set]
    t_low = [t[i] for i in low]
    t_high = [t[i] for i in high]
    surrounded = min(t_high) < min(t_low) and max(t_high) > max(t_low)
    leading = max(t_low) < min(t_high)
    trailing = min(t_low) > max(t_high)
    if gap_min == FLOOR_GAP_LO and (leading or trailing):
        # a small gap plus a purely leading/trailing cluster is weak
        # evidence (it could be a step or the start of a rise)
        return list(range(n))
    if surrounded or (not leading and not trailing):
        return high
    if leading or trailing:
        med_low = median([10.0 ** lv[i] for i in low])
        med_high = median([10.0 ** lv[i] for i in high])
        slow = sorted(lv[i] for i in low)
        iqr = _pct(slow, 0.75) - _pct(slow, 0.25)
        span_low = max(t_low) - min(t_low)
        span_high = max(t_high) - min(t_high)
        dens_low = len(low) / span_low if span_low > 0 else float(len(low))
        dens_high = len(high) / span_high if span_high > 0 else float(len(high))
        if (
            med_low < LEAD_RATIO * med_high
            and iqr < LEAD_IQR
            and dens_low < LEAD_DENSITY * dens_high
        ):
            return high
    return list(range(n))


# --- glitch flagging -------------------------------------------------------
def flag_glitches(lv):
    """True = clean. A reading far from its time neighbours is a glitch,
    unless a neighbour on either side is deviated the same way (then it
    is part of a run -- a step, a ramp or a short departure -- not a lone
    glitch)."""
    n = len(lv)
    clean = [True] * n
    for i in range(n):
        neigh = [lv[j] for j in range(max(0, i - 3), min(n, i + 4)) if j != i]
        if len(neigh) < 2:
            continue
        med = median(neigh)
        mad = _mad(neigh, med)
        thr = max(GLITCH_FLOOR, GLITCH_K * 1.4826 * mad)
        dev = lv[i] - med
        if abs(dev) <= thr:
            continue
        concordant = False
        for j in (i - 1, i + 1):
            if 0 <= j < n:
                d2 = lv[j] - med
                if d2 * dev > 0 and abs(d2) > thr / 2.0:
                    concordant = True
                    break
        if not concordant:
            clean[i] = False
    return clean


# --- blocks ---------------------------------------------------------------
def build_blocks(ct, clv, width):
    """One block per non-empty ~width-day window (median log value, median
    time, count, MAD).  Thin windows are kept as their own block: merging
    a thin window into the next one can straddle a level change and poison
    the pre-change level.  Returns a list of dicts.
    """
    blocks = []
    n = len(ct)
    if n == 0:
        return blocks
    start = ct[0]
    i = 0
    while i < n:
        end = start + width
        vals = []
        times = []
        while i < n and ct[i] < end:
            vals.append(clv[i])
            times.append(ct[i])
            i += 1
        if vals:
            med = median(vals)
            blocks.append(
                {
                    "t": median(times),
                    "t_lo": min(times),
                    "t_hi": max(times),
                    "m": med,
                    "n": len(vals),
                    "mad": _mad(vals, med),
                }
            )
        start = end
    return blocks


# --- smoothing -------------------------------------------------------------
def running_median(ct, clv):
    """Centred running centre over nearby readings (time window +-4 days,
    at least 3 readings, at most 11): a trimmed mean, which averages out
    daily/weekly cycles (a median is unstable for a U-shaped cycle).
    The window is never widened beyond +-7 days: borrowing readings from
    further away would smear the level across a change point (for sparse
    series the smoothed value at the onset would be pulled to the
    post-change level by far-future readings).  With fewer than 3 readings
    nearby, the raw value is used unsmoothed.
    """
    n = len(ct)
    out = [0.0] * n
    for i in range(n):
        idx = [j for j in range(max(0, i - 6), min(n, i + 7)) if abs(ct[j] - ct[i]) <= 4.0]
        if len(idx) < 3:
            idx = [j for j in range(n) if abs(ct[j] - ct[i]) <= 7.0]
        if len(idx) < 3:
            idx = [i]
        if len(idx) > 11:
            idx = sorted(sorted(idx, key=lambda j: (abs(ct[j] - ct[i]), j))[:11])
        out[i] = median([clv[j] for j in idx])
    return out


# --- onset refinement ------------------------------------------------------
def refine_onset(ct, sm, j0, blocks, pre_level, post_level, centre=None, half=None, hi_cap=None):
    """Two-level L1 split of the smoothed series around departure block j0.

    The window spans blocks j0-1 .. j0+1, capped to +-3 block widths around
    the departure block's median time so a long inactive gap cannot pull
    in readings from far after the change.  `centre`/`half` optionally
    narrow the window further (used for short spikes, where recovery
    readings must not be inside the window); `hi_cap` caps the window's
    end (for a spike, the elevation run's end: recovery readings after it
    sit near the pre-change level and would drag the cheapest split to
    the window's end).  Onset is the midpoint of the two raw readings
    straddling the best split.
    """
    b = len(blocks)
    if b == 0 or not ct:
        return ct[0] if ct else 0.0
    width = blocks[1]["t"] - blocks[0]["t"] if b > 1 else 7.0
    ctr = blocks[j0]["t"] if centre is None else centre
    lo_t = blocks[max(0, j0 - 1)]["t_lo"] - width / 2.0
    hi_t = blocks[min(b - 1, j0 + 1)]["t_hi"] + width / 2.0
    lo_t = max(lo_t, ctr - 3.0 * width)
    hi_t = min(hi_t, ctr + 3.0 * width)
    if half is not None:
        lo_t = max(lo_t, ctr - half)
        hi_t = min(hi_t, ctr + half)
    if hi_cap is not None:
        hi_t = min(hi_t, hi_cap)
    lo_i = 0
    hi_i = len(ct) - 1
    while lo_i < len(ct) and ct[lo_i] < lo_t:
        lo_i += 1
    while hi_i >= 0 and ct[hi_i] > hi_t:
        hi_i -= 1
    if hi_i - lo_i < 1:
        lo_i, hi_i = 0, len(ct) - 1
    # two-level L1 split of the smoothed series (pre-change level vs first
    # post-change level).  A plain first-crossing of a small threshold is
    # not used: the baseline itself wanders by as much as the early rise,
    # so a crossing fires on the wander.
    if post_level <= pre_level:
        post_level = pre_level + MIN_DEPART
    span_n = hi_i - lo_i + 1
    pre_cost = [0.0] * (span_n + 1)
    post_cost = [0.0] * (span_n + 1)
    for k in range(lo_i, hi_i + 1):
        idx = k - lo_i
        pre_cost[idx + 1] = pre_cost[idx] + abs(sm[k] - pre_level)
        post_cost[idx + 1] = post_cost[idx] + abs(sm[k] - post_level)
    total_post = post_cost[span_n]
    best_s = None
    best_cost = None
    for s in range(lo_i + 1, hi_i + 1):
        cost = pre_cost[s - lo_i] + (total_post - post_cost[s - lo_i])
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_s = s
    if best_s is None:
        return ct[lo_i]
    return (ct[best_s - 1] + ct[best_s]) / 2.0


# --- rule C ---------------------------------------------------------------
def rule_c_insufficient(at, ct, clv, blocks, baseline, sigma_raw, sigma_block):
    """True when the tail alone forces insufficient_data (rule C)."""
    if not ct:
        return False
    e_raw = max(TAIL_MIN, 3.0 * sigma_raw)
    tail = []
    i = len(ct) - 1
    while i >= 0 and clv[i] > baseline + e_raw:
        tail.append(i)
        i -= 1
    tail.reverse()
    k = len(tail)
    if k < 2 or k > 5:
        return False
    # a decaying tail is a restart transient, not a departure
    if k >= 2 and clv[tail[-1]] < clv[tail[0]] - max(0.08, 2.0 * sigma_raw):
        return False
    tail_level = median([clv[x] for x in tail])
    # a return to an earlier high regime does not trigger C
    tol = max(TAIL_MIN, 2.0 * sigma_block)
    for blk in blocks:
        if blk["t"] >= ct[tail[0]]:
            continue
        if abs(blk["m"] - tail_level) < tol:
            for blk2 in blocks:
                if blk["t"] < blk2["t"] < ct[tail[0]] and blk2["m"] < tail_level - tol:
                    return False
            break
    t_first = ct[tail[0]]
    earlier = [x for x in at if x < t_first]
    if not earlier:
        return False
    t_pre = max(earlier)
    t_last = at[-1]
    d = t_last - (t_pre + t_first) / 2.0
    return d < 7.0


# --- main solver ------------------------------------------------------------
def solve(t, v):
    n = len(t)
    if n < 4:
        return ("insufficient_data", None)
    lv = [_log(x) for x in v]
    act = active_indices(t, lv)
    at = [t[i] for i in act]
    alv = [lv[i] for i in act]
    # rules A / B (glitches still count as active readings)
    if len(at) < 15:
        return ("insufficient_data", None)
    if at[-1] - at[0] < 14.0:
        return ("insufficient_data", None)

    clean = flag_glitches(alv)
    ct = [at[i] for i in range(len(at)) if clean[i]]
    clv = [alv[i] for i in range(len(at)) if clean[i]]
    if len(ct) < 10:  # glitch filter went too far; keep everything
        ct, clv = at, alv

    span = ct[-1] - ct[0]
    width = max(7.0, min(30.0, span / 25.0)) if span > 0 else 7.0
    blocks = build_blocks(ct, clv, width)
    # wide within-block spread means a large cycle: average it out with
    # wider blocks so the block medians stop wandering with the cycle
    _mads0 = [b["mad"] for b in blocks if b["mad"] > 0]
    if _mads0 and median(_mads0) > 0.06 and width < 14.0:
        blocks = build_blocks(ct, clv, 14.0)
    if len(blocks) < 4 and span > 0:
        blocks = build_blocks(ct, clv, span / 4.0)
    if not blocks:
        return ("no_change", None)

    block_mads = [b["mad"] for b in blocks if b["mad"] > 0]
    med_mad = median(block_mads) if block_mads else 0.0
    med_n = median([b["n"] for b in blocks]) or 1
    sigma_raw = 1.4826 * med_mad
    sigma_block = sigma_raw / math.sqrt(med_n) if med_n > 0 else sigma_raw
    if sigma_block <= 0:
        sigma_block = 0.005
    if sigma_raw <= 0:
        sigma_raw = 0.005

    # baseline: first 10 days, else the first 6 clean readings
    base_vals = [clv[i] for i in range(len(ct)) if ct[i] <= ct[0] + 10.0]
    if len(base_vals) < 4:
        base_vals = clv[:6]
    baseline = median(base_vals) if base_vals else median(clv)

    dp = max(MIN_DEPART, 2.5 * sigma_block)
    bcount = len(blocks)
    sm = running_median(ct, clv)
    late_ts = at[-1] - 0.2 * (at[-1] - at[0])

    label = None
    onset = None
    start_idx = 0
    while start_idx < bcount:
        # --- sequential scan: compare each block with the blocks before it
        j = None
        pre_level = baseline
        pre_scale = sigma_block
        for idx in range(max(2, start_idx), bcount):
            pre_ms = [blocks[k]["m"] for k in range(0, idx)]
            pl = median(pre_ms)
            ps = 1.4826 * _mad(pre_ms, pl) if len(pre_ms) >= 2 else sigma_block
            # floor at the global block noise: a few pre blocks can look
            # tighter than the series really is (cycle phase luck), and
            # then a cycle peak block looks like a departure
            ps = max(ps, sigma_block)
            if len(pre_ms) < 4:
                # with only a couple of pre blocks the MAD cannot estimate
                # the block-to-block variability (a cycle fluke block looks
                # like a departure); inflate it
                ps = max(ps, 2.0 * sigma_block)
            thresh = max(MIN_DEPART, 3.0 * ps)
            fwd = median([blocks[k]["m"] for k in range(idx, min(bcount, idx + 3))])
            if fwd > pl + thresh:
                # confirm with the NEXT window too: a genuine change stays
                # high, a cycle-phase fluctuation falls back down.  (Not
                # applied to the single-block rule below: a short spike
                # is one block and its next window is back at baseline.)
                nxt = [blocks[k]["m"] for k in range(idx + 1, min(bcount, idx + 4))]
                if len(nxt) >= 2 and median(nxt) <= pl + thresh:
                    continue
                j, pre_level, pre_scale = idx, pl, ps
                break
            # single-block rule (for a short spike, whose forward median
            # is diluted by the baseline blocks after it): needs a larger
            # margin, since one block alone is weak evidence
            if blocks[idx]["n"] >= 3 and blocks[idx]["m"] > pl + max(2.0 * thresh, 0.12):
                j, pre_level, pre_scale = idx, pl, ps
                break
        if j is None:
            break
        # walk back over contiguous blocks that are at all elevated, so the
        # onset window starts at the first sign of the departure
        walk = max(0.03, 0.5 * pre_scale)
        j0 = j
        while j0 > 0 and blocks[j0 - 1]["m"] > pre_level + walk:
            j0 -= 1
        # post-departure shape
        late_ms = [b["m"] for b in blocks if b["t"] >= late_ts]
        late = median(late_ms) if late_ms else blocks[-1]["m"]
        peak = max(b["m"] for b in blocks[j0:])
        post_blocks = [b["m"] for b in blocks[j0:] if b["m"] > pre_level + dp]
        start_level = median(post_blocks[:2]) if post_blocks else peak
        peak_above = peak - pre_level
        if peak_above <= 0:
            start_idx = j + 1
            continue
        recovery = (peak - late) / peak_above
        peak_idx = max(range(j0, bcount), key=lambda k: blocks[k]["m"])
        peak_t = blocks[peak_idx]["t"]

        # elevation run: consecutive clean readings clearly above the
        # pre-change level, at least half the peak's height (so noise and
        # cycle peaks cannot stretch the run).  Take the run that holds
        # the peak block's median time.
        run_thr = pre_level + max(dp, 0.5 * peak_above)
        runs = []
        cur = []
        for k in range(len(ct)):
            if clv[k] > run_thr:
                cur.append(k)
            else:
                if cur:
                    runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        best_run = []
        for r in runs:
            if ct[r[0]] <= peak_t <= ct[r[-1]]:
                best_run = r
                break
        if not best_run and runs:
            over = [r for r in runs if ct[r[-1]] >= blocks[peak_idx]["t_lo"] and ct[r[0]] <= blocks[peak_idx]["t_hi"]]
            if over:
                best_run = max(over, key=len)
        run_readings = len(best_run)
        run_days = ct[best_run[-1]] - ct[best_run[0]] if best_run else 0.0
        run_after_gap = False
        if best_run:
            first = best_run[0]
            run_after_gap = first > 0 and ct[first] - ct[first - 1] >= 7.0

        is_spike = False
        if recovery > RECOVERY_MIN and peak_above > dp:
            if run_readings >= SPIKE_MIN_READINGS and run_days >= SPIKE_MIN_DAYS:
                if not (run_after_gap and run_days < 7.0):
                    is_spike = True
        if is_spike:
            label = "spike_recovery"
        else:
            # still climbing through the end (rise) or settled (step)?
            # Compare the middle of the clearly post-change period with
            # its end, using only blocks already above the pre-change
            # level: a ramp-step is flat after its ramp, a rise keeps
            # climbing.
            post_ms = [b["m"] for b in blocks[j0:] if b["m"] > pre_level + dp]
            if len(post_ms) >= 4:
                mid_ms = post_ms[len(post_ms) // 3 : 2 * len(post_ms) // 3] or post_ms[
                    len(post_ms) // 2 : len(post_ms) // 2 + 1
                ]
                climb = median(post_ms[-2:]) - median(mid_ms)
            else:
                climb = late - start_level
            if climb > max(0.04, 2.0 * sigma_block):
                label = "sustained_rise"
            else:
                label = "step_stable"

        if label != "spike_recovery":
            # a lasting change needs its late level clearly above the
            # pre-change level, or it is just baseline wander
            if late <= pre_level + dp:
                start_idx = j + 1
                label = None
                continue
            # recurring operating levels: the series returns to baseline
            # mid-way and rises again, or the post level already appeared
            # before the departure -> not a lasting change.
            veto = False
            for idx2 in range(j0 + 1, bcount):
                if blocks[idx2]["t"] >= late_ts:
                    break
                if abs(blocks[idx2]["m"] - pre_level) < dp:
                    if idx2 + 1 < bcount and abs(blocks[idx2 + 1]["m"] - pre_level) < dp:
                        veto = True
                        break
            if not veto:
                for idx2 in range(0, j0):
                    if abs(blocks[idx2]["m"] - late) < dp:
                        others = [
                            b2
                            for b2 in range(0, j0)
                            if b2 != idx2 and abs(blocks[b2]["m"] - late) < dp
                        ]
                        if others:
                            veto = True
                            break
            if veto:
                start_idx = j + 1
                label = None
                continue
            # global check: the last 15% of the series must sit clearly
            # above the first 15% (raw readings, not block medians, so a
            # daily cycle cannot fake a lasting change)
            span_t = ct[-1] - ct[0]
            early = [clv[k] for k in range(len(ct)) if ct[k] <= ct[0] + 0.15 * span_t]
            late_r = [clv[k] for k in range(len(ct)) if ct[k] >= ct[-1] - 0.15 * span_t]
            if (
                len(early) >= 3
                and len(late_r) >= 3
                and median(late_r) <= median(early) + dp
            ):
                start_idx = j + 1
                label = None
                continue

        # levels for the onset split: the local pre-change level (median
        # of the two blocks just before the departure block -- the level
        # the series sat at right before onset, which for a wandering
        # baseline differs from the scan's global pre level), and the
        # level just after onset (see below).
        pre_split = median([b["m"] for b in blocks[max(0, j0 - 2) : j0]]) if j0 > 0 else pre_level
        post_split = median(post_blocks[:2]) if len(post_blocks) >= 2 else (post_blocks[0] if post_blocks else peak)
        above_idx = [
            k
            for k in range(len(ct))
            if blocks[j0]["t_lo"] <= ct[k] <= blocks[j0]["t_hi"]
            and sm[k] > pre_level + dp
        ]
        above = [sm[k] for k in above_idx]
        # the level just after onset is the median of the first two
        # elevated readings in the departure block, when they mark a
        # sustained elevation: either at least half the block is elevated
        # (onset early in the block), or the first two elevated readings
        # are consecutive and the next two readings stay elevated (a
        # slow-starting rise whose departure block is mostly pre-change)
        use_above = False
        if len(above) >= 2 and len(above) * 2 >= blocks[j0]["n"]:
            use_above = True
        elif len(above_idx) >= 2 and above_idx[1] == above_idx[0] + 1:
            nxt2 = [above_idx[1] + 1, above_idx[1] + 2]
            if all(k < len(ct) and sm[k] > pre_level + dp for k in nxt2):
                use_above = True
        if use_above:
            post_split = min(median(above[:2]), post_split)
        # for a spike, cap the split window at the elevation run's end so
        # recovery readings (near the pre-change level) cannot drag the
        # cheapest split to the window's end
        hi_cap = None
        if label == "spike_recovery" and best_run:
            width = blocks[1]["t"] - blocks[0]["t"] if len(blocks) > 1 else 7.0
            hi_cap = ct[best_run[-1]] + width / 2.0
        onset = refine_onset(ct, sm, j0, blocks, pre_split, post_split, hi_cap=hi_cap)
        break

    if label is None:
        # short spike too brief for the block scan: an excursion of the
        # smoothed series above the baseline that then recovers.  The
        # excursion must clear the cycle scale (2x the raw within-block
        # spread), not just a fixed 0.12 dex, or a daily cycle's smoothed
        # peaks look like a spike.
        base = median(clv[: max(3, len(clv) // 5)])
        thr = base + max(0.12, 3.0 * sigma_block, 2.0 * sigma_raw)
        runs = []
        cur = []
        for k in range(len(ct)):
            if sm[k] > thr:
                cur.append(k)
            else:
                if cur:
                    runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            if len(run) < SPIKE_MIN_READINGS:
                continue
            run_days = ct[run[-1]] - ct[run[0]]
            if run_days < SPIKE_MIN_DAYS:
                continue
            peak_sm = max(sm[k] for k in run)
            if peak_sm - base < max(0.15, 3.0 * sigma_block, 2.0 * sigma_raw):
                continue
            # recovery: at least 3 later readings back near baseline
            after = [sm[k] for k in range(run[-1] + 1, len(ct))]
            if sum(1 for x in after if x <= base + dp) < 3:
                continue
            # not a restart transient: starts after a >=7-day gap and
            # lasts <7 days
            if run[0] > 0 and ct[run[0]] - ct[run[0] - 1] >= 7.0 and run_days < 7.0:
                continue
            j0s = 0
            for bi, b in enumerate(blocks):
                if b["t_lo"] <= ct[run[0]] <= b["t_hi"]:
                    j0s = bi
                    break
            else:
                j0s = min(range(len(blocks)), key=lambda bi: abs(blocks[bi]["t"] - ct[run[0]]))
            onset = refine_onset(ct, sm, j0s, blocks, base, peak_sm, centre=ct[run[0]], half=7.0)
            label = "spike_recovery"
            break

    if label is not None:
        # confirmation: >=6 readings spanning >=10 days before onset,
        # >=7 spanning >=14 days at/after onset (all active readings)
        pre = [x for x in at if x < onset]
        post = [x for x in at if x >= onset]
        pre_ok = len(pre) >= 6 and len(pre) > 1 and pre[-1] - pre[0] >= 10.0
        post_ok = len(post) >= 7 and len(post) > 1 and post[-1] - post[0] >= 14.0
        if pre_ok and post_ok:
            onset = min(max(onset, t[0]), t[-1])
            return (label, round(onset, 4))
        return ("insufficient_data", None)

    # no confirmed change: rule C, else no_change
    if rule_c_insufficient(at, ct, clv, blocks, baseline, sigma_raw, sigma_block):
        return ("insufficient_data", None)
    return ("no_change", None)


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_files = []
    if os.path.isdir(in_dir):
        in_files = sorted(
            os.path.join(in_dir, f) for f in os.listdir(in_dir) if f.endswith(".in")
        )
        if not in_files:
            in_files = sorted(
                os.path.join(in_dir, f)
                for f in os.listdir(in_dir)
                if os.path.isfile(os.path.join(in_dir, f))
            )
    for path in argv[1:]:
        if path.endswith(".in") and os.path.isfile(path):
            in_files.append(path)
    if not in_files:
        sys.stderr.write("no input file found in %s\n" % in_dir)
        return 1
    os.makedirs(out_dir, exist_ok=True)
    for path in in_files:
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ts = data["timestamps"]
        vs = data["values"]
        label, onset = solve(ts, vs)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
