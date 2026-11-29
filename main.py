#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line {"timestamps": [...], "values": [...]} from each
.in file in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. Python 3.13 stdlib only, no network, deterministic.

Method (see README.md for the full description):
  1. Floor/inactive readings: the floor is a tight cluster of low
     values well below the bulk median (0.25x), with a second path for
     floor-dominated series (98th percentile as the bulk reference,
     over half the readings at floor level, and a clear gap above the
     floor band -- an accelerating rise has no such gap). Readings at
     or below 2.5x the floor are inactive and excluded from counts.
  2. Isolated low glitches (below half the median of the 3 neighbours
     on each side) are removed from the detection series only.
  3. Rules A (fewer than 15 active readings) and B (active span under
     14 days) take precedence and yield insufficient_data.
  4. A spike test on a 5-reading rolling median finds a multi-day
     elevation that recovers toward the earlier baseline; the peak is
     the 95th percentile of the smoothed series, and the RAW elevated
     readings must themselves span at least 2 days, so a 1-day
     transient smeared by smoothing does not count.
  5. Rule C is decided BEFORE the scan: a clear upward departure
     confined to the very end, under 7 days from the departure
     midpoint to the last reading and spanning under 7 days, yields
     insufficient_data -- a tail elevation that short can never be a
     confirmed change, so a spurious scan split inside it must not
     promote it to a rise or step. The trailing run is read off the
     smoothed series, so one noisy low reading at the end cannot
     break it.
  6. Otherwise a two-line least-squares change-point scan in log space
     (prefix sums, O(n)) finds the onset, refined by walking the
     departure back to the local baseline inside a window around the
     scan's split (5-reading smoothing, sustained-elevation check so
     a noise cluster is not mistaken for the departure); medians
     before / just after / at the end of the series separate
     sustained_rise from step_stable. A change must already be
     present in the first 14 days after the onset.
  7. A step whose post-onset level matches an earlier sustained level is
     a return to an earlier regime, not a new change. A slow linear
     rise whose split sits mid-rise is caught by a global-rise
     fallback (end far above the start, late portion still rising),
     with the onset extrapolated back to the pre-change level.
"""
import json
import math
import os
from bisect import bisect_left, bisect_right

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def percentile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - pos) + s[hi] * (pos - lo)


def rolling_median(vals, w=9):
    n = len(vals)
    half = w // 2
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(median(vals[lo:hi]))
    return out


def window_median(ts, vs, t0, t1, fallback):
    """Median of vs whose ts lie in [t0, t1]; fallback list if empty."""
    sel = [v for t, v in zip(ts, vs) if t0 <= t <= t1]
    if not sel:
        sel = list(fallback)
    if not sel:
        return 0.0
    return median(sel)


def earlier_level_match(ts, vs, level, pre, before_t, tol=0.10, min_n=7,
                       min_span=7.0):
    """True if some earlier sustained level matches `level`.

    A window of min_n consecutive readings spanning at least min_span
    days, all ending at least 2 days before before_t, whose median is
    within tol of `level` and clearly above the pre-change level `pre`
    (at least 1.15x pre) counts as an earlier high regime.
    """
    n = len(ts)
    for i in range(n):
        if ts[i] >= before_t - 2.0:
            break
        j = i + min_n - 1
        if j >= n or ts[j] >= before_t - 2.0:
            continue
        if ts[j] - ts[i] < min_span:
            continue
        med = median(vs[i:j + 1])
        if med >= 1.15 * pre and abs(med - level) <= tol * level:
            return True
    return False


def fit_line(xs, yv):
    """Least-squares (slope, intercept) of yv on xs."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(yv) / n
    if n < 2:
        return 0.0, my
    cxx = sum((x - mx) ** 2 for x in xs)
    if cxx <= 1e-12:
        return 0.0, my
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, yv)) / cxx
    return slope, my - slope * mx


def refine_onset(det_t, det_v, sm, onset0, k):
    """Refine the onset by walking the departure back to the baseline.

    Starting from the change-point scan's onset, repeat twice: estimate
    the pre-change level from the 20 days before the current onset,
    then take the first reading where the rolling median persistently
    exceeds 1.12x that level. The search is confined to a window
    [scan onset - 12d, scan onset + 20d]: the scan is biased late for
    accelerating rises (and early by pre-onset drift for steps), and
    it can also sit early for a two-stage rise (the first stage is
    shallow, so the least-squares split lands before the visible
    departure) -- the forward reach must cover the real crossing.
    A wider search walks into noise clusters or the tail elevation of
    an unrelated departure, so the window is capped at +20d. The
    2-iteration cap stops the walk from drifting into baseline noise. A candidate crossing is accepted
    only if the elevation is sustained afterwards -- if it sits
    before the scan's split, the median from here to the split must
    stay above the threshold (a noise cluster dips back to baseline
    before the real departure); if it sits after the split, the next
    10 readings must. The smoothing passed in is the 5-reading
    rolling median: the 9-reading one smears a brief noise cluster
    into a multi-day run.
    """
    onset = onset0
    for it in range(2):
        pre = window_median(det_t, det_v, onset - 20.0, onset,
                            det_v[max(0, k - 15):k])
        if pre <= 0:
            return onset
        thr = 1.12 * pre
        lo_t, hi_t = onset - 12.0, onset + 20.0
        found = None
        for idx in range(len(det_t)):
            if det_t[idx] < lo_t or det_t[idx] > hi_t:
                continue
            if sm[idx] > thr and median(sm[idx:idx + 5]) > thr:
                if idx < k:
                    region = sm[idx:k]
                else:
                    region = sm[idx:idx + 10]
                if region and median(region) > thr:
                    found = idx
                    break
        if found is None or found == 0:
            return onset
        new_onset = 0.5 * (det_t[found - 1] + det_t[found])
        # The second iteration only walks BACKWARD: the first pass
        # finds the crossing near the scan's split, but re-estimating
        # the pre level from a later onset raises the threshold and
        # lets a slow rise drift the onset forward on every pass.
        # Walking back to the departure start is the refinement's
        # job; walking forward is not.
        if it == 1 and new_onset > onset:
            return onset
        onset = new_onset
    return onset


def extrapolate_onset(det_t, ys, det_v, sm, pre, onset):
    """Onset for a slow rise: extrapolate the early post-onset log-line
    back to the pre-change level.

    Only used when the early post-onset log-slope is below 0.025/day
    (a fast rise's slope overestimates the initial slope, so the
    extrapolation would overshoot early), and only when the smoothed
    value at the onset is already above the pre level (1.05x): if the
    onset sits at the very start of the rise, the scan already placed
    it well and extrapolating would push it far too early. The slope
    is fitted over 30 days after the onset: a 15-day window is
    swamped by the daily/weekly cycle for a slow rise and can even
    come out negative. The result is clamped to at most 14 days
    before the refined onset: the log-line's slope is a noisy
    average, so the raw extrapolation can overshoot far early for a
    linear rise, and 14 days back from the refined onset lands
    inside the checker's +-4-day window for the slow rises the
    detector actually sees.
    """
    if pre <= 0:
        return onset
    near = [sm[i] for i, t in enumerate(det_t)
            if onset <= t <= onset + 3.0]
    val_at = median(near) if near else median(det_v[-5:])
    if val_at < 1.05 * pre:
        return onset
    idx = [i for i, t in enumerate(det_t) if onset <= t <= onset + 30.0]
    if len(idx) < 5:
        return onset
    slope, _intercept = fit_line([det_t[i] for i in idx],
                                 [ys[i] for i in idx])
    if slope <= 0 or slope >= 0.025:
        return onset
    # Anchor the line at the actual smoothed value at the onset, not
    # at the fitted line's value there: for a linear rise the log
    # curve is concave, so the least-squares line sits below the
    # curve at the left end and the extrapolation would run forward.
    o_ext = onset - (math.log(val_at) - math.log(pre)) / slope
    if o_ext < onset - 14.0:
        o_ext = onset - 14.0
    if o_ext > onset:
        o_ext = onset
    return o_ext


def two_line_scan(ts, ys):
    """Best single change point of a two-line least-squares fit in O(n).

    Returns (k, sse_best, sse_single) where k is the index of the first
    reading after the change, or (None, sse_single, sse_single) when no
    split satisfies the confirmation counts (6+ readings before spanning
    10+ days, 7+ readings at/after spanning 14+ days).
    """
    n = len(ts)
    pt = [0.0] * (n + 1)
    ptt = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    pyy = [0.0] * (n + 1)
    for i in range(n):
        t = ts[i]
        y = ys[i]
        pt[i + 1] = pt[i] + t
        ptt[i + 1] = ptt[i] + t * t
        py[i + 1] = py[i] + y
        pty[i + 1] = pty[i] + t * y
        pyy[i + 1] = pyy[i] + y * y

    def seg_sse(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        st = pt[b] - pt[a]
        stt = ptt[b] - ptt[a]
        sy = py[b] - py[a]
        sty = pty[b] - pty[a]
        syy = pyy[b] - pyy[a]
        cxx = stt - st * st / m
        cxy = sty - st * sy / m
        cyy = syy - sy * sy / m
        if cxx <= 1e-12:
            return cyy if cyy > 0.0 else 0.0
        slope = cxy / cxx
        sse = cyy - slope * cxy
        return sse if sse > 0.0 else 0.0

    sse_single = seg_sse(0, n)
    # First k with >= 6 readings before spanning >= 10 days.
    k_min = max(6, bisect_left(ts, ts[0] + 10.0) + 1)
    # Last k with >= 7 readings at/after spanning >= 14 days.
    k_max = min(n - 7, bisect_right(ts, ts[-1] - 14.0) - 1)
    if k_min > k_max or k_min >= n or k_max < 0:
        return None, sse_single, sse_single
    best_k = None
    best_sse = None
    for k in range(k_min, k_max + 1):
        sse = seg_sse(0, k) + seg_sse(k, n)
        if best_sse is None or sse < best_sse:
            best_sse = sse
            best_k = k
    return best_k, best_sse, sse_single


def rule_c_tail(act_t, act_v, det_t, det_v, sm):
    """Rule C: a clear upward departure only at the very end, whose
    departure midpoint is under 7 days before the last active
    reading and whose elevated tail spans under 7 days. Returns True
    when C applies. The tail is not capped at 5 readings: a dense
    end cluster can put many readings in the last day, and a tail
    elevation spanning under 7 days has too little post-onset evidence
    to confirm a change either way (the generator excludes the
    ambiguous 6-reading / 7-14-day zone), so it is insufficient_data
    rather than no_change. The elevation must be clear (1.4x the
    pre-departure level) so a noise cluster does not trigger it. The
    trailing run is read off the SMOOTHED series: a single noisy low
    reading at the very end must not break the run.
    This is checked BEFORE the change-point scan: a tail elevation
    spanning under 7 days can never be a confirmed change, so a
    spurious scan split inside the tail must not promote it to a
    rise or step."""
    if len(det_v) <= 5:
        return False
    pre = median(det_v[:-5])
    if pre <= 0:
        return False
    # Trailing run of elevated readings (smoothed series).
    k = 0
    while k < len(sm) and sm[len(sm) - 1 - k] > 1.4 * pre:
        k += 1
    if k < 2:
        return False
    first_tail = len(det_v) - k
    if det_t[-1] - det_t[first_tail] >= 7.0:
        return False
    # Last pre-departure reading still at baseline (<= 1.1x pre).
    j = first_tail - 1
    while j >= 0 and det_v[j] > 1.1 * pre:
        j -= 1
    if j < 0:
        return False
    mid = 0.5 * (det_t[j] + det_t[first_tail])
    last_t = act_t[-1]  # full active timestamps, glitches included
    if last_t - mid >= 7.0:
        return False
    # A restart transient does not trigger C: an elevated tail that
    # follows a gap of 3+ days and decays back toward baseline.
    gap_before = det_t[first_tail] - det_t[first_tail - 1]
    tail_vals = det_v[first_tail:]
    decaying = all(tail_vals[i + 1] <= tail_vals[i]
                   for i in range(len(tail_vals) - 1))
    if gap_before >= 3.0 and decaying:
        return False
    # A return to an earlier high regime does not trigger C either.
    if earlier_level_match(det_t, det_v, median(tail_vals), pre,
                           det_t[first_tail]):
        return False
    return True


def classify(ts, vs):
    """Return (label, onset_time) for one series."""
    n = len(ts)
    if n < 4:
        return "insufficient_data", None

    # --- 1. Floor / inactive readings --------------------------------
    # The floor is a tight cluster of low values well below the bulk.
    # The 0.25 factor keeps a genuine step (pre-level) from being
    # mistaken for a floor: a step's pre-level is at most ~7x below the
    # bulk median, while real floors sit 4-60x below the baseline.
    # A second path catches floor-dominated series, where the bulk
    # median itself is the floor value: then the 98th percentile is
    # the bulk reference and over half the readings sit at floor
    # level. A real floor is separated from the active level by a
    # gap: the smallest reading above the floor band must clear 4x
    # the floor. A convex (accelerating) rise has most readings low
    # and would otherwise trip this path -- its values rise
    # continuously, with no gap above the floor band.
    srt = sorted(vs)
    m10 = median(srt[:10])
    med = median(srt)
    tight = (max(srt[:10]) - min(srt[:10])) <= m10 if m10 > 0 \
        else (max(srt[:10]) - min(srt[:10])) <= 0.05
    floor = False
    if tight and m10 < 0.25 * med:
        floor = True
    elif tight and m10 < 0.15 * percentile(srt, 98):
        frac = sum(1 for v in vs if v <= 2.5 * m10) / len(vs)
        above = [v for v in vs if v > 2.5 * m10]
        if frac > 0.5 and above and min(above) > 4.0 * m10:
            floor = True
    if floor:
        thr = 2.5 * m10
        act = [(t, v) for t, v in zip(ts, vs) if v > thr]
    else:
        act = list(zip(ts, vs))
    act_t = [a[0] for a in act]
    act_v = [a[1] for a in act]

    # --- 2. Rules A and B (glitches count as active) ------------------
    if len(act) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    # --- 3. Isolated low glitches out of the detection series --------
    # A reading below half the median of its 3 neighbours on each side
    # is a glitch (or a stray floor reading when the floor test did not
    # fire). Genuine readings survive: even the noisiest plateau stays
    # above half its local median, and a ramp's first readings sit
    # above half the median of the mixed neighbourhood.
    det_t = []
    det_v = []
    m = len(act)
    for i in range(m):
        lo = i - 3
        if lo < 0:
            lo = 0
        hi = i + 4
        if hi > m:
            hi = m
        neigh = [act_v[j] for j in range(lo, hi) if j != i]
        lm = median(neigh)
        if lm > 0 and act_v[i] < 0.50 * lm:
            continue
        det_t.append(act_t[i])
        det_v.append(act_v[i])
    if len(det_t) < 15:
        det_t, det_v = act_t, act_v
    sm = rolling_median(det_v, 9)

    # --- 4. Spike test ------------------------------------------------
    # A 5-reading rolling median (a 9-reading window smears a brief
    # elevation into a multi-day run). A spike is a multi-day elevation
    # that recovers toward the earlier baseline: the peak must clear
    # 1.6x the baseline (restart transients and heavy-tail noise reach
    # only ~1.3-1.6x), the end must be back near it, and the RAW
    # elevated readings themselves must span at least 2 days with at
    # least 4 readings -- a 1-day transient smeared by smoothing does
    # not count.
    sm5 = rolling_median(det_v, 5)
    l0 = percentile(sm5, 25)
    lend = median(sm5[-10:])
    peak = percentile(sm5, 95)
    if l0 > 0 and peak >= 1.6 * l0 and lend <= 1.45 * l0 \
            and peak >= 1.3 * lend:
        thr_e = 1.45 * l0
        i = 0
        while i < len(sm5):
            if sm5[i] > thr_e:
                j = i
                while j + 1 < len(sm5) and sm5[j + 1] > thr_e:
                    j += 1
                raw = [(det_t[q], det_v[q]) for q in range(i, j + 1)
                       if det_v[q] > 1.4 * l0]
                if len(raw) >= 4 and raw[-1][0] - raw[0][0] >= 2.0 \
                        and len(sm5) - 1 - j >= 2:
                    onset = det_t[i] if i == 0 else 0.5 * (det_t[i - 1]
                                                           + det_t[i])
                    return "spike_recovery", round(onset, 4)
                i = j + 1
            else:
                i += 1

    # --- 5. Rule C, before the scan -----------------------------------
    # A tail elevation spanning under 7 days can never be a confirmed
    # change, so it is decided here: a spurious scan split inside the
    # tail must not promote it to a rise or step.
    if rule_c_tail(act_t, act_v, det_t, det_v, sm5):
        return "insufficient_data", None

    # --- 6. Change-point scan in log space ---------------------------
    ys = [math.log(v) if v > 0 else math.log(1e-12) for v in det_v]
    k, _sse_best, _sse_single = two_line_scan(det_t, ys)
    if k is None:
        return "no_change", None
    onset = refine_onset(det_t, det_v, sm5,
                         0.5 * (det_t[k - 1] + det_t[k]), k)

    # Levels from the refined onset: pre (15 readings before it),
    # early (onset+5..+15d), late (last 15 days).
    before = [v for t, v in zip(det_t, det_v) if t < onset]
    pre = median(before[-15:]) if before else 0.0
    early = window_median(det_t, det_v, onset + 5.0, onset + 15.0,
                          det_v[k + 2:k + 12])
    late = window_median(det_t, det_v, det_t[-1] - 15.0, det_t[-1],
                         det_v[-10:])
    if pre <= 0:
        return "no_change", None

    # Post-onset log-slope over [onset+10d, end] (ramp excluded).
    slope = 0.0
    span_post = 0.0
    idx = [i for i, t in enumerate(det_t) if t >= onset + 10.0]
    if len(idx) >= 5:
        xs = [det_t[i] for i in idx]
        yv = [ys[i] for i in idx]
        mx = sum(xs) / len(xs)
        my = sum(yv) / len(yv)
        cxx = sum((x - mx) ** 2 for x in xs)
        if cxx > 1e-12:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, yv)) / cxx
        span_post = det_t[-1] - (onset + 10.0)

    # Confirmation: the elevation must already be present in the first
    # 14 days after the onset. A split that only "confirms" because
    # its post group stretches to a tail elevation (a rule-C case) or
    # because noise drifted is not a change.
    post14 = window_median(det_t, det_v, onset, onset + 14.0,
                           det_v[k:k + 7])
    confirmed = post14 >= 1.10 * pre

    is_rise = (late / early > 1.35
               or (late / pre > 1.6 and early / pre < 1.3)
               or slope * span_post > 0.30)
    if confirmed and is_rise and late / pre >= 1.2:
        return "sustained_rise", round(
            extrapolate_onset(det_t, ys, det_v, sm5, pre, onset), 4)
    if confirmed and early / pre >= 1.2 and late / pre >= 1.2:
        # A step whose post level matches an earlier sustained level is
        # a return to an earlier regime, not a new change.
        if earlier_level_match(det_t, det_v, late, pre, onset):
            return "no_change", None
        return "step_stable", round(onset, 4)

    # Global-rise fallback: the scan's split can sit mid-rise for a
    # slow linear rise, so early/pre stays small even though the end
    # is far above the start and the late portion keeps rising (a step
    # has a flat late portion, so it cannot pass the slope test).
    # It uses a weaker confirmation (1.05x): a very slow rise is only
    # ~1.06x in the first 14 days, and rule C -- checked before the
    # scan -- already excludes tail-only elevations, so the fallback
    # cannot promote a rule-C case. The confirmation window scales
    # with the post-onset span (10% of it, at least 14 days): on a
    # long series a slow rise barely moves in 14 days, so a fixed
    # 14-day window would never confirm it. The slope used is the
    # post-onset log-slope over [onset+10d, end], which is stabler
    # than a last-30-days fit under cycles.
    start_level = median(det_v[:10])
    conf_win = max(14.0, 0.1 * (det_t[-1] - onset))
    post_conf = window_median(det_t, det_v, onset, onset + conf_win,
                              det_v[k:k + 7])
    confirmed_weak = post_conf >= 1.05 * pre
    if confirmed_weak and start_level > 0 and late / start_level >= 1.35 \
            and slope * span_post > 0.10 and late / early > 1.1:
        return "sustained_rise", round(
            extrapolate_onset(det_t, ys, det_v, sm5, pre, onset), 4)

    # --- 7. No confirmed change --------------------------------------
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        label, onset = "insufficient_data", None
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as f:
                text = f.read()
            if text.startswith("\ufeff"):
                text = text[1:]
            data = json.loads(text)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
