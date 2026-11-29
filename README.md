# Vibration Trend Classification and Onset Estimation

[![bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/vjmunggahari-ui/vibration-trend-classification-ono10/rank.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/vjmunggahari-ui/vibration-trend-classification-ono10/reward.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

`main.py` (Python 3.13, standard library only, no network) reads one JSON
line `{"timestamps": [...], "values": [...]}` from each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`). Output is deterministic: two
runs write the same bytes. A 30,000-point series runs in ~0.8 s, inside
the 1.2 s per-case cap.

## Method

1. **Inactive (floor) readings.** The floor is a tight cluster of low
   values well below the bulk (median of the 10 smallest values under
   0.25x the bulk median). A second path catches floor-dominated series
   where the bulk median itself is the floor: the 98th percentile is the
   bulk reference, over half the readings sit at floor level, and the
   smallest reading above the floor band clears 4x the floor (a gap an
   accelerating rise does not have, so it is not mistaken for a floor).
   Readings at or below 2.5x the floor are inactive and excluded from
   all counts. Rules A (fewer than 15 active readings) and B (active
   span under 14 days) then take precedence and yield
   `insufficient_data`. Glitches count as active for A/B (they are
   timestamps in an active period).
2. **Isolated glitches.** A reading below half the median of its 3
   neighbours on each side is removed from the detection series only
   (the active series keeps it, so rules A/B/C use full timestamps).
   Genuine readings survive: even the noisiest plateau stays above
   half its local median, and a ramp's first readings sit above half
   the median of the mixed neighbourhood.
3. **Rule C, before the scan.** A clear upward departure confined to
   the very end -- under 7 days from the departure midpoint to the last
   reading and spanning under 7 days -- yields `insufficient_data`. It
   is decided before the change-point scan, because a tail elevation
   that short can never be a confirmed change and a spurious scan split
   inside it must not promote it to a rise or step. The trailing run is
   read off the 5-reading rolling median, so one noisy low reading at
   the end cannot break it, and the elevation must be clear (1.4x the
   pre-departure level). A restart transient (elevated tail after a
   3+ day gap that decays back) and a return to an earlier high regime
   do not trigger C.
4. **Spike test.** On a 5-reading rolling median (a 9-reading window
   smears a brief elevation into a multi-day run): the peak (95th
   percentile) must clear 1.6x the baseline (25th percentile), the end
   must be back near it (median of the last 10 readings under 1.45x),
   and the RAW elevated readings themselves must span at least 2 days
   with at least 4 readings -- a 1-day transient smeared by smoothing
   does not count. Onset is the start of the elevated run.
5. **Change-point scan.** A two-line least-squares fit in log space
   (prefix sums, O(n)) finds the onset, subject to the confirmation
   counts (6+ readings before spanning 10+ days, 7+ at/after spanning
   14+ days). The onset is refined by walking the departure back to
   the local baseline inside [scan - 12d, scan + 20d]: the first
   reading where the 5-reading rolling median persistently exceeds
   1.12x the pre-change level, accepted only if the elevation is
   sustained afterwards (a noise cluster dips back to baseline before
   the real departure). The second refinement pass only walks
   backward: re-estimating the pre level from a later onset raises the
   threshold and lets a slow rise drift the onset forward on every
   pass.
6. **Rise vs step.** Medians before the onset (15 readings), just after
   it (onset+5..+15d) and at the end (last 15 days) separate the two.
   A change must already be present in the first 14 days after the
   onset (median there at least 1.10x pre), which rejects spurious
   splits that only "confirm" because the post group stretches to a
   tail elevation. `sustained_rise` when the end keeps climbing above
   the early post-onset level or the post-onset log-slope keeps adding
   up; `step_stable` when the early and late levels both sit at least
   1.2x pre and the late portion is flat. A step whose post level
   matches an earlier sustained level is a return to an earlier regime
   (`no_change`), not a new change.
7. **Slow rises.** Two fallbacks cover rises whose scan split sits
   mid-rise. (a) A global-rise fallback: end far above the start
   (late/start at least 1.35x), the late portion still rising (total
   post-onset log-change over 0.10), and a weak confirmation (median
   over the first max(14d, 10% of the post-onset span) at least 1.05x
   pre -- on a long series a slow rise barely moves in 14 days). (b)
   Onset extrapolation: for a slow rise the refined onset sits late,
   so the early post-onset log-line (fitted over 30 days, which
   averages out the daily/weekly cycle) is extrapolated back to the
   pre-change level, anchored at the actual smoothed value at the
   onset, clamped to at most 14 days before the refined onset. It is
   skipped for fast rises (log-slope at least 0.025/day) and when the
   onset already sits at the start of the rise (smoothed value under
   1.05x pre).

## Results

### Dev examples (house checker, 8/8)

| case | expected | got | onset (ref) |
| ---- | -------- | --- | ----------- |
| dev-1 | sustained_rise 42.0869 | sustained_rise 41.2722 | within bracket |
| dev-2 | no_change | no_change | — |
| dev-3 | insufficient_data | insufficient_data | — |
| dev-4 | step_stable 74.088 | step_stable 73.9627 | within bracket |
| dev-5 | no_change | no_change | — |
| dev-6 | step_stable 50.9925 | step_stable 49.2 | within bracket |
| dev-7 | spike_recovery 38.9931 | spike_recovery 38.7081 | within bracket |
| dev-8 | no_change | no_change | — |

All 8 pass the reference checker (exit 0). The onset is inside the
checker's ±4-day window around the bracket of adjacent active readings
for every change case.

### Synthetic validation (own generator, 3 seeds × 24 cases)

Each suite mimics the dev set's structure: floor blocks, isolated
glitches, gaps of days to weeks, daily cycles, heavy-tail and correlated
noise, restart transients, operating-level shifts, dense end clusters.
24 cases per seed: 4 rises (linear, accelerating, two-stage, slowing),
4 steps (abrupt, across a gap, ramp, overshoot), 3 spikes (full,
partial, across a gap), 6 no-change (flat, drift, gap-level, transient,
dip, return, cycle), 4 insufficient-data (rule A, rule B, rule C with
3 tail readings, rule C with 5), 1 late step, 1 small rise, 1 cycle.

| seed | score | misses |
| ---- | ----- | ------ |
| 20261129 | 24/24 | — |
| 20261130 | 22/24 | two-stage rise onset 10 days early (extrapolation overshoot when the inter-stage plateau drags the fitted slope down); logistic slowing rise called a step (its mid-phase looks like a step and its onset is flat for ~15 days, so it is not identifiable to ±4 days) |
| 20261131 | 21/24 | accelerating rise onset 5.4 days late; logistic slowing rise called a step; small slow rise called a step (scan split lands 31 days late, where the post-onset segment looks like a plateau) |

Total 67/72 (93%), label correct in 70/72. The misses are all
onset/label edge cases on gradual rises (logistic, two-stage, very slow
linear); every step, spike, no-change and insufficient-data case passes
in all three seeds.

### Scale and determinism

- A 30,000-point, 3,650-day series (3x slow rise + 2% floor readings)
  is labelled `sustained_rise` in ~0.8 s (cap 1.2 s).
- Every dev case run twice writes byte-identical outputs.
- Grader-like verify (read-only copy, run as user `nobody`,
  `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` set): 9 cases (8 dev +
  the 30,000-point case) in 0.82–0.90 s, byte-identical across two runs,
  all 8 dev cases passing the house checker.
