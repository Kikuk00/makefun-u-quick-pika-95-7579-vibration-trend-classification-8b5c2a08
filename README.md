[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Kikuk00/makefun-u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Kikuk00/makefun-u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Reads an irregularly sampled vibration series and classifies its trend
(`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`) with an onset time for genuine changes.

## Method (all in log10 amplitude)

1. Separate low "floor" readings logged during inactive periods from active
   readings (largest log gap, with time-structure tests).
2. Rules A/B: fewer than 15 active readings, or an active span under 14 days,
   means `insufficient_data`.
3. Flag isolated sensor glitches against their time neighbours (excluded from
   fits, kept for counting and timestamps).
4. Block medians over ~7-day windows average out daily/weekly cycles and
   noise; a sequential scan finds the first sustained departure from baseline.
5. The post-departure shape decides the label: returns toward baseline →
   `spike_recovery`; keeps climbing → `sustained_rise`; settles at a new
   plateau → `step_stable`.
6. Onset is refined by a two-level L1 split around the departure; a detected
   change must be confirmed (≥6 readings spanning ≥10 days before onset, ≥7
   spanning ≥14 days after), otherwise `insufficient_data`. Rule C (a short
   elevated tail at the very end) is also `insufficient_data`.
7. Otherwise `no_change`.

## Verification

Passes **8/8** public dev examples (label correct, onset within tolerance) in
well under the 1.2 s per-case time cap.

## How to run

```sh
python3 main.py
```

Reads a JSON line (`timestamps`, `values`) from a `.in` file in
`$MAKEFUN_INPUT_DIR` (default `/input`) and writes a JSON line (`label`,
`onset_time`) to the matching `.out` file in `$MAKEFUN_OUTPUT_DIR` (default
`/output`). Python 3.13, standard library only — no third-party packages.
Deterministic: the same answer on every run.
