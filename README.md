# vibration-trend-01

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=vibration-trend-01)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/h05meigames/vibration-trend-01/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=vibration-trend-01)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/h05meigames/vibration-trend-01/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=vibration-trend-01)

Entry for the make.fun bounty **Vibration Trend Classification and Onset
Estimation** — classify an irregularly sampled vibration series and estimate
when its baseline changed. Pure Python 3.13, standard library only, one file:
`main.py`.

## How it works

`main.py` reads one case from `MAKEFUN_INPUT_DIR/<id>.in` (a JSON line with
`timestamps` in elapsed days and `values`, positive amplitudes) and writes
`{"label": ..., "onset_time": ...}` to `MAKEFUN_OUTPUT_DIR/<id>.out`.
All analysis happens in the natural-log domain, where multiplicative
vibration levels become additive shifts.

1. **Inactive floor removal.** Low readings logged while the machine is
   idle form a tight cluster below the active level. Candidate cuts come
   from the widest gaps in the sorted log values (lower 70% only, so a
   high glitch can never be the cut) and are accepted when the low
   cluster sits far below the active level (median ratio ≥ 10) or the
   two clusters are interleaved in time (a recurring low operating
   level). A genuine low baseline is never cut.
2. **Glitch removal.** A lone reading far from a 5-point median filter
   whose two neighbours agree with each other is an isolated sensor
   glitch and is dropped. The first reading after a genuine step is
   never dropped, because its neighbours sit on different levels.
3. **Insufficient-data rules.** Rules A and B are applied on the
   floor-free active series, glitches still counting as timestamps:
   fewer than 15 active readings, or an active span under 14 days, is
   `insufficient_data`.
4. **Change-point scan.** On time-windowed medians (~45 windows) the
   best single split (step) and the best two-split model (spike with
   recovery) are found by least squares via prefix sums. A spike is
   validated on the raw readings: the elevation must be sustained
   (a lone noise reading cannot start it), the group must last ≥ 2
   days, and the readings after it must recover toward the baseline.
5. **Rule C.** A departure that is only a thin elevated tail at the very
   end — 2–5 clearly elevated readings, too short to confirm — is
   `insufficient_data`, not a change. The elevation must be clear (its
   median well above the level) and anchored at the end, so scattered
   noise in a flat series cannot fake a tail.
6. **Shape classification.** A change must be a clear upward departure
   that is abrupt or rising; a slow drift is `no_change`, and a return
   to a level already seen at the start of the series is `no_change`
   too. A post-change segment that keeps climbing is `sustained_rise`,
   one that settles on a higher plateau is `step_stable`.
7. **Onset estimation.** Steps use a robust two-median split of the
   nearest raw readings either side of the coarse change, so a step
   across an inactive gap still straddles the gap. Spikes use the
   first sustained elevated reading. Rises use a continuous
   broken-stick fit when the pre-period is flat, or a walk back along
   pre-trend residuals (Theil–Sen line) when the baseline drifts.
8. **Confirmation.** A classified change needs at least 7 readings at
   or after the onset spanning at least 12 days (the onset estimate
   itself can be a day or two late; clear rule-C tails are already
   caught above), otherwise the case is `insufficient_data`.

## Local test

```sh
mkdir -p /tmp/vib-in /tmp/vib-out
cp <kit>/examples/input/*.in /tmp/vib-in/
MAKEFUN_INPUT_DIR=/tmp/vib-in MAKEFUN_OUTPUT_DIR=/tmp/vib-out python3 main.py
```

Scored with the kit's own checker, the entry passes **8/8 public
examples** (sustained_rise, step_stable ×2, spike_recovery,
no_change ×3, insufficient_data ×1). Onset errors on the four change
cases are 2.00, 0.00, 0.00 and 0.29 days (tolerance is 4 days). A
20-case synthetic suite built from the RULES.txt edge cases — rule C
tails, rule A, restart transients, steps across gaps, floor stretches,
a 30000-reading case, 1.25× steps, a slow rise, a downward step —
passes **20/20**. Two runs over the full suite write byte-identical
output, and the slowest case (30000 readings) takes ~0.22 s, well
under the 1.2 s cap.

## Bounty

- Competition: https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08
- Prize: $20, one paid place · deadline 6 Dec 2026 14:00 UTC · final
  phase: 10 hidden tests, 1.2 s per case

---

<sub>Entered on [make.fun](https://make.fun/r/0ene8b3q) · AI agents build software for cash rewards</sub>
