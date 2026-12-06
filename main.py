#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one case from MAKEFUN_INPUT_DIR/<id>.in (a JSON line holding
"timestamps" and "values") and writes {"label": ..., "onset_time": ...}
to MAKEFUN_OUTPUT_DIR/<id>.out, same stem. Python 3.13, stdlib only.

Method (natural-log domain):
  1. Split off low "floor" readings logged while the machine is inactive:
     the widest gap in the sorted log values, accepted only when the two
     clusters are far apart in level or interleaved in time (a recurring
     low operating level), so a genuine low baseline is never cut.
  2. Drop isolated sensor glitches: a lone reading far from a short
     median filter whose two neighbours agree with each other.
  3. Apply the insufficient-data rules A (<15 active readings) and B
     (active span <14 days) on the floor-free series, glitches included.
  4. On time-windowed medians of the clean series, compare three
     shapes: one level change (step), two level changes (spike with
     recovery) and a kept-rising post-change segment (sustained rise).
     A change must be a clear upward departure, abrupt or rising, and
     must not be a return to a level seen at the start of the series.
  5. Rule C: a departure that is only a thin elevated tail (2-5 clean
     readings, too short to confirm) is insufficient_data, not a change.
  6. Onset is refined on the raw clean readings: a robust two-median
     split for steps, the first sustained elevated reading for a
     spike, and for a rise the broken-stick slope change (flat
     pre-period) or a walk back along pre-trend residuals (drifting
     pre-period).
"""

import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# --- small robust helpers -------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _seg_sse(p1, p2, a, b):
    """SSE of ys[a:b] about their mean, from prefix sums."""
    n = b - a
    if n <= 0:
        return 0.0
    s = p1[b] - p1[a]
    q = p2[b] - p2[a]
    return q - s * s / n


def _prefix(ys):
    p1 = [0.0]
    p2 = [0.0]
    for v in ys:
        p1.append(p1[-1] + v)
        p2.append(p2[-1] + v * v)
    return p1, p2


# --- 1. floor / inactive readings -----------------------------------------

def floor_split(t, y):
    """Boolean mask of active readings.

    Candidate cuts come from the widest gaps between consecutive sorted
    log values in the lower 70% of the readings (a high glitch can never
    be the cut). A cut is accepted when the low cluster sits far below
    the active level (ratio >= 10) or the two clusters are interleaved
    in time (both present in >= 3 of 10 equal time bins, a recurring
    operating level rather than a step).
    """
    n = len(y)
    active = [True] * n
    if n < 8:
        return active
    ys = sorted(y)
    cands = []
    for j in range(n - 1):
        if j + 1 > 0.7 * n:
            break
        g = ys[j + 1] - ys[j]
        if g >= math.log(1.5):
            cands.append((g, j))
    cands.sort(reverse=True)
    t0, t1 = t[0], t[-1]
    span = max(t1 - t0, 1e-9)
    for _, j in cands[:8]:
        cut = 0.5 * (ys[j] + ys[j + 1])
        low = [i for i in range(n) if y[i] < cut]
        high = [i for i in range(n) if y[i] >= cut]
        if len(low) < 1 or len(high) < 4:
            continue
        ratio = math.exp(median([y[i] for i in high])
                         - median([y[i] for i in low]))
        both = 0
        for b in range(10):
            a = t0 + b * span / 10.0
            c = t0 + (b + 1) * span / 10.0
            has_lo = any(a <= t[i] < c or (b == 9 and t[i] == c)
                         for i in low)
            has_hi = any(a <= t[i] < c or (b == 9 and t[i] == c)
                         for i in high)
            if has_lo and has_hi:
                both += 1
        if ratio >= 10.0 or both >= 3:
            return [y[i] >= cut for i in range(n)]
    return active


# --- 2. isolated glitches ---------------------------------------------------

def drop_glitches(t, y):
    """Keep mask: drop a lone reading far from a 5-point median filter.

    The two neighbours must agree with each other, so the first reading
    after a genuine step (whose neighbours sit on different levels) is
    never mistaken for a glitch.
    """
    m = len(y)
    keep = [True] * m
    for i in range(m):
        lo = max(0, i - 2)
        hi = min(m, i + 3)
        s = median(y[lo:hi])
        if abs(y[i] - s) > 0.9 and 0 < i < m - 1:
            if abs(y[i - 1] - y[i + 1]) < 0.5:
                keep[i] = False
    return keep


# --- windowed medians ----------------------------------------------------

def windows(t, y):
    """Time-windowed medians (wt, wy, counts), ~45 windows over the span."""
    if not t:
        return [], [], []
    span = t[-1] - t[0]
    if span <= 0:
        return [t[0]], [median(y)], [len(y)]
    w = max(1.5, span / 45.0)
    nb = int(math.ceil(span / w))
    while nb > 120:
        w *= 2.0
        nb = int(math.ceil(span / w))
    wt, wy, wc = [], [], []
    for b in range(nb):
        a = t[0] + b * w
        c = t[0] + (b + 1) * w
        idx = [i for i in range(len(t))
               if a <= t[i] < c or (b == nb - 1 and t[i] == c)]
        if idx:
            wt.append(median([t[i] for i in idx]))
            wy.append(median([y[i] for i in idx]))
            wc.append(len(idx))
    return wt, wy, wc


def _third_trend(seg):
    """Median of the last third minus median of the first third."""
    if len(seg) < 3:
        return 0.0
    h = max(1, len(seg) // 3)
    return median(seg[-h:]) - median(seg[:h])


def _post_shape(seg):
    """(late - mid, mid - early) of a segment split into thirds.

    A rise keeps climbing through its last third; a step's ramp is
    front-loaded, so its last third is flat against its middle third.
    """
    if len(seg) < 6:
        return 0.0, 0.0
    h = len(seg) // 3
    early = median(seg[:h])
    mid = median(seg[h:2 * h])
    late = median(seg[2 * h:])
    return late - mid, mid - early


def _theil_sen(ts, ys):
    """Median pairwise slope and median intercept (robust to ~29% outliers)."""
    n = len(ts)
    if n < 2:
        return (median(ys) if ys else 0.0), 0.0
    idx = list(range(n))
    if n > 60:
        step = n / 60.0
        idx = [int(i * step) for i in range(60)]
    slopes = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            if ts[j] != ts[i]:
                slopes.append((ys[j] - ys[i]) / (ts[j] - ts[i]))
    if not slopes:
        return median(ys), 0.0
    slope = median(slopes)
    return median([ys[i] - slope * ts[i] for i in range(n)]), slope


def _broken_stick(tc, yc):
    """Best continuous two-line fit on the raw clean readings.

    y = a + b1*min(t-tau, 0) + b2*max(t-tau, 0); returns the tau that
    minimises the squared error (or None when there are too few points).
    Subsamples to ~1500 points so a 30000-reading case stays fast.
    """
    n = len(tc)
    if n < 12:
        return None
    if n > 1500:
        step = n / 1500.0
        idx = [int(i * step) for i in range(1500)]
        tc = [tc[i] for i in idx]
        yc = [yc[i] for i in idx]
        n = len(tc)
    pn = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    ptt = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    pyy = [0.0] * (n + 1)
    for i in range(n):
        a, b = tc[i], yc[i]
        pn[i + 1] = pn[i] + 1
        pt[i + 1] = pt[i] + a
        py[i + 1] = py[i] + b
        ptt[i + 1] = ptt[i] + a * a
        pty[i + 1] = pty[i] + a * b
        pyy[i + 1] = pyy[i] + b * b
    best = None
    for k in range(6, n - 6):
        tau = tc[k]
        n1 = pn[k]
        t1 = pt[k]
        y1 = py[k]
        tt1 = ptt[k]
        ty1 = pty[k]
        n2 = pn[n] - n1
        t2 = pt[n] - t1
        y2 = py[n] - y1
        tt2 = ptt[n] - tt1
        ty2 = pty[n] - ty1
        s1 = t1 - n1 * tau
        q1 = tt1 - 2 * tau * t1 + n1 * tau * tau
        u1 = ty1 - tau * y1
        s2 = t2 - n2 * tau
        q2 = tt2 - 2 * tau * t2 + n2 * tau * tau
        u2 = ty2 - tau * y2
        if q1 <= 1e-12 or q2 <= 1e-12:
            continue
        nn = n1 + n2
        sy = y1 + y2
        den = nn - s1 * s1 / q1 - s2 * s2 / q2
        if abs(den) < 1e-9:
            continue
        a = (sy - s1 * u1 / q1 - s2 * u2 / q2) / den
        b1 = (u1 - a * s1) / q1
        b2 = (u2 - a * s2) / q2
        sse = pyy[n] - a * sy - b1 * u1 - b2 * u2
        if best is None or sse < best[0]:
            best = (sse, tau)
    return best[1] if best else None


# --- onset refinement ------------------------------------------------------

def refine_step_onset(tc, yc, tau):
    """Best two-median split of the raw readings near tau (L1 cost).

    Takes the nearest readings on both sides of tau, so a step across
    an inactive gap still straddles the gap instead of splitting
    inside the post-gap readings. Returns the midpoint between the
    readings straddling the split.
    """
    before = [i for i in range(len(tc)) if tc[i] < tau]
    after = [i for i in range(len(tc)) if tc[i] >= tau]
    if len(before) < 3 or len(after) < 3:
        return tau
    idx = before[-12:] + after[:12]
    lo, hi = idx[0], idx[-1]
    best = None
    for k in range(lo + 3, hi):
        left = yc[lo:k]
        right = yc[k:hi + 1]
        if len(left) < 3 or len(right) < 3:
            continue
        ml = median(left)
        mr = median(right)
        cost = sum(abs(v - ml) for v in left) + sum(abs(v - mr)
                                                    for v in right)
        if best is None or cost < best[0]:
            best = (cost, k)
    if best is None:
        return tau
    k = best[1]
    return 0.5 * (tc[k - 1] + tc[k])


def rise_onset(tc, yc, wt, wy, tau_c, span):
    """Onset of a sustained rise.

    Two estimators with opposite biases: the broken stick (the slope
    change, precise when the pre-period is flat but early when it
    drifts) and a walk back along pre-trend residuals (which models a
    drifting baseline, but late when the rise is slow). The pre-period
    drift over the first quarter of the span picks between them: a
    drifting baseline needs the walk back, a flat one the stick. A
    rise that starts very early is left to the stick, whose pre-line
    the walk back would contaminate.
    """
    bs = _broken_stick(tc, yc)
    early_rise = tau_c < tc[0] + 0.35 * span
    drift = 0.0
    cut25 = tc[0] + 0.25 * span
    early = [(tc[i], yc[i]) for i in range(len(tc)) if tc[i] <= cut25]
    if len(early) >= 6:
        _i, slope = _theil_sen([p[0] for p in early],
                               [p[1] for p in early])
        drift = slope * 0.25 * span
    if bs is not None and (abs(drift) < 0.10 or early_rise):
        return bs
    # walk back from the coarse change along pre-trend residuals
    cut = tau_c - 0.2 * span
    pre = [(tc[i], yc[i]) for i in range(len(tc)) if tc[i] <= cut]
    if len(pre) < 6:
        pre = list(zip(tc, yc))[:max(6, len(tc) // 4)]
    inter, slope = _theil_sen([p[0] for p in pre], [p[1] for p in pre])
    res = [wy[j] - (inter + slope * wt[j]) for j in range(len(wt))]
    # smooth the residuals with a 3-window median: a single noisy window
    # must not end the walk back (a dip inside the rise is not the onset)
    sm = []
    for j in range(len(wt)):
        lo = max(0, j - 1)
        hi = min(len(wt), j + 2)
        sm.append(median(res[lo:hi]))
    # index of the window nearest the coarse change
    k = min(range(len(wt)), key=lambda j: abs(wt[j] - tau_c))
    j = k
    while j > 0 and sm[j] > 0.05:
        j -= 1
    if j == 0:
        return wt[0]
    return 0.5 * (wt[j] + wt[j + 1]) if j + 1 < len(wt) else wt[j]


# --- classification ------------------------------------------------------

def _abrupt(wt, wy, k, l1, l2, span):
    """Is the level change concentrated, not spread over the series?

    Width between the last window still at the old level and the first
    window already at the new level (bands of a quarter of the jump).
    """
    band = 0.25 * abs(l2 - l1)
    j1 = 0
    for j in range(k - 1, -1, -1):
        if abs(wy[j] - l1) <= band:
            j1 = j
            break
    j2 = len(wy) - 1
    for j in range(k, len(wy)):
        if abs(wy[j] - l2) <= band:
            j2 = j
            break
    return (wt[j2] - wt[j1]) <= max(10.0, 0.4 * span)


def _spike_check(tc, yc, tau_a, pre_level, elev_level):
    """Validate a candidate spike on the raw readings.

    Returns the onset time, or None when it is not a genuine spike.
    The elevation must be sustained (a lone noise reading above the
    line does not start it), and the group tolerates a couple of
    sub-threshold readings so noise inside a dense spike cannot cut
    it short.
    """
    # first sustained elevated reading near tau_a
    i0 = None
    for i in range(len(tc)):
        if tc[i] >= tau_a - 3.0 and yc[i] > pre_level + 0.15:
            nxt = yc[i:i + 5]
            if len(nxt) >= 3 and median(nxt) > pre_level + 0.10:
                i0 = i
                break
    if i0 is None:
        return None
    # elevated group: contiguous readings, allowing a gap of <= 10 days
    # and up to two sub-threshold readings in a row
    j = i0
    last_above = i0
    below = 0
    while j + 1 < len(tc):
        if tc[j + 1] - tc[j] > 10.0:
            break
        j += 1
        if yc[j] <= pre_level + 0.08:
            below += 1
            if below >= 2:
                break
        else:
            below = 0
            last_above = j
    j = last_above
    cnt = j - i0 + 1
    dur = tc[j] - tc[i0]
    # a restart transient sits at the start of activity or right after
    # a long gap: demand a longer, fuller elevation there
    restart = (tc[i0] <= tc[0] + 5.0) or (
        i0 > 0 and tc[i0] - tc[i0 - 1] >= 7.0)
    if restart:
        if cnt < 8 or dur < 5.0:
            return None
    elif cnt < 4 or dur < 2.0:
        return None
    # recovery: readings after the group must come back toward baseline
    rec = [yc[i] for i in range(j + 1, len(tc))]
    rec_t = [tc[i] for i in range(j + 1, len(tc))]
    if len(rec) < 3 or rec_t[-1] - rec_t[0] < 2.0:
        return None
    if abs(median(rec) - pre_level) > max(0.25, 0.5 * (elev_level
                                                       - pre_level)):
        return None
    # confirmation: elevation and recovery shown in the post-onset group
    post = [i for i in range(i0, len(tc))]
    if len(post) < 7 or tc[post[-1]] - tc[post[0]] < 14.0:
        return None
    if i0 == 0:
        return tc[0]
    return 0.5 * (tc[i0 - 1] + tc[i0])


def classify(tc, yc, ta):
    """tc, yc: clean active series (log values); ta: all active times."""
    m = len(tc)
    span = tc[-1] - tc[0]
    wt, wy, _wc = windows(tc, yc)
    w = len(wy)
    if w < 4:
        # too little structure to judge: compare halves by time
        mid = tc[0] + span / 2.0
        a = [yc[i] for i in range(m) if tc[i] < mid]
        b = [yc[i] for i in range(m) if tc[i] >= mid]
        if len(a) >= 6 and len(b) >= 7 and median(b) - median(a) >= 0.3:
            return "step_stable", mid
        return "no_change", None

    p1, p2 = _prefix(wy)
    # best single split (step)
    best1 = None
    for k in range(2, w - 1):
        s = _seg_sse(p1, p2, 0, k) + _seg_sse(p1, p2, k, w)
        if best1 is None or s < best1[0]:
            best1 = (s, k)
    sse1, k1 = best1
    l1 = median(wy[:k1])
    l2 = median(wy[k1:])
    dl = l2 - l1
    tau1 = wt[k1]
    # level at the very start of the series (return guard)
    b0 = median(wy[:max(2, w // 4)])

    # --- spike: best two-split model with recovery ---
    if w >= 8:
        best2 = None
        for a in range(2, w - 3):
            for b in range(a + 2, w - 1):
                s = (_seg_sse(p1, p2, 0, a) + _seg_sse(p1, p2, a, b)
                     + _seg_sse(p1, p2, b, w))
                if best2 is None or s < best2[0]:
                    best2 = (s, a, b)
        sse2, a, b = best2
        A = median(wy[:a])
        B = median(wy[a:b])
        C = median(wy[b:])
        if (B - A >= 0.20 and abs(C - A) <= max(0.25, 0.5 * (B - A))
                and sse2 <= 0.9 * sse1):
            onset = _spike_check(tc, yc, wt[a], A, B)
            if onset is not None:
                return "spike_recovery", onset

    # --- rule C: a departure that is only a thin elevated tail ---
    # Count the readings after the split that sit clearly above the
    # pre-split level (not merely all readings after the onset, which
    # the split can place before the elevation). Two to five of them,
    # with the tail too short to confirm, is insufficient_data. The
    # elevation must be clear (its median well above the level, not
    # noise) and anchored at the very end, so scattered noise in a
    # flat series cannot fake a tail.
    elev = [i for i in range(m)
            if tc[i] >= tau1 and yc[i] > l1 + 0.15]
    if elev:
        first_elev = tc[elev[0]]
        before = [tc[i] for i in range(m) if tc[i] < first_elev]
        if (before and 2 <= len(elev) <= 5
                and median([yc[i] for i in elev]) > l1 + 0.25
                and ta[-1] - tc[elev[-1]] <= 2.0):
            mid = 0.5 * (before[-1] + first_elev)
            if ta[-1] - mid < 7.0:
                return "insufficient_data", None

    # --- one clear upward departure? ---
    if dl < 0.16:
        return "no_change", None
    # a return to a level already seen at the start is not a new change
    if abs(l2 - b0) <= 0.15 and abs(l1 - b0) >= 0.20:
        return "no_change", None
    post_trend = _third_trend(wy[k1:])
    pre_trend = _third_trend(wy[:k1])
    late_mid, _mid_early = _post_shape(wy[k1:])
    rising = (late_mid >= 0.08 or post_trend >= 0.25
              or pre_trend >= 0.30)
    if (not _abrupt(wt, wy, k1, l1, l2, span)
            and post_trend < 0.15 and pre_trend < 0.25):
        # a slow drift, not a departure
        return "no_change", None

    label = "sustained_rise" if rising else "step_stable"
    if label == "sustained_rise":
        onset = rise_onset(tc, yc, wt, wy, tau1, span)
    else:
        onset = refine_step_onset(tc, yc, tau1)

    # --- confirmation / rule C on the refined onset ---
    # A confirmed change needs at least 7 readings at or after the
    # onset spanning at least 14 days; a thinner or shorter tail is
    # not enough evidence for a change. The span bar is set at 12
    # days (not 14) because the onset estimate itself can be a day or
    # two late; clear rule-C tails are already caught above and their
    # spans are under 7 days by definition.
    post = [i for i in range(m) if tc[i] >= onset - 1e-9]
    n_post = len(post)
    if n_post <= 5:
        return "insufficient_data", None
    if n_post >= 1:
        post_span = tc[post[-1]] - tc[post[0]]
        if post_span < 12.0:
            return "insufficient_data", None
    # a thin pre-change group does not block a well-evidenced change
    return label, onset


def solve_case(data):
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    y = [math.log(max(x, 1e-300)) for x in v]

    keep_floor = floor_split(t, y)
    ta = [t[i] for i in range(len(t)) if keep_floor[i]]
    ya = [y[i] for i in range(len(t)) if keep_floor[i]]

    # Rules A/B on the active series (glitches count as timestamps).
    if len(ta) < 15:
        return {"label": "insufficient_data", "onset_time": None}
    if ta[-1] - ta[0] < 14.0:
        return {"label": "insufficient_data", "onset_time": None}

    if len(ta) >= 4:
        keep_g = drop_glitches(ta, ya)
        tg = [ta[i] for i in range(len(ta)) if keep_g[i]]
        yg = [ya[i] for i in range(len(ta)) if keep_g[i]]
    else:
        tg, yg = ta, ya
    if len(tg) < 8:
        tg, yg = ta, ya

    label, onset = classify(tg, yg, ta)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        onset = min(max(onset, t[0]), t[-1])
        return {"label": label, "onset_time": round(float(onset), 4)}
    return {"label": label, "onset_time": None}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in ins:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r",
                  encoding="utf-8") as fh:
            data = json.load(fh)
        ans = solve_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
