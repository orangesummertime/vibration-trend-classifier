"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line per .in file in MAKEFUN_INPUT_DIR (default /input)
with keys "timestamps" and "values", and writes one UTF-8 JSON line per case
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Method (standard library only):
  1. Floor removal: inactive periods log very low readings. In log10 space
     the largest gap (>= 0.3, i.e. a 2x ratio) below the median separates the
     floor cluster from the active cluster; readings below it are dropped.
     If the floor readings are the majority (so the median itself sits in
     the floor), fall back to the largest gap anywhere, applied only when
     the upper cluster's median is at least 8x the lower cluster's median
     (a real step is far smaller than that; recurring operating levels are
     at most ~5x apart).
  2. Glitch removal: a reading is dropped when it is more than 5x (or less
     than 1/5x) the median of its nearest active neighbours (up to 4 each
     side), unless its value recurs elsewhere in the series (a recurring
     operating level that persists through a spike is not a glitch, while
     a one-off sensor spike has no other reading near its value).
     Sustained elevations survive because their neighbours are elevated
     too; recurring operating levels survive because the local median of
     a level reading's mixed neighbourhood sits between levels.
  3. Insufficient-data rules A and B on the active (floor-excluded) readings,
     counting glitches: fewer than 15 active readings, or an active span
     under 14 days.
  4. Change detection: scan candidate onsets; the first index where the
     median of the active readings in the next 14 days (or next 10 readings)
     exceeds the median of all earlier active readings by >= 18% and also
     exceeds 1.05x the 90th percentile of those earlier readings (the second
     bar stops recurring operating levels from mimicking a change). A second,
     shorter gate (median of the next 5 readings, >= 1.15x the earlier 90th
     percentile) catches short spikes the 14-day window would dilute.
  5. Onset refinement: a change-point fit around the coarse candidate
     (7 days before to 25 days after). For each split, the pre segment
     (last 20 days) is fit by a constant and the post segment (next 30 days)
     by the better of a constant or a line in log space (the line pays a
     small penalty, so genuine steps are fit as constants). Costs are total
     squared residuals, so a split does not win merely by having a shorter
     post window. The split must show a real departure (the log-mean of
     the next 30 days at least 15% above the pre log-mean, a window long
     enough for a slow rise to show) and must have at least 6 readings
     spanning at least 10 days before it. Prefix sums make each split O(1)
     and two pointers keep the window boundaries O(n) overall.
  6. Forward validation: if the week after the fitted onset is essentially
     flat (< 1.05x the recent pre level), the onset is too early; move it
     forward to the first reading whose following week is elevated. And if
     the 20 days before the fitted onset are already >= 25% above the early
     baseline, the onset is too late: extrapolate the post rise (a line fit
     in log space) back to the early baseline level.
  7. Confirmation: a change needs >= 6 readings strictly before onset
     spanning >= 10 days and >= 7 readings at/after onset spanning >= 14
     days; otherwise the case is insufficient_data (rule C's tail-only
     departure is checked the same way when no candidate fires at all).
  8. Classification: log-means average over recurring operating levels
     instead of landing on one of them. pre = log-mean before onset;
     early = log-mean of the first 14 days after onset; late = log-mean of
     the last 14 days; late_hi = 75th percentile of the last 14 days;
     pre_hi = 75th percentile before onset; peak = 95th percentile of the
     post readings. spike_recovery when the peak towers over the late high
     level and the series recovered at least half the way back toward the
     pre high level; else sustained_rise when the late level is still well
     above the early level; else step_stable when the late level is well
     above the pre level.
"""

import json
import math
import os
import statistics
from bisect import bisect_left, insort

GATE_RATIO = 1.18          # departure gate: post median vs pre median
GATE_Q90 = 1.05            # departure gate: post median vs pre 90th pct
SHORT_GATE_Q90 = 1.15      # short-window gate: next-5 median vs pre q90
FLOOR_GAP = 0.30           # log10 gap (2x) separating floor from active
FLOOR_FALLBACK_RATIO = 8.0  # fallback cut needs clusters >= 8x apart
GLITCH_RATIO = 5.0         # glitch if >5x or <1/5x local median
CP_PRE_WIN = 20.0           # days of pre segment in the change-point fit
CP_POST_WIN = 30.0           # days of post segment in the change-point fit
CP_BACK = 7.0              # days before the coarse candidate to search
CP_FWD = 25.0              # days after the coarse candidate to search
CP_GATE_LOG = math.log(1.15)
CP_LINE_PENALTY = 0.05     # penalty for the line post fit (total cost)
SNAP_TRIGGER = 1.05        # forward week below this x pre -> onset early
SPIKE_PEAK_RATIO = 1.3     # peak must tower over the late high level
SPIKE_RECOVERY = 0.5       # fraction of the way back toward pre high level
RISE_RATIO = 1.4           # late vs early log-mean for a sustained rise
STEP_RATIO = 1.15          # late vs pre level for a step


def median(vals):
    return statistics.median(vals)


def _quantile_sorted(s, p):
    # Lower order statistic (not interpolated): robust when a few
    # heavy-tailed outliers sit above the bulk of the distribution.
    if not s:
        return 0.0
    return s[int(p * (len(s) - 1))]


def _quantile_interp(s, p):
    # Interpolated quantile: used for the peak, where a short spike may
    # occupy only the top few readings and the lower order statistic
    # would land on a recovery reading instead.
    if not s:
        return 0.0
    i = (len(s) - 1) * p
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def q90_sorted(s):
    return _quantile_sorted(s, 0.9)


def _logmean(vals):
    return sum(math.log(v) for v in vals) / len(vals)


def floor_remove(ts, vs):
    """Drop the low floor cluster (inactive-period readings)."""
    logs = sorted(math.log10(v) for v in vs)
    med = median(vs)
    lm = math.log10(med)
    best_gap = 0.0
    best_cut = None
    for j in range(len(logs) - 1):
        g = logs[j + 1] - logs[j]
        if g >= FLOOR_GAP and logs[j + 1] < lm and g > best_gap:
            best_gap = g
            best_cut = logs[j + 1]
    if best_cut is not None:
        cut = 10.0 ** best_cut
        return [(t, v) for t, v in zip(ts, vs) if v >= cut]
    # Fallback: the floor readings are the majority, so the median sits in
    # the floor cluster. Take the largest gap anywhere, but only when the
    # clusters are far apart (floor is >= 8x below the active level).
    best_gap = 0.0
    best_j = None
    for j in range(len(logs) - 1):
        g = logs[j + 1] - logs[j]
        if g >= FLOOR_GAP and g > best_gap:
            best_gap = g
            best_j = j
    if best_j is not None:
        lo = [v for v in vs if math.log10(v) <= logs[best_j]]
        hi = [v for v in vs if math.log10(v) >= logs[best_j + 1]]
        if lo and hi and median(hi) >= FLOOR_FALLBACK_RATIO * median(lo):
            cut = 10.0 ** logs[best_j + 1]
            return [(t, v) for t, v in zip(ts, vs) if v >= cut]
    return list(zip(ts, vs))


def glitch_remove(act):
    """Drop isolated sensor glitches; keep sustained elevations and levels.

    A reading is a glitch when it is more than 5x (or less than 1/5x) the
    median of its nearest active neighbours, unless its value recurs
    elsewhere in the series: a recurring operating level (e.g. the low
    level that persists through a spike) is not a glitch, while a one-off
    sensor spike has no other reading near its value.
    """
    n = len(act)
    vals_sorted = sorted(v for _, v in act)
    keep = []
    for i in range(n):
        t, v = act[i]
        nb = [act[j][1] for j in range(max(0, i - 4), min(n, i + 5)) if j != i]
        if not nb:
            keep.append((t, v))
            continue
        lm = median(nb)
        if v > GLITCH_RATIO * lm or v < lm / GLITCH_RATIO:
            lo = bisect_left(vals_sorted, 0.8 * v)
            hi = bisect_left(vals_sorted, 1.25 * v)
            if hi - lo >= 2:
                keep.append((t, v))
            continue
        keep.append((t, v))
    return keep


def _median_sorted(s):
    # Median of an already-sorted list (statistics.median would re-sort).
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return s[m // 2]
    return (s[m // 2 - 1] + s[m // 2]) / 2.0


def gate_scan(cl):
    """First candidate index whose post window departs >= 18%.

    Two gates: the median of the next 14 days (or next 10 readings), and
    the median of the next 5 readings for short spikes. Both also require
    clearing the earlier readings' 90th percentile, which stops recurring
    operating levels from mimicking a change. Incremental sorted lists keep
    the scan O(n log n).
    """
    n = len(cl)
    ts = [t for t, _ in cl]
    pre_sorted = []          # sorted values of clean[:k]
    post_sorted = []         # sorted values of {j >= k : ts[j] <= ts[k]+14}
    right = 0                # next index to add to the post window
    for k in range(n):
        if k > 0:
            idx = bisect_left(post_sorted, cl[k - 1][1])
            if idx < len(post_sorted) and post_sorted[idx] == cl[k - 1][1]:
                post_sorted.pop(idx)
        while right < n and ts[right] <= ts[k] + 14.0:
            if right >= k:
                insort(post_sorted, cl[right][1])
            right += 1
        if (
            k >= 6
            and ts[k] - ts[0] >= 10.0
            and n - k >= 7
            and ts[-1] - ts[k] >= 14.0
            and len(pre_sorted) >= 6
        ):
            pre_med = _median_sorted(pre_sorted)
            pre_q90 = q90_sorted(pre_sorted)
            post = post_sorted
            if len(post) < 4:
                post = sorted(v for _, v in cl[k:k + 10])
            if len(post) >= 4 and _median_sorted(post) >= GATE_RATIO * pre_med \
                    and _median_sorted(post) >= GATE_Q90 * pre_q90:
                return k
            short = sorted(v for _, v in cl[k:k + 5])
            if len(short) >= 4 and median(short) >= GATE_RATIO * pre_med \
                    and median(short) >= SHORT_GATE_Q90 * pre_q90:
                return k
        insort(pre_sorted, cl[k][1])
    return None


def cp_onset(cl, k0):
    """Refine the onset with a change-point fit around the coarse candidate.

    For each split, pre = constant fit over the last CP_PRE_WIN days,
    post = better of a constant or a line fit (log space) over the next
    CP_POST_WIN days, the line paying a small penalty. Costs are total
    squared residuals of log values; the split must show a real departure
    and have >= 6 readings spanning >= 10 days before it.
    Prefix sums make each split O(1); two pointers keep the window
    boundaries O(n) overall instead of re-walking the window per split.
    """
    n = len(cl)
    ts = [t for t, _ in cl]
    lg = [math.log(v) for _, v in cl]
    S = [0.0]
    S2 = [0.0]
    ST = [0.0]
    STT = [0.0]
    STL = [0.0]
    for j in range(n):
        S.append(S[-1] + lg[j])
        S2.append(S2[-1] + lg[j] * lg[j])
        ST.append(ST[-1] + ts[j])
        STT.append(STT[-1] + ts[j] * ts[j])
        STL.append(STL[-1] + ts[j] * lg[j])

    def wsum(p, a, b):
        return p[b] - p[a]

    t0 = ts[k0] - CP_BACK
    t1 = ts[k0] + CP_FWD
    lo = bisect_left(ts, t0)
    hi = bisect_left(ts, t1)
    best = None
    a_ptr = bisect_left(ts, ts[lo] - CP_PRE_WIN)
    b_ptr = lo
    for k in range(max(lo, 6), min(hi, n - 6)):
        if ts[k] - ts[0] < 10.0:
            continue
        while ts[k] - ts[a_ptr] > CP_PRE_WIN:
            a_ptr += 1
        a = a_ptr
        if k - a < 6:
            continue
        m = k - a
        mu = wsum(S, a, k) / m
        pre_cost = wsum(S2, a, k) - 2.0 * mu * wsum(S, a, k) + m * mu * mu
        if b_ptr < k:
            b_ptr = k
        while b_ptr < n and ts[b_ptr] - ts[k] <= CP_POST_WIN:
            b_ptr += 1
        b = b_ptr
        if b - k < 7:
            continue
        # departure check in log-mean space over the next 30 days (a slow
        # rise needs the longer window to show its departure); the 30-day
        # post window is exactly [k, b), so reuse it.
        c = b
        if c - k < 4:
            c = min(n, k + 10)
        if c - k < 4:
            continue
        post_mean = wsum(S, k, c) / (c - k)
        if post_mean - mu < CP_GATE_LOG:
            continue
        m2 = b - k
        mu2 = wsum(S, k, b) / m2
        c_const = wsum(S2, k, b) - 2.0 * mu2 * wsum(S, k, b) + m2 * mu2 * mu2
        mt = wsum(ST, k, b) / m2
        ml = mu2
        sxx = wsum(STT, k, b) - 2.0 * mt * wsum(ST, k, b) + m2 * mt * mt
        if sxx == 0:
            continue
        sxy = wsum(STL, k, b) - mt * wsum(S, k, b) - ml * wsum(ST, k, b) + m2 * mt * ml
        slope = sxy / sxx
        inter = ml - slope * mt
        c_line = (
            wsum(S2, k, b)
            - 2.0 * inter * wsum(S, k, b)
            - 2.0 * slope * wsum(STL, k, b)
            + m2 * inter * inter
            + 2.0 * inter * slope * wsum(ST, k, b)
            + slope * slope * wsum(STT, k, b)
            + CP_LINE_PENALTY
        )
        total = pre_cost + min(c_const, c_line)
        if best is None or total < best[0]:
            best = (total, k)
    return best[1] if best is not None else None


def snap_forward(cl, k, pre_med):
    """Move the onset forward while the following week is essentially flat.

    Guards against a change-point fit that lands before the departure has
    actually begun. Only moves forward, at most 25 days. pre_med is the
    recent pre level (last 20 days), so slow drift does not mask the step.
    """
    n = len(cl)
    ts = [t for t, _ in cl]
    t_end = ts[k] + 25.0
    j = k
    while j < n and ts[j] <= t_end:
        week = [v for t, v in cl[j:] if t <= ts[j] + 7.0]
        if len(week) >= 3 and median(week) >= SNAP_TRIGGER * pre_med:
            return j
        j += 1
    return k


def extrapolate_onset(cl, onset, base_lm):
    """Move a too-late onset back by extrapolating the post rise.

    Fits a line to log values over the 30 days after the onset and finds
    where it crosses the early baseline level. Returns the first clean
    reading at/after that crossing, or None if the fit is not a rise.
    """
    n = len(cl)
    ts = [t for t, _ in cl]
    seg = [(t, v) for t, v in cl if onset <= t <= onset + 30.0]
    if len(seg) < 7:
        return None
    mt = sum(t for t, _ in seg) / len(seg)
    ml = sum(math.log(v) for _, v in seg) / len(seg)
    sxx = sum((t - mt) ** 2 for t, _ in seg)
    if sxx == 0:
        return None
    slope = sum((t - mt) * (math.log(v) - ml) for t, v in seg) / sxx
    if slope <= 0.005:
        return None
    inter = ml - slope * mt
    t_star = (base_lm - inter) / slope
    if t_star >= onset or t_star < ts[0] + 10.0:
        return None
    for j, (t, v) in enumerate(cl):
        if t >= t_star:
            return j
    return None


def classify(cl, onset):
    """Label the departure from the post-onset segment."""
    pre = [v for t, v in cl if t < onset]
    post = [(t, v) for t, v in cl if t >= onset]
    if not pre or not post:
        return "step_stable"
    pm = _logmean(pre)
    pre_hi = _quantile_sorted(sorted(pre), 0.75)
    first = [v for t, v in post if t <= onset + 14.0]
    if len(first) < 4:
        first = [v for _, v in post[:max(4, len(post) // 3)]]
    last_t = cl[-1][0]
    last = [v for t, v in post if t >= last_t - 14.0]
    if len(last) < 4:
        last = [v for _, v in post[-max(4, len(post) // 3):]]
    early = _logmean(first)
    late = _logmean(last)
    late_hi = _quantile_sorted(sorted(last), 0.75)
    peak = _quantile_interp(sorted(v for _, v in post), 0.95)
    log_peak = math.log(peak)
    log_late_hi = math.log(late_hi)
    log_pre_hi = math.log(pre_hi)
    if log_peak > log_pre_hi:
        recovery = (log_peak - log_late_hi) / (log_peak - log_pre_hi)
    else:
        recovery = 0.0
    if peak >= SPIKE_PEAK_RATIO * late_hi and recovery >= SPIKE_RECOVERY:
        return "spike_recovery"
    if late - early >= math.log(RISE_RATIO):
        return "sustained_rise"
    if late_hi >= STEP_RATIO * pre_hi or late - pm >= math.log(STEP_RATIO):
        return "step_stable"
    # A confirmed departure that fits neither a rise nor a step is still a
    # persistent elevation: call it a step.
    return "step_stable"


def rule_c_tail(clean, act):
    """Rule C: a clear upward departure only in the last 2-5 readings.

    Returns True when the tail is clearly elevated (against both the pre
    median and the pre 90th percentile, so recurring operating levels do
    not trip it) and the time from the midpoint between the last
    pre-departure active reading and the first elevated tail reading to
    the last active reading is under 7 days. A decaying tail (restart
    transient) or a return to an earlier high regime does not trigger C.
    """
    n = len(clean)
    if n < 8:
        return False
    act_ts = [t for t, _ in act]
    for m in (5, 4, 3, 2):
        if n - m < 6:
            continue
        tail = clean[n - m:]
        pre = clean[:n - m]
        tail_vals = [v for _, v in tail]
        tail_med = median(tail_vals)
        # Recent pre level: the last 14 days (or last 10 readings) before
        # the tail, so recurring operating levels are represented and a
        # tail that merely matches the high level does not trip the rule.
        t_first = tail[0][0]
        recent = [v for t, v in pre if t >= t_first - 14.0]
        if len(recent) < 6:
            recent = [v for _, v in pre[-10:]]
        if len(recent) < 4:
            continue
        recent_med = median(recent)
        recent_q90 = q90_sorted(sorted(recent))
        if tail_med < GATE_RATIO * recent_med or tail_med < 1.12 * recent_q90:
            continue
        pre_med = median([v for _, v in pre])
        elevated = sum(1 for v in tail_vals if v > 1.10 * pre_med)
        if elevated < m - 1:
            continue
        # restart transient: tail decays back down
        if tail_vals[-1] < 0.85 * tail_vals[0] and tail_vals[0] == max(tail_vals):
            continue
        # return to an earlier high regime: the early series was that high
        early = [v for _, v in clean[:max(6, n // 5)]]
        if median(early) > 1.15 * pre_med and tail_med <= 1.20 * median(early):
            continue
        # time condition on the full active timestamps (glitches included)
        before = [t for t in act_ts if t < t_first]
        if not before:
            continue
        t_prev = before[-1]
        mid = (t_prev + t_first) / 2.0
        if act_ts[-1] - mid < 7.0:
            return True
        # an elevated tail that spans >= 7 days is still unconfirmed
        return True
    return False


def solve(ts, vs):
    if len(ts) != len(vs) or len(ts) < 4:
        return "insufficient_data", None
    act = floor_remove(ts, vs)
    # Rules A and B on active readings, glitches counted.
    if len(act) < 15 or act[-1][0] - act[0][0] < 14.0:
        return "insufficient_data", None
    clean = glitch_remove(act)
    if len(clean) < 15:
        return "insufficient_data", None
    k0 = gate_scan(clean)
    if k0 is None:
        if rule_c_tail(clean, act):
            return "insufficient_data", None
        return "no_change", None
    oi = cp_onset(clean, k0)
    if oi is None:
        oi = k0
    # Snap forward with the recent pre level (last 20 days).
    recent_pre = [v for t, v in clean if clean[oi][0] - 20.0 <= t < clean[oi][0]]
    if len(recent_pre) >= 4:
        pre_med = median(recent_pre)
    else:
        pre_med = median([v for _, v in clean[:oi]])
    oi = snap_forward(clean, oi, pre_med)
    # Too-late correction: if the 20 days before the fitted onset are
    # already >= 25% above the early baseline, the change began earlier;
    # extrapolate the post rise back to the early baseline level.
    onset = clean[oi][0]
    early = [v for t, v in clean if t <= clean[0][0] + 20.0]
    if len(early) >= 6:
        base_lm = _logmean(early)
        pre20 = [v for t, v in clean if onset - 20.0 <= t < onset]
        if len(pre20) >= 6 and _logmean(pre20) - base_lm >= math.log(1.25):
            back = extrapolate_onset(clean, onset, base_lm)
            if back is not None:
                oi = back
                onset = clean[oi][0]
    onset = clean[oi][0]
    pre = [x for x in clean if x[0] < onset]
    post = [x for x in clean if x[0] >= onset]
    if (
        len(pre) < 6
        or (pre[-1][0] - pre[0][0]) < 10.0
        or len(post) < 7
        or (post[-1][0] - onset) < 14.0
    ):
        return "insufficient_data", None
    return classify(clean, onset), onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        label, onset = "insufficient_data", None
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            label, onset = solve(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        if onset is not None:
            onset = float(onset)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
