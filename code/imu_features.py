"""원시 IMU 인과 특징 (2026-08-11 신규).

## 왜

현행 23특징은 **전부 SLAM 텔레메트리(추정값)** 다 — 밝기·매칭 인라이어·BA 통계.
전부 추정기 내부 상태라 (a) 추정기가 이미 망가진 뒤에야 움직이고 (b) 라벨과
같은 추정 파이프라인을 공유한다. 원시 IMU 는 그 셋 다에서 독립이다:

  - **인과적**: 시각 프런트엔드보다 앞선다. 자이로가 먼저 튀고 그 다음 프레임에서
    블러·매칭 실패가 난다.
  - **독립**: SLAM 추정에 안 들어간 신호다(이 스윕은 **모노큘러**다 — 엔진이
    IMU 를 아예 안 쓴다. 따라서 누출 경로가 없다).
  - **런타임 가용**: 로봇에 실제로 달려 있다. persistence 와 달리 GT 가 필요 없다.

`HANDOFF_FORECASTER_IMPROVE_2026-08-11.md` §4.2 가 지목한 미시험 축이고,
`grep` 으로 이 저장소에 IMU 를 예보 특징으로 쓴 기록이 없음을 확인했다.

## 인과성 — 이 모듈이 지키는 계약

모든 창은 **[t − W, t]** 다. t 이후 샘플은 한 개도 안 쓴다. `window_slice` 가
`searchsorted(..., side='right')` 로 우측 경계를 t 에 고정하고, 단위검사
(`_selftest_causal`)가 t 이후 IMU 를 전부 NaN 으로 오염시켜도 특징이 안 바뀌는지
확인한다. 이게 깨지면 즉시 실패한다.

## 좌표계

크기 기반 특징만 쓴다(‖ω‖, ‖a‖, 축별 |·|). EuRoC 와 TUM-VI 는 IMU 장착
자세가 다르지만 크기는 프레임 불변이다. 축별 특징은 z(요레이트)만 쓴다 —
둘 다 대략 광축/중력축 정렬이라 의미가 유지되고, 아니어도 도메인 내부에서는
일관된다(평가가 LOSO/LODO 라 도메인 간 전이는 별도로 판정된다).

중력은 상수 9.81 m/s² 로 뺀다. run 중앙값을 쓰면 미래를 보게 된다(비인과).

실행(자체검사): python code/imu_features.py
"""
import sys
from pathlib import Path

import numpy as np

GRAVITY = 9.81
WINDOWS = (0.5, 2.0)        # 짧은 창 = 라벨 창과 같은 폭, 긴 창 = 배경
EPS = 1e-3

EUROC_ROOT = Path(__import__('os').environ.get('EUROC_ROOT', 'datasets/EuRoC'))
TUMVI_ROOT = Path(__import__('os').environ.get('TUMVI_ROOT', 'datasets/TUM_VI'))

# 창 하나가 내는 특징 이름 (순서 고정 — 배열 열 순서와 1:1)
PER_WINDOW = ('w_mean', 'w_std', 'w_max',
              'a_dev_mean', 'a_dev_std', 'a_dev_max',
              'alpha_rms', 'jerk_rms', 'log_rot_trans', 'wz_absmean')
# 창 간 대비 (짧은 창이 긴 창보다 얼마나 튀는가 = 최근 버스트)
CONTRAST = ('log_w_burst', 'log_a_burst')

FEATURE_NAMES = tuple(
    f'imu_{n}_{str(w).replace(".", "p")}' for w in WINDOWS for n in PER_WINDOW
) + tuple(f'imu_{n}' for n in CONTRAST)


class ImuError(RuntimeError):
    pass


# --- 데이터 ---------------------------------------------------------------

def imu_path(seq: str):
    """시퀀스 이름 → mav0/imu0/data.csv. 없으면 None (KITTI 는 IMU 가 없다)."""
    if seq.startswith(('MH_', 'V1_', 'V2_')):
        p = EUROC_ROOT / seq / 'mav0' / 'imu0' / 'data.csv'
        return p if p.is_file() else None
    p = TUMVI_ROOT / f'dataset-{seq}_512_16' / 'mav0' / 'imu0' / 'data.csv'
    return p if p.is_file() else None


_CACHE = {}


def load_imu(seq: str):
    """(t[초, 오름차순], gyro[N,3], acc[N,3]). 시퀀스당 1회만 읽고 캐시한다."""
    if seq in _CACHE:
        return _CACHE[seq]
    path = imu_path(seq)
    if path is None:
        raise ImuError(f'{seq}: IMU 없음')
    raw = np.loadtxt(path, delimiter=',', skiprows=1)
    if raw.ndim != 2 or raw.shape[1] < 7:
        raise ImuError(f'{path}: 열 {raw.shape} — 형식 불일치')
    t = raw[:, 0] / 1e9
    order = np.argsort(t, kind='stable')
    t, raw = t[order], raw[order]
    gyro, acc = raw[:, 1:4], raw[:, 4:7]
    if not np.isfinite(t).all():
        raise ImuError(f'{seq}: 타임스탬프에 비유한값')
    good = np.isfinite(gyro).all(1) & np.isfinite(acc).all(1)
    if good.sum() < 100:
        raise ImuError(f'{seq}: 유효 IMU 표본 {int(good.sum())}개')
    out = (t[good], gyro[good], acc[good])
    _CACHE[seq] = out
    return out


# --- 특징 -----------------------------------------------------------------

def _window_stats(t, wmag, amag_dev, alpha, jerk, wz, lo, hi):
    """[lo, hi) 슬라이스 하나의 통계 10개. 표본 부족이면 NaN."""
    n = hi - lo
    if n < 3:
        return np.full(len(PER_WINDOW), np.nan)
    w = wmag[lo:hi]
    a = amag_dev[lo:hi]
    w_mean, a_mean = float(w.mean()), float(a.mean())
    # 미분량은 창 안쪽 구간만 쓴다 (alpha/jerk 는 이미 i-1→i 차분이라
    # 인덱스 i 의 값이 [t_{i-1}, t_i] 를 대표한다 — lo+1 부터가 창 내부).
    al = alpha[lo + 1:hi]
    jk = jerk[lo + 1:hi]
    return np.array([
        w_mean, float(w.std()), float(w.max()),
        a_mean, float(a.std()), float(a.max()),
        float(np.sqrt((al ** 2).mean())) if len(al) else np.nan,
        float(np.sqrt((jk ** 2).mean())) if len(jk) else np.nan,
        np.log((w_mean + EPS) / (a_mean + EPS)),
        float(np.abs(wz[lo:hi]).mean()),
    ])


def causal_features(seq: str, stamps, windows=WINDOWS, max_gap_s=0.25):
    """stamps 각각에 대해 **[t-W, t]** 창 특징을 낸다. 반환 (F[len, D], ok[len]).

    ok=False 인 행은 IMU 가 그 시각을 안 덮거나(시퀀스 시작 전/끝 후) 창 안에
    표본이 모자란 경우다. 호출자가 마스크로 버려야 한다 — 조용한 대체값 금지.
    """
    t_imu, gyro, acc = load_imu(seq)
    stamps = np.asarray(stamps, dtype=float)

    wmag = np.linalg.norm(gyro, axis=1)
    amag_dev = np.abs(np.linalg.norm(acc, axis=1) - GRAVITY)
    wz = gyro[:, 2]
    dt = np.diff(t_imu)
    dt = np.where(dt > 1e-9, dt, np.nan)
    alpha = np.concatenate([[np.nan],
                            np.linalg.norm(np.diff(gyro, axis=0), axis=1) / dt])
    jerk = np.concatenate([[np.nan],
                           np.linalg.norm(np.diff(acc, axis=0), axis=1) / dt])
    # 첫 표본의 차분은 정의되지 않는다 — 0 으로 채우면 창 통계가 조용히 낮아지므로
    # NaN 을 유지하고, 그 NaN 이 창에 들어오면 그 행 특징이 NaN 이 되어 버려진다.

    out = np.full((len(stamps), len(FEATURE_NAMES)), np.nan)
    # 우측 경계를 t 로 고정 — side='right' 이므로 t 와 정확히 같은 샘플은 포함,
    # t 보다 큰 샘플은 절대 포함되지 않는다. 이것이 인과성 계약이다.
    hi_all = np.searchsorted(t_imu, stamps, side='right')
    lo_all = {w: np.searchsorted(t_imu, stamps - w, side='left')
              for w in windows}

    per_win = {}
    for wi, w in enumerate(windows):
        cols = np.full((len(stamps), len(PER_WINDOW)), np.nan)
        lo_arr, hi_arr = lo_all[w], hi_all
        for i in range(len(stamps)):
            lo, hi = int(lo_arr[i]), int(hi_arr[i])
            if hi <= lo:
                continue
            # 창이 IMU 기록 밖으로 나가면(시퀀스 시작 근처) 실제 폭이 모자란다.
            if t_imu[hi - 1] - t_imu[lo] < w - max_gap_s:
                continue
            cols[i] = _window_stats(t_imu, wmag, amag_dev, alpha, jerk, wz,
                                    lo, hi)
        per_win[w] = cols
        out[:, wi * len(PER_WINDOW):(wi + 1) * len(PER_WINDOW)] = cols

    short, long = per_win[windows[0]], per_win[windows[-1]]
    base = len(windows) * len(PER_WINDOW)
    out[:, base + 0] = np.log((short[:, 0] + EPS) / (long[:, 0] + EPS))
    out[:, base + 1] = np.log((short[:, 3] + EPS) / (long[:, 3] + EPS))

    ok = np.isfinite(out).all(1)
    return out, ok



def future_features(seq: str, stamps, horizon: float, label_w: float = 0.5,
                    max_gap_s: float = 0.25):
    """**미래 창** 오라클 특징 FUT22 (2026-11-10, PREREG_PLAN_ORACLE_CEILING).

    계획(경로) 이 줄 수 있는 미래 운동의 상한. 모든 IMU 표본은 닫힌 구간
    **[t, t+h+label_w]** 안에서만 쓴다. 22열은 causal_features 와 같은 이름
    순서지만 창 정의가 다르다:
      - 짧은 창(열 0~9)  = [t+h, t+h+label_w]   (라벨 창과 같은 시간대)
      - 긴 창 (열 10~19) = [t,   t+h+label_w]   (미래 창 전체)
      - 대비 2열 = log(짧은/긴)
    h=0 이면 두 창이 같아 대비열은 0, 앞 20열은 두 벌 복제가 된다.
    반환 (F[len, 22], ok[len]). 창이 IMU 기록 끝을 넘으면(시퀀스 끝) NaN·ok=False.
    """
    t_imu, gyro, acc = load_imu(seq)
    stamps = np.asarray(stamps, dtype=float)
    wmag = np.linalg.norm(gyro, axis=1)
    amag_dev = np.abs(np.linalg.norm(acc, axis=1) - GRAVITY)
    wz = gyro[:, 2]
    dt = np.diff(t_imu)
    dt = np.where(dt > 1e-9, dt, np.nan)
    alpha = np.concatenate([[np.nan],
                            np.linalg.norm(np.diff(gyro, axis=0), axis=1) / dt])
    jerk = np.concatenate([[np.nan],
                           np.linalg.norm(np.diff(acc, axis=0), axis=1) / dt])
    end = stamps + horizon + label_w
    hi_all = np.searchsorted(t_imu, end, side='right')       # ≤ end 포함
    wins = ((stamps + horizon, label_w),
            (stamps, horizon + label_w))
    out = np.full((len(stamps), len(FEATURE_NAMES)), np.nan)
    cols_by = []
    for wi, (start, w) in enumerate(wins):
        lo_all = np.searchsorted(t_imu, start, side='left')    # ≥ start 포함
        cols = np.full((len(stamps), len(PER_WINDOW)), np.nan)
        for i in range(len(stamps)):
            lo, hi = int(lo_all[i]), int(hi_all[i])
            if hi <= lo or t_imu[hi - 1] - t_imu[lo] < w - max_gap_s:
                continue
            # alpha/jerk 는 _window_stats 가 lo+1 부터 쓴다 → lo-1 (창 밖) 미참조
            cols[i] = _window_stats(t_imu, wmag, amag_dev, alpha, jerk, wz,
                                    lo, hi)
        cols_by.append(cols)
        out[:, wi * len(PER_WINDOW):(wi + 1) * len(PER_WINDOW)] = cols
    short, long = cols_by
    base = 2 * len(PER_WINDOW)
    out[:, base + 0] = np.log((short[:, 0] + EPS) / (long[:, 0] + EPS))
    out[:, base + 1] = np.log((short[:, 3] + EPS) / (long[:, 3] + EPS))
    return out, np.isfinite(out).all(1)


def _taint_check(seq, stamp, horizon, side, label_w=0.5):
    """한 시각 t 에 대해 창 밖 한쪽(side='before': <t, 'after': >t+h+w) IMU 를
    NaN 으로 오염시킨 뒤 특징이 비트 단위로 같은지. 반환 (불변 여부, 원본 ok)."""
    t_imu, gyro, acc = load_imu(seq)
    ref, ok = future_features(seq, [stamp], horizon, label_w)
    bad = (t_imu < stamp) if side == 'before' else (t_imu > stamp + horizon + label_w)
    g, a = gyro.copy(), acc.copy()
    g[bad] = np.nan
    a[bad] = np.nan
    _CACHE[seq] = (t_imu, g, a)
    try:
        tt, ok2 = future_features(seq, [stamp], horizon, label_w)
    finally:
        _CACHE[seq] = (t_imu, gyro, acc)
    return bool(np.array_equal(ref, tt, equal_nan=True) and ok[0] == ok2[0]), bool(ok[0])


def _selftest_future(seq='MH_01_easy', horizons=(0.0, 1.0)):
    """FUT22 창 경계 자체검사 2종 + 민감도 대조.

    (1) t 이전 IMU 를 NaN 오염 → 불변  (2) t+h+0.5 이후 오염 → 불변
    (3) 대조: 창 안쪽 표본 하나를 NaN 으로 → 반드시 NaN 이 되어야 한다
        (검사기가 상수 특징에도 통과하는 것을 막는다).
    """
    t_imu, gyro, acc = load_imu(seq)
    stamps = t_imu[2000:len(t_imu) - 2000:max(1, (len(t_imu) - 4000) // 25)][:25]
    n = 0
    for h in horizons:
        for s in stamps:
            for side in ('before', 'after'):
                same, ok = _taint_check(seq, float(s), h, side)
                if not ok:
                    continue
                if not same:
                    raise ImuError(f'자체검사 실패: {seq} t={s:.3f} h={h} '
                                   f'{side} 오염이 FUT22 를 바꿨다')
                n += 1
            # 대조: 창 안쪽 경계 근처 표본(≥t 첫 표본, ≤t+h+0.5 마지막 표본)
            for j in (int(np.searchsorted(t_imu, s, 'left')),
                      int(np.searchsorted(t_imu, s + h + 0.5, 'right')) - 1):
                g = gyro.copy()
                g[j] = np.nan
                _CACHE[seq] = (t_imu, g, acc)
                try:
                    F, ok = future_features(seq, [float(s)], h)
                finally:
                    _CACHE[seq] = (t_imu, gyro, acc)
                if ok[0]:
                    raise ImuError(f'자체검사(대조) 실패: 창 안 표본 {j} 오염이 '
                                   f'FUT22 에 안 닿았다 (t={s:.3f}, h={h})')
    if n == 0:
        raise ImuError('자체검사: 유효 표본 0 — 검사 무의미')
    return n


def span_features(seq: str, stamps, short, long, max_gap_s: float = 0.25):
    """22특징을 t 기준 **상대 구간** 두 개에서 계산 (v2, PREREG_..._V2_2026-11-11).

    short/long = (시작 오프셋, 끝 오프셋) 초, 닫힌 구간 [t+a, t+b].
      FUT22v2 : short=(h, h+1.0),  long=(0, h+1.0)
      PAST22s : short=(-1.0, 0),   long=(-(h+1.0), 0)
    열 구성은 future_features 와 같다(짧은 10 | 긴 10 | log 대비 2).
    future_features 는 v1 재현성 때문에 그대로 둔다 (ponytail: 중복 ~20줄,
    v1 을 폐기하면 future_features 를 이 함수로 대체).
    창 폭이 IMU 기록으로 안 덮이면(시퀀스 시작/끝) 그 행은 NaN·ok=False.
    """
    t_imu, gyro, acc = load_imu(seq)
    stamps = np.asarray(stamps, dtype=float)
    wmag = np.linalg.norm(gyro, axis=1)
    amag_dev = np.abs(np.linalg.norm(acc, axis=1) - GRAVITY)
    wz = gyro[:, 2]
    dt = np.diff(t_imu)
    dt = np.where(dt > 1e-9, dt, np.nan)
    alpha = np.concatenate([[np.nan],
                            np.linalg.norm(np.diff(gyro, axis=0), axis=1) / dt])
    jerk = np.concatenate([[np.nan],
                           np.linalg.norm(np.diff(acc, axis=0), axis=1) / dt])
    out = np.full((len(stamps), len(FEATURE_NAMES)), np.nan)
    cols_by = []
    for wi, (a, b) in enumerate((short, long)):
        lo_all = np.searchsorted(t_imu, stamps + a, side='left')
        hi_all = np.searchsorted(t_imu, stamps + b, side='right')
        cols = np.full((len(stamps), len(PER_WINDOW)), np.nan)
        for i in range(len(stamps)):
            lo, hi = int(lo_all[i]), int(hi_all[i])
            if hi <= lo or t_imu[hi - 1] - t_imu[lo] < (b - a) - max_gap_s:
                continue
            cols[i] = _window_stats(t_imu, wmag, amag_dev, alpha, jerk, wz,
                                    lo, hi)
        cols_by.append(cols)
        out[:, wi * len(PER_WINDOW):(wi + 1) * len(PER_WINDOW)] = cols
    sh, lg = cols_by
    base = 2 * len(PER_WINDOW)
    out[:, base + 0] = np.log((sh[:, 0] + EPS) / (lg[:, 0] + EPS))
    out[:, base + 1] = np.log((sh[:, 3] + EPS) / (lg[:, 3] + EPS))
    return out, np.isfinite(out).all(1)


def v2_windows(horizon):
    """사전등록 v2 창 정의 (이름 → (short, long))."""
    return {'FUT22v2': ((horizon, horizon + 1.0), (0.0, horizon + 1.0)),
            'PAST22s': ((-1.0, 0.0), (-(horizon + 1.0), 0.0))}


def _span_taint(seq, stamp, short, long, region, cols):
    """region(t_imu→bool) 표본을 NaN 오염 후 cols 열이 비트 단위로 같은지."""
    t_imu, gyro, acc = load_imu(seq)
    ref, ok = span_features(seq, [stamp], short, long)
    g, a = gyro.copy(), acc.copy()
    bad = region(t_imu)
    g[bad] = np.nan
    a[bad] = np.nan
    _CACHE[seq] = (t_imu, g, a)
    try:
        tt, _ = span_features(seq, [stamp], short, long)
    finally:
        _CACHE[seq] = (t_imu, gyro, acc)
    return bool(np.array_equal(ref[0, cols], tt[0, cols], equal_nan=True)), bool(ok[0])


def _selftest_v2(seq='MH_01_easy', horizons=(0.0, 1.0)):
    """v2 경계 자체검사 (사전등록 무효조건).

    FUT22v2: t 이전 오염 → 전체 불변, t+h+1.0 이후 → 전체 불변,
             t+h 이전 오염 → 짧은 창(열 0~9) 불변.
    PAST22s: t 이후 오염 → 전체 불변, t-(h+1) 이전 → 전체 불변.
    민감도 대조: 각 창의 안쪽 끝 표본 하나를 NaN 으로 → 그 창 열이 NaN 이어야 한다.
    """
    t_imu, gyro, acc = load_imu(seq)
    stamps = t_imu[2000:len(t_imu) - 2000:max(1, (len(t_imu) - 4000) // 25)][:25]
    allc, shortc = slice(None), slice(0, len(PER_WINDOW))
    n = 0
    for h in horizons:
        W = v2_windows(h)
        for s in map(float, stamps):
            checks = (
                ('FUT22v2', lambda t: t < s, allc),
                ('FUT22v2', lambda t: t > s + h + 1.0, allc),
                ('FUT22v2', lambda t: t < s + h, shortc),
                ('PAST22s', lambda t: t > s, allc),
                ('PAST22s', lambda t: t < s - (h + 1.0), allc),
            )
            for name, region, cols in checks:
                same, ok = _span_taint(seq, s, *W[name], region, cols)
                if not ok:
                    continue
                if not same:
                    raise ImuError(f'v2 자체검사 실패: {name} t={s:.3f} h={h}')
                n += 1
            for name in W:
                for wi, (a, b) in enumerate(W[name]):
                    for j in (int(np.searchsorted(t_imu, s + a, 'left')),
                              int(np.searchsorted(t_imu, s + b, 'right')) - 1):
                        g = gyro.copy()
                        g[j] = np.nan
                        _CACHE[seq] = (t_imu, g, acc)
                        try:
                            F, _ = span_features(seq, [s], *W[name])
                        finally:
                            _CACHE[seq] = (t_imu, gyro, acc)
                        c = slice(wi * len(PER_WINDOW), (wi + 1) * len(PER_WINDOW))
                        if np.isfinite(F[0, c]).all():
                            raise ImuError(f'v2 대조 실패: {name} 창{wi} 경계 표본 '
                                           f'{j} 오염이 안 닿았다 (t={s:.3f}, h={h})')
    if n == 0:
        raise ImuError('v2 자체검사: 유효 표본 0')
    return n

# --- 자체검사 -------------------------------------------------------------

def _selftest_causal(seq='MH_01_easy'):
    """t 이후의 IMU 를 전부 오염시켜도 특징이 안 바뀌어야 한다."""
    t_imu, gyro, acc = load_imu(seq)
    stamps = t_imu[500:2000:37]
    ref, ok_ref = causal_features(seq, stamps)

    cut = float(stamps.max())
    future = t_imu > cut
    if future.sum() < 50:
        raise ImuError('자체검사: 미래 표본이 부족해 검사가 무의미하다')
    _CACHE[seq] = (t_imu, gyro.copy(), acc.copy())
    _CACHE[seq][1][future] = 1e6          # 미래를 말도 안 되는 값으로 오염
    _CACHE[seq][2][future] = -1e6
    tainted, ok_t = causal_features(seq, stamps)
    _CACHE.pop(seq, None)

    if not np.array_equal(ok_ref, ok_t):
        raise ImuError('자체검사 실패: 미래 오염이 유효 마스크를 바꿨다')
    d = np.abs(ref[ok_ref] - tainted[ok_t])
    if np.nanmax(d) > 0:
        bad = np.unravel_index(int(np.nanargmax(d)), d.shape)
        raise ImuError(f'자체검사 실패: 미래 오염이 특징을 바꿨다 '
                       f'(열 {FEATURE_NAMES[bad[1]]}, Δ={np.nanmax(d):.3e})')
    return int(ok_ref.sum()), len(stamps)


def _selftest_shift(seq='MH_01_easy'):
    """창을 미래로 밀면(비인과) 값이 **달라져야** 한다 — 검사기 자체의 대조군.

    통과 조건이 '안 바뀐다'인 검사는 특징이 상수여도 통과한다. 반대 방향을
    한 번 확인해 검사기가 실제로 민감한지 본다.
    """
    t_imu, _g, _a = load_imu(seq)
    stamps = t_imu[500:2000:37]
    ref, ok = causal_features(seq, stamps)
    fwd, ok2 = causal_features(seq, stamps + 1.0)
    m = ok & ok2
    if m.sum() < 10:
        raise ImuError('자체검사(대조): 공통 유효 표본 부족')
    if np.allclose(ref[m], fwd[m]):
        raise ImuError('자체검사(대조) 실패: 창을 1초 밀어도 특징이 같다 — '
                       '특징이 시간에 반응하지 않는다')
    return float(np.abs(ref[m] - fwd[m]).mean())


if __name__ == '__main__':
    seqs = sys.argv[1:] or ['MH_01_easy', 'V1_03_difficult', 'corridor1']
    print(f'특징 {len(FEATURE_NAMES)}개: {", ".join(FEATURE_NAMES)}\n')
    for s in seqs:
        p = imu_path(s)
        if p is None:
            print(f'{s}: IMU 없음 — 건너뜀')
            continue
        n_ok, n = _selftest_causal(s)
        d = _selftest_shift(s)
        t, g, a = load_imu(s)
        print(f'{s}: IMU {len(t)}표본 {t[0]:.2f}~{t[-1]:.2f}초 '
              f'({len(t) / (t[-1] - t[0]):.0f}Hz)  '
              f'인과검사 통과({n_ok}/{n} 유효)  대조 |Δ|평균 {d:.4f}  '
              f'FUT22 경계검사 통과({_selftest_future(s)}건)  '
              f'v2 경계검사 통과({_selftest_v2(s)}건)')
