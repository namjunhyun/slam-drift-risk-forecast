"""run-상대 인과 정규화 블록 (2026-08-11 신규).

## 왜 — 표적과 특징의 정규화가 어긋나 있다

이진 라벨은 **run별 상위 20%** 다(`classifier_trigger.make_labels`). 즉 표적은
철저히 **run 내부 순위**다. 그런데 특징은 절대값이고 표준화도 학습 fold 전체
통계로 한 번 한다. 그래서 모델 용량의 상당 부분이 "이 run 이 대체로 밝은가/
인라이어가 많은가" 같은 **run 간 차이**에 쓰이는데, 그 정보는 run 내부 순위를
맞히는 데 아무 값도 못 한다 (오히려 LOSO 에서 도메인 이동으로 해가 된다).

`nn_forecaster.causal_z` 가 바로 이 처방인데 **신경망 arm 안에서만 쓰였다**
(nn_forecaster.py:453, nn_fair_rematch.py:251). 선형·트리 모델에 붙여 본 기록이
`grep` 상 없다. 신경망은 은퇴했으므로(NN_RETIRE_2026-08-02) 이 처방은 은퇴한
모델과 함께 묻힌 셈이다 — 처방 자체가 기각된 적은 없다.

## 인과성 계약

세 블록 모두 **run 내부에서 과거만** 본다. run 경계를 넘지 않는다.

  Z (expanding z)  = (x_t − mean(x_0..x_{t-1})) / (std(x_0..x_{t-1}) + eps)
                     `nn_forecaster.causal_z` 를 **그대로 import** 한다(사본 금지).
  E (EWMA z)       = (x_t − m_t) / (sqrt(v_t) + eps),  m·v 는 x_{t-1} 까지의
                     지수가중 평균·분산. 반감기 2초. Z 보다 최근에 민감하다.
  D (인과 델타)    = (x_t − x_{t-Δ}) / (sqrt(v_t) + eps),  Δ = 0.5초.
                     추세. 분모가 EWMA 표준편차라 run 간 척도가 지워진다.

`_selftest_causal` 이 t 이후 행을 오염시켜도 t 이하 출력이 안 바뀌는지 확인하고,
`_selftest_shift` 가 반대 방향(값이 실제로 변하는지)을 확인한다.

실행(자체검사): python code/runrel_features.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nn_forecaster import causal_z  # noqa: E402,F401  (Z 블록 정본)

HALFLIFE_S = 2.0
DELTA_S = 0.5
EPS = 1e-3
CLIP = 8.0


def _ewma_prev(x, alpha):
    """x_{t-1} 까지의 지수가중 평균·분산. 반환 (m_prev[n], v_prev[n]).

    t=0 은 과거가 없으므로 m=x_0, v=0 으로 둔다(중립값). 벡터화가 안 되는
    재귀라 열 단위 루프를 돈다 — run 하나가 수천 행이라 비용은 무시할 만하다.
    """
    n = len(x)
    m_prev = np.empty(n)
    v_prev = np.empty(n)
    m = x[0]
    v = 0.0
    for i in range(n):
        m_prev[i] = m
        v_prev[i] = v
        d = x[i] - m
        m = m + alpha * d
        v = (1.0 - alpha) * (v + alpha * d * d)
    return m_prev, v_prev


def ewma_z(X, key, stamps, halflife_s=HALFLIFE_S):
    """E 블록. run 내부, x_{t-1} 까지의 EWMA 로 표준화한 편차."""
    out = np.empty_like(X, dtype=np.float32)
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        blk = X[idx].astype(np.float64)
        ts = stamps[idx]
        dt = float(np.median(np.diff(ts))) if len(ts) > 2 else 0.05
        if not np.isfinite(dt) or dt <= 0:
            dt = 0.05
        alpha = 1.0 - 0.5 ** (dt / halflife_s)
        z = np.empty_like(blk)
        for c in range(blk.shape[1]):
            m, v = _ewma_prev(blk[:, c], alpha)
            z[:, c] = (blk[:, c] - m) / (np.sqrt(v) + EPS)
        out[idx] = np.clip(z, -CLIP, CLIP).astype(np.float32)
    return out


def causal_delta(X, key, stamps, delta_s=DELTA_S, halflife_s=HALFLIFE_S):
    """D 블록. Δ초 전 값과의 차이를 EWMA 표준편차로 나눈 것."""
    out = np.zeros_like(X, dtype=np.float32)
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        blk = X[idx].astype(np.float64)
        ts = stamps[idx]
        # 과거 쪽 참조 인덱스. 없으면 자기 자신(→ 차이 0, 중립).
        back = np.searchsorted(ts, ts - delta_s, side='left')
        back = np.clip(back, 0, len(ts) - 1)
        dt = float(np.median(np.diff(ts))) if len(ts) > 2 else 0.05
        if not np.isfinite(dt) or dt <= 0:
            dt = 0.05
        alpha = 1.0 - 0.5 ** (dt / halflife_s)
        d = np.empty_like(blk)
        for c in range(blk.shape[1]):
            _m, v = _ewma_prev(blk[:, c], alpha)
            d[:, c] = (blk[:, c] - blk[back, c]) / (np.sqrt(v) + EPS)
        out[idx] = np.clip(d, -CLIP, CLIP).astype(np.float32)
    return out


BLOCKS = {'Z': 'causal_z', 'E': 'ewma_z', 'D': 'causal_delta'}


def build(X, key, stamps, blocks):
    """blocks 문자열(예 'RZE')대로 열을 이어붙인다. R=원본."""
    parts, names = [], []
    for b in blocks:
        if b == 'R':
            parts.append(X.astype(np.float32))
        elif b == 'Z':
            parts.append(causal_z(X.astype(np.float32), key))
        elif b == 'E':
            parts.append(ewma_z(X, key, stamps))
        elif b == 'D':
            parts.append(causal_delta(X, key, stamps))
        else:
            raise SystemExit(f'블록 {b} 미정의')
        names.append(b)
    return np.column_stack(parts)


# --- 자체검사 -------------------------------------------------------------

def _selftest_causal(n=800, d=4, seed=0):
    """t 이후 행을 오염시켜도 t 이하 출력이 안 바뀌어야 한다."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    key = np.array(['a'] * (n // 2) + ['b'] * (n - n // 2))
    stamps = np.concatenate([np.arange(n // 2), np.arange(n - n // 2)]) * 0.05
    cut = n // 4
    for blocks in ('Z', 'E', 'D'):
        ref = build(X, key, stamps, blocks)
        Xt = X.copy()
        Xt[cut:] = 1e6          # 미래 오염 (run 'a' 의 뒷부분 + run 'b' 전체)
        tainted = build(Xt, key, stamps, blocks)
        bad = np.abs(ref[:cut] - tainted[:cut])
        if np.nanmax(bad) > 1e-5:
            raise SystemExit(f'자체검사 실패 [{blocks}]: 미래 오염이 과거 출력을 '
                             f'바꿨다 (최대 Δ={np.nanmax(bad):.3e})')
    return True


def _selftest_boundary(n=400, d=3, seed=1):
    """run 경계를 넘지 않아야 한다 — 다른 run 을 바꿔도 이 run 출력은 불변."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    key = np.array(['a'] * (n // 2) + ['b'] * (n - n // 2))
    stamps = np.concatenate([np.arange(n // 2), np.arange(n - n // 2)]) * 0.05
    for blocks in ('Z', 'E', 'D'):
        ref = build(X, key, stamps, blocks)
        Xt = X.copy()
        Xt[n // 2:] += 1e3      # run 'b' 만 오염
        tainted = build(Xt, key, stamps, blocks)
        bad = np.abs(ref[:n // 2] - tainted[:n // 2])
        if np.nanmax(bad) > 1e-5:
            raise SystemExit(f'자체검사 실패 [{blocks}]: run 경계를 넘었다 '
                             f'(최대 Δ={np.nanmax(bad):.3e})')
    return True


def _selftest_sensitive(n=600, d=3, seed=2):
    """대조군 — 입력을 바꾸면 출력이 실제로 바뀌어야 한다(상수 출력 방지)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    key = np.array(['a'] * n)
    stamps = np.arange(n) * 0.05
    for blocks in ('Z', 'E', 'D'):
        a = build(X, key, stamps, blocks)
        b = build(X * 1.0 + rng.normal(size=X.shape).astype(np.float32),
                  key, stamps, blocks)
        if np.allclose(a, b):
            raise SystemExit(f'자체검사(대조) 실패 [{blocks}]: 입력이 바뀌어도 '
                             '출력이 같다')
        if float(np.std(a)) < 1e-6:
            raise SystemExit(f'자체검사(대조) 실패 [{blocks}]: 출력이 상수다')
    return True


if __name__ == '__main__':
    _selftest_causal()
    _selftest_boundary()
    _selftest_sensitive()
    print('자체검사 통과: 인과성 / run 경계 / 민감도 (Z·E·D 3블록)')
