"""트리거를 분류로 직접 훈련하고 특징 윈저라이즈를 적용한다.

지금까지 예보기는 **회귀**(Ridge)로 미래 드리프트 값을 예측하고 그 출력을
임계로 잘라 트리거로 썼다. 실제 목적함수는 "임계 초과 여부"인데 그것을
직접 최적화한 적이 없다.

그 결과가 정밀도 곡선의 비단조성으로 드러났다 (EuRoC MH, h=1초, 전역 상위 10%):

    발화  5% → 정밀도 0.197    ← 가장 확신하는 구간이
    발화 10% → 정밀도 0.218
    발화 20% → 정밀도 0.279    ← 오히려 더 나쁘다
    발화 30% → 정밀도 0.253

**상위 5%가 20%보다 정밀도가 낮다.** 선형 회귀는 특징이 극단값이면 예측도
극단으로 외삽하므로, 특징 이상치 하나가 실제 위험과 무관하게 "가장 위험"으로
밀어올린다. MSE를 최소화하도록 훈련했으니 상위 순위의 정확성은 최적화 대상이
아니었다.

두 가지를 고친다.
  1. **분류로 직접 훈련** — 로지스틱 회귀로 이진 라벨을 맞힌다
  2. **특징 윈저라이즈** — 학습 fold의 상하위 0.1%로 자른다. 외삽 폭주를 막는다

네 arm을 비교한다: 회귀(기존) / 회귀+윈저 / 분류 / 분류+윈저.
표본 0이면 즉시 실패한다.

실행: python code/classifier_trigger.py results/euroc_baseline_20260801 MH
"""
import sys
from pathlib import Path

import numpy as np
import warnings

warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge, LogisticRegression  # noqa: E402
from sklearn.metrics import (roc_auc_score,  # noqa: E402
                             precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_forecast_generalisation as G  # noqa: E402

HORIZON = 1.0
QUANTILE = 0.80          # run별 상위 20%
FIRE_RATES = (0.05, 0.10, 0.20, 0.30)
WINSOR = 0.001           # 상하위 0.1%
MIN_RUNS = 5


def build(runs, h):
    """캐논 표본 (G.build_samples 위임).

    이전 판은 also_now 가드가 빠진 사본이었다 — 표본이 정본의 superset이 되어
    '회귀 (기존)' arm이 기존 보고와 **다른 표본**에서 평가되고 있었다. 그러면
    분류 전환의 효과와 마스크 차이가 섞인다 (검수 2026-08-01). 위임으로 통일.
    """
    try:
        X, future, seq, _cur, _stamps, key = G.build_samples(runs, h)
    except G.MetricError as exc:
        raise SystemExit(f'{exc} — 판정 불가')
    return X, future, seq, key


def make_labels(future, key, quantile=QUANTILE):
    """run별 임계로 이진 라벨을 만든다.

    전역 임계를 쓰면 시퀀스 간 드리프트 수준 차이(EuRoC MH에서 24.9배) 때문에
    라벨이 "어느 run인가"를 담게 된다. 시간 예측 능력만 재려면 run별이어야 한다.
    """
    labels = np.zeros(len(future), dtype=int)
    for k in np.unique(key):
        m = key == k
        labels[m] = (future[m] > np.quantile(future[m], quantile)).astype(int)
    return labels


def winsorise(train, other, fraction=WINSOR):
    """학습 fold의 분위수로만 자른다. 테스트 정보를 쓰면 누출이다."""
    lo = np.quantile(train, fraction, axis=0)
    hi = np.quantile(train, 1 - fraction, axis=0)
    return np.clip(train, lo, hi), np.clip(other, lo, hi)


def loso_scores(X, future, seq, labels, mode, winsor):
    """mode: 'reg' 회귀 / 'clf' 분류. 반환은 점수(높을수록 위험)."""
    score = np.full(len(future), np.nan)
    for s in np.unique(seq):
        te = seq == s
        tr = ~te
        if te.sum() < 50 or tr.sum() < 200:
            continue
        xtr, xte = X[tr], X[te]
        if winsor:
            xtr, xte = winsorise(xtr, xte)
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-9
        xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
        if mode == 'reg':
            score[te] = Ridge(alpha=G.ALPHA).fit(xtr, future[tr]).predict(xte)
        else:
            ytr = labels[tr]
            if ytr.sum() < 10 or (1 - ytr).sum() < 10:
                continue
            model = LogisticRegression(max_iter=2000, C=1.0)
            model.fit(xtr, ytr)
            # 모듈 상단의 warnings 무시가 ConvergenceWarning 도 삼킨다.
            # 미수렴 확률을 조용히 점수로 쓰면 arm 비교가 오염되므로 직접 본다.
            if int(np.max(model.n_iter_)) >= model.max_iter:
                print(f'  [경고] fold {s}: 로지스틱 미수렴'
                      f'({model.max_iter}회 소진) — 이 fold 점수 해석 주의')
            score[te] = model.predict_proba(xte)[:, 1]
    return score


def main():
    sweep = Path(sys.argv[1])
    prefix = sys.argv[2] if len(sys.argv) > 2 else ''
    runs = G.load_runs(sweep)
    if prefix:
        runs = [r for r in runs if r['seq'].startswith(prefix)]
    if len(runs) < MIN_RUNS:
        raise SystemExit(f'유효 run {len(runs)}개 — 판정 불가')
    X, future, seq, key = build(runs, HORIZON)

    labels = make_labels(future, key)

    print(f'{sweep.name}{" / " + prefix if prefix else ""}: '
          f'run {len(runs)}개, 표본 {len(future)}개, '
          f'사건률 {labels.mean() * 100:.1f}%, h={HORIZON}초\n')

    arms = [('회귀 (기존)', 'reg', False), ('회귀 + 윈저라이즈', 'reg', True),
            ('분류', 'clf', False), ('분류 + 윈저라이즈', 'clf', True)]
    for name, mode, winsor in arms:
        score = loso_scores(X, future, seq, labels, mode, winsor)
        v = np.isfinite(score)
        if v.sum() < 500:
            print(f'{name}: 유효 표본 {int(v.sum())}개 — 판정 불가')
            continue
        # run별 AUC 중앙값 (주 지표)
        aucs = []
        for k in np.unique(key):
            m = (key == k) & v
            if m.sum() < 50 or labels[m].sum() < G.MIN_PER_CLASS \
                    or (1 - labels[m]).sum() < G.MIN_PER_CLASS:
                continue
            aucs.append(roc_auc_score(labels[m], score[m]))
        if len(aucs) < MIN_RUNS:
            print(f'{name}: 유효 run {len(aucs)}개 — 판정 불가')
            continue
        print(f'=== {name} ===')
        print(f'  run별 AUC 중앙 {np.median(aucs):.3f}  '
              f'표본통합 AUC {roc_auc_score(labels[v], score[v]):.3f}')
        print(f"  {'발화':>6}{'정밀도':>9}{'재현율':>9}{'F1':>8}")
        for frac in FIRE_RATES:
            cut = np.quantile(score[v], 1 - frac)
            p, r, f1, _ = precision_recall_fscore_support(
                labels[v], (score[v] > cut).astype(int),
                average='binary', zero_division=0)
            print(f'  {frac * 100:>5.0f}%{p:>9.3f}{r:>9.3f}{f1:>8.3f}')
        # 비단조성 진단: 상위 5% 정밀도가 20%보다 낮으면 여전히 문제다
        cuts = [np.quantile(score[v], 1 - f) for f in (0.05, 0.20)]
        precs = [precision_recall_fscore_support(
            labels[v], (score[v] > c).astype(int), average='binary',
            zero_division=0)[0] for c in cuts]
        flag = '비단조 (상위 구간이 더 나쁨)' if precs[0] < precs[1] else '정상'
        print(f'  정밀도 단조성: {flag}\n')


if __name__ == '__main__':
    main()
