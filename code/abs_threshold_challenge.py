"""표적 구조 교체 — run별 상위 20% 를 버리고 **절대 임계**로 (2026-08-11).

## 왜 버리나 (사용자 지시, 2026-08-11)

기존 이진 라벨은 `classifier_trigger.make_labels` = **run별 상위 20%** 다. 이건
run 마다 양성률을 정확히 20% 로 **강제한다**. 결과:

  - 실제로 안전한 run 에서도 20% 를 "위험"으로 찍는다. 실측(τ=log1.25 기준):
      V1_02_medium|1  실제 위험 구간 1.9%  ← 구 라벨은 20.0% 를 양성으로 만들고
                      그 양성 중 **9.6% 만** 절대 기준으로 진짜 위험이다.
      00|2            실제 2.7% / 구 라벨 20.0% / 진짜 비율 13.5%
      (5% 미만 run 이 69개 중 10개)
  - 반대로 진짜 위험한 run 에서는 20% 만 찍는다(corridor4|3 은 실제 91.2%).
  - 배포에 못 쓴다. 로봇은 "이 run 안에서 상대적으로 나쁜 20%"가 아니라
    **"지금 스케일이 실제로 틀렸는가"**를 알아야 한다.

## 새 표적 (사전등록)

    y = 1  ⟺  max_{[t+h, t+h+0.5s]} Y' > τ,   τ = log(1.25) = 0.2231
    Y' = |dv − median_run(dv)| = 0.5초 창 국소 스케일오차의 log 크기

  τ 는 **물리적 의미로** 골랐다 — 0.5초 사이 이동거리 스케일이 25% 틀린 것.
  부수적으로 전체 양성률이 20.3% 라 구 라벨(19.9%)과 난이도가 비슷해
  숫자를 나란히 놓고 볼 수 있다. 강건성용 부 임계 τ₂ = log(1.5).
  **run 별 양성률이 1.9%~91.2% 로 벌어진다** — 이게 구조 교체의 핵심이다.

## 지표 (구 구조의 병폐를 되살리지 않기 위해 셋을 병기한다)

  1. **pooled AUC / AUPRC** — 전 표본 통합. 배포에서 임계는 하나뿐이므로 이게
     주 지표다. 단 도메인·run 간 위험도 차이가 통째로 들어온다.
  2. **run별 AUC 중앙** — run 내부 판별력만. 절대 임계라 양성률이 강제되지
     않는다. 양·음 각 10 표본 미만인 run 은 제외(§6.3).
  3. **발화 5/10% 정밀도·재현율** — 실제 운용 형태.

  (1) 과 (2) 를 **반드시 같이 읽는다.** (1)≫(2) 면 이득의 상당 부분이
  "어느 run 인가"에서 온 것이다. 그 몫을 재기 위해 `domain_prior` 대조를 둔다
  — 도메인 정체성만으로 얻는 pooled AUC 다.

## 기준선

  - `persistence` (현재 시점 Y') — **GT 를 요구해 배포 불가**. 대조용으로만.
  - `domain_prior` — 도메인별 상수 점수. 사이에 낀 하한.
  - 무예측 = AUC 0.5.

## 판정 (실행 전 고정, `imu_forecast_challenge.verdict` 와 동일)

  짝지은 Δ 의 시퀀스-군집 부트스트랩 4000회 `default_rng(0)` 95% CI 가 0 배제
  AND 시퀀스 부호 순열(전수) p<0.05 → 방향대로 승/패. 사전등록 대비에 Holm.
  **persistence 대비 skill 을 판정표에 반드시 병기한다** — AUC 절대값은 이
  프로젝트의 판정 기준이 아니다.

## 누출 대조

  `posctrl` 이 라벨을 특징에 섞는다. pooled AUC ≈ 1.0 이 아니면 전체 폐기.

실행: nice -n 10 python code/abs_threshold_challenge.py [h] [pop]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import warnings  # noqa: E402

warnings.filterwarnings('ignore')
from sklearn.metrics import (average_precision_score,  # noqa: E402
                             precision_recall_fscore_support, roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_linear_report as FLR  # noqa: E402
import imu_forecast_challenge as IC  # noqa: E402
import runrel_challenge as RC  # noqa: E402

ROOT = Path(__import__('os').environ.get('FK_ROOT', Path(__file__).resolve().parents[1]))
CACHE = ROOT / 'results' / 'runrel_cache_20260811'
OUT = ROOT / 'results' / 'abs_threshold_20260811'
TAU = float(np.log(1.25))
TAU2 = float(np.log(1.5))
FIRE = (0.05, 0.10, 0.20)

# (arm, 블록, 모델, 기저특징 상한)  — 블록은 runrel_cache 의 [R|Z|E|D] 열
# full 모집단(3도메인, 기저 23)과 imu 모집단(E+T, 기저 45=23+IMU22)에서
# **arm 목록이 다르다.** 사전등록은 모집단별로 따로 성립한다.
ARMS_FULL = (
    ('N/linear_R',   'R',    'linear', None),
    ('N/linear_RZE', 'RZE',  'linear', None),
    ('N/hgb_R',      'R',    'hgb',    None),
    ('N/hgb_RZE',    'RZE',  'hgb',    None),
    ('N/hgb_RZED',   'RZED', 'hgb',    None),
    ('N/rf_R',       'R',    'rf',     None),
    ('N/rf_RZE',     'RZE',  'rf',     None),
    ('X/posctrl',    'R',    'linear', None),
)
CONTRASTS_FULL = (
    ('N/linear_RZE', 'N/linear_R'),
    ('N/hgb_RZE',    'N/hgb_R'),
    ('N/hgb_R',      'N/linear_R'),
    ('N/rf_R',       'N/linear_R'),
    ('N/rf_RZE',     'N/hgb_RZE'),
    ('N/hgb_RZED',   'N/hgb_RZE'),
)
# imu 모집단: IMU 를 넣은 판과 뺀 판을 **같은 행**에서 짝지어 본다.
# 절대 임계 표적에서는 IMU 가 물리 단위(rad/s, m/s²)라 도메인을 넘어
# 그대로 해석되므로, run-상대 표적에서 손해였던 것과 결론이 다를 수 있다.
ARMS_IMU = (
    ('M/linear_23',   'R',    'linear', 23),
    ('M/linear_45',   'R',    'linear', None),
    ('M/hgb_23',      'R',    'hgb',    23),
    ('M/hgb_45',      'R',    'hgb',    None),
    ('M/hgb_RZED23',  'RZED', 'hgb',    23),
    ('M/hgb_RZED45',  'RZED', 'hgb',    None),
    ('M/rf_45',       'R',    'rf',     None),
    ('X/posctrl',     'R',    'linear', 23),
)
CONTRASTS_IMU = (
    ('M/linear_45',  'M/linear_23'),
    ('M/hgb_45',     'M/hgb_23'),
    ('M/hgb_RZED45', 'M/hgb_RZED23'),
    ('M/hgb_RZED45', 'M/hgb_45'),
    ('M/rf_45',      'M/hgb_45'),
)


def take(X, n_base, blocks, limit=None):
    """runrel_cache 의 [R|Z|E|D] 배치에서 요청 블록 열을 뽑는다.

    limit 을 주면 각 블록의 **앞 limit 개 기저특징만** 쓴다. imu 모집단은
    기저가 45개(텔레메트리 23 + IMU 22)라 limit=23 이 "IMU 뺀 대조"가 된다.
    limit 은 슬라이스가 아니라 열 선택이므로 두 arm 의 표본 행은 동일하다.
    """
    order = 'RZED'
    take_n = n_base if limit is None else int(limit)
    idx = []
    for b in blocks:
        i = order.index(b)
        idx.append(np.arange(i * n_base, i * n_base + take_n))
    return np.ascontiguousarray(X[:, np.concatenate(idx)])


def pooled_block(score, y, mask=None):
    v = np.isfinite(score) if mask is None else (mask & np.isfinite(score))
    if v.sum() < 500 or y[v].sum() < 10 or (1 - y[v]).sum() < 10:
        return {'error': f'표본 {int(v.sum())} / 양성 {int(y[v].sum())} — 판정 불가'}
    out = {'n': int(v.sum()), 'base_rate': float(y[v].mean()),
           'auc': float(roc_auc_score(y[v], score[v])),
           'auprc': float(average_precision_score(y[v], score[v])), 'fire': {}}
    for f in FIRE:
        cut = np.quantile(score[v], 1 - f)
        p, r, f1, _ = precision_recall_fscore_support(
            y[v], (score[v] > cut).astype(int), average='binary',
            zero_division=0)
        out['fire'][f'{int(f * 100)}%'] = {'precision': float(p),
                                           'recall': float(r), 'f1': float(f1)}
    return out


def main():
    horizon = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    pop = sys.argv[2] if len(sys.argv) > 2 else 'full'
    tag = f"{pop}_h{str(horizon).replace('.', 'p')}"
    out = OUT / tag
    if out.exists():
        raise SystemExit(f'출력 덮어쓰기 거부: {out}')
    t0, log = time.time(), []

    f = CACHE / f"cache_{pop}_h{str(horizon).replace('.', 'p')}.npz"
    if not f.is_file():
        raise SystemExit(f'{f} 없음 — runrel_cache_build.py 를 먼저 돌려라')
    d = dict(np.load(f, allow_pickle=False))
    for k in ('seq', 'key', 'dom', 'grp'):
        d[k] = d[k].astype(str)
    n_base = int(d['n_base'])
    fu = d['future']
    y = (fu > TAU).astype(int)
    y2 = (fu > TAU2).astype(int)
    print(f'{pop} h={horizon}: 표본 {len(fu)} 기저특징 {n_base} '
          f'run {len(set(d["key"].tolist()))} 시퀀스 {len(set(d["seq"].tolist()))}')
    print(f'  τ=log1.25={TAU:.4f} 양성률 {y.mean():.4f} '
          f'(구 라벨 run별상위20% {d["y"].mean():.4f}, 일치율 '
          f'{np.mean(y == d["y"].astype(int)):.4f})')
    rates = [float((y[d['key'] == k]).mean()) for k in np.unique(d['key'])]
    print(f'  run별 양성률 최소 {min(rates)*100:.1f}% 중앙 '
          f'{np.median(rates)*100:.1f}% 최대 {max(rates)*100:.1f}% '
          f'← 강제되지 않는다')

    arms = ARMS_FULL if pop == 'full' else ARMS_IMU
    contrasts = CONTRASTS_FULL if pop == 'full' else CONTRASTS_IMU
    scores, aucs, timing = {}, {}, {}
    for name, blocks, mkey, limit in arms:
        X = take(d['X'], n_base, blocks, limit)
        if name == 'X/posctrl':
            X = np.column_stack([X, y.astype(np.float32)])
        ts = time.time()
        s = IC.loso(X, y, d['seq'], mkey, log)
        scores[name] = s
        aucs[name] = IC.run_auc(s, y, d['key'])
        timing[name] = time.time() - ts
        pb = pooled_block(s, y)
        if not aucs[name]:
            raise SystemExit(f'{name}: 유효 run 0 — 즉시 실패')
        print(f"  {name:<14} {blocks:<5} {mkey:<7} X{X.shape[1]:<4} "
              f"pooled AUC {pb.get('auc', float('nan')):.4f} "
              f"AUPRC {pb.get('auprc', float('nan')):.4f}  "
              f"run중앙 {np.median(list(aucs[name].values())):.4f} "
              f"({len(aucs[name])} run, {timing[name]:.0f}초)")
        if name == 'X/posctrl' and pb.get('auc', 0) < 0.99:
            raise SystemExit(f'양성 대조 pooled AUC {pb.get("auc")} < 0.99 — '
                             '누출 탐지기 고장. 전체 폐기.')

    # 기준선
    scores['B/persistence'] = d['cur'].astype(float)
    aucs['B/persistence'] = IC.run_auc(scores['B/persistence'], y, d['key'])
    # 도메인 정체성만으로 얻는 AUC. **학습 fold 행으로만** 도메인 양성률을
    # 추정한다 — 전체 y 로 계산하면 평가 행의 라벨을 쓰는 오라클이 되어
    # 대조군이 과대해진다(2026-08-11 감사 지적). 이 점수는 도메인 안에서
    # 상수라 run별 AUC 는 구조상 0.5 이고, pooled 에서만 의미가 있다.
    dprior = np.full(len(y), np.nan)
    for s_ in sorted(set(d['seq'].tolist())):
        te = d['seq'] == s_
        tr = ~te
        rate_tr = {g: float(y[tr & (d['grp'] == g)].mean())
                   for g in sorted(set(d['grp'][tr].tolist()))
                   if (tr & (d['grp'] == g)).sum() > 0}
        for g, r_ in rate_tr.items():
            dprior[te & (d['grp'] == g)] = r_
    scores['B/domain_prior'] = dprior
    aucs['B/domain_prior'] = IC.run_auc(dprior, y, d['key'])
    dom_rate = {g: float(y[d['grp'] == g].mean())
                for g in sorted(set(d['grp'].tolist()))}   # 보고용 서술만

    report = {
        'horizon_s': horizon, 'population': pop,
        'started': time.strftime('%F %T'),
        'prereg': __doc__.split('실행:')[0].strip(),
        'arms': [{'name': n, 'blocks': b, 'model': m, 'base_limit': l}
                 for n, b, m, l in arms],
        'tau': TAU, 'tau_meaning': '0.5초 창 국소 스케일오차 25% (log1.25)',
        'tau2': TAU2, 'n_samples': int(len(y)),
        'pos_rate': float(y.mean()), 'pos_rate_tau2': float(y2.mean()),
        'pos_rate_old_label': float(d['y'].mean()),
        'label_agreement_with_old': float(np.mean(y == d['y'].astype(int))),
        'run_pos_rate': {'min': min(rates), 'median': float(np.median(rates)),
                         'max': max(rates)},
        'domain_prior_rate': dom_rate,
        'timing_s': timing, 'log': log,
        'pooled': {}, 'per_run': {}, 'by_group': {},
        'contrasts': {}, 'vs_persistence': {}, 'tau2_pooled': {},
    }
    for name, s in scores.items():
        report['pooled'][name] = pooled_block(s, y)
        report['tau2_pooled'][name] = pooled_block(s, y2)
        report['per_run'][name] = FLR.aggregate(aucs[name],
                                                np.random.default_rng(0))
        grp_of = dict(zip(d['key'].tolist(), d['grp'].tolist()))
        report['by_group'][name] = {
            g: {'pooled': pooled_block(s, y, d['grp'] == g),
                'per_run': FLR.aggregate(
                    {k: v for k, v in aucs[name].items() if grp_of[k] == g},
                    np.random.default_rng(0))}
            for g in sorted(set(d['grp'].tolist()))
            if sum(1 for k in aucs[name] if grp_of[k] == g) >= 3}

    raw_p = {}
    for a, b in contrasts:
        blk = IC.paired(aucs[a], aucs[b])
        blk['verdict'] = IC.verdict(blk)
        report['contrasts'][f'{a} − {b}'] = blk
        raw_p[f'{a} − {b}'] = blk.get('permutation', {}).get('p')
    report['holm_adjusted_p'] = RC.holm(raw_p)
    for k, b in report['contrasts'].items():
        b['p_holm'] = report['holm_adjusted_p'].get(k)
        b['verdict_holm'] = (f'{b["verdict"]}(보정 후 무의미)'
                             if b['verdict'] in ('승', '패')
                             and (b['p_holm'] or 1.0) >= 0.05 else b['verdict'])
    for name, *_ in arms:
        blk = IC.paired(aucs[name], aucs['B/persistence'])
        blk['verdict'] = IC.verdict(blk)
        report['vs_persistence'][name] = blk

    out.mkdir(parents=True)
    report['finished'] = time.strftime('%F %T')
    report['elapsed_s'] = time.time() - t0
    with open(out / 'report.json', 'w', encoding='utf-8') as f2:
        json.dump(report, f2, ensure_ascii=False, indent=1)
    with open(out / 'per_run_auc.json', 'w', encoding='utf-8') as f2:
        json.dump(aucs, f2, ensure_ascii=False, indent=1)

    print(f'\n=== 절대 임계 라벨 (τ=25% 스케일오차), {pop}, h={horizon} ===')
    print(f"  {'arm':<16}{'pooled AUC':>12}{'AUPRC':>9}{'run중앙 AUC':>16}"
          f"{'발화10% 정밀도':>16}")
    for name in list(scores):
        pb, pr = report['pooled'][name], report['per_run'][name]
        prec = pb.get('fire', {}).get('10%', {}).get('precision', float('nan'))
        print(f"  {name:<16}{pb.get('auc', float('nan')):>12.4f}"
              f"{pb.get('auprc', float('nan')):>9.4f}"
              f"{pr['run_median']:>10.4f} "
              f"[{pr['run_median_ci95'][0]:.3f},{pr['run_median_ci95'][1]:.3f}]"
              f"{prec:>10.4f}")
    print('\n=== 사전등록 대비 (run별 AUC 짝지은 Δ) ===')
    for k, b in report['contrasts'].items():
        if 'error' in b:
            print(f'  {k:<32} {b["error"]}')
            continue
        print(f"  {k:<32} Δ {b['delta_run_median']:+.4f} "
              f"[{b['delta_run_median_ci95'][0]:+.4f},"
              f"{b['delta_run_median_ci95'][1]:+.4f}] "
              f"p={b['permutation']['p']:.4f} p_holm={b['p_holm']:.3f} "
              f"→ {b['verdict_holm']}")
    print('\n=== persistence 대비 skill (GT 필요 — 배포 불가 기준선) ===')
    for name, b in report['vs_persistence'].items():
        if 'error' in b:
            continue
        print(f"  {name:<16} skill {b['delta_run_median']:+.4f} "
              f"[{b['delta_run_median_ci95'][0]:+.4f},"
              f"{b['delta_run_median_ci95'][1]:+.4f}] "
              f"p={b['permutation']['p']:.4f} → {b['verdict']}")
    print(f'\n[저장] {out}   총 {time.time() - t0:.0f}초')


if __name__ == '__main__':
    main()
