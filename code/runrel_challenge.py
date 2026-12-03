"""예보기 성능 올리기 ② — run-상대 인과 정규화 × 모델클래스.

## 사전등록 (실행 전 고정)

**가설.** 이진 라벨은 run별 상위 20% 라 표적이 **run 내부 순위**인데 특징은
절대값이다. run 내부에서 "지금이 이 run 의 평소보다 얼마나 이상한가"를
직접 주면 (a) run 간 차이에 낭비되던 용량이 풀리고 (b) LOSO/도메인 이동에
강해진다. `causal_z` 는 신경망 arm 안에서만 쓰였고 선형·트리에는 미시험이다
(`runrel_features` 도입부 참조).

**블록** (전부 인과·run 내부. `runrel_features` 자체검사로 강제)
  R 원본 / Z expanding z / E EWMA z(반감기 2초) / D 0.5초 인과 델타

**모집단** (`imu_cache_build` 캐시 그대로 — 두 모집단을 섞지 마라)
  full : 3도메인 69 run / 23 시퀀스 / 23특징
  imu  : E+T  54 run / 18 시퀀스 / 45특징(23 + IMU 22)

**판정 규칙** (`imu_forecast_challenge.verdict` 와 동일, 실행 전 고정)
  짝지은 Δ 의 시퀀스-군집 부트스트랩 4000회 `default_rng(0)` 95% CI 가 0 을
  배제 AND 시퀀스 부호 순열(양측·전수) p<0.05 → 방향대로 승/패. 아니면 무의미.
  persistence 대조 병기(§6.1). persistence 는 GT 를 요구해 배포 불가라는 점
  명시.

**다중비교.** 아래 CONTRASTS 8개를 사전에 고정한다. 결과를 보고 arm 을
추가·삭제하지 않는다. 8개 중 하나가 p<0.05 를 우연히 넘을 확률은 대략
1−0.95^8 ≈ 0.34 이므로, **주장은 Holm 보정 후에도 살아남는 것만** 한다
(보정값을 report 에 같이 싣는다).

**하드체크.** `C/linear_R` 은 `A/linear23` 과 같은 설정이므로
`forecaster_regauged_20260808` 저장본 0.645409132 를 1e-6 이내로 재현해야
한다. 아니면 즉시 중단.

실행: nice -n 10 python code/runrel_challenge.py [h]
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_linear_report as FLR  # noqa: E402
import imu_forecast_challenge as IC  # noqa: E402  (loso/run_auc/paired/verdict)
import runrel_features as RR  # noqa: E402

ROOT = Path(__import__('os').environ.get('FK_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'results' / 'runrel_verdict_20260811'

# (arm, 모집단, 특징집합, 블록, 모델)
ARMS = (
    ('C/linear_R',    'full', 'base23', 'R',    'linear'),
    ('C/linear_RZE',  'full', 'base23', 'RZE',  'linear'),
    ('C/hgb_R',       'full', 'base23', 'R',    'hgb'),
    ('C/hgb_RZE',     'full', 'base23', 'RZE',  'hgb'),
    ('C/hgb_Z',       'full', 'base23', 'Z',    'hgb'),
    ('C/hgb_RZED',    'full', 'base23', 'RZED', 'hgb'),
    ('C/rf_RZE',      'full', 'base23', 'RZE',  'rf'),
    ('D/hgb_R45',     'imu',  'all45',  'R',    'hgb'),
    ('D/hgb_RZE45',   'imu',  'all45',  'RZE',  'hgb'),
    ('D/hgb_RZE23',   'imu',  'base23', 'RZE',  'hgb'),
)

CONTRASTS = (
    ('C/linear_RZE', 'C/linear_R'),
    ('C/hgb_RZE',    'C/hgb_R'),
    ('C/hgb_Z',      'C/hgb_R'),
    ('C/hgb_RZED',   'C/hgb_RZE'),
    ('C/rf_RZE',     'C/hgb_RZE'),
    ('C/hgb_R',      'C/linear_R'),
    ('D/hgb_RZE45',  'D/hgb_R45'),
    ('D/hgb_RZE45',  'D/hgb_RZE23'),
)


def holm(pvals):
    """Holm-Bonferroni 보정. 입력 {이름: p}, 반환 {이름: 보정 p}."""
    items = sorted((p, k) for k, p in pvals.items() if p is not None)
    m, out, running = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    for k, p in pvals.items():
        if p is None:
            out[k] = None
    return out


def main():
    horizon = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    tag = str(horizon).replace('.', 'p')
    out = OUT / f'h{tag}'
    if out.exists():
        raise SystemExit(f'출력 덮어쓰기 거부: {out}')
    t0 = time.time()
    log, hard = [], []
    data = {p: IC.load(p, horizon) for p in ('full', 'imu')}

    # 블록 사전계산 (arm 마다 다시 만들면 EWMA 루프가 낭비된다)
    RR._selftest_causal()
    RR._selftest_boundary()
    RR._selftest_sensitive()
    print('runrel 자체검사 통과 (인과성 / run 경계 / 민감도)')
    built = {}
    for pop, d in data.items():
        for feat in ('base23', 'all45'):
            if pop == 'full' and feat == 'all45':
                continue
            base = IC.features(d, feat)
            for blocks in ('R', 'Z', 'RZE', 'RZED'):
                if pop == 'imu' and blocks in ('Z', 'RZED'):
                    continue
                ts = time.time()
                built[(pop, feat, blocks)] = RR.build(
                    base, d['key'], d['stamps'], blocks)
                print(f'  블록 {pop}/{feat}/{blocks}: '
                      f'{built[(pop, feat, blocks)].shape} '
                      f'({time.time() - ts:.0f}초)')

    aucs, timing = {}, {}
    for name, pop, feat, blocks, mkey in ARMS:
        d = data[pop]
        X = np.ascontiguousarray(built[(pop, feat, blocks)])
        ts = time.time()
        s = IC.loso(X, d['y'].astype(int), d['seq'], mkey, log)
        a = IC.run_auc(s, d['y'].astype(int), d['key'])
        if not a:
            raise SystemExit(f'{name}: 유효 run 0 — 즉시 실패')
        aucs[name] = a
        timing[name] = time.time() - ts
        med = float(np.median(list(a.values())))
        print(f'  {name:<16} {feat:<7} {blocks:<5} {mkey:<7} X{X.shape[1]:<4} '
              f'run중앙 {med:.4f} ({len(a)} run, {timing[name]:.0f}초)')
        if name == 'C/linear_R' and abs(horizon - 1.0) < 1e-9:
            ref = json.load(open(
                ROOT / 'results' / 'forecaster_regauged_20260808'
                / 'report.json', encoding='utf-8'))['loso']['new']['fold']['all']
            if abs(med - ref['run_median']) > 1e-6 or len(a) != ref['n_runs']:
                raise SystemExit(f'재현 실패 {med:.9f} vs '
                                 f'{ref["run_median"]:.9f} — 중단')
            hard.append(f'C/linear_R == 저장본 {ref["run_median"]:.9f} (|Δ|<1e-6)')
            print('    하드체크 통과')

    pers = {p: IC.run_auc(d['cur'].astype(float), d['y'].astype(int), d['key'])
            for p, d in data.items()}

    report = {
        'horizon_s': horizon, 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
        'prereg': __doc__.split('실행:')[0].strip(),
        'arms': [{'name': n, 'pop': p, 'feats': f, 'blocks': b, 'model': m}
                 for n, p, f, b, m in ARMS],
        'populations': {p: {'n_samples': int(len(d['X'])),
                            'n_runs': len(set(d['key'].tolist())),
                            'n_seqs': len(set(d['seq'].tolist()))}
                        for p, d in data.items()},
        'hardcheck': hard, 'timing_s': timing, 'log': log,
        'summary': {}, 'by_group': {}, 'contrasts': {}, 'vs_persistence': {},
    }
    for name, pop, _f, _b, _m in ARMS:
        report['summary'][name] = FLR.aggregate(aucs[name],
                                                np.random.default_rng(0))
        d = data[pop]
        grp_of = dict(zip(d['key'].tolist(), d['grp'].tolist()))
        report['by_group'][name] = {
            g: FLR.aggregate({k: v for k, v in aucs[name].items()
                              if grp_of[k] == g}, np.random.default_rng(0))
            for g in sorted(set(d['grp'].tolist()))
            if sum(1 for k in aucs[name] if grp_of[k] == g) >= 3}
    for pop in ('full', 'imu'):
        d = data[pop]
        grp_of = dict(zip(d['key'].tolist(), d['grp'].tolist()))
        report['by_group'][f'persistence/{pop}'] = {
            'all': FLR.aggregate(pers[pop], np.random.default_rng(0))} | {
            g: FLR.aggregate({k: v for k, v in pers[pop].items()
                              if grp_of[k] == g}, np.random.default_rng(0))
            for g in sorted(set(d['grp'].tolist()))
            if sum(1 for k in pers[pop] if grp_of[k] == g) >= 3}

    raw_p = {}
    for a, b in CONTRASTS:
        blk = IC.paired(aucs[a], aucs[b])
        blk['verdict'] = IC.verdict(blk)
        report['contrasts'][f'{a} − {b}'] = blk
        raw_p[f'{a} − {b}'] = blk.get('permutation', {}).get('p')
    report['holm_adjusted_p'] = holm(raw_p)
    for k, b in report['contrasts'].items():
        b['p_holm'] = report['holm_adjusted_p'].get(k)
        if b['verdict'] in ('승', '패') and (b['p_holm'] or 1.0) >= 0.05:
            b['verdict_holm'] = f'{b["verdict"]}(보정 후 무의미)'
        else:
            b['verdict_holm'] = b['verdict']
    for name, pop, _f, _b, _m in ARMS:
        blk = IC.paired(aucs[name], pers[pop])
        blk['verdict'] = IC.verdict(blk)
        report['vs_persistence'][name] = blk

    out.mkdir(parents=True)
    report['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    report['elapsed_s'] = time.time() - t0
    with open(out / 'report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    with open(out / 'per_run_auc.json', 'w', encoding='utf-8') as f:
        json.dump(aucs | {f'persistence/{p}': v for p, v in pers.items()},
                  f, ensure_ascii=False, indent=1)

    def ci(b):
        return (f"{b['run_median']:.3f} "
                f"[{b['run_median_ci95'][0]:.3f},{b['run_median_ci95'][1]:.3f}]")

    print(f'\n=== h={horizon}초 arm 별 LOSO run중앙 AUC ===')
    for name, pop, _f, _b, _m in ARMS:
        print(f"  {name:<16} {ci(report['summary'][name]):<24} (모집단 {pop})")
    for pop in ('full', 'imu'):
        print(f"  {'persistence/' + pop:<16} "
              f"{ci(report['by_group']['persistence/' + pop]['all'])}")
    print('\n=== 사전등록 대비 (Δ = arm − 기준) ===')
    for k, b in report['contrasts'].items():
        if 'error' in b:
            print(f'  {k:<34} {b["error"]}')
            continue
        print(f"  {k:<34} Δ {b['delta_run_median']:+.4f} "
              f"[{b['delta_run_median_ci95'][0]:+.4f},"
              f"{b['delta_run_median_ci95'][1]:+.4f}] "
              f"p={b['permutation']['p']:.4f} "
              f"p_holm={b['p_holm']:.3f} "
              f"시퀀스승 {b['n_seqs_improved']}/{b['n_seqs']} "
              f"→ {b['verdict_holm']}")
    print('\n=== persistence 대비 (배포 불가 기준선) ===')
    for name, b in report['vs_persistence'].items():
        if 'error' in b:
            continue
        print(f"  {name:<16} Δ {b['delta_run_median']:+.4f} "
              f"[{b['delta_run_median_ci95'][0]:+.4f},"
              f"{b['delta_run_median_ci95'][1]:+.4f}] "
              f"p={b['permutation']['p']:.4f} → {b['verdict']}")
    print(f'\n[저장] {out}   총 {time.time() - t0:.0f}초')


if __name__ == '__main__':
    main()
