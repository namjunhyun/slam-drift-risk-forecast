"""예보기 성능 올리기 — 특징축(원시 IMU) × 모델축(트리 앙상블) 동시 도전.

## 사전등록 (실행 전 고정 — 튜닝 사파리·중간폐기 금지)

**두 축을 따로 판정한다. 모집단이 다르므로 섞지 마라.**

  축 A '모델클래스'  : 3도메인 69 run / 23 시퀀스 / 23특징
                       linear23 대비 hgb·rf·et 가 이기는가
  축 B '특징추가'    : E+T 54 run / 18 시퀀스 (KITTI 는 IMU 가 없다)
                       같은 모델에서 23특징 대비 23+22(IMU) 가 이기는가

**기저 사실**: 2026-08-06 GBDT 도전은 '선형 유지'로 끝났지만 그건 **구 라벨**
(게이지 미소거, KITTI 97% 가 자)에서였다. 정본 라벨에서 트리를 시험한 기록은
없다. IMU 를 예보 특징으로 쓴 기록도 없다(`grep` 확인).

**주 지표**: run 별 ROC-AUC 의 중앙값. run 키로 짝지은 Δ.
**부 지표**: 발화 5/10% 정밀도, LODO.

**판정 규칙 (실행 전 고정)**
  1. 짝지은 Δ 의 시퀀스-군집 부트스트랩 4000회 `default_rng(0)` 95% CI 가
     0 을 포함하지 않고,
  2. 시퀀스 부호 순열(양측, n=18 이면 전수 2^18) p < 0.05 이고,
  3. 방향이 양(+) 이면 → **승**. 셋 중 하나라도 어긋나면 **무의미**,
     둘 다 음이면 **패**.
  persistence 대조를 반드시 병기한다(§6.1). 배포 축에서는 persistence 가
  GT 를 요구해 배포 불가라는 점도 함께 적는다.

**중간폐기 금지**: arm 목록은 아래 `ARMS` 로 고정한다. 결과를 보고 arm 을
추가·삭제하지 않는다. 추가하고 싶으면 **새 실행**으로 새 디렉터리에 쓴다.

**누출 대조**: `posctrl` arm 은 라벨을 특징에 섞는다. AUC≈1.0 이 아니면
누출 탐지기 자체가 고장난 것이므로 전체 결과를 폐기한다.

실행: nice -n 10 python code/imu_forecast_challenge.py
"""
import itertools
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
from sklearn.ensemble import (ExtraTreesClassifier,  # noqa: E402
                              HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_linear_report as FLR  # noqa: E402

ROOT = Path(__import__('os').environ.get('FK_ROOT', Path(__file__).resolve().parents[1]))
CACHE = ROOT / 'results' / 'imu_forecast_20260811'
OUT = ROOT / 'results' / 'imu_forecast_verdict_20260811'
BOOT = 4000
NJOBS = 6
MIN_PER_CLASS = 10
PERM_EXACT_MAX = 20          # 시퀀스 수가 이 이하면 부호 순열을 전수한다

# (arm 이름, 모집단, 특징집합, 모델키)
ARMS = (
    # --- 축 A: 모델클래스 (3도메인 23특징) ---
    ('A/linear23',   'full', 'base23', 'linear'),
    ('A/hgb23',      'full', 'base23', 'hgb'),
    ('A/hgbdef23',   'full', 'base23', 'hgb_default'),
    ('A/rf23',       'full', 'base23', 'rf'),
    ('A/et23',       'full', 'base23', 'et'),
    # --- 축 B: 특징추가 (E+T) ---
    ('B/linear23',   'imu',  'base23', 'linear'),
    ('B/linear45',   'imu',  'all45',  'linear'),
    ('B/imuonly22',  'imu',  'imu22',  'linear'),
    ('B/hgb23',      'imu',  'base23', 'hgb'),
    ('B/hgb45',      'imu',  'all45',  'hgb'),
    ('B/hgbimu22',   'imu',  'imu22',  'hgb'),
    ('B/rf23',       'imu',  'base23', 'rf'),
    ('B/rf45',       'imu',  'all45',  'rf'),
    ('B/et45',       'imu',  'all45',  'et'),
    # --- 누출 대조 ---
    ('X/posctrl',    'imu',  'poscontrol', 'linear'),
)

# 각 arm 이 "이겨야 하는" 짝 (Δ = arm − 기준). 실행 전 고정.
CONTRASTS = (
    ('A/hgb23',     'A/linear23'), ('A/hgbdef23', 'A/linear23'),
    ('A/rf23',      'A/linear23'), ('A/et23',     'A/linear23'),
    ('B/linear45',  'B/linear23'), ('B/hgb45',    'B/hgb23'),
    ('B/rf45',      'B/rf23'),     ('B/et45',     'B/rf23'),
    ('B/hgb23',     'B/linear23'), ('B/rf23',     'B/linear23'),
    ('B/imuonly22', 'B/linear23'), ('B/hgbimu22', 'B/linear23'),
)


def model(key):
    if key == 'linear':
        return LogisticRegression(max_iter=3000)
    if key == 'hgb':          # gbdt_challenge 의 hgb_reg 설정 그대로
        return HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.06, min_samples_leaf=50,
            l2_regularization=1.0, early_stopping=False, random_state=0)
    if key == 'hgb_default':
        return HistGradientBoostingClassifier(
            early_stopping=False, random_state=0)
    if key == 'rf':
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, max_features='sqrt',
            n_jobs=NJOBS, random_state=0)
    if key == 'et':
        return ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=20, max_features='sqrt',
            n_jobs=NJOBS, random_state=0)
    raise SystemExit(f'모델 키 {key} 미정의')


def features(d, which):
    n = int(d['n_base'])
    X = d['X']
    if which == 'base23':
        return X[:, :n]
    if which == 'all45':
        return X
    if which == 'imu22':
        return X[:, n:]
    if which == 'poscontrol':
        # 라벨을 특징에 섞는다 — 누출 탐지기가 살아 있는지 확인하는 양성 대조.
        return np.column_stack([X[:, :n], d['y'].astype(np.float32)])
    raise SystemExit(f'특징집합 {which} 미정의')


def loso(X, y, seq, mkey, log):
    """시퀀스 하나를 빼고 학습. 표준화는 학습 fold 통계로만 (zmode='fold')."""
    score = np.full(len(y), np.nan)
    for s in sorted(set(seq.tolist())):
        te = seq == s
        tr = ~te
        if te.sum() < 50 or tr.sum() < 200:
            log.append(f'{mkey}: fold {s} 표본부족 te={int(te.sum())} '
                       f'tr={int(tr.sum())} — 건너뜀')
            continue
        if y[tr].sum() < MIN_PER_CLASS or (1 - y[tr]).sum() < MIN_PER_CLASS:
            log.append(f'{mkey}: fold {s} 학습 클래스부족 — 건너뜀')
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        m = model(mkey).fit((X[tr] - mu) / sd, y[tr])
        if mkey == 'linear' and int(np.max(m.n_iter_)) >= 3000:
            log.append(f'{mkey}: fold {s} 로지스틱 미수렴')
        score[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
    return score


def run_auc(score, y, key):
    out = {}
    for k in sorted(set(key.tolist())):
        m = key == k
        if m.sum() < 50 or y[m].sum() < MIN_PER_CLASS \
                or (1 - y[m]).sum() < MIN_PER_CLASS \
                or not np.all(np.isfinite(score[m])):
            continue
        out[str(k)] = float(roc_auc_score(y[m], score[m]))
    return out


# --- 통계 ----------------------------------------------------------------

def by_seq_medians(delta):
    by = {}
    for k, v in delta.items():
        by.setdefault(FLR.seq_of_key(k), []).append(v)
    return {s: float(np.median(v)) for s, v in sorted(by.items())}


def sign_permutation(seq_deltas):
    """시퀀스 부호 순열, 양측. 통계량 = 시퀀스 중앙값.

    n<6 이면 p 하한 2/2^n > 0.05 라 원리적으로 판정 불가 — 그 사실을 반환에
    같이 담는다(§6.2).
    """
    d = np.array([v for v in seq_deltas.values() if np.isfinite(v)])
    n = len(d)
    if n < 3:
        return {'p': None, 'n_seqs': n, 'note': '시퀀스 3개 미만 — 판정 불가'}
    obs = float(np.median(d))
    floor = 2.0 / (2 ** n)
    if n <= PERM_EXACT_MAX:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        stats = np.median(signs * d, axis=1)
        exact = True
    else:
        rng = np.random.default_rng(0)
        signs = rng.choice((1.0, -1.0), size=(20000, n))
        stats = np.median(signs * d, axis=1)
        exact = False
    p = float((np.abs(stats) >= abs(obs) - 1e-12).mean())
    return {'p': p, 'n_seqs': n, 'exact': exact, 'p_floor': floor,
            'observed': obs,
            'note': ('시퀀스 <6 — p<0.05 원리적 불가' if n < 6 else '')}


def paired(a, b, rng_seed=0):
    """Δ = a − b (공통 run). 군집 CI + 부호 순열 + 승수."""
    keys = sorted(set(a) & set(b))
    if len(keys) < 5:
        return {'error': f'공통 run {len(keys)}개 — 판정 불가'}
    delta = {k: a[k] - b[k] for k in keys}
    seq_med = by_seq_medians(delta)
    return {
        'n_runs': len(keys), 'n_seqs': len(seq_med),
        'delta_run_median': float(np.median(list(delta.values()))),
        'delta_run_median_ci95': FLR.cluster_ci(
            delta, np.random.default_rng(rng_seed)),
        'delta_seq_median': float(np.median(list(seq_med.values()))),
        'n_runs_improved': int(sum(1 for v in delta.values() if v > 0)),
        'n_seqs_improved': int(sum(1 for v in seq_med.values() if v > 0)),
        'permutation': sign_permutation(seq_med),
        'per_seq_delta': seq_med,
    }


def verdict(blk):
    """사전등록 판정 규칙. CI·순열·방향 셋이 맞아야 승/패."""
    if 'error' in blk:
        return '판정 불가'
    lo, hi = blk['delta_run_median_ci95']
    p = blk['permutation'].get('p')
    ci_excl = (lo > 0) or (hi < 0)
    sig = p is not None and p < 0.05
    if ci_excl and sig:
        return '승' if blk['delta_run_median'] > 0 else '패'
    return '무의미'


# --- 본체 ----------------------------------------------------------------

def load(pop, h):
    tag = str(h).replace('.', 'p')
    f = CACHE / f'cache_{pop}_h{tag}.npz'
    if not f.is_file():
        raise SystemExit(f'{f} 없음 — imu_cache_build.py 를 먼저 돌려라')
    d = dict(np.load(f, allow_pickle=False))
    for k in ('seq', 'key', 'dom', 'grp'):
        d[k] = d[k].astype(str)
    return d


def main():
    horizon = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    tag = str(horizon).replace('.', 'p')
    out = OUT / f'h{tag}'
    if out.exists():
        raise SystemExit(f'출력 덮어쓰기 거부: {out}')
    t0 = time.time()
    log = []
    data = {p: load(p, horizon) for p in ('full', 'imu')}
    for p, d in data.items():
        print(f'{p}: 표본 {len(d["X"])}, 특징 {d["X"].shape[1]}, '
              f'run {len(set(d["key"].tolist()))}, '
              f'시퀀스 {len(set(d["seq"].tolist()))}, '
              f'양성률 {d["y"].mean():.4f}')

    aucs, timing, report_hardcheck = {}, {}, []
    for name, pop, feat, mkey in ARMS:
        d = data[pop]
        # dtype 은 float32 를 유지한다 — 정본(nn_forecaster.samples)이 float32 로
        # 캐스팅하므로, float64 로 올리면 저장본과 1.5e-4 어긋나 하드체크가
        # 통과하지 못한다(수치오차일 뿐이지만 재현 계약을 깬다).
        X = np.ascontiguousarray(features(d, feat))
        ts = time.time()
        s = loso(X, d['y'].astype(int), d['seq'], mkey, log)
        a = run_auc(s, d['y'].astype(int), d['key'])
        if not a:
            raise SystemExit(f'{name}: 유효 run 0 — 즉시 실패')
        aucs[name] = a
        timing[name] = time.time() - ts
        med = float(np.median(list(a.values())))
        print(f'  {name:<14} {feat:<10} {mkey:<12} '
              f'run중앙 {med:.4f}  ({len(a)} run, {timing[name]:.0f}초)')
        # 누출 대조는 즉시 확인 — 실패하면 전체 폐기
        if name == 'X/posctrl' and med < 0.99:
            raise SystemExit(f'양성 대조 AUC {med:.3f} < 0.99 — '
                             '누출 탐지기 고장. 전체 결과 폐기.')
        # 하드체크: 현행 헤드라인(정본 게이지-소거 라벨, LOSO fold, 3도메인)을
        # 1e-6 이내로 재현하지 못하면 파이프라인이 달라진 것이므로 중단한다.
        if name == 'A/linear23' and abs(horizon - 1.0) < 1e-9:
            saved = json.load(open(
                ROOT / 'results' / 'forecaster_regauged_20260808'
                / 'report.json', encoding='utf-8'))
            ref = saved['loso']['new']['fold']['all']
            if abs(med - ref['run_median']) > 1e-6 \
                    or len(a) != ref['n_runs']:
                raise SystemExit(
                    f'재현 실패: linear23 {med:.9f}/{len(a)}run vs '
                    f'저장본 {ref["run_median"]:.9f}/{ref["n_runs"]}run — 중단')
            print(f'    하드체크 통과: 저장본 {ref["run_median"]:.9f} 일치')
            report_hardcheck.append(
                f'A/linear23 == forecaster_regauged_20260808 '
                f'loso.new.fold.all ({ref["run_median"]:.9f}, |Δ|<1e-6)')

    # persistence 기준선 (모집단별)
    pers = {}
    for pop, d in data.items():
        pers[pop] = run_auc(d['cur'].astype(float), d['y'].astype(int),
                            d['key'])

    report = {
        'horizon_s': horizon, 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
        'prereg': __doc__.split('실행:')[0].strip(),
        'arms': [{'name': n, 'pop': p, 'feats': f, 'model': m}
                 for n, p, f, m in ARMS],
        'populations': {p: {'n_samples': int(len(d['X'])),
                            'n_feats': int(d['X'].shape[1]),
                            'n_runs': len(set(d['key'].tolist())),
                            'n_seqs': len(set(d['seq'].tolist())),
                            'pos_rate': float(d['y'].mean())}
                        for p, d in data.items()},
        'timing_s': timing, 'log': log, 'hardcheck': report_hardcheck,
        'summary': {}, 'by_group': {}, 'contrasts': {}, 'vs_persistence': {},
    }

    rng = np.random.default_rng(0)
    for name, pop, _f, _m in ARMS:
        report['summary'][name] = FLR.aggregate(aucs[name],
                                                np.random.default_rng(0))
        d = data[pop]
        grp_of = {k: g for k, g in zip(d['key'].tolist(), d['grp'].tolist())}
        blk = {}
        for g in sorted(set(d['grp'].tolist())):
            sub = {k: v for k, v in aucs[name].items() if grp_of[k] == g}
            if len(sub) >= 3:
                blk[g] = FLR.aggregate(sub, np.random.default_rng(0))
        report['by_group'][name] = blk
    for pop in ('full', 'imu'):
        d = data[pop]
        grp_of = {k: g for k, g in zip(d['key'].tolist(), d['grp'].tolist())}
        blk = {'all': FLR.aggregate(pers[pop], np.random.default_rng(0))}
        for g in sorted(set(d['grp'].tolist())):
            sub = {k: v for k, v in pers[pop].items() if grp_of[k] == g}
            if len(sub) >= 3:
                blk[g] = FLR.aggregate(sub, np.random.default_rng(0))
        report['by_group'][f'persistence/{pop}'] = blk

    for a, b in CONTRASTS:
        report['contrasts'][f'{a} − {b}'] = blk_ = paired(aucs[a], aucs[b])
        blk_['verdict'] = verdict(blk_)
    for name, pop, _f, _m in ARMS:
        if name.startswith('X/'):
            continue
        blk_ = paired(aucs[name], pers[pop])
        blk_['verdict'] = verdict(blk_)
        report['vs_persistence'][name] = blk_

    out.mkdir(parents=True)
    report['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    report['elapsed_s'] = time.time() - t0
    with open(out / 'report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    with open(out / 'per_run_auc.json', 'w', encoding='utf-8') as f:
        json.dump(aucs | {f'persistence/{p}': v for p, v in pers.items()},
                  f, ensure_ascii=False, indent=1)

    # --- 표 -------------------------------------------------------------
    def ci(b):
        return (f"{b['run_median']:.3f} "
                f"[{b['run_median_ci95'][0]:.3f},{b['run_median_ci95'][1]:.3f}]")

    print(f'\n=== h={horizon}초  arm 별 LOSO run중앙 AUC ===')
    for name, pop, _f, _m in ARMS:
        print(f"  {name:<14} {ci(report['summary'][name]):<24} "
              f"(모집단 {pop}, run {report['summary'][name]['n_runs']})")
    for pop in ('full', 'imu'):
        print(f"  {'persistence/' + pop:<14} "
              f"{ci(report['by_group']['persistence/' + pop]['all'])}")

    print(f'\n=== 사전등록 대비 (Δ = arm − 기준) ===')
    for k, b in report['contrasts'].items():
        if 'error' in b:
            print(f'  {k:<28} {b["error"]}')
            continue
        p = b['permutation']['p']
        print(f"  {k:<28} Δ {b['delta_run_median']:+.4f} "
              f"[{b['delta_run_median_ci95'][0]:+.4f},"
              f"{b['delta_run_median_ci95'][1]:+.4f}]  "
              f"p={p:.4f}  시퀀스승 {b['n_seqs_improved']}/{b['n_seqs']}  "
              f"→ {b['verdict']}")

    print(f'\n=== persistence 대비 (배포 불가 기준선 — 참고용) ===')
    for name, b in report['vs_persistence'].items():
        if 'error' in b:
            continue
        print(f"  {name:<14} Δ {b['delta_run_median']:+.4f} "
              f"[{b['delta_run_median_ci95'][0]:+.4f},"
              f"{b['delta_run_median_ci95'][1]:+.4f}]  "
              f"p={b['permutation']['p']:.4f} → {b['verdict']}")
    print(f'\n[저장] {out}   총 {time.time() - t0:.0f}초')
    if log:
        print(f'경고 {len(log)}건 — report.json 의 log 참조')


if __name__ == '__main__':
    main()
