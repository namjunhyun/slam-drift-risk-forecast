"""게이지-소거 라벨로 예보기 전면 재측정 (2026-08-08).

## 왜

정본 라벨은 `check_forecast_generalisation.signed_drift` 의 부호있는 log 비
`dv = log(est_d/ref_d)` 의 **절대값**이다. 단안에서 `dv = log(g) + e` 이고
전역 게이지 `log g` 는 run 안에서 거의 상수다 (라벨 결함 검증 2026-08-08:
게이지/중앙제거산포 = EuRoC 1.37 / TUM-VI 2.11 / **KITTI 11.86**).
`eval_metrics.gauge_free_scale_drift` 는 run 중앙값으로 나눠 게이지를 지우는데
`signed_drift` 에는 그 나눗셈이 없다.

그래서 "KITTI 0.604 / EuRoC V 0.546 = 예보기가 약하다"가 예보기가 아니라
**자(ruler)의 성질**일 수 있다. 이 스크립트가 그것을 판정한다.

## 무엇을

기존 라벨과 새 라벨을 **같은 코드**로 두 벌 내서 나란히 비교한다.
  1. LOSO (23시퀀스, 3도메인 합동, zmode = global·fold 둘 다)
  2. LODO 3 fold (E/T/K 도메인 통째 제외)
  3. 짝지은 변화 (같은 run 에서 새−기존), 시퀀스 군집 부트스트랩 CI
  4. 발화 5% 정밀도, persistence 기준선 AUC

**하드체크**: 기존 라벨 결과가 저장본(final_linear_20260802/report.json,
nn_forecaster_20260802/results.json)과 1e-6 이내로 일치하지 않으면 즉시 중단.
일치하지 않는다는 것은 파이프라인이 달라졌다는 뜻이고, 그러면 두 라벨의
비교 자체가 성립하지 않는다.

## 구현상의 요점 — 라벨 외에는 아무것도 바뀌지 않는다

`G.signed_drift` 를 **게이지 소거판으로 잠깐 갈아끼운다**(`gauge_free_mode`).
`G.load_runs` 는 그 반환에 `np.abs` 를 씌우는데 Y' 는 이미 비음수라
`abs` 가 항등이다. 창 선택·GT 공백 가드·특징·타임스탬프·`build_samples`
마스크는 코드가 같으므로 바뀔 수 없고, 그것을 X·key·seq·stamps 원소단위
동일성으로 **assert 한다**.

게이지 소거 산식 자체는 `gauge_free_label.gauge_free_drift` 하나만 쓴다
(사본 금지 — 정본 규격은 label_gauge_repair_20260808/label_spec.json).

실행: nice -n 19 python code/forecaster_regauged.py
"""
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import warnings

warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_forecast_generalisation as G  # noqa: E402
import gauge_free_label as GF  # noqa: E402
import nn_forecaster as NF  # noqa: E402
import final_linear_report as FLR  # noqa: E402  (LOSO/LODO/집계 프로토콜 재사용)
import operating_window as OW  # noqa: E402  (sign_test)

ROOT = Path(__import__('os').environ.get('FK_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'results' / 'forecaster_regauged_20260808'
SAVED_REPORT = ROOT / 'results' / 'final_linear_20260802' / 'report.json'
SAVED_NN = ROOT / 'results' / 'nn_forecaster_20260802' / 'results.json'
SWEEPS = (('results/euroc_baseline_20260801', 'E'),
          ('results/tumvi_baseline_20260801', 'T'),
          ('results/kitti_baseline_20260802/full', 'K'))
GROUPS = ('E-MH', 'E-V', 'K', 'T')
TOL = 1e-6


# --- 라벨 스위치 ----------------------------------------------------------

@contextlib.contextmanager
def gauge_free_mode():
    """`G.signed_drift` 를 게이지-소거판으로 교체. 라벨 외에는 불변.

    `GF.gauge_free_drift` 가 내부에서 `G.signed_drift` 를 다시 부르므로
    호출 동안에는 원본을 되돌려 재진입을 막는다(단일 스레드 전제).
    """
    orig = G.signed_drift

    def patched(ref_pos, est_pos, stamps, window_s=G.WINDOW_S,
                max_gap_s=G.MAX_GAP_S):
        G.signed_drift = orig
        try:
            ds, mag, _gauge = GF.gauge_free_drift(
                ref_pos, est_pos, stamps, window_s=window_s,
                max_gap_s=max_gap_s)
        finally:
            G.signed_drift = patched
        return ds, mag        # load_runs 의 np.abs 는 비음수에 항등

    G.signed_drift = patched
    try:
        yield
    finally:
        G.signed_drift = orig


def load_all(gauge_free):
    ctx = gauge_free_mode() if gauge_free else contextlib.nullcontext()
    with ctx:
        runs = []
        for sweep, tag in SWEEPS:
            sub = NF.load_domain(sweep, '', tag)
            if not sub:
                raise SystemExit(f'{sweep}: 유효 run 0 — 즉시 실패')
            runs += sub
    return runs


# --- 집계 유틸 (FLR 프로토콜 재사용) --------------------------------------

def agg(aucs):
    """시퀀스 군집 부트스트랩 4000회, default_rng(0). 표본 0이면 실패."""
    if not aucs:
        raise SystemExit('AUC 표본 0 — 즉시 실패')
    return FLR.aggregate(aucs, np.random.default_rng(0))


def by_group(aucs, grp_of_seq):
    out = {}
    for g in GROUPS:
        sub = {k: v for k, v in aucs.items()
               if grp_of_seq[FLR.seq_of_key(k)] == g}
        out[g] = agg(sub)
    out['all'] = agg(aucs)
    return out


def paired_block(new, old, grp_of_seq):
    """같은 run 에서 (새 − 기존). 중앙 + 시퀀스 군집 CI + 시퀀스 부호검정."""
    shared = sorted(set(new) & set(old))
    if len(shared) < 5:
        raise SystemExit(f'짝지은 run {len(shared)}개 — 판정 불가')
    delta = {k: new[k] - old[k] for k in shared}
    out = {}
    for g in list(GROUPS) + ['all']:
        sub = {k: v for k, v in delta.items()
               if g == 'all' or grp_of_seq[FLR.seq_of_key(k)] == g}
        if not sub:
            raise SystemExit(f'{g}: 짝 표본 0 — 즉시 실패')
        by_seq = {}
        for k, v in sub.items():
            by_seq.setdefault(FLR.seq_of_key(k), []).append(v)
        folded = [float(np.median(v)) for v in by_seq.values()]
        p, n_sig, wins = OW.sign_test(folded)
        out[g] = {
            'n_runs': len(sub), 'n_seqs': len(by_seq),
            'delta_run_median': float(np.median(list(sub.values()))),
            'delta_run_median_ci95': FLR.cluster_ci(
                sub, np.random.default_rng(0)),
            'delta_seq_median': float(np.median(folded)),
            'n_runs_improved': int(sum(1 for v in sub.values() if v > 0)),
            'sign_test_seq': {'p_one_sided_gt0': p, 'n': n_sig, 'wins': wins},
        }
    return out, delta


def persistence_auc(cur, y, key):
    return FLR.keyed_run_auc(cur.astype(float), y, key)


# --- 본체 ----------------------------------------------------------------

def main():
    if OUT.exists():
        raise SystemExit(f'출력 덮어쓰기 거부: {OUT}')
    t0 = time.strftime('%H:%M:%S')
    print(f'[{t0}] 로딩 — 기존 라벨')
    runs_old = load_all(False)
    print(f'[{time.strftime("%H:%M:%S")}] 로딩 — 게이지-소거 라벨')
    runs_new = load_all(True)

    if len(runs_old) != len(runs_new):
        raise SystemExit(f'run 수 불일치 {len(runs_old)} vs {len(runs_new)}')
    for a, b in zip(runs_old, runs_new):
        assert (a['seq'], a['rep']) == (b['seq'], b['rep'])
        assert np.array_equal(a['ds'], b['ds'])
        assert np.array_equal(a['feats'], b['feats'])
        assert np.array_equal(a['tstamps'], b['tstamps'])
        assert not np.array_equal(a['mag'], b['mag']), a['seq']

    # 라벨 산식 교차확인: 패치 경로 == gauge_free_label.load_runs_gauge_free
    ref_mag = {}
    for sweep, _tag in SWEEPS:
        for r in GF.load_runs_gauge_free(ROOT / sweep):
            ref_mag[f"{r['seq']}|{r['rep']}"] = r['mag']
    n_xchk = 0
    for r in runs_new:
        k = f"{r['seq']}|{r['rep']}"
        if k in ref_mag:
            assert np.array_equal(r['mag'], ref_mag[k]), k
            n_xchk += 1
    if n_xchk < len(runs_new):
        raise SystemExit(f'교차확인 {n_xchk}/{len(runs_new)} — 부족')
    print(f'교차확인 통과: 패치 경로 mag == gauge_free_label ({n_xchk} run)')

    # --- 표본 ------------------------------------------------------------
    Xo, yo, _a, sqo, keyo, domo = NF.samples(runs_old)
    Xn, yn, _b, sqn, keyn, domn = NF.samples(runs_new)
    _Xo2, fu_o, _s, cur_o, _t, _k = G.build_samples(runs_old, NF.H)
    _Xn2, fu_n, _s2, cur_n, _t2, _k2 = G.build_samples(runs_new, NF.H)
    if not len(Xo):
        raise SystemExit('표본 0 — 즉시 실패')
    # NF.samples 는 float32 로 캐스팅하므로 직접 호출한 build_samples 의
    # float64 원본과는 같은 정밀도로 맞춰 비교한다.
    for name, a, b in (('X', Xo, Xn), ('seq', sqo, sqn), ('key', keyo, keyn),
                       ('dom', domo, domn),
                       ('Xdup', Xo, _Xo2.astype(np.float32)),
                       ('Xdup2', Xn, _Xn2.astype(np.float32))):
        if not np.array_equal(a, b):
            raise SystemExit(f'{name} 불일치 — 라벨 외의 것이 바뀌었다. 중단')
    yo_i, yn_i = yo.astype(int), yn.astype(int)
    print(f'표본 {len(Xo)}개, 특징 {Xo.shape[1]}개, run {len(runs_old)}개, '
          f'양성률 구 {yo_i.mean():.4f} / 신 {yn_i.mean():.4f}, '
          f'라벨 일치율 {float((yo_i == yn_i).mean()):.4f}')
    jac = (float((yo_i & yn_i).sum()) / max(float((yo_i | yn_i).sum()), 1.0))
    print(f'양성 Jaccard {jac:.4f}')

    grp_of_seq = {r['seq']: FLR.group_of(r['seq'], r['tag']) for r in runs_old}
    report = {
        'started': t0, 'n_runs': len(runs_old), 'n_samples': int(len(Xo)),
        'feat_names': runs_old[0]['feat_names'], 'horizon_s': NF.H,
        'label_spec': 'code/gauge_free_label.py (Y\' = |dv - median(dv)|)',
        'sample_identity': 'X/seq/key/dom 원소단위 동일 — 라벨만 교체',
        'label_overlap': {'agreement': float((yo_i == yn_i).mean()),
                          'pos_jaccard': jac,
                          'pos_rate_old': float(yo_i.mean()),
                          'pos_rate_new': float(yn_i.mean())},
        'loso': {}, 'lodo': {}, 'paired': {}, 'precision': {},
        'persistence': {}, 'per_sequence': {},
    }

    # --- LOSO ------------------------------------------------------------
    scores, aucs = {}, {}
    for lab, yv in (('old', yo_i), ('new', yn_i)):
        for zmode in ('global', 'fold'):
            print(f'[{time.strftime("%H:%M:%S")}] LOSO {lab}/{zmode}')
            s = FLR.loso_scores(Xo, yv, sqo, zmode)
            scores[(lab, zmode)] = s
            a = FLR.keyed_run_auc(s, yv, keyo)
            aucs[(lab, zmode)] = a
            report['loso'].setdefault(lab, {})[zmode] = by_group(a, grp_of_seq)

    # 하드체크 1: 기존 라벨 LOSO == 저장본
    saved = json.load(open(SAVED_REPORT, encoding='utf-8'))
    bad = []
    for zmode in ('global', 'fold'):
        for g in list(GROUPS) + ['all']:
            mine = report['loso']['old'][zmode][g]['run_median']
            ref = saved['loso'][zmode][g]['run_median']
            if abs(mine - ref) > TOL:
                bad.append((f'LOSO/{zmode}/{g}', ref, mine))
            nr = report['loso']['old'][zmode][g]['n_runs']
            if nr != saved['loso'][zmode][g]['n_runs']:
                bad.append((f'LOSO/{zmode}/{g}:n_runs',
                            saved['loso'][zmode][g]['n_runs'], nr))
    # 하드체크 1b: 시퀀스별 중앙 == nn_forecaster results.json (23개)
    prev = json.load(open(SAVED_NN, encoding='utf-8'))['loso']['linear']
    by_seq_g = {}
    for k, v in aucs[('old', 'global')].items():
        by_seq_g.setdefault(FLR.seq_of_key(k), []).append(v)
    for s_, vals in prev.items():
        mine = float(np.median(by_seq_g.get(s_, [np.nan])))
        if not np.isfinite(mine) or abs(mine - float(vals[0])) > TOL:
            bad.append((f'LOSO/seq/{s_}', float(vals[0]), mine))
    if bad:
        for n_, r_, m_ in bad:
            print(f'  [불일치] {n_}: 저장 {r_:.9f} vs 재현 {m_:.9f}')
        raise SystemExit('LOSO 재현 실패 — 파이프라인이 달라졌다. 인용 중단.')
    print(f'하드체크 통과: LOSO 기존 라벨 (그룹 10개 + 시퀀스 {len(prev)}개)')
    report['hardcheck_loso'] = (
        f'final_linear report.json loso.global/fold 그룹 10개 + '
        f'nn_forecaster results.json loso.linear 시퀀스 {len(prev)}개, |Δ|<{TOL}')

    # --- LODO ------------------------------------------------------------
    lodo_aucs = {}
    for lab, yv in (('old', yo_i), ('new', yn_i)):
        for held in ('E', 'T', 'K'):
            tr, te = domo != held, domo == held
            mu, sd = Xo[tr].mean(0), Xo[tr].std(0) + 1e-9
            s = FLR.fit_predict((Xo[tr] - mu) / sd, yv[tr], (Xo[te] - mu) / sd)
            a = FLR.keyed_run_auc(s, yv[te], keyo[te])
            lodo_aucs[(lab, held)] = a
            report['lodo'].setdefault(lab, {})[held] = agg(a)
        print(f'[{time.strftime("%H:%M:%S")}] LODO {lab} 완료')

    # 하드체크 2: 기존 라벨 LODO == 저장본 (run_median + per-run 배열)
    prev_lodo = json.load(open(SAVED_NN, encoding='utf-8'))['lodo3']
    bad = []
    for held in ('E', 'T', 'K'):
        mine = report['lodo']['old'][held]['run_median']
        ref = saved['lodo_linear'][held]['run_median']
        if abs(mine - ref) > TOL:
            bad.append((f'LODO/{held}', ref, mine))
        arr = np.sort(np.array(list(lodo_aucs[('old', held)].values())))
        sarr = np.sort(np.array(prev_lodo[held]['linear']))
        if len(arr) != len(sarr) or not np.allclose(arr, sarr, atol=TOL):
            bad.append((f'LODO/{held}:runs', float(np.median(sarr)),
                        float(np.median(arr))))
    if bad:
        for n_, r_, m_ in bad:
            print(f'  [불일치] {n_}: 저장 {r_:.9f} vs 재현 {m_:.9f}')
        raise SystemExit('LODO 재현 실패 — 인용 중단.')
    print('하드체크 통과: LODO 기존 라벨 3 fold (run_median + run별 배열)')
    report['hardcheck_lodo'] = (
        'report.json lodo_linear run_median 3개 + results.json lodo3 '
        f'run별 배열 3개, |Δ|<{TOL}')

    # --- 짝지은 변화 ------------------------------------------------------
    for zmode in ('global', 'fold'):
        blk, _d = paired_block(aucs[('new', zmode)], aucs[('old', zmode)],
                               grp_of_seq)
        report['paired'].setdefault('loso', {})[zmode] = blk
    lodo_pair = {}
    for held in ('E', 'T', 'K'):
        new, old = lodo_aucs[('new', held)], lodo_aucs[('old', held)]
        shared = sorted(set(new) & set(old))
        d = {k: new[k] - old[k] for k in shared}
        lodo_pair[held] = {
            'n_runs': len(shared),
            'delta_run_median': float(np.median(list(d.values()))),
            'delta_run_median_ci95': FLR.cluster_ci(
                d, np.random.default_rng(0)),
            'n_runs_improved': int(sum(1 for v in d.values() if v > 0)),
        }
    report['paired']['lodo'] = lodo_pair

    # --- 시퀀스별 (핵심 질문: E-V·K 가 어디서 오는가) ----------------------
    for lab in ('old', 'new'):
        per_seq = {}
        for k, v in aucs[(lab, 'fold')].items():
            per_seq.setdefault(FLR.seq_of_key(k), []).append(v)
        report['per_sequence'][lab] = {
            s_: {'group': grp_of_seq[s_], 'n_runs': len(v),
                 'median': float(np.median(v)),
                 'runs': [float(x) for x in sorted(v)]}
            for s_, v in sorted(per_seq.items())}

    # --- 정밀도 + persistence --------------------------------------------
    grp = np.array([grp_of_seq[s_] for s_ in sqo])
    for lab, yv in (('old', yo_i), ('new', yn_i)):
        report['precision'][lab] = {
            g: {zm: FLR.precision_block(scores[(lab, zm)], yv, grp == g)
                for zm in ('global', 'fold')} for g in GROUPS}
    for lab, yv, cur in (('old', yo_i, cur_o), ('new', yn_i, cur_n)):
        a = persistence_auc(cur, yv, keyo)
        report['persistence'][lab] = by_group(a, grp_of_seq)
    # persistence 도 짝지어 본다
    p_new = persistence_auc(cur_n, yn_i, keyo)
    p_old = persistence_auc(cur_o, yo_i, keyo)
    report['paired']['persistence'], _ = paired_block(p_new, p_old, grp_of_seq)

    # --- 라벨 분포 요약 ---------------------------------------------------
    dom_summary = {}
    for d in ('E', 'T', 'K'):
        m = domo == d
        dom_summary[d] = {
            'n_samples': int(m.sum()),
            'future_old_median': float(np.median(fu_o[m])),
            'future_old_q95': float(np.quantile(fu_o[m], 0.95)),
            'future_new_median': float(np.median(fu_n[m])),
            'future_new_q95': float(np.quantile(fu_n[m], 0.95)),
        }
    report['label_distribution'] = dom_summary

    OUT.mkdir(parents=True)
    report['finished'] = time.strftime('%H:%M:%S')
    with open(OUT / 'report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    with open(OUT / 'per_run_auc.json', 'w', encoding='utf-8') as f:
        json.dump({f'{lab}|{zm}': aucs[(lab, zm)]
                   for lab in ('old', 'new') for zm in ('global', 'fold')}
                  | {f'lodo|{lab}|{h}': lodo_aucs[(lab, h)]
                     for lab in ('old', 'new') for h in ('E', 'T', 'K')},
                  f, ensure_ascii=False, indent=1)

    # --- 표 ---------------------------------------------------------------
    def line(b):
        return (f"{b['run_median']:>8.3f}  "
                f"[{b['run_median_ci95'][0]:.3f}, {b['run_median_ci95'][1]:.3f}]")

    print('\n=== LOSO run별 AUC 중앙 (fold 표준화) ===')
    print(f"  {'그룹':<6}{'기존 라벨':>26}{'게이지-소거 라벨':>28}"
          f"{'짝지은 Δ':>26}")
    for g in list(GROUPS) + ['all']:
        o = report['loso']['old']['fold'][g]
        n = report['loso']['new']['fold'][g]
        p = report['paired']['loso']['fold'][g]
        print(f"  {g:<6}{line(o):>26}{line(n):>28}"
              f"   {p['delta_run_median']:+.3f} "
              f"[{p['delta_run_median_ci95'][0]:+.3f}, "
              f"{p['delta_run_median_ci95'][1]:+.3f}] "
              f"{p['n_runs_improved']}/{p['n_runs']}")
    print('\n=== LODO (도메인 통째 제외) ===')
    for h in ('E', 'T', 'K'):
        o, n = report['lodo']['old'][h], report['lodo']['new'][h]
        p = lodo_pair[h]
        print(f"  {h:<6}{line(o):>26}{line(n):>28}"
              f"   {p['delta_run_median']:+.3f} "
              f"[{p['delta_run_median_ci95'][0]:+.3f}, "
              f"{p['delta_run_median_ci95'][1]:+.3f}] "
              f"{p['n_runs_improved']}/{p['n_runs']}")
    print('\n=== persistence 기준선 (fold 무관) ===')
    for g in list(GROUPS) + ['all']:
        o, n = report['persistence']['old'][g], report['persistence']['new'][g]
        print(f'  {g:<6}{line(o):>26}{line(n):>28}')
    print('\n=== 발화 5% 정밀도 (fold 표준화) ===')
    for g in GROUPS:
        o = report['precision']['old'][g]['fold']
        n = report['precision']['new'][g]['fold']
        if 'error' in o or 'error' in n:
            print(f'  {g}: 판정 불가')
            continue
        print(f"  {g:<6} 기저 {o['base_rate']:.3f}/{n['base_rate']:.3f}  "
              f"5%: 기존 {o['rates']['5%']['precision']:.3f} → "
              f"신 {n['rates']['5%']['precision']:.3f}   "
              f"10%: {o['rates']['10%']['precision']:.3f} → "
              f"{n['rates']['10%']['precision']:.3f}")
    print(f'\n[저장] {OUT}')
    print(f'시작 {t0} → 종료 {report["finished"]}')


if __name__ == '__main__':
    main()
