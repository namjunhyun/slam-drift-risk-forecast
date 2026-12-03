"""최종 모델(3도메인 합동 선형) 종합 보고 + 배포물 재적합.

LODO 재대결에서 선형이 확정된 뒤(LODO3_VERDICT_2026-08-02.md) 남은 세 가지를
한 번에 처리한다. 전부 **새 디렉토리**에 쓴다 — results/ 기존 산출물 불변.

  1. LOSO 재현 + 군집 CI
     nn_forecaster.py 의 3도메인 LOSO(linear)를 그대로 재현하고, 저장된
     results.json 과 시퀀스별 중앙값이 일치하는지 **하드 체크**한다
     (기존 결론은 재현 후 인용). 그 위에 시퀀스-군집 부트스트랩 CI를 얹는다
     — run 3개는 같은 시퀀스의 반복이라 독립이 아니다.

  2. 집계 두 벌 병기
     이제까지 두 집계가 섞여 있었다:
       run-중앙   = run별 AUC의 중앙 (classifier_trigger·motion 계열, 0.773 등)
       seq-중앙   = 시퀀스별 run-중앙의 중앙 (재대결 표, 0.829 등)
     비교 오염을 막기 위해 **둘 다** 계산해 명시한다. 서로 섞어 쓰지 말 것.

  3. 정밀도 곡선 재계산
     기존 헤드라인 0.63(발화 10%)은 단일도메인 13특징 분류+윈저 모델이다
     (results/trigger_classifier_20260801/euroc_mh.txt). 같은 모집단(E-MH 표본)
     · 같은 발화 규칙(통합 점수의 전역 상위 X%)으로 최종 모델의 곡선을 다시
     잰다. 프로토콜 차이는 표준화(전역 vs fold)와 윈저 유무 — note 에 남긴다.

  4. 배포물 재적합
     69 run 전체로 로지스틱을 다시 맞춰 linear_joint_3dom.json 저장.
     기존 2도메인 배포물(nn_forecaster_20260802/linear_joint.json)은 불변.

부수 검증: LOSO 의 전역 표준화(문맥: nn_forecaster 는 mu/sd 를 전체 표본으로
계산했다 — 모멘트가 held-out 을 살짝 본다)를 fold-내 표준화와 비교해 차이가
0.005 를 넘으면 경고를 남긴다.

실행: python code/final_linear_report.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_forecaster as NF  # noqa: E402  (load_domain·samples 재사용 — 사본 금지)

ROOT = Path(__import__('os').environ.get('FK_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'results' / 'final_linear_20260802'
PREV = ROOT / 'results' / 'nn_forecaster_20260802' / 'results.json'
FIRE_RATES = (0.05, 0.10, 0.20, 0.30)
BOOT = 4000
MIN_POOL = 500           # classifier_trigger 와 같은 통합 표본 하한


def group_of(seq, tag):
    if tag == 'E':
        return 'E-MH' if seq.startswith('MH') else 'E-V'
    return tag


def keyed_run_auc(score, y, key):
    """run키 → AUC. 가드는 nn_forecaster.per_run_auc 와 동일."""
    out = {}
    for k in np.unique(key):
        m = key == k
        if m.sum() < 50 or y[m].sum() < NF.MIN_PER_CLASS \
                or (1 - y[m]).sum() < NF.MIN_PER_CLASS \
                or not np.all(np.isfinite(score[m])):
            continue
        out[str(k)] = float(roc_auc_score(y[m], score[m]))
    return out


def fit_predict(Xtr, ytr, Xte):
    m = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
    if int(np.max(m.n_iter_)) >= 3000:
        print('  [경고] 로지스틱 미수렴 fold 발견')
    return m.predict_proba(Xte)[:, 1]


def loso_scores(X, y, sq, zmode):
    score = np.full(len(y), np.nan)
    if zmode == 'global':
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - mu) / sd
    for s in sorted(set(sq)):
        te = sq == s
        if te.sum() < 50:
            continue
        if zmode == 'global':
            score[te] = fit_predict(Z[~te], y[~te], Z[te])
        else:
            mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-9
            score[te] = fit_predict((X[~te] - mu) / sd, y[~te],
                                    (X[te] - mu) / sd)
    return score


def seq_of_key(k):
    return k.rsplit('|', 1)[0]


def cluster_ci(aucs_by_run, rng):
    """시퀀스-군집 부트스트랩: 시퀀스를 재표집하고 그 run AUC 를 모아 중앙."""
    by_seq = {}
    for k, v in aucs_by_run.items():
        by_seq.setdefault(seq_of_key(k), []).append(v)
    seqs = sorted(by_seq)
    stats = []
    for _ in range(BOOT):
        pick = rng.choice(len(seqs), len(seqs))
        pool = [v for i in pick for v in by_seq[seqs[i]]]
        stats.append(np.median(pool))
    return [float(np.percentile(stats, 2.5)),
            float(np.percentile(stats, 97.5))]


def aggregate(aucs_by_run, rng):
    by_seq = {}
    for k, v in aucs_by_run.items():
        by_seq.setdefault(seq_of_key(k), []).append(v)
    runs = list(aucs_by_run.values())
    seq_med = [float(np.median(v)) for v in by_seq.values()]
    return {
        'n_runs': len(runs), 'n_seqs': len(by_seq),
        'run_median': float(np.median(runs)),
        'run_median_ci95': cluster_ci(aucs_by_run, rng),
        'seq_median_of_medians': float(np.median(seq_med)),
    }


def precision_block(score, y, mask):
    v = mask & np.isfinite(score)
    if v.sum() < MIN_POOL:
        return {'error': f'통합 표본 {int(v.sum())}개 — 판정 불가'}
    rows = {}
    for frac in FIRE_RATES:
        cut = np.quantile(score[v], 1 - frac)
        p, r, f1, _ = precision_recall_fscore_support(
            y[v], (score[v] > cut).astype(int), average='binary',
            zero_division=0)
        rows[f'{int(frac * 100)}%'] = {
            'precision': float(p), 'recall': float(r), 'f1': float(f1)}
    return {'n_samples': int(v.sum()), 'base_rate': float(y[v].mean()),
            'rates': rows}


def main():
    if OUT.exists():
        raise SystemExit(f'출력 덮어쓰기 거부: {OUT}')
    t0 = time.strftime('%H:%M:%S')
    rng = np.random.default_rng(0)

    E = NF.load_domain('results/euroc_baseline_20260801', '', 'E')
    T = NF.load_domain('results/tumvi_baseline_20260801', '', 'T')
    K = NF.load_domain('results/kitti_baseline_20260802/full', '', 'K')
    all_runs = E + T + K
    X, y, _aux, sq, key, dom = NF.samples(all_runs)
    if not len(X):
        raise SystemExit('표본 0 — 판정 불가')
    yi = y.astype(int)
    grp_of_seq = {r['seq']: group_of(r['seq'], r['tag']) for r in all_runs}
    grp = np.array([grp_of_seq[s] for s in sq])
    groups = sorted(set(grp))
    print(f'run {len(all_runs)}개(E {len(E)}/T {len(T)}/K {len(K)}), '
          f'표본 {len(X)}개, 특징 {X.shape[1]}개, 그룹 {groups}')

    # --- 1. LOSO 두 변형 ---------------------------------------------------
    report = {'started': t0, 'n_runs': len(all_runs), 'n_samples': int(len(X)),
              'feat_names': all_runs[0]['feat_names'], 'loso': {},
              'precision': {}, 'lodo_linear': {}}
    scores = {}
    for zmode in ('global', 'fold'):
        scores[zmode] = loso_scores(X, yi, sq, zmode)
        aucs = keyed_run_auc(scores[zmode], yi, key)
        blk = {g: aggregate({k: v for k, v in aucs.items()
                             if grp_of_seq[seq_of_key(k)] == g}, rng)
               for g in groups}
        blk['all'] = aggregate(aucs, rng)
        report['loso'][zmode] = blk

    # 재현 하드 체크: 전역 표준화 LOSO 의 시퀀스별 중앙 == results.json
    prev = json.load(open(PREV, encoding='utf-8'))['loso']['linear']
    aucs_g = keyed_run_auc(scores['global'], yi, key)
    by_seq = {}
    for k, v in aucs_g.items():
        by_seq.setdefault(seq_of_key(k), []).append(v)
    bad = []
    for s, vals in prev.items():
        mine = float(np.median(by_seq.get(s, [np.nan])))
        if not np.isfinite(mine) or abs(mine - float(vals[0])) > 1e-6:
            bad.append((s, float(vals[0]), mine))
    if bad:
        for s, old, mine in bad:
            print(f'  [불일치] {s}: 저장 {old:.6f} vs 재현 {mine:.6f}')
        raise SystemExit('LOSO 재현 실패 — 파이프라인이 달라졌다. 인용 중단.')
    print(f'재현 체크 통과: LOSO(linear) 시퀀스 {len(prev)}개 전부 일치')
    report['reproduction_check'] = f'results.json loso.linear {len(prev)}개 일치'

    # 전역/fold 표준화 차이 감시
    for g in groups + ['all']:
        d = abs(report['loso']['global'][g]['run_median']
                - report['loso']['fold'][g]['run_median'])
        if d > 0.005:
            print(f'  [경고] {g}: 전역 vs fold 표준화 run-중앙 차 {d:.4f}')

    # --- 2. 정밀도 곡선 (fold 표준화 = 배포 현실형) -------------------------
    for g in groups:
        report['precision'][g] = {
            zm: precision_block(scores[zm], yi, grp == g)
            for zm in ('global', 'fold')}
    report['precision_note'] = (
        '기존 헤드라인 0.626(발화 10%)은 단일도메인 13특징 분류+윈저 '
        '(trigger_classifier_20260801/euroc_mh.txt). 여기는 3도메인 합동 '
        '23특징, 윈저 없음. 발화 규칙은 동일(그룹 통합 점수의 전역 상위 X%).')

    # --- 3. LODO(linear) 재현 + 시퀀스 군집 CI ------------------------------
    prev_lodo = json.load(open(PREV, encoding='utf-8'))['lodo3']
    for held in ('E', 'T', 'K'):
        tr, te = dom != held, dom == held
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        s = fit_predict((X[tr] - mu) / sd, yi[tr], (X[te] - mu) / sd)
        aucs = keyed_run_auc(s, yi[te], key[te])
        mine = np.array([aucs[k] for k in sorted(aucs)])
        saved = np.array(prev_lodo[held]['linear'])
        if len(mine) != len(saved) or not np.allclose(
                np.sort(mine), np.sort(saved), atol=1e-6):
            raise SystemExit(f'LODO {held} 재현 실패 — 인용 중단')
        report['lodo_linear'][held] = aggregate(aucs, rng)
    print('재현 체크 통과: LODO(linear) 3개 held-out 전부 일치')

    # --- 4. 배포물 재적합 (69 run 전체) -------------------------------------
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression(max_iter=3000).fit((X - mu) / sd, yi)
    assert int(np.max(m.n_iter_)) < 3000, '배포 적합 미수렴'
    deploy = {
        'kind': 'joint_linear_logistic',
        'trained_on': (f'EuRoC full ({len(E)} runs, incl V) + '
                       f'TUM-VI ({len(T)} runs) + KITTI ({len(K)} runs)'),
        'n_samples': int(len(X)), 'horizon_s': NF.H,
        'feat_names': all_runs[0]['feat_names'],
        'mu': mu.tolist(), 'sd': sd.tolist(),
        'coef': m.coef_[0].tolist(), 'intercept': float(m.intercept_[0]),
        'eval_protocol': ('cross-domain LOSO / LODO — 집계 두 벌 '
                          '(run_median·seq_median_of_medians) report.json 참조'),
        'loso_run_median': {g: report['loso']['global'][g]['run_median']
                            for g in groups},
        'lodo_run_median': {h: report['lodo_linear'][h]['run_median']
                            for h in ('E', 'T', 'K')},
        'note': ('LODO 재대결에서 NN(tcn/tfm 앙상블)이 선형을 유의하게 이기지 '
                 '못함 — LODO3_VERDICT_2026-08-02.md. 2도메인 구판은 '
                 'nn_forecaster_20260802/linear_joint.json (불변 보존).'),
    }

    OUT.mkdir(parents=True)
    report['finished'] = time.strftime('%H:%M:%S')
    with open(OUT / 'report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    with open(OUT / 'linear_joint_3dom.json', 'w', encoding='utf-8') as f:
        json.dump(deploy, f, ensure_ascii=False, indent=1)

    # --- 표 출력 ------------------------------------------------------------
    print('\n=== 최종 모델 LOSO (전역 표준화 = 저장본과 동일 프로토콜) ===')
    print(f"  {'그룹':<7}{'run중앙':>9}{'  95% CI(seq군집)':>19}"
          f"{'seq중앙':>9}{'runs':>6}")
    for g in groups + ['all']:
        b = report['loso']['global'][g]
        print(f"  {g:<7}{b['run_median']:>9.3f}"
              f"   [{b['run_median_ci95'][0]:.3f}, {b['run_median_ci95'][1]:.3f}]"
              f"{b['seq_median_of_medians']:>9.3f}{b['n_runs']:>6}")
    print('\n=== LODO linear + 시퀀스 군집 CI ===')
    for h in ('E', 'T', 'K'):
        b = report['lodo_linear'][h]
        print(f"  {h:<7}{b['run_median']:>9.3f}"
              f"   [{b['run_median_ci95'][0]:.3f}, {b['run_median_ci95'][1]:.3f}]"
              f"{b['n_runs']:>6}")
    print('\n=== 정밀도 (fold 표준화, 그룹 내 전역 상위 X% 발화) ===')
    for g in groups:
        blk = report['precision'][g]['fold']
        if 'error' in blk:
            print(f'  {g}: {blk["error"]}')
            continue
        row = '  '.join(f"{r}: {blk['rates'][r]['precision']:.3f}"
                        for r in blk['rates'])
        print(f'  {g:<7} 기저 {blk["base_rate"]:.3f} | {row}')
    print(f'\n[저장] {OUT}/report.json, linear_joint_3dom.json')
    print(f'시작 {t0} → 종료 {report["finished"]}')


if __name__ == '__main__':
    main()
