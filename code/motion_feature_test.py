"""운동 특징을 넣으면 예보기가 나아지는가.

동기: 해상도 레버 분석에서 **persistence(GT 필요)가 오라클의 93%를 회수**하는데
우리 학습 예보기는 59%였다. 목표는 매우 예측 가능한데 우리가 못 따라간다.
그 간격을 메울 후보가 로그에 이미 들어 있었다.

텔레메트리 45열 중 예보기는 13열만 쓴다. 안 쓰던 것 중 살아 있는 것:

  DX, DY, DZ          프레임간 이동 (표준편차 0.002~0.003, 값이 있다)
  Yaw, Pitch, Roll    자세 (표준편차 1.5~2.2)
  num_OptKF_BA        BA 최적화 키프레임 수
  num_edges_BA        BA 간선 수

(num_MPs_BA·local_visual_BA_Err·RefRatio·Inlier는 전부 0이거나 상수인 죽은 열이다.)

**가장 유망한 것은 병진/회전 비다.** 단안에서 순수 회전은 시차를 만들지 못해
스케일이 원리적으로 관측 불가능해진다. 즉 "회전이 큰데 병진이 작은 순간"이
곧 스케일 드리프트가 커지는 순간이고, 이건 **GT 없이 관측된다.**

**새 SLAM run이 필요 없다** — 열이 이미 기록돼 있다.

세 arm을 비교한다.
  기존 13열 / 기존 + 운동 파생 / 운동 파생만

실행: python code/motion_feature_test.py results/euroc_baseline_20260801 MH
"""
import sys
from pathlib import Path

import numpy as np
import warnings

warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_forecast_generalisation as G  # noqa: E402
import classifier_trigger as CT  # noqa: E402

H = 1.0
QUANTILE = 0.80
MIN_RUNS = 5
RAW_MOTION = ('DX', 'DY', 'DZ', 'Yaw', 'Pitch', 'Roll',
              'num_OptKF_BA', 'num_edges_BA')
SMOOTH = 15          # 이동 통계 창(프레임). 20Hz 기준 약 0.75초


def angdiff(a):
    """각도 계열의 프레임간 차이. ±π 감김을 처리한다."""
    d = np.diff(a, prepend=a[:1])
    return (d + np.pi) % (2 * np.pi) - np.pi


def rolling(x, k, fn):
    """뒤를 보는 이동 통계. 미래를 참조하면 누출이다."""
    out = np.empty(len(x))
    for i in range(len(x)):
        lo = max(0, i - k + 1)
        out[i] = fn(x[lo:i + 1])
    return out


def derive(table, cols):
    """원시 열에서 물리적으로 의미 있는 특징을 만든다."""
    idx = {c: cols.index(c) for c in cols}

    def col(name):
        return table[:, idx[name]] if name in idx else None

    dx, dy, dz = col('DX'), col('DY'), col('DZ')
    yaw, pitch, roll = col('Yaw'), col('Pitch'), col('Roll')
    feats, names = [], []

    if dx is not None:
        trans = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        feats += [trans, rolling(trans, SMOOTH, np.mean),
                  rolling(trans, SMOOTH, np.std)]
        names += ['trans_mag', 'trans_mean', 'trans_std']
    if yaw is not None:
        rot = np.sqrt(angdiff(yaw) ** 2 + angdiff(pitch) ** 2
                      + angdiff(roll) ** 2)
        feats += [rot, rolling(rot, SMOOTH, np.mean),
                  rolling(rot, SMOOTH, np.std)]
        names += ['rot_mag', 'rot_mean', 'rot_std']
    if dx is not None and yaw is not None:
        # **시차 대리 지표.** 단안에서 순수 회전은 시차를 못 만들어
        # 스케일이 관측 불가능해진다. 회전 대비 병진이 작을수록 위험하다.
        ratio = np.log((trans + 1e-6) / (rot + 1e-6))
        feats += [ratio, rolling(ratio, SMOOTH, np.mean)]
        names += ['log_trans_over_rot', 'log_tr_ratio_mean']
    for name in ('num_OptKF_BA', 'num_edges_BA'):
        v = col(name)
        if v is not None:
            feats.append(v)
            names.append(name)
    if not feats:
        return None, []
    return np.column_stack(feats), names


def load(sweep, prefix):
    """운동 열을 포함해 run을 읽고 파생 특징을 붙인다."""
    original = G.FEATURE_COLUMNS
    G.FEATURE_COLUMNS = tuple(original) + RAW_MOTION
    try:
        runs = G.load_runs(Path(sweep))
    finally:
        G.FEATURE_COLUMNS = original
    if prefix:
        runs = [r for r in runs if r['seq'].startswith(prefix)]
    out = []
    for r in runs:
        base_idx = [r['cols'].index(c) for c in original if c in r['cols']]
        motion, names = derive(r['feats'], r['cols'])
        if motion is None or len(names) < 5:
            continue
        keep = np.isfinite(motion).all(1)
        if keep.sum() < 100:
            continue
        r['base'] = r['feats'][:, base_idx][keep]
        r['motion'] = motion[keep]
        r['tstamps'] = r['tstamps'][keep]
        r['motion_names'] = names
        out.append(r)
    return out


def evaluate(runs, which):
    """arm 하나를 LOSO 분류로 평가하고 run별 AUC 목록을 낸다."""
    for r in runs:
        if which == 'base':
            r['feats'] = r['base']
        elif which == 'motion':
            r['feats'] = r['motion']
        else:
            r['feats'] = np.column_stack([r['base'], r['motion']])
    try:
        X, fu, sq, _cur, _st, key = G.build_samples(runs, H)
    except G.MetricError as exc:
        raise SystemExit(f'{exc} — 판정 불가')
    labels = CT.make_labels(fu, key, QUANTILE)

    score = np.full(len(fu), np.nan)
    for s in np.unique(sq):
        te, tr = sq == s, sq != s
        if te.sum() < 50 or tr.sum() < 200:
            continue
        if labels[tr].sum() < 10 or (1 - labels[tr]).sum() < 10:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        model = LogisticRegression(max_iter=3000, C=1.0)
        model.fit((X[tr] - mu) / sd, labels[tr])
        if int(np.max(model.n_iter_)) >= model.max_iter:
            print(f'  [경고] fold {s} 미수렴')
        score[te] = model.predict_proba((X[te] - mu) / sd)[:, 1]

    # **run 키로 반환한다.** 목록 순서로 짝지으면 arm마다 살아남는 run이
    # 다를 때 엉뚱한 짝이 생긴다. 키로 맞춰야 시퀀스 수준 검정이 성립한다.
    per_run, valid = {}, np.isfinite(score)
    for k in np.unique(key):
        m = (key == k) & valid
        if m.sum() < 50 or labels[m].sum() < G.MIN_PER_CLASS \
                or (1 - labels[m]).sum() < G.MIN_PER_CLASS:
            continue
        per_run[str(k)] = float(roc_auc_score(labels[m], score[m]))
    return per_run, X.shape[1]


def main():
    sweep = sys.argv[1]
    prefix = sys.argv[2] if len(sys.argv) > 2 else ''
    runs = load(sweep, prefix)
    if len(runs) < MIN_RUNS:
        raise SystemExit(f'유효 run {len(runs)}개 — 판정 불가')
    print(f'{Path(sweep).name}{" / " + prefix if prefix else ""}: '
          f'run {len(runs)}개, h={H}초, run별 상위 20%')
    print(f'운동 파생 특징: {", ".join(runs[0]["motion_names"])}\n')

    results = {}
    print(f"  {'arm':<22}{'차원':>5}{'run별 AUC 중앙':>16}{'유효 run':>9}")
    for which, label in (('base', '기존 13열'),
                         ('motion', '운동 파생만'),
                         ('both', '기존 + 운동')):
        per_run, dim = evaluate(runs, which)
        if len(per_run) < MIN_RUNS:
            print(f'  {label:<22}{dim:>5}   유효 run {len(per_run)}개 — 판정 불가')
            continue
        results[which] = per_run
        print(f'  {label:<22}{dim:>5}'
              f'{np.median(list(per_run.values())):>16.3f}{len(per_run):>9}')

    # --- 시퀀스 수준 검정 --------------------------------------------------
    # run은 독립이 아니다(같은 시퀀스의 반복). 시퀀스로 접어야 정직하다.
    import operating_window as W
    for which, label in (('motion', '운동 파생만'), ('both', '기존 + 운동')):
        if 'base' not in results or which not in results:
            continue
        shared = sorted(set(results['base']) & set(results[which]))
        if len(shared) < MIN_RUNS:
            print(f'\n  {label}: 공통 run {len(shared)}개 — 검정 불가')
            continue
        by_seq = {}
        for k in shared:
            by_seq.setdefault(k.split('|')[0], []).append(
                results[which][k] - results['base'][k])
        folded = [float(np.median(v)) for v in by_seq.values()]
        p, n, wins = W.sign_test(folded)
        delta = np.array([results[which][k] - results['base'][k]
                          for k in shared])
        rows = [dict(tag='x', sequence=k.split('|')[0], run=k,
                     learned=results[which][k], persist=results['base'][k])
                for k in shared]
        point, lo, hi = W.cluster_bootstrap_median(rows)
        print(f'\n  === {label} vs 기존 13열 ===')
        print(f'  run 수준: 이득 중앙 {np.median(delta):+.3f}, '
              f'{int((delta > 0).sum())}/{len(delta)} 개선')
        print(f'  **시퀀스 수준**: {len(by_seq)}개 시퀀스, '
              + (f'{wins}/{n} 개선, 부호검정 p={p:.4f}' if p is not None
                 else '표본 부족'))
        if point is not None:
            print(f'  군집 부트스트랩 이득 중앙 {point:+.3f} '
                  f'[95% CI {lo:+.3f}, {hi:+.3f}]  '
                  + ('→ 0을 넘지 않는다, 유의' if lo > 0 else '→ 0을 품는다'))


if __name__ == '__main__':
    main()
