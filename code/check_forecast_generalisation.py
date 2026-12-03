"""예보가 다른 데이터셋에서도 성립하는가 — 트리거 AUC로 확인한다.

OpenLORIS에서 얻은 결론(`TRIGGER_AUC_2026-08-01.md`)은 이랬다.

  run별 임계, 사건 창 [t+h, t+h+0.5초], run별 ROC-AUC 중앙값
    learned      0.720 / 0.749 / 0.748   (h = 0.5 / 1 / 2.5초)
    VarMPDepth   0.670 / 0.688 / 0.709
    MatchedInlier 0.663 / 0.688 / 0.596
    persistence  0.642 / 0.573 / 0.516

핵심은 **리드타임이 길어질수록 예보와 반응형의 격차가 벌어진다**는 것이다.
persistence가 2.5초에서 무작위까지 무너지는 동안 학습 모델은 버틴다.
이것이 EuRoC(드론, 6-DoF, 격렬한 운동)에서도 성립하는지 같은 코드로 잰다.

설계상 반드시 지켜야 할 두 가지 — 둘 다 OpenLORIS에서 한 번씩 틀렸다.
  1. 사건 창이 **t보다 h만큼 뒤에서 시작**해야 한다. 현재 시점을 포함하면
     "현재값 > 임계 ⟹ 사건 1"이 되어 persistence가 자동으로 완벽해진다(AUC 0.998).
  2. 임계는 **run별**이어야 한다. 전역 임계면 "어느 run인가"만 맞혀도 AUC가
     올라간다(시퀀스 간 드리프트 수준이 24.9배 차이 났다).

실행:
  python code/check_forecast_generalisation.py results/euroc_baseline_20260801
"""
import sys
import json
import collections
from pathlib import Path

import numpy as np
import warnings

warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics import load_tum, associate, MetricError  # noqa: E402

WINDOW_S = 0.5          # 국소 드리프트 창. Q11에서 확인된 동작 구간
EVENT_W = 0.5           # 사건 창 길이
HORIZONS = (0.5, 1.0, 2.5)
QUANTILE = 0.80         # run별 상위 20%를 '어려움'으로
ALPHA = 10.0
MIN_ROWS = 100
MIN_PER_CLASS = 10      # run별 AUC를 인정하는 최소 양/음 표본 수.
                        # 검수(2026-08-01)에서 스크립트마다 8과 10이 갈려
                        # 같은 스윕의 "유효 run" 집합이 표마다 달랐다 — 여기로 통일
# GT 공백 허용치. 창의 실제 시간 폭이 window_s + 이 값을 넘으면 공백을 건너뛴
# 것으로 보고 버린다. 표본 간격(0.05초)의 몇 배 여유.
MAX_GAP_S = 0.25

# 예보기 입력으로 쓸 텔레메트리 열. 이미지 통계·기하·매칭을 모두 포함한다.
FEATURE_COLUMNS = (
    'Brightness', 'Contrast', 'Entropy', 'Laplacian',
    'AvgMPDepth', 'VarMPDepth', 'PrePOOutlier', 'PrePOKeyMapLoss', 'Inlier',
    'PostPOOutlier', 'PostPOKeyMapLoss', 'MatchedInlier', 'NumberKeyPoints',
)


def read_telemetry(path: Path):
    """log.csv → (스탬프[초], {열이름: 값})."""
    rows = [line.split(',') for line in
            path.read_text().splitlines() if line.strip()]
    if len(rows) < MIN_ROWS:
        raise MetricError(f'텔레메트리 {len(rows)}행 — 부족')
    header = [h.strip() for h in rows[0]]
    body = np.array([[float(v) if v.strip() else np.nan for v in r]
                     for r in rows[1:] if len(r) == len(header)])
    if len(body) < MIN_ROWS:
        raise MetricError(f'파싱된 텔레메트리 {len(body)}행 — 부족')
    table = {name: body[:, i] for i, name in enumerate(header)}
    if 'TimeStamp' not in table:
        raise MetricError('TimeStamp 열이 없다')
    stamps = table['TimeStamp']
    # 나노초로 기록된 경우가 있어 초 단위로 맞춘다.
    if np.nanmedian(stamps) > 1e12:
        stamps = stamps / 1e9
    return stamps, table


def signed_drift(ref_pos, est_pos, stamps, window_s=WINDOW_S,
                 max_gap_s=MAX_GAP_S):
    """[t, t+W] 변위 크기의 log 비. **GT 공백을 건너뛰는 창은 버린다.**

    TUM-VI는 mocap이 방 안만 덮어 시퀀스 중간에 수백 초짜리 GT 공백이 있다
    (corridor1은 299.5초 중 247.5초가 한 덩어리로 비어 있다). 그 공백을 사이에
    둔 두 시점으로 "0.5초 창의 변위비"를 계산하면 실제로는 수백 초 간격의
    변위를 0.5초로 착각해 라벨이 완전히 망가진다.

    `searchsorted`는 공백 여부를 모르므로 창의 실제 시간 폭을 직접 확인하고
    `window_s`의 몇 배를 넘으면 버린다.
    """
    ahead = np.searchsorted(stamps, stamps + window_s)
    ok = ahead < len(stamps)
    idx = np.flatnonzero(ok)
    end = ahead[ok]
    span = stamps[end] - stamps[idx]
    ref_d = np.linalg.norm(ref_pos[end] - ref_pos[idx], axis=1)
    est_d = np.linalg.norm(est_pos[end] - est_pos[idx], axis=1)
    # 창이 요청 길이보다 크게 벌어지면 공백을 건너뛴 것이다.
    good = (ref_d > 1e-4) & (est_d > 1e-9) & (span <= window_s + max_gap_s)
    dropped = int((span > window_s + max_gap_s).sum())
    if good.sum() < 30:
        raise MetricError(
            f'유효 창 {int(good.sum())}개 (공백으로 버린 창 {dropped}개)')
    return stamps[idx][good], np.log(est_d[good] / ref_d[good])


def load_runs(sweep: Path):
    report = sweep / 'report.json'
    if not report.is_file():
        raise SystemExit(f'{report} 없음')
    out = []
    dropped = []
    for rec in json.load(open(report))['runs']:
        run_dir = Path(rec['run_dir'])
        try:
            ref = load_tum(run_dir / 'ground_truth_tum.txt')
            est = load_tum(run_dir / 'trajectory_seconds.txt')
            ri, ei = associate(ref, est, max_diff_s=0.02)
            if len(ri) < MIN_ROWS:
                continue
            ds, dv = signed_drift(ref.positions[ri], est.positions[ei],
                                  est.stamps[ei])
            tstamps, table = read_telemetry(run_dir / 'logs' / 'log.csv')
            cols = [c for c in FEATURE_COLUMNS if c in table]
            if len(cols) < 5:
                continue
            feats = np.column_stack([table[c] for c in cols])
            keep = np.isfinite(feats).all(1)
            if keep.sum() < MIN_ROWS:
                continue
            out.append(dict(seq=rec['sequence'], rep=rec['repetition'],
                            ds=ds, mag=np.abs(dv),
                            tstamps=tstamps[keep], feats=feats[keep],
                            cols=cols))
        except (MetricError, FileNotFoundError, OSError, ValueError) as exc:
            # 예상된 데이터 결손(짧은 run, GT 공백)과 진짜 회귀(형식 변경으로
            # 전 run이 ValueError)를 구분할 수 없으므로 **조용히 버리지 않는다**.
            # 표본 잠식은 이 프로젝트가 가드로 막기로 한 실패 유형이다.
            dropped.append(f'{run_dir.name}({type(exc).__name__})')
            continue
    if dropped:
        print(f'[load_runs] {sweep.name}: {len(dropped)}개 run 제외 — '
              + ', '.join(dropped[:4])
              + (' 외' if len(dropped) > 4 else ''), file=sys.stderr)
    return out


def build_samples(runs, horizon, event_w=EVENT_W, max_gap_s=MAX_GAP_S,
                  min_rows=50):
    """캐논 표본 구축 — **모든 스크립트가 이 함수를 쓴다. 복사 금지.**

    검수(2026-08-01)에서 이 블록의 사본 5개가 이미 갈라져 있었다.
    classifier_trigger 사본은 also_now 가드가 빠져 표본이 superset이었고,
    스크립트 간 "같은 설계" 비교가 실제로는 다른 표본에서 계산되고 있었다.

    가드 세 개:
      starts_near  t+h가 GT 공백 안으로 떨어져 창이 수백 초 뒤에서 시작하는 것 차단
      span_ok      사건 창 자체가 공백을 건너뛰는 것 차단
      also_now     현재값(persistence 비교용)이 공백 안에 있는 것 차단

    반환: (X, future, seq, current, stamps, key)
    표본 0이면 MetricError — 호출자가 각자 맥락에 맞게 죽거나 건너뛴다.
    주의: 모든 run의 feats가 **같은 열 순서**라고 가정한다. 열이 다를 수 있는
    입력은 호출 전에 공통 열로 맞춘다 (run_adaptive_gain·operating_window 참조).
    """
    X, future, seq, cur, stamps, key = [], [], [], [], [], []
    for r in runs:
        ts = r['tstamps']
        lo = np.searchsorted(r['ds'], ts + horizon)
        hi = np.searchsorted(r['ds'], ts + horizon + event_w)
        now = np.clip(np.searchsorted(r['ds'], ts), 0, len(r['mag']) - 1)
        ok = (hi > lo) & (hi <= len(r['ds']))
        safe = np.zeros(len(ts), dtype=bool)
        valid = np.flatnonzero(ok)
        if len(valid):
            starts_near = (np.abs(r['ds'][lo[valid]] - (ts[valid] + horizon))
                           <= max_gap_s)
            span_ok = (r['ds'][hi[valid] - 1] - r['ds'][lo[valid]]
                       <= event_w + max_gap_s)
            also_now = (np.abs(r['ds'][now[valid]] - ts[valid]) <= max_gap_s)
            safe[valid] = starts_near & span_ok & also_now
        ok = ok & safe
        if ok.sum() < min_rows:
            continue
        X.append(r['feats'][ok])
        future.append(np.array([r['mag'][a:b].max()
                                for a, b in zip(lo[ok], hi[ok])]))
        seq.append(np.full(int(ok.sum()), r['seq']))
        cur.append(r['mag'][now[ok]])
        stamps.append(ts[ok])
        key.append(np.array([f"{r['seq']}|{r['rep']}"] * int(ok.sum())))
    if not X:
        raise MetricError('표본 0 — 모든 run이 가드에서 탈락')
    return (np.vstack(X), np.concatenate(future), np.concatenate(seq),
            np.concatenate(cur), np.concatenate(stamps), np.concatenate(key))


def loso_predict(X, y, seq, alpha=ALPHA, min_test=50, min_train=200):
    """시퀀스 하나를 빼고 학습해 그 시퀀스를 예측한다. 표준화는 학습 fold로만.

    이것도 세 파일에 인라인 사본이 있었다(50/200 임계와 1e-9 엡실론 포함).
    임계를 조정할 일이 생기면 여기 한 곳만 바꾼다.
    """
    pred = np.full(len(y), np.nan)
    for s in np.unique(seq):
        te = seq == s
        tr = ~te
        if te.sum() < min_test or tr.sum() < min_train:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        pred[te] = Ridge(alpha=alpha).fit(
            (X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd)
    return pred


def main():
    sweep = Path(sys.argv[1])
    runs = load_runs(sweep)
    if len(runs) < 6:
        raise SystemExit(f'유효 run {len(runs)}개 — 판정 불가 (LOSO에 부족)')
    seqs = sorted({r['seq'] for r in runs})
    print(f'{sweep.name}: run {len(runs)}개, 시퀀스 {len(seqs)}개')
    print(f'특징 {len(runs[0]["cols"])}개, 라벨 창 {WINDOW_S}초, '
          f'사건 창 [t+h, t+h+{EVENT_W}초], run별 상위 '
          f'{int((1 - QUANTILE) * 100)}%\n')

    var_idx = runs[0]['cols'].index('VarMPDepth') \
        if 'VarMPDepth' in runs[0]['cols'] else None
    inl_idx = runs[0]['cols'].index('MatchedInlier') \
        if 'MatchedInlier' in runs[0]['cols'] else None

    for h in HORIZONS:
        try:
            X, future, seq, cur, _stamps, key = build_samples(runs, h)
        except MetricError:
            print(f'h={h}: 표본 0 — 판정 불가')
            continue
        pred = loso_predict(X, future, seq)

        signals = {'learned': pred, 'persistence': cur}
        if var_idx is not None:
            signals['VarMPDepth'] = -X[:, var_idx]
        if inl_idx is not None:
            signals['MatchedInlier'] = -X[:, inl_idx]

        scores = {n: [] for n in signals}
        n_runs = 0
        for k in np.unique(key):
            m = (key == k) & np.isfinite(pred)
            if m.sum() < 50:
                continue
            lab = (future[m] > np.quantile(future[m], QUANTILE)).astype(int)
            if lab.sum() < MIN_PER_CLASS or (1 - lab).sum() < MIN_PER_CLASS:
                continue
            n_runs += 1
            for name, sc in signals.items():
                scores[name].append(roc_auc_score(lab, sc[m]))
        if n_runs < 5:
            print(f'h={h}: 유효 run {n_runs}개 — 판정 불가')
            continue
        print(f'--- h = {h}초  (유효 run {n_runs}) ---')
        print(f"{'신호':<16}{'AUC 중앙':>10}{'평균':>8}{'>0.6인 run':>12}")
        for name in ('learned', 'VarMPDepth', 'MatchedInlier', 'persistence'):
            if name not in scores or len(scores[name]) < 5:
                continue
            arr = np.array(scores[name])
            print(f'{name:<16}{np.median(arr):>10.3f}{arr.mean():>8.3f}'
                  f'{int((arr > 0.6).sum()):>8}/{len(arr)}')
        print()
    print('OpenLORIS 대조 (2026-07-31 별도 계산치를 표시만 하는 것 — '
          '재현 전 인용 금지):')
    print('  learned      0.720 / 0.749 / 0.748')
    print('  VarMPDepth   0.670 / 0.688 / 0.709')
    print('  MatchedInlier 0.663 / 0.688 / 0.596')
    print('  persistence  0.642 / 0.573 / 0.516')


if __name__ == '__main__':
    main()
