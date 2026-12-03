"""OpenLORIS를 EuRoC·TUM-VI와 같은 형태로 실어 작동 구간 분석에 합친다.

`check_forecast_generalisation.load_runs`는 run 디렉터리의 `logs/log.csv`에서
텔레메트리를 읽는다. OpenLORIS의 baseline run들은 그 형식으로 남아 있지 않고,
대신 특징이 `results/openloris_drift_20260731/dataset.npz`에 창 형태로 모여 있다.

이 어댑터는 npz의 창 특징을 run별로 쪼개고, 궤적에서 국소 드리프트를 다시
계산해 같은 자료 구조로 돌려준다. **특징 열 이름을 EuRoC·TUM-VI와 맞춘다** —
그래야 세 데이터셋을 한 표에 놓을 수 있다.

주의: npz 창은 30프레임(1초) 창의 마지막 프레임 값을 쓴다. EuRoC·TUM-VI는
텔레메트리 원본을 그대로 쓰므로 완전히 동일하진 않지만, 두 경우 모두 "그 시점의
엔진 상태"라는 의미는 같다. 이 차이는 문서에 남긴다.
"""
from pathlib import Path

import numpy as np

from eval_metrics import load_tum, associate, MetricError
# 국소 드리프트는 반드시 정본을 쓴다. 지역 사본은 GT 공백 가드(span 검사)가
# 빠진 채 갈라져 있었다 — TUM-VI corridor에서 라벨을 망가뜨렸던 바로 그 버그를
# 사본이 다시 들여오고 있었다 (검수 2026-08-01).
from check_forecast_generalisation import signed_drift

ROOT = Path(__import__('os').environ.get('FK_ROOT', Path(__file__).resolve().parents[1]))
DATASET = ROOT / 'results/openloris_drift_20260731/dataset.npz'
RUNS_DIR = ROOT / 'results/openloris_ours_20260730'
MIN_ROWS = 100

# EuRoC·TUM-VI 텔레메트리와 이름이 겹치는 열만 쓴다. 세 데이터셋에서 같은
# 특징 집합을 써야 비교가 성립한다.
SHARED = ('Brightness', 'Contrast', 'Entropy', 'Laplacian',
          'AvgMPDepth', 'VarMPDepth', 'MatchedInlier', 'NumberKeyPoints')


def load_runs(_unused=None):
    """`check_forecast_generalisation.load_runs`와 같은 형태로 반환한다."""
    if not DATASET.is_file():
        raise SystemExit(f'{DATASET} 없음')
    data = np.load(DATASET, allow_pickle=True)
    names = [str(n) for n in data['feature_names']]
    cols = [c for c in SHARED if c in names]
    if len(cols) < 5:
        raise SystemExit(f'공통 특징 {len(cols)}개 — 비교 불가')
    idx = [names.index(c) for c in cols]
    windows = data['windows'][:, -1, :][:, idx]     # 창의 마지막 프레임
    ids = np.array([str(x) for x in data['ids']])
    stamps = data['stamps']

    out = []
    for run_id in np.unique(ids):
        sequence, _, rep_text = run_id.partition('/')
        try:
            rep = int(rep_text)
        except ValueError:
            continue
        run_dir = RUNS_DIR / f'{sequence}_baseline_r{rep + 1:02d}'
        mask = ids == run_id
        if mask.sum() < MIN_ROWS:
            continue
        try:
            ref = load_tum(run_dir / 'ground_truth_tum.txt')
            est = load_tum(run_dir / 'trajectory_seconds.txt')
            ri, ei = associate(ref, est, max_diff_s=0.02)
            if len(ri) < MIN_ROWS:
                continue
            drift_stamps, drift = signed_drift(
                ref.positions[ri], est.positions[ei], est.stamps[ei])
        except (MetricError, FileNotFoundError, OSError):
            continue
        order = np.argsort(stamps[mask])
        feats = windows[mask][order]
        keep = np.isfinite(feats).all(1)
        if keep.sum() < MIN_ROWS:
            continue
        out.append(dict(seq=sequence, rep=rep + 1,
                        ds=drift_stamps, mag=np.abs(drift),
                        tstamps=stamps[mask][order][keep],
                        feats=feats[keep], cols=cols))
    return out


if __name__ == '__main__':
    runs = load_runs()
    print(f'OpenLORIS run {len(runs)}개, 시퀀스 '
          f'{len({r["seq"] for r in runs})}개, 특징 {len(runs[0]["cols"])}개')
    print('공통 특징:', ', '.join(runs[0]['cols']))
