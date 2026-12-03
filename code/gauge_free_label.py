"""정본 게이지-소거 라벨 (2026-08-08 확정).

**왜 바꾸나.** 정본 라벨은 `check_forecast_generalisation.signed_drift` 가
반환하는 부호있는 log 비 `dv_i = log(est_d_i / ref_d_i)` 의 절대값이다
(`load_runs`: `mag=np.abs(dv)`). 단안에서는

    log(est_d_i / ref_d_i) = log(g) + (국소 스케일 드리프트)_i

로 전역 게이지 `g` 가 통째로 더해져 있고, `signed_drift` 에는
`eval_metrics.gauge_free_scale_drift` 가 하는 **run 중앙값 나눗셈**
(`deviation = |log(pooled / gauge)|`, eval_metrics.py:299-302) 이 없다.
그래서 |Y| 는 대부분 상수 |log g| 이고, 게이지가 큰 도메인(KITTI)에서는
라벨이 사실상 상수가 된다.

**규약.**
    r_i = est_d_i / ref_d_i        (창 [t, t+WINDOW_S] 의 변위 크기 비)
    g   = median_i(r_i)            (run 내부에서만; log 로는 median(dv))
    Y'_i = |log(r_i / g)| = |dv_i - median(dv)|

창 선택·GT 공백 가드·창 길이(WINDOW_S=0.5s)·수평선 h 는 정본과 **완전히
동일**하다 — 이 모듈은 `signed_drift` 를 그대로 호출하고 중앙만 뺀다.
따라서 `build_samples` 가 내는 표본 마스크가 바뀔 수 없다 (`assert_same_mask`
로 강제 확인).

이진 라벨은 기존 규약 그대로: `classifier_trigger.make_labels(future, key)`
= run별 상위 20%.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics import load_tum, associate, MetricError  # noqa: E402
import check_forecast_generalisation as G  # noqa: E402


def gauge_free_drift(ref_pos, est_pos, stamps, window_s=G.WINDOW_S,
                     max_gap_s=G.MAX_GAP_S):
    """signed_drift 를 게이지 소거한 것. 반환 (stamps, Y', log_gauge).

    Y' 는 **비음수**(절대값)이고, log_gauge 는 run 진단용 부호있는 스칼라다.
    """
    ds, dv = G.signed_drift(ref_pos, est_pos, stamps,
                            window_s=window_s, max_gap_s=max_gap_s)
    log_gauge = float(np.median(dv))
    if not np.isfinite(log_gauge):
        raise MetricError(f'게이지가 비정상이다: {log_gauge}')
    return ds, np.abs(dv - log_gauge), log_gauge


def load_runs_gauge_free(sweep: Path):
    """G.load_runs 와 같은 run 집합·같은 ds/feats. mag 만 게이지 소거.

    G.load_runs 가 이미 |dv| 로 접어 부호를 잃으므로 그 결과를 후처리할 수
    없다 — 같은 경로·같은 가드로 다시 읽는다(구조는 G.load_runs 그대로).
    """
    import json
    report = Path(sweep) / 'report.json'
    if not report.is_file():
        raise SystemExit(f'{report} 없음')
    out, dropped = [], []
    for rec in json.load(open(report))['runs']:
        run_dir = Path(rec['run_dir'])
        try:
            ref = load_tum(run_dir / 'ground_truth_tum.txt')
            est = load_tum(run_dir / 'trajectory_seconds.txt')
            ri, ei = associate(ref, est, max_diff_s=0.02)
            if len(ri) < G.MIN_ROWS:
                continue
            ds, mag, gauge = gauge_free_drift(
                ref.positions[ri], est.positions[ei], est.stamps[ei])
            tstamps, table = G.read_telemetry(run_dir / 'logs' / 'log.csv')
            cols = [c for c in G.FEATURE_COLUMNS if c in table]
            if len(cols) < 5:
                continue
            feats = np.column_stack([table[c] for c in cols])
            keep = np.isfinite(feats).all(1)
            if keep.sum() < G.MIN_ROWS:
                continue
            out.append(dict(seq=rec['sequence'], rep=rec['repetition'],
                            ds=ds, mag=mag, gauge_log=gauge,
                            tstamps=tstamps[keep], feats=feats[keep],
                            cols=cols))
        except (MetricError, FileNotFoundError, OSError, ValueError) as exc:
            dropped.append(f'{run_dir.name}({type(exc).__name__})')
            continue
    if dropped:
        print(f'[load_runs_gauge_free] {Path(sweep).name}: '
              f'{len(dropped)}개 run 제외 — ' + ', '.join(dropped[:4])
              + (' 외' if len(dropped) > 4 else ''), file=sys.stderr)
    if not out:
        raise MetricError('유효 run 0 — 즉시 실패')
    return out


def assert_same_mask(sweep: Path, horizons=(0.5, 1.0, 2.5)):
    """정본 build_samples 표본 마스크가 라벨 교체로 바뀌지 않음을 강제."""
    base = G.load_runs(Path(sweep))
    new = load_runs_gauge_free(Path(sweep))
    assert len(base) == len(new), (len(base), len(new))
    for b, n in zip(base, new):
        assert b['seq'] == n['seq'] and b['rep'] == n['rep']
        assert np.array_equal(b['ds'], n['ds']), b['seq']
        assert np.array_equal(b['tstamps'], n['tstamps'])
        assert np.array_equal(b['feats'], n['feats'])
    for h in horizons:
        Xb, fb, sb, cb, tb, kb = G.build_samples(base, h)
        Xn, fn, sn, cn, tn, kn = G.build_samples(new, h)
        assert np.array_equal(Xb, Xn), h
        assert np.array_equal(kb, kn) and np.array_equal(sb, sn)
        assert np.array_equal(tb, tn)
        assert fb.shape == fn.shape and cb.shape == cn.shape
    return True


if __name__ == '__main__':
    for s in sys.argv[1:]:
        assert_same_mask(s)
        print(f'{s}: 마스크 동일 확인')
