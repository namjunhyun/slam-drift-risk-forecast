"""IMU 증강 표본 캐시 빌더 (2026-08-11).

정본 게이지-소거 라벨 + 정본 23특징에 `imu_features.causal_features` 22개를
붙여 npz 로 굳힌다. 평가 스크립트가 이걸 읽어서 arm 을 돌린다 (로딩 재현이
느려 반복 실험을 막기 때문).

**표본 계약** — 모든 arm 이 완전히 같은 행에서 평가되게 만든다.
  - 라벨: `gauge_free_label` (forecaster_regauged.gauge_free_mode 경유)
  - 특징 23개: `nn_forecaster.load_domain` (13 텔레메트리 + 10 운동)
  - IMU 22개: `imu_features.causal_features` — **[t-W, t] 인과 창만**
  - IMU 가 유효하지 않은 행은 **특징을 붙이기 전에** 버린다. 그래야
    `G.build_samples` 가 두 특징집합에서 같은 마스크를 낸다.
  - KITTI 는 IMU 가 없다 → IMU 모집단에서 통째로 빠진다. 그래서 캐시를
    **두 벌** 만든다:
        full : 3도메인 69 run, 23특징만        (모델클래스 축)
        imu  : E+T 54 run, 23+22 특징          (특징추가 축)
    두 축을 섞어서 비교하지 마라 — 모집단이 다르다.

수평선은 h=1.0(주)과 h=0.0(나우캐스트, 부) 둘 다 굳힌다.

실행: nice -n 10 python code/imu_cache_build.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_forecast_generalisation as G  # noqa: E402
import classifier_trigger as CT  # noqa: E402
import final_linear_report as FLR  # noqa: E402
import forecaster_regauged as FR  # noqa: E402
import imu_features as IMU  # noqa: E402

ROOT = Path(__import__('os').environ.get('FK_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'results' / 'imu_forecast_20260811'
HORIZONS = (1.0, 0.0)


def attach_imu(runs):
    """IMU 특징을 붙이고 유효행만 남긴다. 반환 (증강 run, 통계)."""
    out, stats = [], []
    for r in runs:
        if IMU.imu_path(r['seq']) is None:
            stats.append((r['seq'], r['rep'], 'no_imu', 0, len(r['tstamps'])))
            continue
        F, ok = IMU.causal_features(r['seq'], r['tstamps'])
        if ok.sum() < G.MIN_ROWS:
            stats.append((r['seq'], r['rep'], 'too_few', int(ok.sum()),
                          len(r['tstamps'])))
            continue
        stats.append((r['seq'], r['rep'], 'ok', int(ok.sum()),
                      len(r['tstamps'])))
        n = dict(r)
        n['feats'] = np.column_stack([r['feats'][ok], F[ok]])
        n['tstamps'] = r['tstamps'][ok]
        n['feat_names'] = list(r['feat_names']) + list(IMU.FEATURE_NAMES)
        out.append(n)
    return out, stats


def pack(runs, h, n_base):
    """G.build_samples → 평가에 필요한 전부. 표본 0 이면 즉시 실패."""
    X, fu, sq, cur, st, key = G.build_samples(runs, h)
    if not len(X):
        raise SystemExit(f'h={h}: 표본 0 — 즉시 실패')
    y = CT.make_labels(fu, key)
    tag_of = {f"{r['seq']}|{r['rep']}": r['tag'] for r in runs}
    dom = np.array([tag_of[k] for k in key])
    grp = np.array([FLR.group_of(FLR.seq_of_key(k), tag_of[k]) for k in key])
    return dict(X=X.astype(np.float32), future=fu, y=y.astype(np.int8),
                cur=cur, seq=sq, key=key, dom=dom, grp=grp, stamps=st,
                n_base=np.int32(n_base))


def save(name, runs, n_base, meta):
    OUT.mkdir(parents=True, exist_ok=True)
    for h in HORIZONS:
        d = pack(runs, h, n_base)
        tag = str(h).replace('.', 'p')
        np.savez_compressed(OUT / f'cache_{name}_h{tag}.npz', **d)
        pos = float(d['y'].mean())
        print(f'  [{name} h={h}] 표본 {len(d["X"])}  특징 {d["X"].shape[1]}  '
              f'run {len(set(d["key"]))}  시퀀스 {len(set(d["seq"]))}  '
              f'양성률 {pos:.4f}')
        meta.setdefault(name, {})[f'h{tag}'] = {
            'n_samples': int(len(d['X'])), 'n_feats': int(d['X'].shape[1]),
            'n_runs': len(set(d['key'].tolist())),
            'n_seqs': len(set(d['seq'].tolist())),
            'pos_rate': pos, 'n_base_feats': int(n_base)}


def main():
    t0 = time.time()
    print('[1/4] 정본 로딩 (게이지-소거 라벨, 23특징)')
    runs = FR.load_all(True)
    print(f'  run {len(runs)}개, 특징 {len(runs[0]["feat_names"])}개, '
          f'{time.time() - t0:.0f}초')
    n_base = len(runs[0]['feat_names'])
    if n_base != 23:
        raise SystemExit(f'기저 특징 {n_base}개 — 23 이어야 한다. 중단')

    print('[2/4] IMU 인과 자체검사')
    for s in ('MH_01_easy', 'V1_03_difficult', 'corridor1'):
        n_ok, n = IMU._selftest_causal(s)
        d = IMU._selftest_shift(s)
        print(f'  {s}: 미래오염 불변 {n_ok}/{n}, 1초 이동 |Δ|평균 {d:.4f}')

    print('[3/4] IMU 부착')
    aug, stats = attach_imu(runs)
    n_ok = sum(1 for s in stats if s[2] == 'ok')
    lost = sum(s[4] - s[3] for s in stats if s[2] == 'ok')
    tot = sum(s[4] for s in stats if s[2] == 'ok')
    print(f'  IMU 부착 성공 {n_ok}/{len(runs)} run, '
          f'행 손실 {lost}/{tot} ({100.0 * lost / max(tot, 1):.2f}%)')
    no_imu = sorted({s[0] for s in stats if s[2] == 'no_imu'})
    print(f'  IMU 없는 시퀀스: {", ".join(no_imu) if no_imu else "없음"}')
    if lost / max(tot, 1) > 0.05:
        raise SystemExit('IMU 부착으로 행 5% 넘게 손실 — 정렬 의심. 중단')

    print('[4/4] 표본 굳히기')
    meta = {'built': time.strftime('%Y-%m-%d %H:%M:%S'),
            'label': "gauge_free_label.py  Y'=|dv-median(dv)|, W=0.5s",
            'binary': 'classifier_trigger.make_labels run별 상위 20%',
            'base_feat_names': list(runs[0]['feat_names']),
            'imu_feat_names': list(IMU.FEATURE_NAMES),
            'imu_attach': [{'seq': s[0], 'rep': int(s[1]), 'status': s[2],
                            'n_ok': s[3], 'n_rows': s[4]} for s in stats]}
    save('full', runs, n_base, meta)
    save('imu', aug, n_base, meta)

    with open(OUT / 'cache_meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f'\n[저장] {OUT}   총 {time.time() - t0:.0f}초')


if __name__ == '__main__':
    main()
