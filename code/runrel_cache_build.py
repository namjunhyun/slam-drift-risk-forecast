"""run-상대 블록을 **마스킹 전 원시 시계열**에서 계산해 캐시한다 (2026-08-11).

## 왜 따로 만드나 — 배포 의미론

`runrel_challenge` 1차판은 Z/E/D 를 `G.build_samples` 가 이미 걸러낸 표본 행
위에서 계산했다. 그 마스크는 **GT 커버리지**(창이 GT 공백을 건너뛰는가)에
의존한다. 라벨값이 아니라 GT 타임스탬프 가용성만 쓰므로 라벨 누출은 아니지만,
런타임 로봇은 그 마스크를 모른다 — 로봇은 **모든 프레임**을 본다. 그러니
expanding 평균·EWMA 의 모집단이 배포 때와 달라진다.

이 빌더는 순서를 뒤집는다: run 의 **전체 텔레메트리 시계열**에서 Z/E/D 를 먼저
만들고, 그 다음에 `build_samples` 가 행을 거른다. 이게 배포 때 실제로 계산되는
값이다. 1차판 수치는 탐색용, 이 캐시로 낸 수치가 **확정용**이다.

부수 효과로 마스크가 1차판과 동일하다(열만 늘 뿐 행 선택 규칙은 그대로) —
`R` 블록만 쓰면 정본 파이프라인을 그대로 재현해야 하고, 그것을 하드체크한다.

열 배치 (base = 23 또는 45):
    [ R(base) | Z(base) | E(base) | D(base) ]
IMU 모집단(E+T)은 base=45(23 텔레메트리 + 22 IMU)라 총 180열이 된다.

실행: nice -n 10 python code/runrel_cache_build.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_forecast_generalisation as G  # noqa: E402
import forecaster_regauged as FR  # noqa: E402
import imu_cache_build as IB  # noqa: E402
import imu_features as IMU  # noqa: E402
import runrel_features as RR  # noqa: E402

OUT = Path(__import__('os').environ.get('FK_ROOT', Path(__file__).resolve().parents[1])) / 'results' / 'runrel_cache_20260811'
HORIZONS = (1.0, 0.0)
BLOCKS = 'RZED'


def expand(runs):
    """각 run 의 전체 시계열에서 Z/E/D 를 만들어 feats 를 4배로 넓힌다."""
    out = []
    for r in runs:
        key = np.full(len(r['tstamps']), f"{r['seq']}|{r['rep']}")
        wide = RR.build(r['feats'].astype(np.float32), key, r['tstamps'],
                        BLOCKS)
        if not np.isfinite(wide).all():
            raise SystemExit(f"{r['seq']}|{r['rep']}: 블록에 비유한값 — 중단")
        n = dict(r)
        n['feats'] = wide
        out.append(n)
    return out


def main():
    t0 = time.time()
    if OUT.exists():
        raise SystemExit(f'출력 덮어쓰기 거부: {OUT}')
    print('[1/3] 정본 로딩 (게이지-소거 라벨)')
    runs = FR.load_all(True)
    n_base = len(runs[0]['feat_names'])
    if n_base != 23:
        raise SystemExit(f'기저 특징 {n_base}개 — 중단')
    aug, stats = IB.attach_imu(runs)
    n_aug = 23 + len(IMU.FEATURE_NAMES)
    print(f'  full {len(runs)} run(23특징) / imu {len(aug)} run({n_aug}특징)')

    print('[2/3] run 전체 시계열에서 블록 계산')
    ts = time.time()
    wide_full, wide_imu = expand(runs), expand(aug)
    print(f'  full {wide_full[0]["feats"].shape[1]}열 / '
          f'imu {wide_imu[0]["feats"].shape[1]}열 ({time.time() - ts:.0f}초)')

    print('[3/3] 표본 굳히기')
    OUT.mkdir(parents=True)
    meta = {'built': time.strftime('%F %T'), 'blocks': BLOCKS,
            'note': '블록을 마스킹 전 전체 시계열에서 계산 (배포 의미론)',
            'base_feat_names': list(runs[0]['feat_names']),
            'imu_feat_names': list(IMU.FEATURE_NAMES),
            'n_base': {'full': 23, 'imu': n_aug},
            'imu_attach': [{'seq': s[0], 'rep': int(s[1]), 'status': s[2],
                            'n_ok': s[3], 'n_rows': s[4]} for s in stats],
            'caches': {}}
    for name, rs, nb in (('full', wide_full, 23), ('imu', wide_imu, n_aug)):
        for h in HORIZONS:
            d = IB.pack(rs, h, nb)
            tag = str(h).replace('.', 'p')
            np.savez_compressed(OUT / f'cache_{name}_h{tag}.npz', **d)
            print(f'  [{name} h={h}] 표본 {len(d["X"])} 열 {d["X"].shape[1]} '
                  f'run {len(set(d["key"].tolist()))} '
                  f'시퀀스 {len(set(d["seq"].tolist()))}')
            meta['caches'][f'{name}_h{tag}'] = {
                'n_samples': int(len(d['X'])), 'n_cols': int(d['X'].shape[1]),
                'n_base': nb,
                'n_runs': len(set(d['key'].tolist())),
                'n_seqs': len(set(d['seq'].tolist()))}
    # 하드체크: R 블록만 쓰면 표본이 1차 캐시와 원소단위 동일해야 한다.
    old = np.load(Path(__import__('os').environ.get('FK_ROOT', Path(__file__).resolve().parents[1])) / ('results/'
                       'imu_forecast_20260811/cache_full_h1p0.npz'))
    new = np.load(OUT / 'cache_full_h1p0.npz')
    if not np.array_equal(old['X'], new['X'][:, :23]):
        raise SystemExit('하드체크 실패: R 블록이 1차 캐시와 다르다')
    if not np.array_equal(old['y'], new['y']) \
            or not np.array_equal(old['key'], new['key']):
        raise SystemExit('하드체크 실패: 라벨/키가 다르다')
    print('하드체크 통과: R 블록·라벨·키가 1차 캐시와 원소단위 동일')
    meta['hardcheck'] = ('cache_full_h1p0 의 R 블록 == '
                         'imu_forecast_20260811/cache_full_h1p0 (원소단위)')
    with open(OUT / 'cache_meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f'\n[저장] {OUT}   총 {time.time() - t0:.0f}초')


if __name__ == '__main__':
    main()
