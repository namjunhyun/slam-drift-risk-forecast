"""예보가 값어치를 갖는 작동 구간을 찾고, 그 구간이 진짜인지 캐묻는다.

가설: 자기상관이 너무 낮으면 아무도 못 맞히고, 너무 높으면 현재값(persistence)만으로
충분하다. 그 사이에서만 학습 예보기가 남길 것이 있다 — 뒤집힌 U자.

임시 스크립트로 돌리던 것을 여기로 옮긴다. 논문 헤드라인이 될 분석이 임시
디렉터리에 있으면 안 된다. 옮기면서 세 가지를 더한다.

**1. 캐시.** run별 (자기상관, learned AUC, persistence AUC)를 JSON으로 남긴다.
   비싼 부분은 한 번만 돌리고, 구간을 다시 나누는 것은 공짜가 된다.

**2. 군집 보정.** run 93개는 독립이 아니다 — 같은 시퀀스를 10번 반복한 것이
   섞여 있다. run을 독립 표본으로 세면 유효 표본이 부풀려지고 p값이 작아진다.
   시퀀스 수준으로 접어서 다시 검정하고, 군집 부트스트랩으로 구간을 낸다.
   **이전에 보고한 "14/17, p=0.0064"는 run 수준 검정이므로 과대평가일 수 있다.**

**3. 구간 나눔 민감도.** 0.40·0.55라는 경계는 내가 고른 것이다. 경계에 의존하지
   않는 두 가지를 함께 낸다 — 이동창 곡선과 2차항 검정(뒤집힌 U자면 2차 계수가
   음수여야 한다).

실행:
    python code/operating_window.py --refresh    # 재계산 + 캐시
    python code/operating_window.py              # 캐시에서 즉시 분석
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import warnings

warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score  # noqa: E402
from scipy.stats import binomtest, pearsonr, spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_forecast_generalisation as G  # noqa: E402

ROOT = Path(__import__('os').environ.get('FK_ROOT', Path(__file__).resolve().parents[1]))
CACHE = ROOT / 'results/operating_window_rows.json'
H = 1.0
QUANTILE = 0.80
BOOT = 4000
MIN_RUNS = 20

# 세 데이터셋이 공통으로 가진 특징. EuRoC·TUM-VI는 텔레메트리 원본을,
# OpenLORIS는 1초 창의 마지막 프레임 값을 쓴다(어댑터 참조).
COMMON = ('Brightness', 'Contrast', 'Entropy', 'Laplacian',
          'AvgMPDepth', 'VarMPDepth', 'MatchedInlier')

SOURCES = (('results/euroc_baseline_20260801', 'EuRoC'),
           ('results/tumvi_baseline_20260801', 'TUM-VI'),
           (None, 'OpenLORIS'))


def autocorr(x, k):
    x = np.asarray(x, float)
    x = x - x.mean()
    denom = np.dot(x, x)
    return (float(np.dot(x[:-k], x[k:]) / denom)
            if denom > 1e-12 and len(x) > k + 10 else np.nan)


def analyse(sweep, tag):
    """한 데이터셋 안에서 LOSO를 돌리고 run별 행을 만든다.

    데이터셋을 섞지 않는다 — 섞으면 "어느 데이터셋인가"를 맞히는 성분이 든다.
    """
    if tag == 'OpenLORIS':
        import openloris_adapter
        runs = openloris_adapter.load_runs()
    else:
        runs = G.load_runs(Path(sweep))
    if runs:
        shared = set(runs[0]['cols'])
        for r in runs:
            shared &= set(r['cols'])
        shared = [c for c in runs[0]['cols'] if c in shared and c in COMMON]
        for r in runs:
            sel = [r['cols'].index(c) for c in shared]
            r['feats'] = r['feats'][:, sel]
            r['cols'] = shared
    if len(runs) < 6:
        return []

    # 표본 마스크·LOSO는 정본을 쓴다 (검수 2026-08-01: 인라인 사본 5개가
    # 이미 갈라져 있었다 — 복사 금지)
    try:
        X, fu, sq, cu, _stamps, key = G.build_samples(runs, H)
    except G.MetricError:
        return []
    pred = G.loso_predict(X, fu, sq)
    valid = np.isfinite(pred)

    ac_by_run = {}
    for r in runs:
        step = np.median(np.diff(r['ds'])) if len(r['ds']) > 1 else 1.0
        k = max(1, int(round(H / step)))
        ac_by_run[f"{r['seq']}|{r['rep']}"] = autocorr(r['mag'], k)

    rows = []
    for kk in np.unique(key):
        m = (key == kk) & valid
        if m.sum() < 50:
            continue
        lab = (fu[m] > np.quantile(fu[m], QUANTILE)).astype(int)
        if lab.sum() < G.MIN_PER_CLASS or (1 - lab).sum() < G.MIN_PER_CLASS:
            continue
        a = ac_by_run.get(kk, np.nan)
        if not np.isfinite(a):
            continue
        rows.append(dict(tag=tag, run=kk, sequence=kk.split('|')[0], ac=a,
                         learned=roc_auc_score(lab, pred[m]),
                         persist=roc_auc_score(lab, cu[m])))
    return rows


def refresh(cache=CACHE):
    rows = []
    for sweep, tag in SOURCES:
        rows += analyse(sweep, tag)
    if len(rows) < MIN_RUNS:
        raise SystemExit(f'유효 run {len(rows)}개 — 판정 불가')
    cache.parent.mkdir(parents=True, exist_ok=True)
    # 컨텍스트 매니저 + 명시 인코딩. 열어둔 핸들에 기대면 중단 시 캐시가
    # 잘린 채 남아 다음 실행이 JSONDecodeError로 죽는다 (검수 2026-08-01).
    with open(cache, 'w', encoding='utf-8') as f:
        json.dump({'horizon_s': H, 'quantile': QUANTILE, 'rows': rows},
                  f, ensure_ascii=False, indent=1)
    return rows


def load(cache=CACHE):
    if not cache.is_file():
        raise SystemExit(f'{cache} 없음 — 먼저 --refresh 로 계산한다')
    with open(cache, encoding='utf-8') as f:
        rows = json.load(f)['rows']
    if len(rows) < MIN_RUNS:
        raise SystemExit(f'캐시에 run {len(rows)}개 — 판정 불가')
    return rows


# --- 검정 ---------------------------------------------------------------

def cluster_key(row):
    """군집은 (데이터셋, 시퀀스)다. 같은 시퀀스의 반복은 독립이 아니다."""
    return f"{row['tag']}|{row['sequence']}"


def sign_test(gaps):
    """격차가 0보다 큰 쪽으로 치우쳤는지. 단측."""
    gaps = [g for g in gaps if np.isfinite(g) and g != 0.0]
    if len(gaps) < 3:
        return None, len(gaps), 0
    wins = sum(1 for g in gaps if g > 0)
    return (binomtest(wins, len(gaps), 0.5, alternative='greater').pvalue,
            len(gaps), wins)


def cluster_bootstrap_median(rows, boot=BOOT, seed=0):
    """시퀀스를 재표집해 격차 중앙값의 95% 구간을 낸다."""
    if len(rows) < 3:
        return None, None, None
    by = {}
    for r in rows:
        by.setdefault(cluster_key(r), []).append(r['learned'] - r['persist'])
    groups = list(by.values())
    if len(groups) < 2:
        return None, None, None
    rng = np.random.default_rng(seed)
    meds = []
    for _ in range(boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        pooled = [g for i in pick for g in groups[i]]
        meds.append(np.median(pooled))
    point = float(np.median([r['learned'] - r['persist'] for r in rows]))
    return (point, float(np.percentile(meds, 2.5)),
            float(np.percentile(meds, 97.5)))


def quadratic_shape_test(rows, boot=BOOT, seed=0, min_clusters=8):
    """구간 나눔에 기대지 않고 뒤집힌 U자를 검정한다.

    격차 ~ b0 + b1·ac + b2·ac² 를 맞추고 b2 < 0 인지 본다.

    두 가지를 지킨다.

    **시퀀스 단위로 접는다.** 같은 시퀀스의 반복 run은 독립이 아니다. 반복을
    그대로 세면 표본이 부풀려진다.

    **귀무분포는 순열로 만든다.** 부트스트랩 재표집 분포는 *관측된* b2를 중심에
    두므로, 잡음에서 우연히 b2가 음수로 나온 경우에도 "재표집의 대부분이 음수"가
    되어 작은 p값이 나온다. 실제로 평평한 합성 데이터에서 p=0.027이 나오는 것을
    단위 테스트에서 확인했다 — 이건 검정이 아니라 관측값 되풀이다. 자기상관과
    격차의 짝을 끊은 순열 분포와 비교해야 "우연보다 아래로 볼록한가"를 묻게 된다.
    부트스트랩은 계수의 **구간**을 내는 데만 쓴다.
    """
    by = {}
    for r in rows:
        by.setdefault(cluster_key(r), []).append(r)
    if len(by) < min_clusters:
        return None
    ac = np.array([float(np.median([r['ac'] for r in g])) for g in by.values()])
    gap = np.array([float(np.median([r['learned'] - r['persist'] for r in g]))
                    for g in by.values()])
    keep = np.isfinite(ac) & np.isfinite(gap)
    ac, gap = ac[keep], gap[keep]
    if len(ac) < min_clusters or len(np.unique(ac)) < 4:
        return None

    observed = np.polyfit(ac, gap, 2)
    rng = np.random.default_rng(seed)

    # 순열 귀무 — 자기상관과 격차의 짝을 끊는다
    null_b2 = np.array([np.polyfit(ac, rng.permutation(gap), 2)[0]
                        for _ in range(boot)])
    p_value = float((np.sum(null_b2 <= observed[0]) + 1) / (boot + 1))

    # 군집 부트스트랩 — 계수와 정점의 구간
    boot_b2, peaks = [], []
    for _ in range(boot):
        pick = rng.integers(0, len(ac), size=len(ac))
        if len(np.unique(ac[pick])) < 4:
            continue
        coef = np.polyfit(ac[pick], gap[pick], 2)
        boot_b2.append(coef[0])
        if coef[0] < 0:                       # 아래로 볼록해야 정점이 존재
            peaks.append(-coef[1] / (2 * coef[0]))
    if len(boot_b2) < boot // 4:
        return None
    boot_b2 = np.array(boot_b2)
    out = dict(clusters=int(len(ac)), b2=float(observed[0]),
               b2_lo=float(np.percentile(boot_b2, 2.5)),
               b2_hi=float(np.percentile(boot_b2, 97.5)),
               p_inverted_u=p_value)
    if len(peaks) >= boot // 4:
        peaks = np.clip(peaks, -1.0, 1.0)
        out.update(peak=float(np.median(peaks)),
                   peak_lo=float(np.percentile(peaks, 2.5)),
                   peak_hi=float(np.percentile(peaks, 97.5)))
    return out


def sliding_curve(rows, half_width=0.10, step=0.05):
    """경계를 고르지 않고 곡선 모양을 본다."""
    ac = np.array([r['ac'] for r in rows])
    gap = np.array([r['learned'] - r['persist'] for r in rows])
    out = []
    for centre in np.arange(-0.05, 0.81, step):
        m = np.abs(ac - centre) <= half_width
        if m.sum() < 5:
            continue
        p, n, wins = sign_test(gap[m])
        seqs = len({cluster_key(r) for r, k in zip(rows, m) if k})
        out.append(dict(centre=float(centre), n=int(m.sum()), sequences=seqs,
                        gap=float(np.median(gap[m])), wins=wins, p=p))
    return out


# --- 출력 ---------------------------------------------------------------

def report(rows):
    ac = np.array([r['ac'] for r in rows])
    gap = np.array([r['learned'] - r['persist'] for r in rows])
    clusters = {cluster_key(r) for r in rows}
    by_tag = {}
    for r in rows:
        by_tag[r['tag']] = by_tag.get(r['tag'], 0) + 1

    print(f'run {len(rows)}개 ('
          + ', '.join(f'{k} {v}' for k, v in sorted(by_tag.items()))
          + f'), **독립 시퀀스 {len(clusters)}개**, h={H}초, '
            f'run별 상위 {int((1 - QUANTILE) * 100)}%')
    print('  run은 독립 표본이 아니다 — 같은 시퀀스의 반복이 섞여 있다.')
    print('  아래 검정은 모두 시퀀스 단위로 접거나 군집 재표집한 것이다.\n')

    # --- 고정 구간 (기존 표) ------------------------------------------
    print('=== 고정 구간 ===')
    print(f"{'자기상관':<16}{'run':>5}{'시퀀스':>7}{'learned':>9}{'persist':>9}"
          f"{'격차':>8}{'run 부호':>10}{'시퀀스 부호':>13}")
    edges = [-1.0, 0.1, 0.25, 0.40, 0.55, 1.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ac >= lo) & (ac < hi)
        sub = [r for r, k in zip(rows, m) if k]
        if len(sub) < 3:
            print(f'{lo:>6.2f} ~ {hi:<8.2f}{len(sub):>5}   표본 부족')
            continue
        seq_gap = {}
        for r in sub:
            seq_gap.setdefault(cluster_key(r), []).append(
                r['learned'] - r['persist'])
        folded = [float(np.median(v)) for v in seq_gap.values()]
        pr, nr, wr = sign_test(gap[m])
        ps, ns, ws = sign_test(folded)
        rtxt = f'{wr}/{nr} p={pr:.3f}' if pr is not None else '—'
        stxt = f'{ws}/{ns} p={ps:.3f}' if ps is not None else '표본 부족'
        print(f'{lo:>6.2f} ~ {hi:<8.2f}{len(sub):>5}{len(seq_gap):>7}'
              f'{np.median([r["learned"] for r in sub]):>9.3f}'
              f'{np.median([r["persist"] for r in sub]):>9.3f}'
              f'{np.median(gap[m]):>8.3f}{rtxt:>16}{stxt:>17}')

    print('\n  run 부호검정은 반복을 독립으로 세므로 p값이 낙관적이다.')
    print('  시퀀스 부호검정이 정직한 쪽이고, 그만큼 표본이 작아진다.\n')

    # --- 최적 구간 상세 -------------------------------------------------
    best = [r for r in rows if 0.40 <= r['ac'] < 0.55]
    if len(best) >= 3:
        point, lo, hi = cluster_bootstrap_median(best)
        seqs = sorted({cluster_key(r) for r in best})
        print('=== 0.40~0.55 구간 상세 ===')
        print(f'  run {len(best)}개가 시퀀스 {len(seqs)}개에서 나왔다')
        for s in seqs:
            g = [r['learned'] - r['persist'] for r in best
                 if cluster_key(r) == s]
            print(f'    {s:<28} run {len(g):>2}개  격차 중앙 {np.median(g):+.3f}')
        if point is not None:
            print(f'\n  격차 중앙 {point:+.3f}  '
                  f'[군집 부트스트랩 95% CI {lo:+.3f}, {hi:+.3f}]')
            verdict = ('구간이 0을 품는다 — 시퀀스 수준에서는 유의하지 않다'
                       if lo <= 0 <= hi else '구간이 0을 넘지 않는다 — 유의하다')
            print(f'  판정: {verdict}')
        print()

    # --- 구간 나눔에 기대지 않는 검정 -----------------------------------
    print('=== 구간 나눔 민감도 ===')
    shape = quadratic_shape_test(rows)
    if shape is None:
        print('  2차항 검정: 군집이 부족해 판정 불가')
    else:
        print(f'  시퀀스 {shape["clusters"]}개로 접어 적합')
        print(f'  2차 계수 b2 = {shape["b2"]:+.3f} '
              f'[군집 부트스트랩 {shape["b2_lo"]:+.3f}, {shape["b2_hi"]:+.3f}]  '
              f'(뒤집힌 U자면 음수)')
        print(f'  순열 검정 p = {shape["p_inverted_u"]:.4f}  '
              f'(자기상관과 격차의 짝을 끊은 귀무분포 대비)')
        if 'peak' in shape:
            print(f'  정점 위치 {shape["peak"]:.3f} '
                  f'[{shape["peak_lo"]:.3f}, {shape["peak_hi"]:.3f}]')
        print('  → ' + ('뒤집힌 U자가 경계 선택과 무관하게 지지된다'
                        if shape['p_inverted_u'] < 0.05 else
                        '경계를 안 쓰면 뒤집힌 U자가 유의하지 않다'))

    print('\n=== 이동창 (경계 없이 본 모양) ===')
    print(f"  {'중심':>6}{'run':>5}{'시퀀스':>7}{'격차':>8}{'run 부호':>12}")
    for c in sliding_curve(rows):
        ptxt = f'{c["wins"]}/{c["n"]} p={c["p"]:.3f}' if c['p'] else '—'
        print(f'  {c["centre"]:>6.2f}{c["n"]:>5}{c["sequences"]:>7}'
              f'{c["gap"]:>8.3f}{ptxt:>16}')

    ok = np.isfinite(ac) & np.isfinite(gap)
    print(f'\n전체 상관 — 자기상관 vs 격차: '
          f'Pearson {pearsonr(ac[ok], gap[ok])[0]:+.3f}  '
          f'Spearman {spearmanr(ac[ok], gap[ok]).statistic:+.3f}')
    print('  (관계가 단조가 아니므로 전체 상관은 낮게 나오는 것이 정상이다)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refresh', action='store_true',
                    help='궤적에서 다시 계산해 캐시를 갱신한다 (비싸다)')
    ap.add_argument('--cache', type=Path, default=CACHE)
    args = ap.parse_args()
    rows = refresh(args.cache) if args.refresh else load(args.cache)
    report(rows)


if __name__ == '__main__':
    main()
