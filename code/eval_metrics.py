"""궤적 평가 지표 — 고친 자.

2026-07-31 감사에서 기존 ATE 경로에 결함 셋이 확인됐다. 이 모듈은 그 셋을
모두 막는다.

1. **Sim(3) 정렬이 스케일 오차를 지웠다.** 보고돼온 ATE는 evo `-as`,
   즉 추정 궤적에 전역 스케일을 자유롭게 곱해 GT에 맞춘 뒤 잰 값이다.
   59 run 전부에서 SE(3)로 재면 오차가 커지고 배율 중앙이 8.0배, 최대 29.4배다.
   이 프로젝트의 서사가 "지배적 실패는 누적 스케일 오차"인데 주 지표가 정확히
   그 오차에 눈을 감고 있었다. 그래서 `align="se3"`가 기본값이다.

2. **중복 행.** 궤적 파일에 동일 (타임스탬프, 포즈)가 블록으로 반복 기록돼
   evo가 이중 집계한다. 59 run 중 11개에서 report ATE가 재계산과 1% 이상
   어긋나고 최대 63.9%다. `load_tum`이 제거하고 몇 개를 지웠는지 보고한다.

3. **부분 궤적 편향.** ATE는 추적 성공 + 최대 맵 소속 프레임에서만 계산되므로
   (`System.cc SaveTrajectoryEuRoC`) 일찍 포기할수록 기계적으로 유리하다.
   키프레임 오라클에서 ATE 0.049 vs 기준 0.220이 전부 착시였고, 미터당 오차로는
   0.0098 vs 0.0097로 같았다. 그래서 커버리지를 항상 함께 반환하고,
   `compare_conditions`가 추적률이 떨어진 조건의 ATE 비교를 무효 처리한다.

그리고 넷째, run당 수치 하나로는 아무것도 증명할 수 없다. 같은 설정을 3회
돌렸을 때 ATE가 중앙 2.1배, 최대 25.3배 흔들린다(kf_oracle 실측).
**구간별 RPE**는 run당 표본을 수백 개로 늘려 이 잡음을 이긴다. KITTI 오도메트리
관행과 같은 방식이며, 스케일 드리프트가 구간 길이에 비례해 드러난다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# evo main_ape 기본값과 동일. 이 값보다 멀리 떨어진 GT는 대응으로 보지 않는다.
DEFAULT_MAX_DIFF_S = 0.01
# 구간 길이를 궤적 길이의 백분율로 잡는다. KITTI의 고정 100~800m는 주행용이라
# 실내에 안 맞는다 — office1-1은 매칭 궤적이 5.2m라 5m 구간조차 표본이 0개다.
# 백분율은 실내 8m부터 실외 수 km까지 같은 코드로 덮는다.
# (Zhang & Scaramuzza, IROS 2018 평가 튜토리얼의 sub-trajectory 관행)
DEFAULT_SEGMENT_FRACTIONS = (0.10, 0.20, 0.30, 0.40, 0.50)


class MetricError(ValueError):
    """표본이 없거나 입력이 규격을 벗어났을 때. 조용히 nan을 반환하지 않는다."""


@dataclass
class Trajectory:
    stamps: np.ndarray          # (N,)
    positions: np.ndarray       # (N, 3)
    rotations: np.ndarray       # (N, 3, 3)
    duplicates_removed: int = 0

    def __len__(self) -> int:
        return len(self.stamps)

    def arc_length(self) -> float:
        if len(self) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(self.positions, axis=0),
                                    axis=1).sum())

    def cumulative_length(self) -> np.ndarray:
        """각 시점까지의 누적 이동 거리. 구간 길이 탐색에 쓴다."""
        if len(self) < 2:
            return np.zeros(len(self))
        step = np.linalg.norm(np.diff(self.positions, axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(step)])


def quaternion_to_matrix(quat_xyzw: np.ndarray) -> np.ndarray:
    """TUM 규약(qx qy qz qw)의 쿼터니언 배열 → (N,3,3) 회전행렬."""
    q = np.asarray(quat_xyzw, dtype=float)
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if np.any(norm < 1e-9):
        raise MetricError("길이가 0인 쿼터니언이 있다")
    x, y, z, w = (q / norm).T
    out = np.empty((len(q), 3, 3))
    out[:, 0, 0] = 1 - 2 * (y * y + z * z)
    out[:, 0, 1] = 2 * (x * y - z * w)
    out[:, 0, 2] = 2 * (x * z + y * w)
    out[:, 1, 0] = 2 * (x * y + z * w)
    out[:, 1, 1] = 1 - 2 * (x * x + z * z)
    out[:, 1, 2] = 2 * (y * z - x * w)
    out[:, 2, 0] = 2 * (x * z - y * w)
    out[:, 2, 1] = 2 * (y * z + x * w)
    out[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def load_tum(path) -> Trajectory:
    """TUM 형식(timestamp tx ty tz qx qy qz qw) 궤적을 읽고 중복을 제거한다.

    같은 (타임스탬프, 포즈) 행이 블록으로 반복 기록되는 경우가 있어 그대로
    쓰면 오차가 이중 집계된다. 시간순 정렬 후 중복 타임스탬프를 지운다.
    """
    raw = np.loadtxt(str(path))
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if raw.size == 0:
        raise MetricError(f"빈 궤적 파일: {path}")
    if raw.shape[1] < 8:
        raise MetricError(
            f"TUM 형식은 8열이어야 한다(timestamp tx ty tz qx qy qz qw), "
            f"{raw.shape[1]}열: {path}")
    order = np.argsort(raw[:, 0], kind="stable")
    raw = raw[order]
    keep = np.concatenate([[True], np.diff(raw[:, 0]) > 0])
    removed = int((~keep).sum())
    raw = raw[keep]
    if len(raw) == 0:
        raise MetricError(f"중복 제거 후 남은 행이 없다: {path}")
    return Trajectory(stamps=raw[:, 0], positions=raw[:, 1:4],
                      rotations=quaternion_to_matrix(raw[:, 4:8]),
                      duplicates_removed=removed)


def associate(reference: Trajectory, estimate: Trajectory,
              max_diff_s: float = DEFAULT_MAX_DIFF_S):
    """추정 궤적의 각 시점에 가장 가까운 GT를 짝짓는다.

    허용 오차를 넘으면 버린다. 한 GT가 여러 추정에 중복 배정되지 않도록
    각 GT는 한 번만 쓴다.
    """
    if len(reference) == 0 or len(estimate) == 0:
        raise MetricError("빈 궤적은 대응시킬 수 없다")
    idx = np.searchsorted(reference.stamps, estimate.stamps)
    idx = np.clip(idx, 1, len(reference) - 1)
    left, right = idx - 1, idx
    pick = np.where(
        np.abs(estimate.stamps - reference.stamps[left])
        <= np.abs(reference.stamps[right] - estimate.stamps), left, right)
    within = np.abs(reference.stamps[pick] - estimate.stamps) <= max_diff_s
    ref_idx, est_idx = pick[within], np.flatnonzero(within)
    # 같은 GT에 여러 추정이 붙으면 첫 번째만 남긴다.
    _, first = np.unique(ref_idx, return_index=True)
    first.sort()
    return ref_idx[first], est_idx[first]


def umeyama(source: np.ndarray, target: np.ndarray, with_scale: bool):
    """source를 target에 맞추는 회전·평행이동(·스케일). Umeyama 1991.

    with_scale=True가 Sim(3), False가 SE(3)다. **기본은 SE(3)여야 한다** —
    Sim(3)는 전역 스케일을 자유롭게 맞춰버려 스케일 오차를 지운다.
    """
    if len(source) < 3:
        raise MetricError(f"정렬에는 최소 3점이 필요하다, {len(source)}점")
    mu_s, mu_t = source.mean(0), target.mean(0)
    src, tgt = source - mu_s, target - mu_t
    cov = tgt.T @ src / len(source)
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1.0
    rotation = u @ s @ vt
    if with_scale:
        var = float((src ** 2).sum() / len(source))
        scale = float(np.trace(np.diag(d) @ s) / var) if var > 1e-12 else 1.0
    else:
        scale = 1.0
    translation = mu_t - scale * rotation @ mu_s
    return rotation, translation, scale


def ate_rmse(reference: np.ndarray, estimate: np.ndarray,
             align: str = "se3") -> float:
    """정렬 후 위치 오차의 RMSE.

    align="se3"  스케일 보정 없음. 스케일 드리프트가 그대로 남는다 (기본).
    align="sim3" 전역 스케일을 맞춘 뒤 잰다. 회전·형상 오차용 보조 지표.
    align="none" 정렬 없음.
    """
    if align not in ("se3", "sim3", "none"):
        raise MetricError(f"align은 se3/sim3/none 중 하나, 받은 값 {align!r}")
    if len(reference) != len(estimate):
        raise MetricError("대응된 두 궤적의 길이가 다르다")
    if len(reference) < 3:
        raise MetricError(f"표본 {len(reference)}개로는 ATE를 계산하지 않는다")
    if align == "none":
        aligned = estimate
    else:
        rot, trans, scale = umeyama(estimate, reference, align == "sim3")
        aligned = (scale * (rot @ estimate.T).T) + trans
    return float(np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=1))))


def segment_rpe(reference: Trajectory, estimate: Trajectory,
                ref_idx: np.ndarray, est_idx: np.ndarray,
                fractions=DEFAULT_SEGMENT_FRACTIONS,
                align: str = "se3", lengths_m=None) -> dict:
    """KITTI식 구간별 상대 오차. run당 표본을 수백 개로 늘린다.

    각 구간 길이 L에 대해, GT 기준 이동 거리가 L이 되는 시점 쌍 (i, j)를 모아
    상대 변위 오차를 L로 나눈다. 결과는 퍼센트다.

    ATE 하나로는 재실행 잡음(같은 설정 3회에 최대 25배)을 못 이긴다. 구간별은
    표본이 많아 중앙값과 산포를 함께 볼 수 있고, 스케일 드리프트가 구간 길이에
    비례해 드러난다.
    """
    ref_pos = reference.positions[ref_idx]
    est_pos = estimate.positions[est_idx]
    if len(ref_pos) < 3:
        raise MetricError(f"대응 표본 {len(ref_pos)}개로는 구간 오차를 못 낸다")
    if align != "none":
        rot, trans, scale = umeyama(est_pos, ref_pos, align == "sim3")
        est_pos = (scale * (rot @ est_pos.T).T) + trans

    step = np.linalg.norm(np.diff(ref_pos, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(step)])
    total = float(cumulative[-1])
    if total < 1e-6:
        raise MetricError("GT 이동 거리가 0이다 — 정지 궤적은 구간 오차가 없다")

    # 명시적 미터 길이를 주면 그것을, 아니면 궤적 길이의 백분율을 쓴다.
    if lengths_m is None:
        lengths_m = [total * f for f in fractions]

    out, errors_all = {}, []
    for length in lengths_m:
        if length <= 0 or total < length * 1.5:
            # 궤적이 구간 길이의 1.5배도 안 되면 표본이 몇 개 안 나와
            # 통계가 의미 없다. 조용히 0개를 반환하는 대신 건너뛴다.
            continue
        ends = np.searchsorted(cumulative, cumulative + length)
        valid = ends < len(cumulative)
        starts = np.flatnonzero(valid)
        ends = ends[valid]
        if len(starts) < 5:
            continue
        actual = cumulative[ends] - cumulative[starts]
        ref_delta = np.linalg.norm(ref_pos[ends] - ref_pos[starts], axis=1)
        est_delta = np.linalg.norm(est_pos[ends] - est_pos[starts], axis=1)
        # 변위 크기의 상대 오차. 스케일 드리프트에 직접 반응한다.
        rel = np.abs(est_delta - ref_delta) / np.maximum(actual, 1e-9) * 100.0
        out[f"{length:g}m"] = {
            "n": int(len(rel)),
            "median_pct": float(np.median(rel)),
            "mean_pct": float(np.mean(rel)),
            "p90_pct": float(np.percentile(rel, 90)),
        }
        errors_all.append(rel)
    if not errors_all:
        raise MetricError(
            f"구간 오차 표본 0개 — GT 이동 거리 {total:.1f}m가 "
            f"가장 짧은 구간 {min(lengths_m):g}m에 비해 너무 짧거나, "
            f"구간당 표본이 5개 미만이다")
    pooled = np.concatenate(errors_all)
    return {
        "per_length": out,
        "n_total": int(len(pooled)),
        "median_pct": float(np.median(pooled)),
        "mean_pct": float(np.mean(pooled)),
        "p90_pct": float(np.percentile(pooled, 90)),
        "gt_length_m": total,
    }


def gauge_free_scale_drift(reference: Trajectory, estimate: Trajectory,
                           ref_idx: np.ndarray, est_idx: np.ndarray,
                           fractions=DEFAULT_SEGMENT_FRACTIONS) -> dict:
    """전역 스케일을 소거하고 그 **변동**만 재는 단안 전용 지표.

    단안에서 절대 스케일은 관측 불가한 게이지 자유도다. 그래서 정렬 방식마다
    다른 함정이 있다 — SE(3)는 임의 게이지를 그대로 재고(구간 오차가 25~79%로
    나온다), Sim(3)는 궤적 전체에 스케일을 맞추므로 **게이지 자체가 드리프트에
    의존해** 결합이 생긴다(재실행 배율이 최악 27.9배까지 간다).

    구간별 스케일 비를 run 자신의 중앙값으로 나누면 게이지가 소거되고 변동만
    남는다. 이것이 우리가 실제로 재려는 양(누적 스케일 드리프트)이다.
    """
    ref_pos = reference.positions[ref_idx]
    est_pos = estimate.positions[est_idx]
    if len(ref_pos) < 10:
        raise MetricError(f"대응 {len(ref_pos)}개로는 스케일 변동을 못 잰다")
    cumulative = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(ref_pos, axis=0), axis=1))])
    total = float(cumulative[-1])
    if total < 1e-6:
        raise MetricError("GT 이동 거리가 0이다")

    ratios = []
    for fraction in fractions:
        length = total * fraction
        ends = np.searchsorted(cumulative, cumulative + length)
        valid = ends < len(cumulative)
        starts = np.flatnonzero(valid)
        ends = ends[valid]
        if len(starts) < 5:
            continue
        ref_delta = np.linalg.norm(ref_pos[ends] - ref_pos[starts], axis=1)
        est_delta = np.linalg.norm(est_pos[ends] - est_pos[starts], axis=1)
        usable = ref_delta > 1e-6
        if usable.any():
            ratios.append(est_delta[usable] / ref_delta[usable])
    if not ratios:
        raise MetricError("구간 표본 0개 — 점이 모자라거나 궤적이 너무 짧다")

    pooled = np.concatenate(ratios)
    gauge = float(np.median(pooled))
    if not np.isfinite(gauge) or gauge <= 0:
        raise MetricError(f"게이지가 비정상이다: {gauge}")
    deviation = np.abs(np.log(np.maximum(pooled / gauge, 1e-12)))
    return {
        "n": int(len(pooled)),
        "gauge_scale": gauge,
        "median_pct": float(np.median(deviation)) * 100.0,
        "p90_pct": float(np.percentile(deviation, 90)) * 100.0,
    }


def score_run(estimate_path, reference_path,
              max_diff_s: float = DEFAULT_MAX_DIFF_S,
              fractions=DEFAULT_SEGMENT_FRACTIONS) -> dict:
    """한 run의 전체 지표. 커버리지를 항상 함께 낸다.

    ATE는 추적된 프레임에서만 계산되므로 커버리지 없이 비교하면 안 된다.
    """
    reference = load_tum(reference_path)
    estimate = load_tum(estimate_path)
    ref_idx, est_idx = associate(reference, estimate, max_diff_s)
    matched = len(ref_idx)
    if matched < 3:
        raise MetricError(f"대응 {matched}개 — 비교 불가")

    ref_pos = reference.positions[ref_idx]
    est_pos = estimate.positions[est_idx]
    span = (reference.stamps[ref_idx][0], reference.stamps[ref_idx][-1])
    inside = (reference.stamps >= span[0]) & (reference.stamps <= span[1])
    covered = Trajectory(reference.stamps[inside], reference.positions[inside],
                         reference.rotations[inside]).arc_length()
    full = reference.arc_length()

    # 커버리지는 **첫 대응~마지막 대응 구간**으로만 재므로 중간에 추적을 잃었다가
    # 되찾은 경우를 못 잡는다(구간은 그대로이고 그 안이 성기어질 뿐이다).
    # 대응 밀도를 함께 내서 그 구멍을 막는다 (검수 2026-08-02).
    gt_in_span = int(inside.sum())
    result = {
        "n_matches": matched,
        "gt_points_in_span": gt_in_span,
        "match_density": (matched / gt_in_span) if gt_in_span else None,
        "duplicates_removed_est": estimate.duplicates_removed,
        "duplicates_removed_ref": reference.duplicates_removed,
        "ate_se3_m": ate_rmse(ref_pos, est_pos, "se3"),
        "ate_sim3_m": ate_rmse(ref_pos, est_pos, "sim3"),
        "gt_covered_len_m": covered,
        "gt_full_len_m": full,
        "coverage_len_fraction": covered / full if full > 1e-9 else None,
        "coverage_time_fraction": (
            (span[1] - span[0]) /
            (reference.stamps[-1] - reference.stamps[0])
            if reference.stamps[-1] > reference.stamps[0] else None),
    }
    result["error_per_meter_se3"] = (
        result["ate_se3_m"] / covered if covered > 0.5 else None)
    try:
        result["segment_rpe_se3"] = segment_rpe(
            reference, estimate, ref_idx, est_idx, fractions, "se3")
        result["segment_rpe_sim3"] = segment_rpe(
            reference, estimate, ref_idx, est_idx, fractions, "sim3")
    except MetricError as exc:
        result["segment_rpe_se3"] = None
        result["segment_rpe_sim3"] = None
        result["segment_rpe_note"] = str(exc)
    try:
        result["scale_drift"] = gauge_free_scale_drift(
            reference, estimate, ref_idx, est_idx, fractions)
    except MetricError as exc:
        result["scale_drift"] = None
        result["scale_drift_note"] = str(exc)
    return result


@dataclass
class ConditionVerdict:
    condition: str
    valid: bool
    reason: str = ""
    values: dict = field(default_factory=dict)


def compare_conditions(rows, reference_condition: str,
                       coverage_drop_invalid: float = 0.10):
    """조건별 비교. 커버리지가 무너진 조건의 ATE 비교는 무효 처리한다.

    rows: {"condition", "coverage_len_fraction", 그 외 지표} 딕셔너리 목록.
    같은 조건의 여러 반복은 중앙값으로 모은다 — ORB-SLAM3 원논문도 10회 실행
    중앙값을 보고한다. 평균은 25배짜리 이상치 하나에 끌려간다.
    """
    if not rows:
        raise MetricError("비교할 표본이 없다")
    grouped: dict[str, list] = {}
    for row in rows:
        grouped.setdefault(row["condition"], []).append(row)
    if reference_condition not in grouped:
        raise MetricError(
            f"기준 조건 {reference_condition!r}이 표본에 없다. "
            f"있는 조건: {sorted(grouped)}")

    def summarize(group):
        out = {}
        for key in ("ate_se3_m", "ate_sim3_m", "error_per_meter_se3",
                    "coverage_len_fraction"):
            vals = [r[key] for r in group if r.get(key) is not None]
            if vals:
                out[key] = float(np.median(vals))
                out[key + "_spread"] = (float(np.min(vals)), float(np.max(vals)))
        seg = [r["segment_rpe_se3"]["median_pct"] for r in group
               if r.get("segment_rpe_se3")]
        if seg:
            out["segment_rpe_median_pct"] = float(np.median(seg))
            out["segment_rpe_spread"] = (float(np.min(seg)), float(np.max(seg)))
        out["n_runs"] = len(group)
        return out

    baseline = summarize(grouped[reference_condition])
    verdicts = []
    for condition, group in sorted(grouped.items()):
        values = summarize(group)
        drop = (baseline.get("coverage_len_fraction", 0.0)
                - values.get("coverage_len_fraction", 0.0))
        if condition != reference_condition and drop > coverage_drop_invalid:
            verdicts.append(ConditionVerdict(
                condition, False,
                f"커버리지가 기준 대비 {drop:.3f} 낮다 — 짧게 추적할수록 ATE가 "
                f"기계적으로 작아지므로 비교 무효", values))
        else:
            verdicts.append(ConditionVerdict(condition, True, "", values))
    return verdicts
