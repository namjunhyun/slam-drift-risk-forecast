"""강력한 신경망 예보기 — 다도메인 학습 + 제3도메인 zero-shot 검증.

## 왜 이 구조인가 (train_forecaster_nn.py 결과가 정한 것)

단일 도메인 학습은 어느 쪽도 못 쓴다는 것이 확인됐다.
  선형:  E→T 0.685 로 되지만 T→E 0.509 (무작위)
  TCN :  T→E 0.668 로 살리지만 E→T 0.362 (**체계적 부호 반전**)
표현 교체(순위·RevIN)로는 안 풀렸다 — 도메인 이동이 수준 차이가 아니라
비선형·시간 구조의 차이라는 뜻이다.

그래서 여기서는:
  1) **EuRoC 전체(33 run, V 포함) + TUM-VI(21 run)를 함께 학습**한다.
     도메인 균형 배치로, 한쪽에서만 성립하는 관계에 기대지 못하게 한다
  2) 평가는 **교차 도메인 LOSO** — held-out 시퀀스는 학습에 없다
  3) **진짜 zero-shot 은 OpenLORIS**가 맡는다 (공통 7특징 모델을 따로 학습,
     39 run 전체를 한 번도 안 본 상태로 평가)
  4) 배포용으로 **seed 3개 앙상블**을 저장한다 — 이후 선행 개입 피드의
     위험도 생성기로 쓸 수 있다

## 모델

  tcn   확장 팽창 TCN (폭 96, 팽창 1·2·4 — 1.5초 창 전체를 덮는다)
  tfm   소형 Transformer (d=64, 2층, 4헤드, 마지막 토큰 = 현재 시각)

공통 장치:
  - **보조 손실**: 미래 드리프트 크기(로그, run별 표준화)를 회귀로 같이 맞춘다.
    이진 라벨(상위 20%)이 버리는 순서 정보를 되살리는 정규화다
  - **채널 드롭아웃**: 학습 중 특징 채널을 통째로 무작위 제거 — 도메인
    특이 채널(BA 작업량 등)에 대한 과의존을 막는다
  - **인과 표준화 arm**: run의 과거만으로 계산한 확장 창 z-점수 입력.
    배포 가능한 도메인 정규화가 성립하는지 본다

## 규약 (전부 기존 체크리스트를 따른다)

  - 문맥 창은 과거만, run 경계 안 넘음
  - 조기종료 검증은 학습 도메인의 시퀀스로만 (held-out 시퀀스·도메인 금지)
  - NN은 seed 복수로 돌리고 중앙·범위 보고
  - run별 AUC, MIN_PER_CLASS=10, 라벨은 run별 상위 20%
  - CPU 1스레드 (lead 스윕과의 경합 최소화)

실행:
  python code/nn_forecaster.py            # 전체 (GPU, 약 40~60분)
  python code/nn_forecaster.py --smoke    # 파이프라인 검증 (약 3분)
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_forecast_generalisation as G  # noqa: E402
import classifier_trigger as CT  # noqa: E402
import motion_feature_test as MF  # noqa: E402

ROOT = Path(__import__('os').environ.get('FK_ROOT', Path(__file__).resolve().parents[1]))
OUTDIR = ROOT / 'results' / 'nn_forecaster_20260802'
H = 1.0
CTX = 30
MAX_EPOCHS = 60
PATIENCE = 8
FOLD_SEEDS = (0, 1)        # 교차 도메인 LOSO 용
FINAL_SEEDS = (0, 1, 2)    # 배포 앙상블·LODO 용
AUX_W = 0.3
CH_DROP = 0.10
MIN_PER_CLASS = 10
ORIG13 = ('Brightness', 'Contrast', 'Entropy', 'Laplacian', 'AvgMPDepth',
          'VarMPDepth', 'PrePOOutlier', 'PrePOKeyMapLoss', 'Inlier',
          'PostPOOutlier', 'PostPOKeyMapLoss', 'MatchedInlier',
          'NumberKeyPoints')

torch.set_num_threads(1)


# --- 데이터 --------------------------------------------------------------

def load_domain(sweep, prefix, tag):
    runs = MF.load(str(ROOT / sweep), prefix)
    for r in runs:
        r['tag'] = tag
        r['base_names'] = [c for c in ORIG13 if c in r['cols']]
        r['feats'] = np.column_stack([r['base'], r['motion']])
        r['feat_names'] = r['base_names'] + list(r['motion_names'])
    return runs


def samples(runs):
    """정본 표본 + 도메인 라벨 + 보조 타깃(run별 표준화 로그 드리프트)."""
    X, fu, sq, _cur, _t, key = G.build_samples(runs, H)
    y = CT.make_labels(fu, key).astype(np.float32)
    tag_of = {f"{r['seq']}|{r['rep']}": r['tag'] for r in runs}
    dom = np.array([tag_of[k] for k in key])
    aux = np.log(fu + 1e-6).astype(np.float32)
    for k in np.unique(key):
        m = key == k
        aux[m] = (aux[m] - aux[m].mean()) / (aux[m].std() + 1e-6)
    return X.astype(np.float32), y, aux, np.asarray(sq), np.asarray(key), dom


def windows(X, key, ctx):
    out = np.empty((len(X), ctx, X.shape[1]), dtype=np.float32)
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        blk = X[idx]
        pad = np.concatenate([np.repeat(blk[:1], ctx - 1, axis=0), blk], 0)
        sw = np.lib.stride_tricks.sliding_window_view(pad, ctx, axis=0)
        out[idx] = np.transpose(sw[:len(blk)], (0, 2, 1))
    return out


def causal_z(X, key, warmup=5):
    """run의 **과거만**으로 확장 표준화. 배포 가능한 도메인 정규화."""
    out = np.empty_like(X)
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        blk = X[idx].astype(np.float64)
        n = np.arange(1, len(blk) + 1)[:, None]
        csum = np.cumsum(blk, 0)
        csq = np.cumsum(blk ** 2, 0)
        mean_prev = np.vstack([blk[:1], csum[:-1] / n[:-1]])
        var_prev = np.vstack([np.zeros((1, blk.shape[1])),
                              np.maximum(csq[:-1] / n[:-1] - mean_prev[1:] ** 2,
                                         0.0)])
        z = (blk - mean_prev) / (np.sqrt(var_prev) + 1e-3)
        z[:warmup] = 0.0                       # 통계가 서기 전엔 중립값
        out[idx] = np.clip(z, -8, 8).astype(np.float32)
    return out


# --- 모델 ----------------------------------------------------------------

class ChannelDrop(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):                      # (N, T, C)
        if not self.training or self.p <= 0:
            return x
        keep = (torch.rand(x.shape[0], 1, x.shape[2], device=x.device)
                > self.p).float()
        return x * keep / (1 - self.p)


class TCNBig(nn.Module):
    def __init__(self, dim, width=96, drop=CH_DROP):
        super().__init__()
        self.indrop = ChannelDrop(drop)
        blocks = []
        c = dim
        for d in (1, 2, 4):
            blocks += [nn.Conv1d(c, width, 5, padding=2 * d, dilation=d),
                       nn.GELU(), nn.BatchNorm1d(width), nn.Dropout(0.2)]
            c = width
        self.body = nn.Sequential(*blocks)
        self.head_main = nn.Linear(width, 1)
        self.head_aux = nn.Linear(width, 1)

    def forward(self, x):                      # (N, T, C)
        h = self.body(self.indrop(x).transpose(1, 2)).mean(-1)
        return self.head_main(h).squeeze(-1), self.head_aux(h).squeeze(-1)


class Tfm(nn.Module):
    def __init__(self, dim, ctx=CTX, d=64, drop=CH_DROP):
        super().__init__()
        self.indrop = ChannelDrop(drop)
        self.proj = nn.Linear(dim, d)
        self.pos = nn.Parameter(torch.randn(1, ctx, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=128, dropout=0.2,
            batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head_main = nn.Linear(d, 1)
        self.head_aux = nn.Linear(d, 1)

    def forward(self, x):                      # (N, T, C)
        h = self.enc(self.proj(self.indrop(x)) + self.pos)[:, -1]
        return self.head_main(h).squeeze(-1), self.head_aux(h).squeeze(-1)


# --- 학습 ----------------------------------------------------------------

def fit(model, W, y, aux, key, dom, excl_mask, va_mask, device, seed,
        max_epochs=MAX_EPOCHS, patience=PATIENCE):
    """도메인 균형 배치 + 보조 손실 + 조기종료.

    excl_mask  학습에서 뺄 표본 (검증 + held-out 시퀀스)
    va_mask    조기종료 검증에 쓸 표본 — **held-out 을 절대 포함하면 안 된다**
    """
    assert not np.any(va_mask & ~excl_mask), '검증 표본이 학습에 섞였다'
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    tr = ~excl_mask
    xt = torch.as_tensor(W[tr], device=device)
    yt = torch.as_tensor(y[tr], device=device)
    at = torch.as_tensor(aux[tr], device=device)
    dom_tr = dom[tr]
    pools = [torch.as_tensor(np.flatnonzero(dom_tr == t), device=device)
             for t in np.unique(dom_tr)]
    pos = float(yt.sum())
    bce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([(len(yt) - pos) / max(pos, 1.0)],
                                device=device))
    sl1 = nn.SmoothL1Loss()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = max(1, len(yt) // 512)
    best, best_state, since = -1.0, None, 0
    gen = torch.Generator(device=device).manual_seed(seed)
    for _epoch in range(max_epochs):
        model.train()
        for _ in range(steps):
            j = torch.cat([p[torch.randint(len(p), (256,), generator=gen,
                                           device=device)] for p in pools])
            opt.zero_grad()
            logit, apred = model(xt[j])
            loss = bce(logit, yt[j]) + AUX_W * sl1(apred, at[j])
            loss.backward()
            opt.step()
        va = per_run_auc(predict(model, W[va_mask], device),
                         y[va_mask], key[va_mask])
        score = float(np.median(va)) if va else -1.0
        if score > best + 1e-4:
            best, since = score, 0
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


def predict(model, W, device):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(W), 8192):
            xb = torch.as_tensor(W[i:i + 8192], device=device)
            out.append(torch.sigmoid(model(xb)[0]).cpu().numpy())
    return np.concatenate(out)


def per_run_auc(score, y, key):
    aucs = []
    for k in np.unique(key):
        m = key == k
        if m.sum() < 50 or y[m].sum() < MIN_PER_CLASS \
                or (1 - y[m]).sum() < MIN_PER_CLASS:
            continue
        aucs.append(float(roc_auc_score(y[m], score[m])))
    return aucs


def val_mask_for(seed, sq, dom, test_seqs):
    """검증용: 각 학습 도메인에서 시퀀스 하나 (held-out 시퀀스 제외, seed 회전)."""
    mask = np.zeros(len(sq), dtype=bool)
    for t in np.unique(dom):
        cand = sorted(set(sq[(dom == t)]) - set(test_seqs))
        if cand:
            mask |= (sq == cand[seed % len(cand)]) & (dom == t)
    return mask


# --- 프로토콜 2: OpenLORIS zero-shot (공통 특징) ---------------------------

def lodo_openloris(E, T, device, seeds, ctx, epochs):
    import openloris_adapter as OA
    L = OA.load_runs()
    if len(L) < 10:
        return None
    shared = [c for c in L[0]['cols']]
    idx_L = list(range(len(shared)))

    def subset(runs):
        out = []
        for r in runs:
            names = r['feat_names']
            if not all(c in names for c in shared):
                continue
            sel = [names.index(c) for c in shared]
            rr = dict(r)
            rr['feats'] = r['feats'][:, sel]
            out.append(rr)
        return out

    ET = subset(E) + subset(T)
    for r in L:
        r['tag'] = 'L'
    Xtr, ytr, auxtr, sqtr, ktr, domtr = samples(ET)
    Xte, yte, _aux2, _sq2, kte, _dom2 = samples(L)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Wtr = windows((Xtr - mu) / sd, ktr, ctx)
    Wte = windows((Xte - mu) / sd, kte, ctx)

    out = {}
    m = LogisticRegression(max_iter=3000).fit((Xtr - mu) / sd, ytr)
    out['linear'] = {'runs': per_run_auc(
        m.predict_proba((Xte - mu) / sd)[:, 1], yte, kte)}
    for arm, make in (('tcn', lambda: TCNBig(Wtr.shape[2])),
                      ('tfm', lambda: Tfm(Wtr.shape[2], ctx))):
        preds = []
        for seed in seeds:
            va = val_mask_for(seed, sqtr, domtr, set())
            model = fit(make(), Wtr, ytr, auxtr, ktr, domtr, va, va,
                        device, seed, max_epochs=epochs)
            preds.append(predict(model, Wte, device))
        ens = np.mean(preds, axis=0)
        out[arm] = {'runs': per_run_auc(ens, yte, kte),
                    'per_seed': [float(np.median(per_run_auc(p, yte, kte)))
                                 for p in preds]}
    out['n_features'] = len(shared)
    out['shared'] = shared
    return out


# --- 배포 앙상블 ----------------------------------------------------------

def train_final(E, T, device, seeds, ctx, epochs):
    X, y, aux, sq, key, dom = samples(E + T)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    W = windows((X - mu) / sd, key, ctx)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        va = val_mask_for(seed, sq, dom, set())
        model = fit(TCNBig(W.shape[2]), W, y, aux, key, dom, va, va,
                    device, seed, max_epochs=epochs)
        torch.save(model.state_dict(), OUTDIR / f'tcn_seed{seed}.pt')
    meta = dict(mu=mu.tolist(), sd=sd.tolist(), ctx=ctx,
                feat_names=(E + T)[0]['feat_names'], arch='TCNBig',
                seeds=list(seeds), horizon_s=H)
    with open(OUTDIR / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f'\n[저장] 배포 앙상블 {len(seeds)}개 seed → {OUTDIR}')


# --- 보고 ----------------------------------------------------------------

def report_loso(results, all_runs):
    tag_of = {}
    for r in all_runs:
        if r['tag'] == 'E':
            tag_of[r['seq']] = 'E-MH' if r['seq'].startswith('MH') else 'E-V'
        else:
            tag_of[r['seq']] = r['tag']
    cols = sorted({v for v in tag_of.values()})
    print('\n=== 교차 도메인 LOSO (전 도메인 함께 학습) ===')
    print('  held-out 시퀀스는 학습에 없다. 값은 시퀀스별 run-AUC 중앙의 중앙.')
    print('  ' + f"{'arm':<13}" + ''.join(f'{c:>10}' for c in cols)
          + f"{'전체':>10}")
    for arm, per_seq in results.items():
        groups = {c: [] for c in cols}
        for s, vals in per_seq.items():
            groups[tag_of[s]].append(float(np.nanmedian(vals)))
        allv = [v for g in groups.values() for v in g]
        row = ''.join(f'{np.median(groups[c]):>10.3f}' if groups[c]
                      else f'{"—":>10}' for c in cols)
        row += f'{np.median(allv):>10.3f}' if allv else f'{"—":>10}'
        print(f'  {arm:<13}{row}')


def lodo_rematch(domains, device, seeds, ctx, epochs):
    """**재대결 본선** — 도메인 하나를 통째로 빼고 학습, 그 도메인 전체 평가.

    정적 도메인 3개(E·T·K)가 갖춰졌을 때만 의미가 있다. NN 은 seed 앙상블
    (확률 평균)로 평가한다 — 배포에서도 그렇게 쓸 것이기 때문이다.
    """
    print('\n=== LODO 재대결 (도메인 통째 제외 — 진짜 zero-shot) ===')
    print(f"  {'held-out':<10}{'linear':>9}{'tcn(ens)':>10}{'tfm(ens)':>10}"
          f"{'  run수':>7}")
    out = {}
    for held in sorted({r['tag'] for sub in domains for r in sub}):
        train_runs = [r for sub in domains for r in sub if r['tag'] != held]
        test_runs = [r for sub in domains for r in sub if r['tag'] == held]
        Xtr, ytr, auxtr, sqtr, ktr, domtr = samples(train_runs)
        Xte, yte, _a, _s, kte, _d = samples(test_runs)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Wtr = windows((Xtr - mu) / sd, ktr, ctx)
        Wte = windows((Xte - mu) / sd, kte, ctx)
        row = {}
        m = LogisticRegression(max_iter=3000).fit((Xtr - mu) / sd, ytr)
        row['linear'] = per_run_auc(m.predict_proba((Xte - mu) / sd)[:, 1],
                                    yte, kte)
        for arm, make in (('tcn', lambda: TCNBig(Wtr.shape[2])),
                          ('tfm', lambda: Tfm(Wtr.shape[2], ctx))):
            preds = []
            for seed in seeds:
                va = val_mask_for(seed, sqtr, domtr, set())
                model = fit(make(), Wtr, ytr, auxtr, ktr, domtr, va, va,
                            device, seed, max_epochs=epochs)
                preds.append(predict(model, Wte, device))
            row[arm] = per_run_auc(np.mean(preds, axis=0), yte, kte)
        out[held] = {k: v for k, v in row.items()}
        cells = ''.join(
            f'{np.median(row[a]):>9.3f}' if len(row[a]) >= 3 else f'{"—":>9}'
            for a in ('linear',)) + ''.join(
            f'{np.median(row[a]):>10.3f}' if len(row[a]) >= 3 else f'{"—":>10}'
            for a in ('tcn', 'tfm'))
        print(f'  {held:<10}{cells}{len(row["linear"]):>7}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--kitti', type=Path, default=None,
                    help='KITTI baseline 스윕 경로 — 주면 3도메인 재대결')
    args = ap.parse_args()
    ctx = 10 if args.smoke else CTX
    epochs = 3 if args.smoke else MAX_EPOCHS
    fold_seeds = (0,) if args.smoke else FOLD_SEEDS
    final_seeds = (0,) if args.smoke else FINAL_SEEDS

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.strftime('%H:%M:%S')
    print(f'장치 {device}, 문맥 {ctx}, 최대 {epochs} epoch, '
          f'LOSO seed {list(fold_seeds)}, 최종 seed {list(final_seeds)}')

    E = load_domain('results/euroc_baseline_20260801', '', 'E')
    T = load_domain('results/tumvi_baseline_20260801', '', 'T')
    domains = [E, T]
    msg = (f'EuRoC 전체 {len(E)} run({len({r["seq"] for r in E})}시퀀스, V 포함) '
           f'+ TUM-VI {len(T)} run({len({r["seq"] for r in T})}시퀀스)')
    if args.kitti:
        K = load_domain(str(args.kitti.relative_to(ROOT))
                        if args.kitti.is_absolute() else str(args.kitti),
                        '', 'K')
        if len(K) < 6:
            raise SystemExit(f'KITTI run {len(K)}개 — 재대결 불가 '
                             '(텔레메트리·운동특징 확인)')
        domains.append(K)
        msg += f' + KITTI {len(K)} run({len({r["seq"] for r in K})}시퀀스)'
    print(msg)

    results = {a: {} for a in ('linear', 'tcn', 'tfm', 'tcn_causalz')}
    all_runs = [r for sub in domains for r in sub]
    X, y, aux, sq, key, dom = samples(all_runs)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    WZ = windows(Z, key, ctx)
    WC = windows(causal_z(X, key), key, ctx)
    seqs = sorted(set(sq))
    if args.smoke:
        seqs = [seqs[0], seqs[-1]]
    for s in seqs:
        te = sq == s
        if te.sum() < 50:
            continue
        m = LogisticRegression(max_iter=3000).fit(Z[~te], y[~te])
        aucs = per_run_auc(m.predict_proba(Z[te])[:, 1], y[te], key[te])
        if aucs:
            results['linear'].setdefault(s, []).append(float(np.median(aucs)))
        for arm, W_, make in (
                ('tcn', WZ, lambda: TCNBig(WZ.shape[2])),
                ('tfm', WZ, lambda: Tfm(WZ.shape[2], ctx)),
                ('tcn_causalz', WC, lambda: TCNBig(WC.shape[2]))):
            for seed in fold_seeds:
                va = val_mask_for(seed, sq, dom, {s}) & ~te
                model = fit(make(), W_, y, aux, key, dom, va | te, va,
                            device, seed, max_epochs=epochs)
                aucs = per_run_auc(predict(model, W_[te], device),
                                   y[te], key[te])
                if aucs:
                    results[arm].setdefault(s, []).append(
                        float(np.median(aucs)))
        print(f'  fold {s} 완료 {time.strftime("%H:%M:%S")}')
    report_loso(results, all_runs)

    lodo3 = None
    if args.kitti:
        lodo3 = lodo_rematch(domains, device,
                             (0,) if args.smoke else FINAL_SEEDS, ctx, epochs)

    print('\n=== OpenLORIS zero-shot (공통 특징, 한 번도 안 본 도메인) ===')
    lodo = lodo_openloris(E, T, device, final_seeds, ctx, epochs)
    if lodo is None:
        print('  OpenLORIS 적재 실패 — 건너뜀')
    else:
        print(f'  공통 특징 {lodo["n_features"]}개: {lodo["shared"]}')
        for arm in ('linear', 'tcn', 'tfm'):
            r = lodo[arm]['runs']
            extra = (f'  seed별 {lodo[arm]["per_seed"]}'
                     if 'per_seed' in lodo[arm] else '')
            print(f'  {arm:<8} run별 AUC 중앙 '
                  f'{np.median(r):.3f} (run {len(r)}개){extra}')

    if not args.smoke:
        train_final(E, T, device, final_seeds, ctx, epochs)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    with open(OUTDIR / 'results.json', 'w', encoding='utf-8') as f:
        json.dump(dict(started=t0, smoke=args.smoke, loso=results,
                       lodo=lodo, lodo3=lodo3,
                       finished=time.strftime('%H:%M:%S')),
                  f, ensure_ascii=False, indent=1)
    print(f'\n[JSON] {OUTDIR / "results.json"}')
    print(f'시작 {t0} → 종료 {time.strftime("%H:%M:%S")}')


if __name__ == '__main__':
    main()
