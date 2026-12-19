"""이상지질혈증 — 기준선(나이+체질량지수) 대 입력 9칸.

당뇨와 **같은 모델·같은 평가 절차**로 돌린다. 바뀌는 것은 정답뿐이다.
  · 모델    prep/model.py 의 make() — 로지스틱 회귀, 전처리 파이프라인 그대로
  · 평가    조사구(psu) 단위 StratifiedGroupKFold 5겹, 시드 0 (04_baseline·05_candidates 와 같은 겹)
  · 주지표  Brier 점수와 보정, AUC 는 순위 확인용 (D-049)

입력 9칸은 당뇨 11칸에서 **이상지질 진단·약 두 개를 뺀 것**이다. 그 둘은 이 타깃의
정답이므로 넣으면 누수다. 당뇨의 '9개'(음주 두 문항을 뺀 것)와는 다른 9개다.

기준선 둘을 함께 낸다.
  · 양성률만  학습 겹의 양성률을 전원에게 그대로 내는 모델. Brier 의 바닥.
  · 나이+BMI  입력을 거의 안 쓰는 모델. 9칸이 그보다 얼마나 버는지 본다.

마지막에 **LDL 단독 양성자의 점수 분포**를 본다 (코덱스 제안, 2026-12-18).
축별 AUC 넷을 재는 것보다 "LDL 만 높은 사람이 낮은 확률을 받아 검사를 미루게 되나"
라는 실제 걱정에 직접 답한다.

실행:  python3 eda/07_lipid.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prep"))
import data_lipid as L   # noqa: E402
import features as F     # noqa: E402
import model as M        # noqa: E402

SEED = 0
BANDS = [0, .10, .20, .30, .40, .50, 1.0]          # 보기용 경계. 모델을 고르는 데 쓰지 않는다
NINE = [c for c in M.ELEVEN if c not in ("dyslip_dx", "dyslip_med")]


# ── 자료 ─────────────────────────────────────────────────────────────────────
ch, y = L.load_cohort()
y = np.asarray(y)
ax = L.axes(ch)
X = F.build(ch)
keep = X["bmi"].notna().values                     # 당뇨와 같은 처리 — D-047
X, ch, ax, y = (X[keep].reset_index(drop=True), ch[keep].reset_index(drop=True),
                ax[keep].reset_index(drop=True), y[keep])
print(f"대상 {len(X):,}명 · 양성 {int(y.sum()):,}명 ({y.mean()*100:.1f}%) "
      f"· 체질량지수 결측 {int((~keep).sum())}명 제외")

Xp = M.prepare(X, NINE)
text = lambda s: np.array([v.decode() if isinstance(v, bytes) else str(v) for v in s])  # noqa: E731
year = ch.year.astype(int).values
psu = np.array([f"{a}_{b}" for a, b in zip(year, text(ch.psu.values))])
strata = np.array([f"{a}_{b}" for a, b in zip(y, year)])
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xp, strata, psu))

seen = np.zeros(len(y), int)
for _, te in folds:
    seen[te] += 1
if not (seen == 1).all():
    raise ValueError("각 사람이 평가에 정확히 한 번 들어가지 않는다")
print(f"조사구 {len(set(psu)):,}개 · 5겹 · 평가 인원 "
      f"{', '.join(f'{len(te):,}' for _, te in folds)}")


# ── 겹마다 학습하고 검증 겹 예측을 모은다 ─────────────────────────────────────
def oof(cols):
    p = np.empty(len(y))
    for tr, te in folds:
        if cols is None:                           # 양성률만 내는 기준선
            p[te] = y[tr].mean()
        else:
            m = M.make(cols).fit(M.prepare(X.iloc[tr], cols), y[tr])
            p[te] = m.predict_proba(M.prepare(X.iloc[te], cols))[:, 1]
    return p


RUNS = [("양성률만", None), ("나이+체질량지수", M.BASE), ("입력 9칸", NINE)]
P = {name: oof(cols) for name, cols in RUNS}

print("\n" + "─" * 64)
print(f"{'':<16}{'앱 칸':>5}{'Brier':>10}{'AUC':>8}{'평균 예측':>10}")
for name, cols in RUNS:
    p = P[name]
    칸 = "—" if cols is None else ("3" if cols is M.BASE else "10")
    auc = "—" if cols is None else f"{roc_auc_score(y, p):.4f}"
    print(f"{name:<16}{칸:>5}{brier_score_loss(y, p):>10.5f}{auc:>8}{p.mean()*100:>9.1f}%")
print(f"{'실제 양성률':<16}{'':>5}{'':>10}{'':>8}{y.mean()*100:>9.1f}%")
print("─" * 64)


# ── 구간별 표 — 보정을 본다 (주지표) ──────────────────────────────────────────
p9 = P["입력 9칸"]
print("\n입력 9칸 · 구간별 (예측 확률 구간 / 인원 / 평균 예측 / 실제 양성률)")
for lo, hi in zip(BANDS, BANDS[1:]):
    k = (p9 >= lo) & (p9 < hi) if hi < 1 else (p9 >= lo)
    if k.sum():
        print(f"  {lo*100:>3.0f}–{hi*100:>3.0f}%  {int(k.sum()):>5,}명   "
              f"예측 {p9[k].mean()*100:>5.1f}%   실제 {y[k].mean()*100:>5.1f}%")


# ── LDL 단독 양성자는 어떤 점수를 받았나 ──────────────────────────────────────
n_ax = ax.sum(axis=1).values
clean = (n_ax == 0)                                # 네 축 모두 정상
print(f"\n점수 분포 (네 축 정상 {int(clean.sum()):,}명 기준)")
print(f"  {'집단':<20}{'인원':>7}{'평균':>8}{'중앙':>8}{'20% 미만':>10}")
rows = [("네 축 정상", clean)]
for v, label in [("ldl", "LDL 단독 양성"), ("hdl", "HDL 단독 양성"),
                 ("tg", "중성지방 단독"), ("tc", "총콜레스테롤 단독")]:
    rows.append((label, (ax[v].values & (n_ax == 1))))
rows.append(("2축 이상 양성", n_ax >= 2))
for label, k in rows:
    q = p9[k]
    print(f"  {label:<20}{int(k.sum()):>7,}{q.mean()*100:>7.1f}%{np.median(q)*100:>7.1f}%"
          f"{(q < 0.20).mean()*100:>9.1f}%")
print("\n'20% 미만' 은 그 집단 중 예측이 20% 아래인 비율이다. 전체 양성률이 "
      f"{y.mean()*100:.1f}% 이므로 20% 는 평균보다 낮게 본 쪽이다.")


# ── 기준선과 9칸은 같은 사람을 어떻게 다르게 보나 ──────────────────────────────
# AUC 두 개만 보면 "0.011 올랐다"에서 멈춘다. 7문항이 실제로 **누구를 어디로
# 옮겼고, 그 이동이 맞았는지**를 본다.
pb = P["나이+체질량지수"]
d = p9 - pb
print(f"\n같은 사람에 대한 확률 차이 (9칸 − 기준선, {len(y):,}명)")
print(f"  평균 절대차 {np.abs(d).mean()*100:.1f}%p · 중앙 {np.median(np.abs(d))*100:.1f}%p "
      f"· 최대 {np.abs(d).max()*100:.1f}%p")
print(f"  5%p 넘게 움직인 사람 {int((np.abs(d) > .05).sum()):,}명 "
      f"({(np.abs(d) > .05).mean()*100:.0f}%)")

band = lambda p: np.digitize(p, BANDS[1:-1])       # noqa: E731
moved = band(p9) != band(pb)
print(f"  구간이 바뀐 사람 {int(moved.sum()):,}명 ({moved.mean()*100:.0f}%)")

print("\n9칸이 옮긴 방향이 맞았나 (5%p 넘게 움직인 사람만)")
print(f"  {'':<14}{'인원':>7}{'기준선 예측':>12}{'9칸 예측':>10}{'실제':>8}")
for label, k in [("위로 올림", d > .05), ("아래로 내림", d < -.05)]:
    print(f"  {label:<14}{int(k.sum()):>7,}{pb[k].mean()*100:>11.1f}%"
          f"{p9[k].mean()*100:>9.1f}%{y[k].mean()*100:>7.1f}%")

# 무엇이 사람을 움직였나 — 전원 학습 모델의 계수
m = M.make(NINE).fit(Xp, y)
names = m[0].get_feature_names_out()
coef = m[1].coef_[0]
order = np.argsort(-np.abs(coef))
print("\n계수 (절대값 큰 순, 상위 8개)")
for i in order[:8]:
    print(f"  {names[i].split('__')[-1]:<22}{coef[i]:>+8.3f}")


# ── 2022 → 2023 전이 ─────────────────────────────────────────────────────────
# 위 교차검증은 각 겹의 학습·검증에 두 해가 섞여 있다. 연도 경계를 넘어서도
# 기준선 대비 개선과 보정이 유지되는지는 2022년으로 학습해 2023년에 채점해야 보인다.
# 당뇨에서 이 검증으로 "상위 20% 추가 포착은 재현되지 않는다"를 잡았다 — D-048.
tr, te = (year == 2022), (year == 2023)
print("\n" + "─" * 64)
print(f"2022 → 2023 전이 (학습 {int(tr.sum()):,}명 / 평가 {int(te.sum()):,}명)")
print(f"{'':<16}{'앱 칸':>5}{'Brier':>10}{'AUC':>8}{'평균 예측':>10}")
T = {}
for name, cols in RUNS:
    if cols is None:
        p = np.full(int(te.sum()), y[tr].mean())
    else:
        m = M.make(cols).fit(M.prepare(X[tr], cols), y[tr])
        p = m.predict_proba(M.prepare(X[te], cols))[:, 1]
    T[name] = p
    칸 = "—" if cols is None else ("3" if cols is M.BASE else "10")
    auc = "—" if cols is None else f"{roc_auc_score(y[te], p):.4f}"
    print(f"{name:<16}{칸:>5}{brier_score_loss(y[te], p):>10.5f}{auc:>8}{p.mean()*100:>9.1f}%")
print(f"{'2023년 실제':<16}{'':>5}{'':>10}{'':>8}{y[te].mean()*100:>9.1f}%")
print("─" * 64)

print("\n교차검증 대비 (음수면 전이에서 나빠진 것)")
for name, cols in RUNS:
    db = brier_score_loss(y, P[name]) - brier_score_loss(y[te], T[name])
    line = f"  {name:<16}Brier {db:>+8.5f}"
    if cols is not None:
        line += f"   AUC {roc_auc_score(y[te], T[name]) - roc_auc_score(y, P[name]):>+7.4f}"
    print(line)

t9 = T["입력 9칸"]
print("\n2023년 · 입력 9칸 구간별")
for lo, hi in zip(BANDS, BANDS[1:]):
    k = (t9 >= lo) & (t9 < hi) if hi < 1 else (t9 >= lo)
    if k.sum():
        print(f"  {lo*100:>3.0f}–{hi*100:>3.0f}%  {int(k.sum()):>5,}명   "
              f"예측 {t9[k].mean()*100:>5.1f}%   실제 {y[te][k].mean()*100:>5.1f}%")


# ── 짝지은 재표집 — 두 모델 '차이'의 불확실성 ─────────────────────────────────
# 한 모델 성적의 표준오차는 두 모델 **차이**의 자가 아니다. 같은 사람을 보므로
# 오차가 훨씬 작다. 당뇨에서 이것을 혼동해 "표본 수 탓"이라고 단정한 적이 있다 — D-048.
# 2023년 조사구를 복원추출로 다시 뽑아, 매번 같은 사람들에게 두 모델을 함께 채점한다.
BOOT = 1000
yte, pb_t, p9_t = y[te], T["나이+체질량지수"], t9
groups = psu[te]
by = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
keys = np.array(sorted(by))
rng = np.random.default_rng(SEED)                  # 생성기 하나로 끝까지 — 재현된다
d_auc, d_brier = [], []
for _ in range(BOOT):
    pick = rng.choice(len(keys), size=len(keys), replace=True)
    idx = np.concatenate([by[keys[i]] for i in pick])
    if yte[idx].min() == yte[idx].max():            # 한쪽만 뽑히면 AUC 가 없다
        continue
    d_auc.append(roc_auc_score(yte[idx], p9_t[idx]) - roc_auc_score(yte[idx], pb_t[idx]))
    d_brier.append(brier_score_loss(yte[idx], p9_t[idx])
                   - brier_score_loss(yte[idx], pb_t[idx]))

d_auc, d_brier = np.array(d_auc), np.array(d_brier)
lo_a, hi_a = np.percentile(d_auc, [2.5, 97.5])
lo_b, hi_b = np.percentile(d_brier, [2.5, 97.5])
print(f"\n짝지은 재표집 {len(d_auc):,}번 · 2023년 조사구 {len(keys)}개 · 시드 {SEED}")
print(f"  입력 9칸 − 나이+체질량지수")
print(f"    AUC   차이 {d_auc.mean():>+8.4f}   95% 구간 [{lo_a:+.4f}, {hi_a:+.4f}]"
      f"   0 을 {'넘는다' if lo_a > 0 else '포함한다'}")
print(f"    Brier 차이 {d_brier.mean():>+8.5f}   95% 구간 [{lo_b:+.5f}, {hi_b:+.5f}]"
      f"   0 을 {'넘는다' if hi_b < 0 else '포함한다'}  (음수가 좋음)")
