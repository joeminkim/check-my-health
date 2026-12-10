"""데이터 딕셔너리 생성 + 검산.

만드는 것 (docs/):
  data_dictionary.csv        변수 1개 = 1행. 연도별 존재·유효응답·응답연령·코드집합 비교와 판정
  data_dictionary_codes.csv  변수 × 코드 = 1행. 지침서 뜻 + 결측코드 3분류 + 경고 + 연도별 빈도
                             code_kind: 유효 / 구조적비해당 / 미상·무응답 / 미기재
                             code_src : 보기목록(범주형 전체) / 결측코드만(자유입력·연속형)
                             note     : 지침서 원문 자체가 틀린 코드에 붙는 경고
                             "0으로 채울지"는 여기서 정하지 않는다 → 전처리 표 (D-029)

자료 출처 (2024년 원자료는 열지 않는다 — docs/test_set_policy.md "문항 호환성 확인"):
  코드북  docs/knhanes_codebook_ch4.csv        변수 × 코드 × 뜻 (9기 3년 공통 문서)
  연도표  docs/knhanes_survey_years_ch3.csv    항목 × 연도. 임상검사 절은 item이 변수명으로 시작
  데이터  data/raw/hn22_all.sas7bdat, hn23_all.sas7bdat   ← 22·23년만. 값을 읽는 것은 이 두 해뿐
  2024년  열 이름만: data/interim/hn24_columns.txt (checks/extract_hn24_columns.py가 헤더에서 뽑음)
          값·코드·분포는 읽지 않았다. 코드 쪽 2024년 정보는 연도표와 코드북 각주로만 채운다

실행: python_modeling 폴더에서 python checks/build_data_dictionary.py

2026-12-10 기준 예상 출력 (검산 44개 모두 OK여야 통과):
- 변수 1,026개 / 코드 2,623행(변수 732개). 코드행 2,259 → 2,623은 D-029로 364행이 늘어난 것
- code_kind: 유효 1,534 / 미상·무응답 644 / 구조적비해당 444 / 미기재 1
- n_dusual 2022년 유효응답 5,830명 ("." 435건은 결측), marri_2 2023년 4,831명(응답거부 1명 제외)
- he_ualb_etc 2023년에 지침서에 없는 ">4400.0" 1건 (지침서는 하한 "<3.0"만 정의)
- 데이터 열: 2022년 700개 / 2023년 647개 / 2024년 813개(이름만), 22·23년 공통 624개
- 3년 공통 열 534개(소문자 통일) / 533개(대소문자 구분, 2023년만 LF_SECUR_Y)
- lf_secur_y는 2023년 원본에서만 대문자(LF_SECUR_Y)
- bm14_1에 지침서에 없는 99가 2022년 70명 / 2023년 145명
- be3_31의 8은 비해당이 아니라 '7일(매일)' → 결측코드 아님. 이 변수의 비해당은 88
- bs3_2(하루 흡연량)의 888은 비해당 → 결측코드
- bp5(2주이상 우울감): 2022년 응답 332명이 전원 12~18세, 2023년은 6,160명 전연령
- bp16_11~24(2024년 수면 문항)는 22·23년에 열이 없음
- he_glu·he_hba1c는 연도표에서 3년 모두 조사
- 안검사 e_cl_1: 응답연령 2022년 60~80세 vs 2023년 40~59세 (코드북 각주와 일치)
- 악력 gs_use: 응답연령 2022년 10~80세 vs 2023년 65~80세
- he_fh(가족력): 19세 이상 '있음' 73.0%(2022) → 60.8%(2023).
  19세 이상 결측도 112 → 843명 (9=모름 포함 219 → 922명). 593 → 1,380명은 전연령 기준이다
- ainc_unit1(소득단위): '월' 응답 414 → 1,317명
- 연도표(문서)와 데이터가 어긋나지 않음: 2022년 조사인데 열이 없는 변수 0개,
  2024년만 조사인 5개(he_alp·he_ca·he_mg·he_p·he_pth)는 22·23년에 열이 없음
- 공식 당뇨 판정에 쓰는 열 7개(he_glu, he_hba1c, he_fst, he_dm_hba1c, de1_dg, de1_31, de1_32)는
  22·23년 모두 있고 판정이 '동일'
"""
import re
import sys

import pandas as pd

CB = "docs/knhanes_codebook_ch4.csv"
YR = "docs/knhanes_survey_years_ch3.csv"
RAW = {2022: "data/raw/hn22_all.sas7bdat", 2023: "data/raw/hn23_all.sas7bdat"}
OUT_VAR = "docs/data_dictionary.csv"
OUT_CODE = "docs/data_dictionary_codes.csv"

MISSING_WORDS = re.compile(r"비해당|모름|무응답|응답거부|해당없음|판독불가|미검진")

# 결측코드 3분류 (D-029). 순서가 뜻을 가른다: "무응답(미검진)"은 미상 쪽이다.
#   구조적비해당 = 문항을 받지 않아 값이 없음        → 참값이 있을 수 있다 (전처리 표에서 판단)
#   미상·무응답   = 받았으나 답을 모르거나 거부      → 참값을 모른다
# "0으로 채울지"는 여기서 정하지 않는다. 변수·용도별 결정이므로 전처리 표가 맡는다.
SKIP_WORDS = re.compile(r"비해당|해당없음")
UNKNOWN_WORDS = re.compile(r"모름|무응답|응답거부|판독불가|미검진")
CHAR_BLANK = {".", "", "nan", "NaN"}   # SAS 문자형 결측은 "." 한 글자로 들어온다

# 지침서 원문 자체가 틀린 코드에 붙이는 경고 (D-031).
# 원문 정리본은 틀린 대로 보존하고(규약: knhanes_csv_만든_이유.md), 파생 사전에서 경고만 붙인다.
# 근거: 설문지 6-2~6-4 원문 (docs/knhanes_guide_ch4_변수설명서_원문.md, 본문 199 / PDF 207쪽)
CODE_NOTE = {
    ("t_q_cr2", "1"): "지침서 보기 오류 — 설문지 6-2는 '4일미만'",
    ("t_q_cr2", "2"): "지침서 보기 오류 — 설문지 6-2는 '4일이상'",
    ("t_q_cr3", "1"): "지침서 보기 오류 — 설문지 6-3은 '1달미만'",
    ("t_q_cr3", "2"): "지침서 보기 오류 — 설문지 6-3은 '1달이상'",
    ("t_q_cr4", "1"): "지침서 보기 오류 — 설문지 6-4는 '예'",
    ("t_q_cr4", "2"): "지침서 보기 오류 — 설문지 6-4는 '아니오'",
}


def as_text(x):
    """read_sas가 encoding 없이 읽어 문자형이 bytes로 온다. 안전하게 문자열로 바꾼다."""
    if isinstance(x, (bytes, bytearray)):
        for enc in ("utf-8", "cp949"):
            try:
                return x.decode(enc).strip()
            except UnicodeDecodeError:
                continue
        return x.decode("latin1").strip()
    return str(x).strip()


def code_kind(mean):
    if UNKNOWN_WORDS.search(mean):
        return "미상·무응답"
    if SKIP_WORDS.search(mean):
        return "구조적비해당"
    return "유효"
YEAR_PAT = re.compile(r"[’'`‘]?(?:19|20)?(?:98|0[1-9]|1[0-9]|2[0-4])\s*년|(?:19|20)\d{2}\s*[-~]\s*(?:19|20)?\d{2}\s*년")
RANGE_VAR = re.compile(r"(\w*?)(\d+)\s*~\s*(\w*?)(\d+)")
NUM_RANGE = re.compile(r"(-?[\d.,]+)\s*[~∼-]\s*(-?[\d.,]+)")
SPECIAL_SHAPE = re.compile(r"8{2,}|9{2,}")   # 자유입력 변수에서 특수코드 모양만 의심

MIN_N_DIST = 100      # 분포·연령 비교 최소 유효응답 수 (양쪽 모두)
TVD_CUT = 0.10        # 분포차이로 볼 총변동거리
AGE_CUT = 10          # 응답연령 차이로 볼 세 (표본 때문에 최솟값이 몇 살 다른 경우를 걸러낸다)
NEAR = 2.5            # 연속형에서 '옆 값'으로 볼 거리
SPARSE_RATIO = 0.10   # 한쪽 유효응답률이 다른 해의 10% 미만이면 응답희박


# ---------- 1. 코드북 ----------
def expand_var(v):
    """범위 표기 변수명(AC3_1_01~AC3_1_06)을 개별 변수로 펼친다."""
    v = v.strip()
    m = RANGE_VAR.fullmatch(v)
    if m and m.group(1).lower() == m.group(3).lower():
        w = len(m.group(2))
        return [f"{m.group(1)}{i:0{w}d}" for i in range(int(m.group(2)), int(m.group(4)) + 1)]
    return [v]


def to_num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def fmt(vals, limit=14):
    out = [str(int(v)) if float(v).is_integer() else f"{v:g}" for v in sorted(vals)]
    return ",".join(out[:limit]) + ("…" if len(out) > limit else "")


def fmt_s(vals, limit=14):
    """문자형 값용. '<5'·'>4400.0'처럼 숫자로 못 바꾸는 표기가 있다."""
    out = sorted(str(v) for v in vals)
    return ",".join(out[:limit]) + ("…" if len(out) > limit else "")


def code_table(g):
    """코드북 한 변수의 코드 목록 -> (고정코드:뜻, 범위, 결측코드, 자유입력여부)"""
    codes, ranges, miss = {}, [], set()
    has_box = False
    for _, r in g.iterrows():
        c, mean = r["code"].strip(), r["meaning"].strip()
        if c == "":
            has_box = True            # □□ 자유 입력
            continue
        m = NUM_RANGE.fullmatch(c)
        if m and to_num(m.group(1)) is not None and to_num(m.group(2)) is not None:
            ranges.append((to_num(m.group(1)), to_num(m.group(2))))
            continue
        n = to_num(c)
        if n is None:
            continue
        codes[n] = mean
        if MISSING_WORDS.search(mean):
            miss.add(n)
    return codes, ranges, miss, has_box


cb = pd.read_csv(CB, dtype=str, keep_default_na=False)
cb["var_doc"] = cb["var"].str.strip()
cb["var"] = cb["var_doc"].map(expand_var)
cb = cb.explode("var")
cb["key"] = cb["var"].str.strip().str.lower()

# ---------- 2. 연도표 (임상검사 절: item이 '변수명 한글설명' 형태) ----------
yr = pd.read_csv(YR, dtype=str, keep_default_na=False)
lab = yr[yr["item"].str.match(r"^[A-Za-z][A-Za-z0-9_]*(\s|$)")].copy()
lab["key"] = lab["item"].str.split().str[0].str.lower()
doc_year = lab.groupby("key")[["y2022", "y2023", "y2024"]].first().rename(columns=lambda c: f"doc_{c}")

# ---------- 3. 2024년 열 이름 스냅샷 (값은 읽지 않음, checks/extract_hn24_columns.py) ----------
H24 = "data/interim/hn24_columns.txt"
cols24_raw = [ln.strip() for ln in open(H24) if ln.strip() and not ln.startswith("#")]
cols24 = {c.lower() for c in cols24_raw}

# ---------- 3. 데이터 22·23 ----------
data, raw_cols = {}, {}
for y, path in RAW.items():
    d = pd.read_sas(path, format="sas7bdat")
    raw_cols[y] = list(d.columns)
    d.columns = [c.lower() for c in d.columns]
    data[y] = d
    print(f"{y}년: {d.shape[0]}행 {d.shape[1]}열", file=sys.stderr)
YEARS = sorted(data)

# ---------- 4. 변수별 집계 ----------
rows, code_rows = [], []
for key, g in cb.groupby("key", sort=True):
    codes, ranges, miss, has_box = code_table(g)
    doc_codes = set(codes)
    is_cat = bool(doc_codes) and not has_box and not ranges

    rec = {
        "var": key,
        "var_doc": g["var_doc"].iloc[0],
        "label": g["label"].iloc[0],
        "section": g["section"].iloc[0],
        "var_type": g["var_type"].iloc[0],
        "pdf_page": g["pdf_page"].iloc[0],
        "kind": "범주형" if is_cat else ("자유입력" if has_box else ("범위" if ranges else "연속형/기타")),
        "doc_codes": fmt(doc_codes),
        "missing_codes": fmt(miss),
    }

    # 코드북 각주·코드 뜻 안의 연도 조건 (2024년 정보가 들어 있는 유일한 문서 근거)
    txt = " | ".join(dict.fromkeys(
        f for f in (g["label"].tolist() + g["meaning"].tolist() + g["note"].tolist()) if f.strip()))
    rec["year_note"] = "; ".join(dict.fromkeys(
        f.strip() for f in re.split(r"\s*[;|]\s*", txt) if YEAR_PAT.search(f)))[:300]

    obs_valid = {}   # 연도 -> 유효응답 Series
    obs_all = {}     # 연도 -> 관측값 집합
    for y in YEARS:
        d = data[y]
        if key not in d.columns:
            rec[f"in_{y}"] = 0
            continue
        rec[f"in_{y}"] = 1
        col = d[key]
        if col.dtype == object:
            # 문자형도 값을 검증한다 (D-030). 전에는 notna()만 세어, "." 435건(n_dusual)이
            # 유효응답에 들어가고 ">4400.0" 1건(he_ualb_etc)이 미기재코드로 잡히지 않았다.
            rec[f"dtype_{y}"] = "문자"
            s = col.dropna().map(as_text)
            # 숫자형과 대칭: 결측코드도 유효응답에서 뺀다. 지금은 n_dusual의 9가 0건이라
            # 증상이 없지만, 관측되면 유효로 세던 구조였다 (2026-12-10 보완).
            miss_s = {str(int(c)) if float(c).is_integer() else str(c) for c in miss}
            blank = s.isin(CHAR_BLANK | miss_s)
            rec[f"n_{y}"] = int(len(s))
            rec[f"n_valid_{y}"] = int((~blank).sum())
            # 값 대조는 문서에 보기가 적힌 변수만 한다.
            # ID(id·psu)와 한글 자유기술(bm14_2·n_dt_ds 등)은 대조할 목록이 없다.
            doc_str = {c for c in g["code"].str.strip() if c}   # 문자형은 코드북 원문 표기 그대로
            if doc_str:
                obs = set(s[~blank].unique())
                rec[f"codes_{y}"] = fmt_s(obs)
                rec[f"undoc_{y}"] = fmt_s(obs - doc_str)
                rec[f"n_undoc_{y}"] = int(s.isin(obs - doc_str).sum())
            continue
        rec[f"dtype_{y}"] = "숫자"
        v = col.dropna()
        valid = v[~v.isin(list(miss))]
        rec[f"n_{y}"] = int(len(v))
        rec[f"n_valid_{y}"] = int(len(valid))
        obs_all[y], obs_valid[y] = set(v.unique()), valid
        # 연속형·자유입력: 88·99·888 모양이면서 '옆 값'이 없는 것만 특수코드로 의심한다.
        # 혈당 88mg/dL처럼 가까운 값이 함께 있으면 실제 값이다 (docs/knhanes_확인사항.md).
        undoc = (obs_all[y] - doc_codes) if is_cat else {
            x for x in obs_all[y] - doc_codes
            if float(x).is_integer() and SPECIAL_SHAPE.fullmatch(str(int(x)))
            and not any(0 < abs(w - x) <= NEAR for w in obs_all[y])}
        rec[f"undoc_{y}"] = fmt(undoc)
        # n_valid은 "결측코드가 아닌 값"의 수여서 미기재 값을 포함한다.
        # 뜻을 모르는 값을 결측으로 단정하지 않기 위해 빼지 않고, 몇 명인지 따로 적는다.
        # 문서로 확인된 응답 수 = n_valid - n_undoc  (bm14_1: 1,551-70=1,481 / 1,510-145=1,365)
        rec[f"n_undoc_{y}"] = int(v.isin(list(undoc)).sum())
        if is_cat:
            rec[f"codes_{y}"] = fmt(obs_all[y])
        elif len(valid):
            rec[f"range_{y}"] = f"{valid.min():g}~{valid.max():g}"
            rec[f"mean_{y}"] = round(float(valid.mean()), 3)
        if len(valid) and "age" in d.columns:   # 유효응답자의 나이 범위
            a = d.loc[valid.index, "age"].dropna()
            if len(a):
                rec[f"age_{y}"] = f"{a.min():g}~{a.max():g}"

    # 코드별 연도 빈도
    # 범주형: 관측값 + 문서 코드 전부. 자유입력·연속형: 결측코드만 (D-029).
    # 전에는 범주형만 코드행을 만들어, bs3_2(하루 흡연량)의 888처럼 보기 목록이 없는
    # 변수 103개의 결측코드가 코드 사전에서 빠졌다. 실제 값은 range·mean 열에 이미 있다.
    if is_cat:
        allc = doc_codes | set().union(*obs_all.values()) if obs_all else doc_codes
    else:
        allc = set(miss)
    for c in sorted(allc):
        mean = codes.get(c, "※지침서에 없는 값")
        # code는 문자열로 쓴다. 골밀도(dw_*)의 결측코드 9999.999처럼 소수가 섞이면
        # 실수 열이 되어 모든 코드가 1.0·88.0으로 적힌다.
        cstr = str(int(c)) if float(c).is_integer() else str(c)
        cr = {"var": key, "code": cstr,
              "meaning": mean, "is_missing_code": int(c in miss),
              "code_kind": code_kind(mean) if c in miss else (
                  "미기재" if mean == "※지침서에 없는 값" else "유효"),
              "code_src": "보기목록" if is_cat else "결측코드만",
              "note": CODE_NOTE.get((key, cstr), "")}
        for y in YEARS:
            cr[f"n_{y}"] = int((data[y][key] == c).sum()) if y in obs_all else None
        code_rows.append(cr)

    # ---------- 5. 연도 비교 판정 ----------
    flags, detail = [], []
    if rec["in_2022"] and not rec["in_2023"]:
        flags.append("열없음:2023")
    elif rec["in_2023"] and not rec["in_2022"]:
        flags.append("열없음:2022")
    elif not rec["in_2022"] and not rec["in_2023"]:
        flags.append("22·23년 열없음")
    else:
        if rec.get("dtype_2022") != rec.get("dtype_2023"):
            flags.append("유형불일치")
        nrow = {y: len(data[y]) for y in YEARS}
        rate = {y: rec[f"n_valid_{y}"] / nrow[y] for y in YEARS}
        for y in YEARS:
            other = 2023 if y == 2022 else 2022
            if rec[f"n_valid_{y}"] == 0:
                flags.append(f"유효응답0:{y}")
            elif rate[other] and rate[y] < SPARSE_RATIO * rate[other]:
                flags.append(f"응답희박:{y}")
        # 응답자 나이 범위 차이
        a22, a23 = rec.get("age_2022"), rec.get("age_2023")
        if a22 and a23 and a22 != a23 and all(rec[f"n_valid_{y}"] >= MIN_N_DIST for y in YEARS):
            lo22, hi22 = (float(x) for x in a22.split("~"))
            lo23, hi23 = (float(x) for x in a23.split("~"))
            if abs(lo22 - lo23) >= AGE_CUT or abs(hi22 - hi23) >= AGE_CUT:
                flags.append("응답연령차이")
                detail.append(f"나이 2022:{a22} vs 2023:{a23}")
        if is_cat and len(obs_all) == 2:
            a, b = obs_all[2022] - miss, obs_all[2023] - miss
            if a != b:
                only, mx = [], 0
                for y, s in ((2022, a - b), (2023, b - a)):
                    for c in sorted(s):
                        n = int((data[y][key] == c).sum())
                        mx = max(mx, n)
                        only.append(f"{y}만 {fmt([c])}(n={n})")
                # 한쪽에만 나온 코드가 모두 5명 이하면 문항 변경이 아니라 표본 때문이다
                flags.append("코드차이:희귀" if mx <= 5 else "코드차이")
                detail.append(" / ".join(only))
        if any(rec.get(f"undoc_{y}") for y in YEARS):
            flags.append("미기재코드")
        # 분포 차이 (유효응답이 양쪽 100명 이상인 범주형만)
        if is_cat and len(obs_valid) == 2 and all(len(v) >= MIN_N_DIST for v in obs_valid.values()):
            p = obs_valid[2022].value_counts(normalize=True)
            q = obs_valid[2023].value_counts(normalize=True)
            idx = p.index.union(q.index)
            tvd = float((p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).abs().sum() / 2)
            rec["tvd_22_23"] = round(tvd, 4)
            if tvd >= TVD_CUT:
                flags.append("분포차이")
    rec["flag_22_23"] = ";".join(dict.fromkeys(flags)) or "동일"
    rec["flag_detail"] = " | ".join(detail)

    # 열 구성(3년): 2024년은 열 이름만 확인했다. 값·코드는 모른다
    rec["in_2024"] = int(key in cols24)
    have = [y for y in (2022, 2023, 2024) if rec[f"in_{y}"]]
    rec["열구성"] = {3: "3년공통", 0: "데이터없음"}.get(len(have)) or "·".join(str(y)[2:] + "년" for y in have)
    rows.append(rec)

dd = pd.DataFrame(rows).merge(doc_year, left_on="var", right_index=True, how="left")


def y2024_src(r):
    if isinstance(r.get("doc_y2024"), str) and r["doc_y2024"] != "":
        return f"연도표:{r['doc_y2024']}"
    return "코드북각주" if r["year_note"] else "미확인"


dd["y2024_근거"] = dd.apply(y2024_src, axis=1)

order = (["var", "var_doc", "label", "section", "var_type", "pdf_page", "kind"]
         + ["in_2022", "in_2023", "in_2024", "열구성"]
         + [f"{p}_{y}" for p in ("dtype", "n", "n_valid", "age") for y in YEARS]
         + ["doc_codes", "missing_codes"]
         + [f"{p}_{y}" for p in ("codes", "undoc", "n_undoc", "range", "mean") for y in YEARS]
         + ["tvd_22_23", "flag_22_23", "flag_detail",
            "doc_y2022", "doc_y2023", "doc_y2024", "y2024_근거", "year_note"])
dd = dd.reindex(columns=[c for c in order if c in dd.columns])
dd.to_csv(OUT_VAR, index=False)
pd.DataFrame(code_rows).to_csv(OUT_CODE, index=False)

# ---------- 6. 검산 ----------
cols = {y: set(data[y].columns) for y in YEARS}
r = dd.set_index("var")
checks = []


def ck(name, cond, got=""):
    checks.append((name, bool(cond), got))


ck("2022년 열 700개", len(cols[2022]) == 700, len(cols[2022]))
ck("2023년 열 647개", len(cols[2023]) == 647, len(cols[2023]))
ck("22·23년 공통 열 624개", len(cols[2022] & cols[2023]) == 624, len(cols[2022] & cols[2023]))
ck("데이터 열이 모두 코드북에 있음",
   not (cols[2022] | cols[2023]) - set(dd["var"]), sorted((cols[2022] | cols[2023]) - set(dd["var"]))[:10])
ck("lf_secur_y 2023년만 원본 대문자",
   "LF_SECUR_Y" in raw_cols[2023] and "LF_secur_y" in raw_cols[2022])
ck("bm14_1 미기재코드 99", r.loc["bm14_1", "undoc_2022"] == "99" and r.loc["bm14_1", "undoc_2023"] == "99")
ck("bm14_1 99명수 70/145",
   int((data[2022]["bm14_1"] == 99).sum()) == 70 and int((data[2023]["bm14_1"] == 99).sum()) == 145)
ck("be3_31의 8은 결측코드 아님 (비해당은 88)",
   "8" not in r.loc["be3_31", "missing_codes"].split(",") and "88" in r.loc["be3_31", "missing_codes"].split(","),
   r.loc["be3_31", "missing_codes"])
ck("bs3_2의 888은 결측코드", "888" in r.loc["bs3_2", "missing_codes"].split(","), r.loc["bs3_2", "missing_codes"])

# ----- 2026-12-10 전수검사 수정분 (D-029~031) -----
cd = pd.DataFrame(code_rows)
cmiss = cd[cd.is_missing_code == 1].groupby("var")["code"].apply(set).to_dict()
gap = [v for v in r.index[(r.in_2022 == 1) | (r.in_2023 == 1)]
       if (s := {x.strip() for x in str(r.loc[v, "missing_codes"]).split(",") if x.strip()})
       and s - cmiss.get(v, set())]
ck("D-029 변수사전에만 있는 결측코드 없음 (전 103개)", not gap, gap[:8])
ck("D-029 bs3_2의 888·999가 코드사전에 있음",
   cmiss.get("bs3_2") == {"888", "999"}, cmiss.get("bs3_2"))
ck("D-029 be3_31의 8은 코드사전에서 결측 아님 (88·99만)",
   cmiss.get("be3_31") == {"88", "99"}, cmiss.get("be3_31"))
ck("D-029 결측코드 3분류: 구조적비해당 / 미상·무응답만",
   set(cd[cd.is_missing_code == 1].code_kind) == {"구조적비해당", "미상·무응답"},
   sorted(set(cd[cd.is_missing_code == 1].code_kind)))
ck("D-029 marri_2의 8(응답거부)이 미상·무응답",
   "8" in cmiss.get("marri_2", set())
   and cd[(cd["var"] == "marri_2") & (cd.code == "8")].code_kind.iloc[0] == "미상·무응답")
ck("D-030 n_dusual 2022년 유효응답 5,830 ('.' 435건 제외)",
   r.loc["n_dusual", "n_valid_2022"] == 5830, r.loc["n_dusual", "n_valid_2022"])
ck("D-030 he_ualb_etc 2023년 미기재코드 '>4400.0'",
   r.loc["he_ualb_etc", "undoc_2023"] == ">4400.0", r.loc["he_ualb_etc", "undoc_2023"])
ck("D-031 t_q_cr2~4의 1·2에 지침서 보기 오류 경고",
   cd[cd["var"].isin(["t_q_cr2", "t_q_cr3", "t_q_cr4"]) & cd.code.isin(["1", "2"])].note.ne("").all())
# ----- 문서 예제 실행 검사 (2026-12-10, D-033) -----
# docs/data_dictionary.md의 예제를 꺼내 그대로 돌린다. 검사 코드를 따로 적지 않고
# 문서의 코드를 원본으로 쓰므로, 설명서와 검사가 어긋날 수 없다.
# 문서에서 dtype={"code": str}를 빼면 888이 888.0이 되어 아래 세 검사가 실패한다.
MD_DOC = "docs/data_dictionary.md"
MARK = "<!-- CHECKED-EXAMPLE: codes-csv-read -->"
blks = re.findall(re.escape(MARK) + r"\s*```python\n(.*?)```", open(MD_DOC).read(), re.S)
ck(f"문서({MD_DOC})에 표시된 예제 블록이 정확히 1개", len(blks) == 1, len(blks))
ns, err = {}, ""
if len(blks) == 1:
    try:
        exec(blks[0], ns)          # 예제에 import pandas as pd가 들어 있어야 그대로 돌아간다
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
ck("문서 예제가 복사한 그대로 실행된다", len(blks) == 1 and not err and "skip" in ns, err)
sk = ns.get("skip")
ck("문서 예제: bs3_2의 888이 구조적비해당 (code를 문자열로 읽어야 맞는다)",
   sk is not None and sk.get("bs3_2") == ["888"], None if sk is None else sk.get("bs3_2"))
ck("문서 예제: be3_31은 88만 (8은 '7일(매일)'이라 건너뛰기가 아니다)",
   sk is not None and sk.get("be3_31") == ["88"], None if sk is None else sk.get("be3_31"))
ck("문서 예제: de1_31의 8이 구조적비해당으로 남는다",
   sk is not None and sk.get("de1_31") == ["8"], None if sk is None else sk.get("de1_31"))
# unk 쪽도 확인한다. skip만 검사하면 예제의 unk 줄을 틀리게 고쳐도 통과한다 (2026-12-10 보완).
uk = ns.get("unk")
ck("문서 예제: bs3_2의 999가 미상·무응답 (unk 분류도 맞는지)",
   uk is not None and uk.get("bs3_2") == ["999"], None if uk is None else uk.get("bs3_2"))
ck("문서 예제: skip과 unk가 겹치지 않는다",
   sk is not None and uk is not None
   and not any(set(sk.get(v, [])) & set(uk.get(v, [])) for v in set(sk.index) & set(uk.index)))

ck("보완① bm14_1 미기재 99의 인원 70/145, 문서 기준 유효 1,481/1,365",
   r.loc["bm14_1", "n_undoc_2022"] == 70 and r.loc["bm14_1", "n_undoc_2023"] == 145
   and r.loc["bm14_1", "n_valid_2022"] - r.loc["bm14_1", "n_undoc_2022"] == 1481
   and r.loc["bm14_1", "n_valid_2023"] - r.loc["bm14_1", "n_undoc_2023"] == 1365,
   (r.loc["bm14_1", "n_undoc_2022"], r.loc["bm14_1", "n_undoc_2023"]))
ck("보완① he_ualb_etc 미기재 >4400.0의 인원 0/1",
   r.loc["he_ualb_etc", "n_undoc_2022"] == 0 and r.loc["he_ualb_etc", "n_undoc_2023"] == 1,
   (r.loc["he_ualb_etc", "n_undoc_2022"], r.loc["he_ualb_etc", "n_undoc_2023"]))
ck("보완③ 문자형도 결측코드를 유효응답에서 뺀다 (n_dusual의 9는 22·23년 0건)",
   int((data[2022]["n_dusual"].dropna().map(as_text) == "9").sum()) == 0
   and int((data[2023]["n_dusual"].dropna().map(as_text) == "9").sum()) == 0
   and r.loc["n_dusual", "n_valid_2022"] == 5830)
ck("D-031 t_q_cr1(발생계절)에는 경고 없음",
   cd[(cd["var"] == "t_q_cr1") & cd.code.isin(["1", "2"])].note.eq("").all())
ck("bp5 응답연령차이 (2022년은 12~18세 332명)",
   "응답연령차이" in r.loc["bp5", "flag_22_23"] and r.loc["bp5", "age_2022"] == "12~18"
   and r.loc["bp5", "n_valid_2022"] == 332, f'{r.loc["bp5","age_2022"]} n={r.loc["bp5","n_valid_2022"]}')
ck("bp16_11 22·23년 열없음", r.loc["bp16_11", "in_2022"] == 0 and r.loc["bp16_11", "in_2023"] == 0)
ck("he_glu·he_hba1c 연도표에서 3년 모두 조사",
   all(r.loc[v, "doc_y2024"] == "1" for v in ("he_glu", "he_hba1c")))
ck("e_cl_1 안검사 응답연령 60~80 vs 40~59 (코드북 각주와 일치)",
   r.loc["e_cl_1", "age_2022"] == "60~80" and r.loc["e_cl_1", "age_2023"] == "40~59"
   and "2022년 60세이상" in r.loc["e_cl_1", "year_note"])
ck("gs_use 악력 응답연령 10~80 vs 65~80",
   r.loc["gs_use", "age_2022"] == "10~80" and r.loc["gs_use", "age_2023"] == "65~80")
ck("he_fh 가족력 분포차이 (19세+ '있음' 73.0% → 60.8%)",
   "분포차이" in r.loc["he_fh", "flag_22_23"]
   and all(round(data[y].loc[data[y].age >= 19, "he_fh"].eq(1).sum()
                 / data[y].loc[data[y].age >= 19, "he_fh"].isin([0, 1]).sum() * 100, 1) == v
           for y, v in ((2022, 73.0), (2023, 60.8))))
ck("ainc_unit1 소득단위 '월' 414 → 1317",
   int((data[2022]["ainc_unit1"] == 2).sum()) == 414 and int((data[2023]["ainc_unit1"] == 2).sum()) == 1317)
ck("2024년 열 813개 (이름만 읽음)", len(cols24_raw) == 813, len(cols24_raw))
ck("3년 공통 열 534개 (소문자 통일)", len(cols[2022] & cols[2023] & cols24) == 534,
   len(cols[2022] & cols[2023] & cols24))
ck("대소문자 구분하면 533개 (2023년만 LF_SECUR_Y)",
   len(set(raw_cols[2022]) & set(raw_cols[2023]) & set(cols24_raw)) == 533,
   len(set(raw_cols[2022]) & set(raw_cols[2023]) & set(cols24_raw)))
ck("당뇨 판정 열 7개가 2024년에도 있음",
   all(v in cols24 for v in ["he_glu", "he_hba1c", "he_fst", "he_dm_hba1c", "de1_dg", "de1_31", "de1_32"]),
   [v for v in ["he_glu", "he_hba1c", "he_fst", "he_dm_hba1c", "de1_dg", "de1_31", "de1_32"] if v not in cols24])
ck("bp16_11~24(2024 수면 문항)는 2024년에만 있음",
   all(f"bp16_1{i}" in cols24 for i in range(1, 5))
   and not any(f"bp16_1{i}" in cols[2022] | cols[2023] for i in range(1, 5)))

# 연도표(문서) ↔ 데이터 교차확인
y22 = r["doc_y2022"].fillna("")
ck("연도표에서 2022년 조사인데 데이터에 열이 없는 변수 없음",
   not list(r.index[(y22 == "1") & (r["in_2022"] == 0)]),
   list(r.index[(y22 == "1") & (r["in_2022"] == 0)]))
only24 = r.index[(r["doc_y2024"].fillna("") == "1") & (y22 == "0")]
ck("연도표에서 2024년만 조사인 5개(he_alp·he_ca·he_mg·he_p·he_pth)는 22·23년 열없음",
   len(only24) == 5 and all(r.loc[v, "in_2022"] == 0 and r.loc[v, "in_2023"] == 0 for v in only24),
   list(only24))
DM = ["he_glu", "he_hba1c", "he_fst", "he_dm_hba1c", "de1_dg", "de1_31", "de1_32"]
ck("당뇨 판정 열 7개 22·23년 모두 있음", all(r.loc[v, "in_2022"] and r.loc[v, "in_2023"] for v in DM),
   {v: (r.loc[v, "in_2022"], r.loc[v, "in_2023"]) for v in DM})
ck("당뇨 판정 열 7개 판정 '동일'", all(r.loc[v, "flag_22_23"] == "동일" for v in DM),
   {v: r.loc[v, "flag_22_23"] for v in DM if r.loc[v, "flag_22_23"] != "동일"})

print(f"\n변수 {len(dd)}개 → {OUT_VAR}")
print(f"코드 {len(code_rows)}행 → {OUT_CODE}")
print(f"\n데이터 열(소문자) 2022 {len(cols[2022])} / 2023 {len(cols[2023])} / 공통 {len(cols[2022] & cols[2023])}")
print(f"2024년 열(이름만 확인) {len(cols24_raw)} / 3년 공통 {len(cols[2022] & cols[2023] & cols24)}")
print("\n열구성(3년)")
print(dd["열구성"].value_counts().to_string())
print("\nflag_22_23 분포 (22·23년 값 비교. 2024년 값은 읽지 않음)")
print(dd["flag_22_23"].value_counts().to_string())
print("\ny2024 근거 분포")
print(dd["y2024_근거"].value_counts().to_string())

print("\n검산")
bad = 0
for name, ok, got in checks:
    print(f"  [{'OK' if ok else '실패'}] {name}" + (f"  → {got}" if not ok else ""))
    bad += not ok
print(f"\n{len(checks) - bad}/{len(checks)} 통과")
sys.exit(1 if bad else 0)
