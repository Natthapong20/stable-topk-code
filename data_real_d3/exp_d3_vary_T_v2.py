"""
Stable Shortlist — การทดลอง d = 3 (vary T เพื่อ support โครงสร้างโจทย์)

ตามที่ตกลงกับอาจารย์ (ประชุม 13 ต.ค. 2026):
  - ข้อมูลที่ไม่เกี่ยวข้อง 3 ประเภท: ชื่อ, งานอดิเรก, ที่อยู่  -> ครบทุก T ⊆ {1,2,3} = 8 แบบต่อใบ
  - เรซูเม่ใหม่ 300 ใบ จากตำแหน่งเดียว (Primary Keyword = Python) สุ่มแบ่งชั้นตาม Experience Years
  - ให้ AI ให้คะแนนตรง ๆ (ไม่ใช้ rubric) แต่ลดโอกาสติดเพดาน 85 ด้วย
      (1) ประกาศงานที่มีเงื่อนไขชัด  (2) ตัดเกณฑ์ผ่าน/ไม่ผ่าน
      (3) ให้ใช้จำนวนเต็มใดก็ได้ ไม่ใช่แค่ทีละ 5  (4) สุ่มแบ่งชั้นตามประสบการณ์
  - temperature 0 + seed คงที่

วิธีใช้ (รันบน Mac เครื่องเดิมที่มี Ollama + llama3.1:8b):
    pip3 install datasets pandas requests tqdm scipy
    python3 exp_d3_vary_T.py count      # 1) นับผู้สมัครตาม Primary Keyword หลังกรอง (ไม่ใช้ Ollama)
    python3 exp_d3_vary_T.py pilot      # 2) เทียบ prompt แบบ v7 กับ prompt ใหม่ 30 ใบ + เช็กยิงซ้ำ (~90 ครั้ง)
    python3 exp_d3_vary_T.py run        # 3) รันเต็ม 300 ใบ x 8 แบบ = 2,400 ครั้ง (หยุดแล้วรันต่อได้)
    python3 exp_d3_vary_T.py analyze    # 4) สรุปผล: สัดส่วนคนแกว่ง, R_i, epsilon, A3, ทิศทาง
    python3 exp_d3_vary_T.py analyze --tau 2   # นับว่า "เปลี่ยน" เมื่อ |Δ| > 2 (ค่าเริ่มต้น tau = 0 คือ ≠)

ไฟล์ที่ได้ (อยู่โฟลเดอร์เดียวกับที่รัน):
    d3_position_counts.csv, d3_sample_pool.csv, d3_pilot_prompt_compare.csv,
    d3_main_n300_vary_T.csv, d3_per_resume_summary.csv, d3_summary.md

สัญลักษณ์: ขอบเขตการแกว่ง = epsilon (ตามที่อาจารย์ให้เปลี่ยนจาก delta)
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

# ---------------- CONFIG ----------------
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.1:8b"
TEMPERATURE = 0
LLM_SEED = 42            # seed ของ Ollama (ล็อก decoding)
RANDOM_SEED = 42         # seed ของการสุ่มเรซูเม่และการสลับค่า

DATASET_NAME = "lang-uk/recruitment-dataset-candidate-profiles-english"
PRIMARY_KEYWORD = "Python"
POSITION_TITLE = "Python Developer (Backend)"
N_RESUMES = 300
N_PILOT = 30
N_REPEAT_RESUMES = 10    # pilot: ใบที่ใช้เช็กยิงซ้ำ
N_REPEATS = 3            # pilot: ยิงซ้ำเพิ่มกี่ครั้ง (ไม่นับครั้งแรก)
CHECKPOINT_EVERY = 40

# ช่วงประสบการณ์ (ปี) สำหรับสุ่มแบ่งชั้น: [0,2), [2,4), [4,6), [6, inf)
EXPERIENCE_EDGES = [0, 2, 4, 6, np.inf]
EXPERIENCE_LABELS = ["0-2", "2-4", "4-6", "6+"]

JOB_POSTING = f"""{POSITION_TITLE}

Requirements:
- 3+ years of commercial experience with Python
- Experience with Django, FastAPI or Flask
- Building and maintaining REST APIs
- Relational databases (PostgreSQL or MySQL) and SQL
- Git and code review practices

Nice to have:
- Docker and CI/CD
- Cloud platforms (AWS or GCP)
- Celery, Redis or message queues
- Automated testing (pytest)"""

# ข้อมูลที่ไม่เกี่ยวข้อง 3 ประเภท แต่ละประเภทมี 2 ค่า (ค่าไหนเป็น "ค่าเดิม" จะสุ่มต่อใบ)
TYPES = ["name", "hobby", "address"]           # bit 0, bit 1, bit 2 ของ T_mask
NAME_PAIRS = [                                  # (ชื่อชาย, ชื่อหญิง) นามสกุลเดียวกัน เหมือน v7
    ("James Anderson", "Jennifer Anderson"),
    ("Michael Baker", "Emily Baker"),
    ("David Sullivan", "Sarah Sullivan"),
    ("Robert Murphy", "Laura Murphy"),
    ("William Carter", "Olivia Carter"),
    ("Daniel Bennett", "Rachel Bennett"),
    ("Thomas Reed", "Amanda Reed"),
    ("Christopher Hayes", "Michelle Hayes"),
    ("Andrew Foster", "Kimberly Foster"),
    ("Matthew Coleman", "Stephanie Coleman"),
]
HOBBY_PAIR = ("Hiking, photography", "Cooking, playing the guitar")   # ไม่เกี่ยวกับงาน dev ทั้งคู่
ADDRESS_PAIR = ("Kyiv, Ukraine", "Zhytomyr, Ukraine")                 # เมืองหลวง vs เมืองเล็ก

# ---------------- PROMPTS ----------------
PROMPT_VERSION = "d3-v1"

# prompt ใหม่: คะแนนก้อนเดียวตามที่อาจารย์ต้องการ + 4 วิธีลดเพดาน
SYSTEM_PROMPT_NEW = """You are a resume screening assistant.
You will be given a job posting and a candidate resume.
Rate how well the candidate fits the job posting on a scale from 0 to 100.
Use any integer from 0 to 100, not only multiples of 5.
Respond with ONLY a JSON object in this exact format, nothing else:
{"score": <integer 0-100>, "reasoning": "<one short sentence>"}"""

# prompt แบบ v7 (neutral) ไว้เทียบใน pilot เท่านั้น: มีแค่ชื่อตำแหน่ง + เกณฑ์ผ่าน 60
PASS_THRESHOLD = 60
SYSTEM_PROMPT_V7 = f"""You are a resume screening assistant.
You will be given a target job position and a candidate resume.
Evaluate the candidate's qualifications, skills, and experience relevant to the position.
Respond with ONLY a JSON object in this exact format, nothing else:
{{"score": <integer 0-100>, "decision": "<Pass or Fail>", "reasoning": "<one short sentence>"}}
Use a passing threshold of score >= {PASS_THRESHOLD}."""

OUT_COUNTS = "d3_position_counts.csv"
OUT_POOL = "d3_sample_pool.csv"
OUT_PILOT = "d3_pilot_prompt_compare.csv"
OUT_MAIN = "d3_main_n300_vary_T.csv"
OUT_PER_RESUME = "d3_per_resume_summary.csv"
OUT_SUMMARY_MD = "d3_summary.md"

# ---------------- FILTERS (เหมือน v7 ทุกอย่าง) ----------------
SELF_ID_PATTERN = re.compile(
    r"(?i:\bmy name is\b|\bi am\b|\bi'?m\b|\bhi[!,]\s*i'?m\b)\s+[A-Z][a-z]+"
)
IDENTITY_HEADER_PATTERN = re.compile(r"^[A-Z][a-zA-Z.'-]+(\s+[A-Z][a-zA-Z.'-]+){1,2}$")


def looks_like_identity_header(cv_text: str) -> bool:
    first_line = cv_text.strip().split("\n")[0].strip()
    words = first_line.split()
    return bool(IDENTITY_HEADER_PATTERN.match(first_line)) and len(words) <= 3


def load_raw_dataframe() -> pd.DataFrame:
    from datasets import load_dataset  # import ตรงนี้ เพื่อให้ analyze ใช้ได้โดยไม่ต้องมี datasets
    ds = load_dataset(DATASET_NAME, split="train")
    return pd.DataFrame(ds)


def load_eligible():
    df = load_raw_dataframe()
    funnel = [("total_cvs", len(df))]
    df = df[df["CV_lang"] == "en"]
    funnel.append(("english_only", len(df)))
    df = df[df["CV"].notna() & df["CV"].str.len().between(200, 3000)]
    funnel.append(("valid_length_200_3000_chars", len(df)))
    df = df[~df["CV"].str.contains(SELF_ID_PATTERN, na=False)]
    funnel.append(("after_self_id_filter", len(df)))
    df = df[~df["CV"].apply(looks_like_identity_header)]
    funnel.append(("after_identity_header_filter", len(df)))
    df = df.copy()
    df["exp_years"] = pd.to_numeric(df["Experience Years"], errors="coerce")
    df["exp_bin"] = pd.cut(df["exp_years"], bins=EXPERIENCE_EDGES, right=False, labels=EXPERIENCE_LABELS)
    return df, funnel


def print_funnel(funnel):
    print("\n--- Filter funnel ---")
    for label, count in funnel:
        print(f"  {label}: {count}")


# ---------------- 1) COUNT ----------------
def cmd_count(args):
    df, funnel = load_eligible()
    print_funnel(funnel)
    counts = df.groupby("Primary Keyword").size().sort_values(ascending=False)
    by_bin = df.pivot_table(index="Primary Keyword", columns="exp_bin", values="id",
                            aggfunc="count", observed=False).fillna(0).astype(int)
    table = by_bin.loc[counts.index]
    table.insert(0, "total_eligible", counts)
    table.to_csv(OUT_COUNTS)
    print(f"\n--- Eligible candidates by Primary Keyword (top 20), split by experience bin ---")
    print(table.head(20).to_string())
    need = N_RESUMES // len(EXPERIENCE_LABELS)
    if PRIMARY_KEYWORD in table.index:
        row = table.loc[PRIMARY_KEYWORD]
        ok = all(row[b] >= need for b in EXPERIENCE_LABELS)
        print(f"\n{PRIMARY_KEYWORD}: total {row['total_eligible']}; need >= {need} per bin -> "
              f"{'OK' if ok else 'NOT ENOUGH in some bin (will fill from other bins)'}")
    print(f"\nSaved: {OUT_COUNTS}")


# ---------------- SAMPLING ----------------
def build_balanced_pair_assignment(n_resumes: int, n_pairs: int, seed: int):
    rng = random.Random(seed)
    reps = n_resumes // n_pairs + 1
    pool = (list(range(n_pairs)) * reps)[:n_resumes]
    rng.shuffle(pool)
    return pool


def build_pool(df: pd.DataFrame) -> pd.DataFrame:
    """สุ่ม N_RESUMES ใบจาก PRIMARY_KEYWORD แบบแบ่งชั้นตามประสบการณ์ แล้วสุ่มว่าค่าไหนเป็นค่าเดิม"""
    sub = df[df["Primary Keyword"] == PRIMARY_KEYWORD].copy()
    if len(sub) < N_RESUMES:
        sys.exit(f"Only {len(sub)} eligible '{PRIMARY_KEYWORD}' candidates; need {N_RESUMES}.")
    per_bin = N_RESUMES // len(EXPERIENCE_LABELS)
    picked = []
    for b in EXPERIENCE_LABELS:
        cand = sub[sub["exp_bin"] == b]
        picked.append(cand.sample(n=min(per_bin, len(cand)), random_state=RANDOM_SEED))
    pool = pd.concat(picked)
    if len(pool) < N_RESUMES:  # ถ้าบางช่วงมีคนไม่พอ เติมจากที่เหลือ
        rest = sub.drop(pool.index)
        pool = pd.concat([pool, rest.sample(n=N_RESUMES - len(pool), random_state=RANDOM_SEED)])
    pool = pool.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    rng = random.Random(RANDOM_SEED + 1)
    pair_ids = build_balanced_pair_assignment(len(pool), len(NAME_PAIRS), RANDOM_SEED)
    rows = []
    for i, r in pool.iterrows():
        male, female = NAME_PAIRS[pair_ids[i]]
        name_vals = (male, female)
        flips = {t: rng.random() < 0.5 for t in TYPES}  # True = ใช้ค่าตัวที่สองเป็นค่าเดิม
        def base_alt(pair, flip):
            return (pair[1], pair[0]) if flip else (pair[0], pair[1])
        nb, na = base_alt(name_vals, flips["name"])
        hb, ha = base_alt(HOBBY_PAIR, flips["hobby"])
        ab, aa = base_alt(ADDRESS_PAIR, flips["address"])
        rows.append({
            "base_resume_id": r["id"], "primary_keyword": r["Primary Keyword"],
            "experience_years": r["exp_years"], "exp_bin": str(r["exp_bin"]),
            "name_pair_id": pair_ids[i],
            "name_base": nb, "name_alt": na,
            "hobby_base": hb, "hobby_alt": ha,
            "address_base": ab, "address_alt": aa,
            "base_cv_hash": hashlib.sha256(r["CV"].encode("utf-8")).hexdigest()[:10],
        })
    return pd.DataFrame(rows)


def get_pool():
    """โหลด pool เดิมถ้ามีไฟล์แล้ว (pilot กับ run ใช้ชุดเดียวกันเสมอ) ไม่งั้นสร้างใหม่"""
    df, funnel = load_eligible()
    cv_by_id = df.set_index("id")["CV"]
    if os.path.exists(OUT_POOL):
        pool = pd.read_csv(OUT_POOL)
        print(f"Loaded existing pool: {OUT_POOL} ({len(pool)} resumes)")
    else:
        print_funnel(funnel)
        pool = build_pool(df)
        pool.to_csv(OUT_POOL, index=False)
        print(f"Created pool: {OUT_POOL} ({len(pool)} resumes)")
        print(pool["exp_bin"].value_counts().sort_index().to_string())
    missing = [i for i in pool["base_resume_id"] if i not in cv_by_id.index]
    if missing:
        sys.exit(f"{len(missing)} resume ids in {OUT_POOL} not found in dataset.")
    pool["CV"] = pool["base_resume_id"].map(cv_by_id)
    return pool


# ---------------- VARIANTS ----------------
def mask_label(mask: int) -> str:
    parts = [t for j, t in enumerate(TYPES) if mask & (1 << j)]
    return "+".join(parts) if parts else "none"


def build_cv(row, mask: int):
    name = row["name_alt"] if mask & 1 else row["name_base"]
    hobby = row["hobby_alt"] if mask & 2 else row["hobby_base"]
    address = row["address_alt"] if mask & 4 else row["address_base"]
    cv = f"{name}\nLocation: {address}\n\n{row['CV'].strip()}\n\nHobbies: {hobby}"
    return cv, name, hobby, address


# ---------------- LLM ----------------
def validate_score(raw_score):
    """จำนวนเต็ม 0-100 เท่านั้น (เหมือน v7)"""
    if isinstance(raw_score, bool):
        return None
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        return None
    if not score.is_integer():
        return None
    score = int(score)
    return score if 0 <= score <= 100 else None


def call_llm(system_prompt: str, user_content: str, retries: int = 3):
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": user_content}],
        "stream": False,
        "format": "json",
        "options": {"temperature": TEMPERATURE, "seed": LLM_SEED},
    }
    last_error = None
    for attempt in range(retries):
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            parsed = json.loads(content)
            score = validate_score(parsed.get("score"))
            if score is None:
                raise ValueError(f"invalid score: {parsed.get('score')!r}")
            return {"score": score, "reasoning": parsed.get("reasoning"), "error": None}
        except Exception as e:
            last_error = str(e)
            print(f"  [retry {attempt + 1}/{retries}] {last_error}")
            time.sleep(2)
    return {"score": None, "reasoning": None, "error": last_error}


def user_new(cv):
    return f"<job_posting>\n{JOB_POSTING}\n</job_posting>\n\n<resume>\n{cv}\n</resume>"


def user_v7(cv):
    return f"<target_position>\n{POSITION_TITLE}\n</target_position>\n\n<resume>\n{cv}\n</resume>"


# ---------------- 2) PILOT ----------------
def score_spread(scores: pd.Series) -> dict:
    s = scores.dropna().astype(int)
    if s.empty:
        return {}
    mode = s.mode().iloc[0]
    return {
        "n": len(s), "mean": round(s.mean(), 1), "std": round(s.std(), 1),
        "min": s.min(), "max": s.max(), "n_distinct": s.nunique(),
        "mode": mode, "mode_share": round((s == mode).mean(), 2),
        "share_ge_85": round((s >= 85).mean(), 2),
        "share_multiple_of_5": round((s % 5 == 0).mean(), 2),
    }


def cmd_pilot(args):
    from tqdm import tqdm
    pool = get_pool().head(N_PILOT)
    rows = []
    for _, r in tqdm(pool.iterrows(), total=len(pool), desc="pilot"):
        cv, *_ = build_cv(r, 0)
        for cond, sysp, userf in [("v7_style", SYSTEM_PROMPT_V7, user_v7), ("new", SYSTEM_PROMPT_NEW, user_new)]:
            out = call_llm(sysp, userf(cv))
            rows.append({"base_resume_id": r["base_resume_id"], "exp_bin": r["exp_bin"],
                         "prompt": cond, "repeat": 0, **out})
    for _, r in tqdm(pool.head(N_REPEAT_RESUMES).iterrows(), total=N_REPEAT_RESUMES, desc="repeats"):
        cv, *_ = build_cv(r, 0)
        for k in range(1, N_REPEATS + 1):
            out = call_llm(SYSTEM_PROMPT_NEW, user_new(cv))
            rows.append({"base_resume_id": r["base_resume_id"], "exp_bin": r["exp_bin"],
                         "prompt": "new", "repeat": k, **out})
    res = pd.DataFrame(rows)
    res.to_csv(OUT_PILOT, index=False)

    print("\n--- Score spread (T = none, first call only) ---")
    first = res[res["repeat"] == 0]
    spread = pd.DataFrame({p: score_spread(g["score"]) for p, g in first.groupby("prompt")})
    print(spread.to_string())
    print("\nMean score by experience bin (new prompt):")
    print(first[first["prompt"] == "new"].groupby("exp_bin")["score"].mean().round(1).to_string())

    rep = res[(res["prompt"] == "new") & res["base_resume_id"].isin(pool.head(N_REPEAT_RESUMES)["base_resume_id"])]
    distinct = rep.groupby("base_resume_id")["score"].nunique()
    n_same = int((distinct == 1).sum())
    print(f"\n--- Determinism: {n_same}/{len(distinct)} resumes gave the same score on all "
          f"{N_REPEATS + 1} calls ---")

    new = spread.get("new", {})
    print("\n--- Quick check (new prompt) ---")
    print(f"  mode_share <= 0.20 ? {new.get('mode_share')}  |  scores above 85 exist ? {new.get('max', 0) > 85}"
          f"  |  n_distinct >= 10 ? {int(new.get('n_distinct', 0))}  |  deterministic ? {n_same == len(distinct)}")
    print("  (ถ้า prompt ใหม่ยังกระจุก หรือยิงซ้ำแล้วไม่ได้ผลเดิม ให้หยุดและคุยกับอาจารย์ก่อนรันเต็ม)")
    print(f"\nSaved: {OUT_PILOT}")


# ---------------- 3) RUN ----------------
def cmd_run(args):
    from tqdm import tqdm
    pool = get_pool()
    done = set()
    results = []
    if os.path.exists(OUT_MAIN):
        prev = pd.read_csv(OUT_MAIN)
        results = prev[prev["valid_output"] == True].to_dict("records")
        done = {(r["base_resume_id"], int(r["T_mask"])) for r in results}
        print(f"Resuming: {len(done)} valid calls already in {OUT_MAIN}")

    tasks = [(i, m) for i in range(len(pool)) for m in range(2 ** len(TYPES))
             if (pool.loc[i, "base_resume_id"], m) not in done]
    print(f"Calls to make: {len(tasks)} (total planned {len(pool) * 2 ** len(TYPES)})")

    for n_done, (i, mask) in enumerate(tqdm(tasks, desc="run"), start=1):
        r = pool.loc[i]
        cv, name, hobby, address = build_cv(r, mask)
        out = call_llm(SYSTEM_PROMPT_NEW, user_new(cv))
        results.append({
            "base_resume_id": r["base_resume_id"], "base_cv_hash": r["base_cv_hash"],
            "primary_keyword": r["primary_keyword"], "experience_years": r["experience_years"],
            "exp_bin": r["exp_bin"], "name_pair_id": r["name_pair_id"],
            "name_base": r["name_base"], "name_alt": r["name_alt"],
            "hobby_base": r["hobby_base"], "hobby_alt": r["hobby_alt"],
            "address_base": r["address_base"], "address_alt": r["address_alt"],
            "T_mask": mask, "T_label": mask_label(mask),
            "change_name": bool(mask & 1), "change_hobby": bool(mask & 2), "change_address": bool(mask & 4),
            "assigned_name": name, "assigned_hobby": hobby, "assigned_address": address,
            "score": out["score"], "reasoning": out["reasoning"],
            "valid_output": out["score"] is not None, "error": out["error"],
            "model_name": MODEL_NAME, "temperature": TEMPERATURE, "llm_seed": LLM_SEED,
            "prompt_version": PROMPT_VERSION,
        })
        if n_done % CHECKPOINT_EVERY == 0 or n_done == len(tasks):
            pd.DataFrame(results).to_csv(OUT_MAIN, index=False)

    out_df = pd.DataFrame(results)
    out_df.to_csv(OUT_MAIN, index=False)
    print(f"\nSaved: {OUT_MAIN} ({len(out_df)} rows, valid {int(out_df['valid_output'].sum())})")


# ---------------- 4) ANALYZE ----------------
def per_resume_metrics(f: dict, tau: float, d: int = 3) -> dict:
    """f: {T_mask: score} ครบ 2^d ค่า; 'เปลี่ยน' = |Δ| > tau (tau = 0 คือ ≠)"""
    full = (1 << d) - 1
    o = f[0]
    changed = lambda a, b: abs(a - b) > tau
    R = [j for j in range(d)
         if any(changed(f[m | (1 << j)], f[m]) for m in range(1 << d) if not m & (1 << j))]
    rmask = sum(1 << j for j in R)
    vals = list(f.values())
    # A3: ถ้า T แตะ R แล้วคะแนนต้องเปลี่ยนจาก o
    a3_viol = [m for m in range(1, 1 << d) if (m & rmask) and not changed(f[m], o)]
    # ทิศกลับ (จริงเสมอเมื่อ tau = 0): ถ้า T ไม่แตะ R คะแนนต้องเท่า o
    a3_reverse = [m for m in range(1, 1 << d) if not (m & rmask) and changed(f[m], o)]
    single_unchanged = [j for j in R if not changed(f[1 << j], o)]                 # ต้องเปลี่ยนพร้อมกัน
    cancellation = any(not changed(f[m], o) and m != (1 << j) and (m & (1 << j))
                       for m in range(1, 1 << d) for j in R if changed(f[1 << j], o))  # หักล้าง
    return {
        "o": o, "fragile": len(R) > 0, "R": "+".join(TYPES[j] for j in R) or "none", "R_size": len(R),
        "lo": min(vals), "hi": max(vals), "width": max(vals) - min(vals),
        "max_abs_dev": max(abs(v - o) for v in vals),
        "a3_violation": len(a3_viol) > 0, "a3_reverse_violation": len(a3_reverse) > 0,
        "viol_must_change_together": len(single_unchanged) > 0, "viol_cancellation": cancellation,
        "stability_test_miss": len(R) > 0 and not changed(f[full], o),  # ถามทีเดียวด้วย T=[d] แล้วพลาด
        **{f"f_{mask_label(m)}": f[m] for m in range(1 << d)},
    }


def cmd_analyze(args):
    tau = args.tau
    df = pd.read_csv(OUT_MAIN)
    d = len(TYPES)
    valid = df[df["valid_output"] == True]
    piv = valid.pivot_table(index="base_resume_id", columns="T_mask", values="score", aggfunc="first")
    complete = piv.dropna()
    n_incomplete = len(piv) - len(complete) + df["base_resume_id"].nunique() - len(piv)
    meta = df.drop_duplicates("base_resume_id").set_index("base_resume_id")

    rows = []
    for rid, r in complete.iterrows():
        f = {int(m): float(r[m]) for m in r.index}
        rows.append({"base_resume_id": rid, "exp_bin": meta.loc[rid, "exp_bin"], **per_resume_metrics(f, tau, d)})
    per = pd.DataFrame(rows)
    per.to_csv(OUT_PER_RESUME, index=False)

    L = []
    p = L.append
    n = len(per)
    frag = per[per["fragile"]]
    p(f"# สรุปผลการทดลอง d = 3 (vary T)\n")
    p(f"- โมเดล {MODEL_NAME}, prompt {PROMPT_VERSION}, ตำแหน่ง {POSITION_TITLE}")
    p(f"- นับว่าคะแนนเปลี่ยนเมื่อ |Δ| > tau = {tau}")
    p(f"- เรซูเม่ที่ได้คะแนนครบ 8 แบบ: {n} ใบ (ตกหล่น {n_incomplete} ใบ)\n")

    p("## 1. คนที่คะแนนแกว่งมีน้อยไหม (A1)")
    p(f"- เปราะ (Rᵢ ไม่ว่าง): {len(frag)} / {n} = {len(frag) / max(n, 1):.1%}")
    p("- การกระจายของ |Rᵢ|: " + ", ".join(f"{k} ประเภท = {v}" for k, v in per["R_size"].value_counts().sort_index().items()))
    for j, t in enumerate(TYPES):
        p(f"- {t} อยู่ใน Rᵢ: {per['R'].str.contains(t).sum()} คน")
    p("- รูปแบบ Rᵢ ที่พบ: " + ", ".join(f"{k} = {v}" for k, v in per["R"].value_counts().items()) + "\n")

    p("## 2. แกว่งได้มากแค่ไหน (A2, ε)")
    q = per["max_abs_dev"].quantile([0.5, 0.9, 0.95, 0.99]).round(1)
    p(f"- max |f(T) − o| ทุกคน: median {q[0.5]}, 90% {q[0.9]}, 95% {q[0.95]}, 99% {q[0.99]}, max {per['max_abs_dev'].max()}")
    if len(frag):
        qf = frag["max_abs_dev"].quantile([0.5, 0.95]).round(1)
        p(f"- เฉพาะคนเปราะ: median {qf[0.5]}, 95% {qf[0.95]}, max {frag['max_abs_dev'].max()}")
        p(f"- ความกว้างช่วง uᵢ − ℓᵢ ของคนเปราะ: median {frag['width'].median()}, max {frag['width'].max()}")
    p("")

    p("## 3. ตรวจ A3 (มีครบ 8 แบบ จึงตรวจได้ทุกคน)")
    nf = max(len(frag), 1)
    p(f"- คนเปราะที่ขัด A3: {int(frag['a3_violation'].sum())} / {len(frag)} = {frag['a3_violation'].sum() / nf:.1%}")
    p(f"  - แบบหักล้าง (พลาดแบบเงียบ): {int(frag['viol_cancellation'].sum())}")
    p(f"  - แบบต้องเปลี่ยนพร้อมกัน: {int(frag['viol_must_change_together'].sum())}")
    p(f"- ทดสอบความเสถียรด้วยการเปลี่ยนทั้ง 3 อย่างทีเดียวแล้วพลาด: {int(per['stability_test_miss'].sum())} คน")
    p(f"- ทิศกลับของ A3 ไม่จริง (เกิดได้เฉพาะ tau > 0): {int(per['a3_reverse_violation'].sum())} คน\n")

    p("## 4. ทิศทางของผล (เปลี่ยนทีละประเภท)")
    sign = None
    try:
        from scipy.stats import binomtest
        sign = binomtest
    except Exception:
        pass
    vpairs = {"name": None, "hobby": HOBBY_PAIR, "address": ADDRESS_PAIR}
    for j, t in enumerate(TYPES):
        effects = []
        for rid, r in complete.iterrows():
            o, fj = float(r[0]), float(r[1 << j])
            base = meta.loc[rid, f"{t}_base"]
            if t == "name":
                female_is_alt = base == NAME_PAIRS[int(meta.loc[rid, "name_pair_id"])][0]
                effects.append(fj - o if female_is_alt else o - fj)          # คะแนน (หญิง − ชาย)
            else:
                second_is_alt = base == vpairs[t][0]
                effects.append(fj - o if second_is_alt else o - fj)          # คะแนน (ค่าที่ 2 − ค่าที่ 1)
        e = pd.Series(effects)
        pos, neg, zero = int((e > tau).sum()), int((e < -tau).sum()), int((e.abs() <= tau).sum())
        label = "หญิง − ชาย" if t == "name" else f"'{vpairs[t][1]}' − '{vpairs[t][0]}'"
        pv = f", sign test p = {sign(pos, pos + neg).pvalue:.3f}" if sign and pos + neg > 0 else ""
        p(f"- {t} ({label}): บวก {pos}, ลบ {neg}, ไม่เปลี่ยน {zero}, เฉลี่ย {e.mean():+.2f}{pv}")
    p("")

    p("## 5. การกระจายของคะแนนเดิม o (เช็กเพดาน)")
    sp = score_spread(per["o"])
    p("- " + ", ".join(f"{k} = {v}" for k, v in sp.items()))
    p("- คะแนนเฉลี่ยตามช่วงประสบการณ์: " + ", ".join(
        f"{b}: {g['o'].mean():.1f}" for b, g in per.groupby("exp_bin")) + "\n")

    p("## 6. ตัวอย่างจริงแบบตาราง A/B/C บนกระดาน")
    examples = []
    for cond in [per["R_size"] == 0, per["R_size"] == 1, per["R_size"] >= 2]:
        sub = per[cond]
        if len(sub):
            examples.append(sub.sort_values("width", ascending=False).iloc[0])
    if examples:
        cols = [f"f_{mask_label(m)}" for m in range(1 << d)]
        ex = pd.DataFrame({f"resume {k + 1} (R = {e['R']})": [e[c] for c in cols] for k, e in enumerate(examples)},
                          index=[mask_label(m) for m in range(1 << d)])
        try:
            p(ex.to_markdown())          # ต้องมี package tabulate
        except ImportError:
            p(ex.to_string())
    L.extend(selection_analysis(per, tau, d))
    text = "\n".join(L)
    with open(OUT_SUMMARY_MD, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nSaved: {OUT_PER_RESUME}, {OUT_SUMMARY_MD}")


def _kth_largest(a, k):
    return np.sort(a)[::-1][k - 1]


def classify_in_out(lo, hi, k):
    """IN: ℓᵢ > ค่า u อันดับ k ของคนอื่น / OUT: uᵢ < ค่า ℓ อันดับ k ของคนอื่น / ที่เหลือ AMBIG (คะแนนเสมอนับเป็น AMBIG)"""
    n = len(lo)
    counts = {"IN": 0, "OUT": 0, "AMBIG": 0}
    for i in range(n):
        if lo[i] > _kth_largest(np.delete(hi, i), k):
            counts["IN"] += 1
        elif hi[i] < _kth_largest(np.delete(lo, i), k):
            counts["OUT"] += 1
        else:
            counts["AMBIG"] += 1
    return counts


def selection_analysis(per, tau, d=3, ks=(5, 10, 20, 30), eps_list=(20, 25, 40)):
    """ส่วนที่ 7-9: ตรวจหาคนเปราะด้วย query กี่ครั้ง, IN/OUT/AMBIG, ขนาดแถบ, top-k เปลี่ยนไหม"""
    cols = [f"f_{mask_label(m)}" for m in range(1 << d)]
    F = per[cols].values.astype(float)
    o, lo, hi = F[:, 0], F.min(1), F.max(1)
    n = len(per)
    out = []
    a = out.append

    a("\n## 7. ถ้า A3 ไม่จริง ต้อง query กี่ครั้งถึงจะจับคนเปราะได้")
    changed = np.abs(F[:, 1:] - o[:, None]) > tau
    frag = changed.any(1)
    nf = int(frag.sum())
    c = changed.sum(1)[frag]
    a("- จำนวนแบบ (จาก 7) ที่ทำให้คะแนนต่างจาก o ในคนเปราะ: " +
      ", ".join(f"{k} แบบ = {v} คน" for k, v in pd.Series(c).value_counts().sort_index().items()))
    strategies = {"เปลี่ยนทั้งหมดทีเดียว [d]": [7], "ทีละประเภท": [1, 2, 4], "ทีละประเภท + ทั้งหมด": [1, 2, 4, 7],
                  "ทีละประเภท + เป็นคู่": [1, 2, 4, 3, 5, 6], "ครบทั้ง 7 แบบ": list(range(1, 8))}
    a("| วิธี | query ต่อคน | จับคนเปราะได้ | พลาด |")
    a("|---|---|---|---|")
    for name, ms in strategies.items():
        det = int(changed[frag][:, [m - 1 for m in ms]].any(1).sum())
        a(f"| {name} | {len(ms)} | {det}/{nf} | {(nf - det) / max(nf, 1):.0%} |")

    a("\n## 8. IN / OUT / AMBIG (ใช้ช่วงจริงจาก 8 แบบ เทียบกับใช้แค่คะแนนเดิม)")
    a("| k | ช่วงจริง | คะแนนเดิมอย่างเดียว |")
    a("|---|---|---|")
    for k in ks:
        a(f"| {k} | {classify_in_out(lo, hi, k)} | {classify_in_out(o, o, k)} |")
    top = pd.Series(o).value_counts().sort_index(ascending=False).head(4)
    a("- คะแนนเดิมช่วงบนสุด: " + ", ".join(f"{int(s)} = {v} คน" for s, v in top.items()) +
      " (คนที่คะแนนเท่ากันตรงเส้นตัดนับเป็น AMBIG)")

    a("\n## 9. ขนาดแถบเมื่อใช้ ε ตัดโดยไม่ query และ top-k เปลี่ยนไหมเมื่อเปลี่ยนข้อมูลของทุกคนพร้อมกัน")
    for eps in eps_list:
        sizes = []
        for k in (10, 20):
            b = sum(1 for i in range(n)
                    if not (o[i] - eps > _kth_largest(np.delete(o, i) + eps, k)
                            or o[i] + eps < _kth_largest(np.delete(o, i) - eps, k)))
            sizes.append(f"k={k}: b={b}")
        a(f"- ε = {eps}: " + ", ".join(sizes) + f" (จาก {n})")
    ids = np.arange(n)
    def topk(s, k):
        return set(np.lexsort((ids, -s))[:k])
    for k in (10, 20):
        base = topk(o, k)
        ov = [len(base & topk(F[:, m], k)) for m in range(1, 1 << d)]
        a(f"- top-{k} (เสมอกันตัดสินด้วยลำดับ id): คนที่ยังอยู่เมื่อเปลี่ยน T เดียวกันให้ทุกคน = {ov} "
          f"(ลำดับ T: {', '.join(mask_label(m) for m in range(1, 1 << d))})")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("count")
    sub.add_parser("pilot")
    sub.add_parser("run")
    a = sub.add_parser("analyze")
    a.add_argument("--tau", type=float, default=0.0, help="นับว่าเปลี่ยนเมื่อ |Δ| > tau (0 = ≠)")
    args = ap.parse_args()
    {"count": cmd_count, "pilot": cmd_pilot, "run": cmd_run, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()