import os
import numpy as np
import pandas as pd
import xgboost as xgb

LABELS = {
    "RIDAGEYR": "Age", "RIAGENDR": "Sex", "RIDRETH3": "Race/ethnicity",
    "DMDEDUC2": "Education", "INDFMPIR": "Income-to-poverty ratio",
    "BMXWT": "Weight", "BMXHT": "Height", "BMXBMI": "BMI",
    "BMXWAIST": "Waist", "BPXOSY1": "Systolic BP", "BPXODI1": "Diastolic BP",
    "DIQ010": "Diabetes answer", "SMQ020": "Smoked 100+ cigarettes ever",
    "PAQ605": "Vigorous work activity", "PAQ620": "Moderate work activity",
    "PAQ635": "Walking/cycling for travel", "PAQ650": "Vigorous recreation",
    "PAQ665": "Moderate recreation", "PAD680": "Daily sitting time",
    "LBXGH": "HbA1c", "LBXTC": "Total cholesterol", "LBDHDD": "HDL cholesterol"}


def missing(v):
    return v is None or pd.isna(v)


def predict(bundle, data):
    row = pd.DataFrame([data])[bundle["features"]].astype(float)
    return float(bundle["model"].predict_proba(row)[0, 1])


def band(bundle, score):
    if score < bundle["low_cut"]:
        return "Lower"
    return "Intermediate" if score < bundle["high_cut"] else "Higher"


def explain(bundle, data):
    """SHAP values for ONE person, one-hot columns added back together."""
    pipe = bundle["model"].calibrated_classifiers_[0].estimator
    row = pd.DataFrame([data])[bundle["features"]].astype(float)
    post = pipe.named_steps["post_smote"]
    Z = post.transform(pipe.named_steps["pre_smote"].transform(row))
    booster = pipe.named_steps["model"].get_booster()
    values = booster.predict(xgb.DMatrix(Z), pred_contribs=True)[0][:-1]

    n = len(bundle["numeric"])
    grouped = dict(zip(bundle["numeric"], values[:n]))
    start = n
    for col, cats in zip(bundle["categorical"],
                         post.named_transformers_["cat"].categories_):
        grouped[col] = values[start:start + len(cats)].sum()
        start += len(cats)

    table = pd.DataFrame([{
        "code": c, "Factor": LABELS[c], "SHAP": float(v),
        "Provided": not missing(data[c])} for c, v in grouped.items()])
    return table.sort_values("SHAP", key=abs, ascending=False)


def severe_bp(d):
    s, di = d.get("BPXOSY1"), d.get("BPXODI1")
    return (not missing(s) and s > 180) or (not missing(di) and di > 120)


def warning_signs(d, current_smoker=None):
    """Fixed rules, checked for EVERY user, whatever the model says."""
    found, not_checked = [], []

    s, di = d.get("BPXOSY1"), d.get("BPXODI1")
    s_ok, d_ok = not missing(s), not missing(di)
    if severe_bp(d):
        found.append("Blood pressure is severely high.")
    elif (s_ok and s >= 140) or (d_ok and di >= 90):
        found.append("Blood pressure reading is in the stage 2 high range.")
    elif (s_ok and s >= 130) or (d_ok and di >= 80):
        found.append("Blood pressure reading is in the stage 1 high range.")
    elif s_ok and s >= 120:
        found.append("Blood pressure reading is in the elevated range.")
    if not (s_ok and d_ok):
        not_checked.append("blood pressure (complete reading)")

    a = d.get("LBXGH")
    if missing(a):
        not_checked.append("HbA1c")
    elif a >= 6.5:
        found.append("HbA1c is in the diabetes range (a clinician must interpret or confirm it).")
    elif a >= 5.7:
        found.append("HbA1c is in the prediabetes range.")
    if d.get("DIQ010") == 1:
        found.append("Diabetes was reported.")
    elif d.get("DIQ010") == 3:
        found.append("Borderline diabetes was reported.")

    tc = d.get("LBXTC")
    if missing(tc):
        not_checked.append("total cholesterol")
    elif tc > 200:
        found.append("Total cholesterol is above 200 mg/dL.")

    hdl, sex = d.get("LBDHDD"), d.get("RIAGENDR")
    if missing(hdl):
        not_checked.append("HDL cholesterol")
    elif hdl < (40 if sex == 1 else 50):
        found.append("HDL cholesterol is low.")

    bmi = d.get("BMXBMI")
    if missing(bmi):
        not_checked.append("BMI")
    elif bmi >= 30:
        found.append("BMI is in the obesity range.")
    elif bmi >= 25:
        found.append("BMI is in the overweight range.")
    elif bmi >= 23 and d.get("RIDRETH3") == 6:
        found.append("BMI is 23 or more; lower BMI cut-offs are often used for Asian adults.")

    w = d.get("BMXWAIST")
    if missing(w):
        not_checked.append("waist")
    elif w > (102 if sex == 1 else 88):
        found.append("Waist size is above the NHLBI higher-risk level "
                     "(this level may be too high for some groups, including South Asians).")

    if current_smoker:
        found.append("Current smoking was reported.")

    activity = [d.get(c) for c in ["PAQ605", "PAQ620", "PAQ635", "PAQ650", "PAQ665"]]
    if all(v == 2 for v in activity):
        found.append("No work, travel or recreational physical activity was reported.")

    return found, not_checked


def what_if(bundle, data):
    """Model sensitivity only. NOT a forecast and NOT a treatment effect."""
    base = predict(bundle, data)
    rows = []

    def add(label, changes):
        new = {**data, **changes}
        score = predict(bundle, new)
        rows.append({"Scenario": label, "Score": score,
                     "Change": score - base, "Band": band(bundle, score)})

    for years in (5, 10):
        if data["RIDAGEYR"] + years <= 80:
            add(f"Age +{years} years, all else the same",
                {"RIDAGEYR": data["RIDAGEYR"] + years})
    if not missing(data["BPXOSY1"]):
        add("Systolic BP 20 mmHg higher", {"BPXOSY1": data["BPXOSY1"] + 20})
        if data["BPXOSY1"] > 120:
            add("Systolic BP set to 120", {"BPXOSY1": 120})
    if not missing(data["LBXGH"]):
        add("HbA1c 1 point higher", {"LBXGH": data["LBXGH"] + 1})
    if not missing(data["LBDHDD"]):
        add("HDL 10 mg/dL lower", {"LBDHDD": max(data["LBDHDD"] - 10, 10)})
    if not missing(data["BMXWT"]) and not missing(data["BMXHT"]):
        wt = data["BMXWT"] * 1.10
        add("Weight 10% higher (waist unchanged)",
            {"BMXWT": wt, "BMXBMI": wt / (data["BMXHT"] / 100) ** 2})
    return base, pd.DataFrame(rows)


SYSTEM_PROMPT = """You explain the output of a student research app in simple English.
Rules you must follow:
1. Use only the facts given. Do not invent values, numbers or causes.
2. Never diagnose, never say the person is safe, and never predict future disease.
3. A lower model score does not rule out heart disease or future risk.
4. Do not suggest medicines, supplements, doses or targets.
5. Model factors show what moved the score. They are not proven causes.
6. If items were not checked, say they are unknown, not normal.
Write at most 180 words with these headings: What the result means,
Things to pay attention to, General next steps.
Next steps may only cover: discussing results with a doctor, having missing
checks done, not using tobacco, regular physical activity, a balanced diet,
and enough sleep. Remind people to ask a doctor before starting hard exercise."""


def build_facts(score_band, found, not_checked, factors):
    skip = {"RIDRETH3", "DMDEDUC2", "INDFMPIR", "RIAGENDR"}
    used = factors[factors["Provided"] & ~factors["code"].isin(skip)].head(5)
    lines = [f"Model score band: {score_band}",
             "Rule-based findings: " + ("; ".join(found) or "none among the items checked"),
             "Not checked: " + (", ".join(not_checked) or "none of the listed checks"),
             "Factors that moved this person's score:"]
    for _, r in used.iterrows():
        direction = "upward" if r["SHAP"] > 0 else "downward"
        lines.append(f"- {r['Factor']}: {direction}")
    return "\n".join(lines)


def template_text(score_band, found, not_checked):
    text = (f"**What the result means:** Your model score band is {score_band}. "
            "This is not a diagnosis and does not rule out heart disease or future risk.\n\n"
            "**Things to pay attention to:**\n")
    text += "".join(f"- {f}\n" for f in found) or \
            "- No warning signs among the items checked. This does not check everything.\n"
    if not_checked:
        text += f"\n**Unknown (not checked):** {', '.join(not_checked)}.\n"
    text += ("\n**General next steps:** Discuss your results with a doctor, "
             "get missing checks done, and keep healthy daily habits.")
    return text


def llm_explanation(facts, fallback):
    """Returns (text, source). Falls back to fixed text if the LLM fails."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return fallback, "Fixed template (no API key set)"
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=key)
        reply = client.models.generate_content(
            model=model, contents=facts,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT, temperature=0.2))
        if not reply.text:
            raise ValueError("empty reply")
        return reply.text, f"AI-generated by {model}; it can make mistakes"
    except Exception as e:
        print("LLM error:", e)
        return fallback, f"Fixed template (LLM unavailable: {type(e).__name__})"


def build_facts(score_band, found, not_checked, factors=None):
    return "\n".join([
        f"Model score band: {score_band}",
        "Rule-based findings: " + ("; ".join(found) or "none among the items checked"),
        "Not checked: " + (", ".join(not_checked) or "none of the listed checks")])


def build_facts(score_band, found, not_checked, factors=None):
    return "\n".join([
        f"Model score band: {score_band}",
        "Rule-based findings: " + ("; ".join(found) or "none among the items checked"),
        "Not checked: " + (", ".join(not_checked) or "none of the listed checks")])
