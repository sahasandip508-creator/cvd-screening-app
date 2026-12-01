import numpy as np
import pandas as pd
import joblib
import streamlit as st
import cvd_support as cs

st.set_page_config(page_title="CVD Model Score", page_icon="❤️")


@st.cache_resource
def load():
    return joblib.load("cvd_bundle.pkl")


bundle = load()

st.title("❤️ CVD Model Score and Prevention Guide")
st.info("Student research tool for adults aged 20+. It scores similarity to people who "
        "already reported heart failure, coronary heart disease or angina. "
        "It is not a diagnosis or a future-risk prediction.")
st.warning("Chest pain or pressure, trouble breathing, fainting, or sudden weakness or "
           "trouble speaking? Get emergency medical help now. Do not wait for this app.")


def number(label, lo, hi, help=None):
    v = st.number_input(label, min_value=float(lo), max_value=float(hi),
                        value=None, placeholder="Leave blank if unknown", help=help)
    return np.nan if v is None else float(v)


def choice(label, options):
    pick = st.selectbox(label, list(options), index=None,
                        placeholder="Leave blank if unknown")
    return options.get(pick, np.nan)


YN = {"Yes": 1, "No": 2}

with st.form("inputs"):
    st.subheader("Personal information (age and sex are required)")
    age = st.number_input("Age (enter 80 if 80 or older)", 20, 80, value=None)
    sex = choice("Sex", {"Male": 1, "Female": 2})
    race = choice("Race / ethnicity (US survey categories)", {
        "Mexican American": 1, "Other Hispanic": 2, "Non-Hispanic White": 3,
        "Non-Hispanic Black": 4, "Non-Hispanic Asian": 6, "Other / Multiracial": 7})
    edu = choice("Education", {
        "Less than 9th grade": 1, "9-11th grade": 2, "High school graduate / GED": 3,
        "Some college or Associate degree": 4, "College graduate or above": 5})
    pir = number("Income-to-poverty ratio (0 to 5)", 0, 5,
                 "US survey measure; 5 means 5 or more. Leave blank if unknown.")

    st.subheader("Measurements")
    wt = number("Weight (kg)", 20, 300)
    ht = number("Height (cm)", 100, 230)
    waist = number("Waist (cm)", 40, 200)
    sbp = number("Systolic BP (mmHg)", 60, 300)
    dbp = number("Diastolic BP (mmHg)", 30, 200)

    st.subheader("Health and activity")
    diab = choice("Has a doctor ever told you that you have diabetes?",
                  {"Yes": 1, "No": 2, "Borderline": 3})
    smoke100 = choice("Smoked at least 100 cigarettes in your life?", YN)
    current = st.checkbox("I currently smoke (used for warning signs only)")
    p605 = choice("Vigorous activity at work?", YN)
    p620 = choice("Moderate activity at work?", YN)
    p635 = choice("Walk or cycle for travel, 10+ minutes at a time?", YN)
    p650 = choice("Vigorous sports or recreation?", YN)
    p665 = choice("Moderate sports or recreation?", YN)
    sit = number("Sitting minutes on a typical day", 0, 1440)

    st.subheader("Blood tests")
    a1c = number("HbA1c (%)", 3, 20)
    tc = number("Total cholesterol (mg/dL)", 50, 600)
    hdl = number("HDL cholesterol (mg/dL)", 10, 200)

    use_llm = st.checkbox(
        "Use AI wording. I agree that my result summary (score band, health findings and "
        "factor names) is sent to Google's Gemini API. Use test data only.")
    submitted = st.form_submit_button("Analyze", type="primary")

if submitted:
    if age is None or np.isnan(sex):
        st.error("Please enter age and sex.")
        st.stop()
    if not np.isnan(sbp) and not np.isnan(dbp) and dbp >= sbp:
        st.error("Diastolic BP must be lower than systolic BP. Please check.")
        st.stop()

    bmi = wt / (ht / 100) ** 2 if not (np.isnan(wt) or np.isnan(ht)) else np.nan
    data = {"RIDAGEYR": float(age), "RIAGENDR": sex, "RIDRETH3": race,
            "DMDEDUC2": edu, "INDFMPIR": pir, "BMXWT": wt, "BMXHT": ht,
            "BMXBMI": bmi, "BMXWAIST": waist, "BPXOSY1": sbp, "BPXODI1": dbp,
            "DIQ010": diab, "SMQ020": smoke100, "PAQ605": p605, "PAQ620": p620,
            "PAQ635": p635, "PAQ650": p650, "PAQ665": p665, "PAD680": sit,
            "LBXGH": a1c, "LBXTC": tc, "LBDHDD": hdl}

    severe = cs.severe_bp(data)
    if severe:
        st.error("Severely high blood pressure entered. Rest and measure again after "
                 "at least one minute. If it is still this high, contact a doctor "
                 "urgently. With chest pain, breathing trouble, weakness, vision or "
                 "speech changes, get emergency help now.")

    score = cs.predict(bundle, data)
    score_band = cs.band(bundle, score)
    found, not_checked = cs.warning_signs(data, current)
    factors = cs.explain(bundle, data)

    st.header("1. Model score")
    st.metric("Calibrated model score", f"{score:.1%}", f"{score_band} band",
              delta_color="off")
    st.caption("Research bands. The score reflects patterns in one US survey. "
               "A lower band does NOT rule out heart disease or future risk.")
    missing_names = [cs.LABELS[k] for k, v in data.items() if cs.missing(v)]
    if missing_names:
        st.warning("Blank items were filled with typical training values, so the score "
                   "is less reliable. Blank: " + ", ".join(missing_names))

    if "conditions" in bundle:
        st.subheader("Similarity for each condition")
        row = pd.DataFrame([data])[bundle["features"]].astype(float)
        results = []
        for name, item in bundle["conditions"].items():
            p = float(item["model"].predict_proba(row)[0, 1])
            results.append({"Reported condition": name, "Model score": f"{p:.1%}",
                            "Research cut-off": f"{item['cut']:.1%}",
                            "At or above cut-off": "Yes" if p >= item["cut"] else "No"})
        st.dataframe(pd.DataFrame(results), hide_index=True)
        st.caption("Each score comes from a separate model. It shows similarity to people "
                   "who already reported that condition. It does not show which condition "
                   "you have or will get. 'No' does not rule it out. These scores need not "
                   "add up to the main score.")

    st.header("2. Warning signs (checked even for a lower score)")
    if found:
        for item in found:
            st.write("⚠️ " + item)
    else:
        st.write("No warning signs among the items checked. This does not check everything.")
    if not_checked:
        st.write("**Not checked:** " + ", ".join(not_checked))
    st.caption("Screening flags from single entries, not diagnoses.")

    st.header("3. What moved your score")
    shown = factors[factors["Provided"]].head(8).copy()
    shown["Effect on model score"] = np.where(shown["SHAP"] > 0, "Pushed up", "Pushed down")
    st.dataframe(shown[["Factor", "Effect on model score", "SHAP"]], hide_index=True)
    st.caption("SHAP describes the model's behaviour, not causes of disease.")

    st.header("4. Explanation")
    fallback = cs.template_text(score_band, found, not_checked)
    if use_llm and not severe:
        facts = cs.build_facts(score_band, found, not_checked, factors)
        with st.spinner("Writing explanation..."):
            text, source = cs.llm_explanation(facts, fallback)
    else:
        text, source = fallback, "Fixed template"
    st.markdown(text)
    st.caption(source)
    st.info("Please discuss health concerns with a qualified doctor. For validated "
            "future-risk estimates, clinicians can use tools such as the AHA PREVENT "
            "equations, which need extra inputs and apply to specific ages.")
