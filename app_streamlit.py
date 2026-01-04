# app_streamlit_final.py
# Run with: streamlit run app_streamlit_final.py

import json
import inspect
import math

import streamlit as st
import pandas as pd
import numpy as np

from mlxtend.frequent_patterns import apriori, association_rules

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import plotly.express as px


# =================== CUSTOM STYLING ===================
def apply_custom_styling():
    st.markdown("""
    <style>
    /* Main background and text */
    .main {
        background-color: #f8f9fa;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #2c3e50;
        font-family: 'Segoe UI', sans-serif;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background-color: #2c3e50;
    }
    
    /* Cards and containers */
    .card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 1rem 0;
        border-left: 4px solid #3498db;
    }
    
    /* Success messages */
    .success-card {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        border-left: 4px solid #28a745;
    }
    
    /* Warning messages */
    .warning-card {
        background: linear-gradient(135deg, #fff3cd, #ffeaa7);
        border-left: 4px solid #ffc107;
    }
    
    /* Error messages */
    .error-card {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        border-left: 4px solid #dc3545;
    }
    
    /* Info messages */
    .info-card {
        background: linear-gradient(135deg, #d1ecf1, #bee5eb);
        border-left: 4px solid #17a2b8;
    }
    
    /* Buttons */
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #e9ecef;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #3498db;
        color: white;
    }
    
    /* Dataframes */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
    }
    
    /* Metrics */
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        text-align: center;
        border-top: 4px solid #3498db;
    }
    
    /* Icons */
    .icon {
        font-size: 1.5rem;
        margin-right: 0.5rem;
    }
    </style>
    """, unsafe_allow_html=True)


# Apply custom styling
apply_custom_styling()

# =================== Helper: OneHotEncoder compatibility ===================
def make_ohe():
    params = dict(handle_unknown="ignore")
    if "sparse_output" in inspect.signature(OneHotEncoder).parameters:
        params["sparse_output"] = False
    else:
        params["sparse"] = False
    return OneHotEncoder(**params)


# =================== Default rule base (editable) ===================
DEFAULT_RULES = {
    "contraindications": {
        "ibuprofen": ["ulcer", "asthma"],
        "aspirin": ["ulcer", "bleeding_disorder"],
        "pseudoephedrine": ["hypertension"],
        "metformin": ["renal_failure"]
    },
    "allergy_conflicts": {
        "penicillin": ["amoxicillin", "ampicillin"],
        "sulfa": ["sulfamethoxazole", "sulfadiazine"],
        "aspirin": ["aspirin"]
    },
    "safer_alternatives": {
        "ibuprofen": ["paracetamol"],
        "aspirin": ["paracetamol"],
        "diclofenac": ["paracetamol"],
        "omeprazole": ["pantoprazole"]
    },
    "dosage_limits_mg_per_day": {
        "paracetamol": 3000,
        "ibuprofen": 1200,
        "aspirin": 3000,
        "theophylline": 1200,
        "salbutamol": 800,
        "montelukast": 20
    },
    "interval_hours_min": {
        "paracetamol": 6,
        "ibuprofen": 8,
        "aspirin": 8,
        "theophylline": 12,
        "salbutamol": 6,
        "montelukast": 24
    },
    "risky_pairs": [
        ["ibuprofen", "aspirin"],
        ["ibuprofen", "diclofenac"],
        ["aspirin", "warfarin"]
    ]
}


# =================== Cleaning & Feature Engineering ===================
def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Normalize duplicate dosage columns
    rename_map = {}
    if "Actual_Dosage (mg)" in df.columns:
        rename_map["Actual_Dosage (mg)"] = "Actual_Dosage_mg"
    if "Actual_Dosage (mg).1" in df.columns:
        rename_map["Actual_Dosage (mg).1"] = "Actual_Dosage_count"
    df = df.rename(columns=rename_map)

    # Parse DD-MM-YYYY dates
    for c in ["Start_Date", "End_Date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", dayfirst=True)

    # Duration
    if "Start_Date" in df.columns and "End_Date" in df.columns:
        df["Duration_days"] = (df["End_Date"] - df["Start_Date"]).dt.days

    # Drop IDs & raw datetime
    for c in ["ID", "Start_Date", "End_Date"]:
        if c in df.columns:
            df.drop(columns=c, inplace=True)

    # Normalize objects
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    likely_num = [
        "Age", "Dosage_mg", "Frequency_per_day", "Total_Days",
        "Nscore", "Impulsiveness", "Actual_Dosage_mg",
        "Actual_Dosage_count", "Duration_days"
    ]
    for col in likely_num:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# =================== Association rules on training data ===================
def build_transactions(df_for_tx: pd.DataFrame) -> pd.DataFrame:
    if "Medicine_Name" not in df_for_tx.columns:
        raise ValueError("Need 'Medicine_Name' column for association mining.")

    df = df_for_tx.copy()
    key_cols = []
    for cand in ["ID", "Gender", "Country", "Health_Condition"]:
        if cand in df.columns:
            key_cols.append(cand)
            break
    if not key_cols:
        key_cols = ["Gender"] if "Gender" in df.columns else []

    basket = (
        df.groupby(key_cols + ["Medicine_Name"])["Medicine_Name"]
        .count().unstack().fillna(0.0)
    )
    basket = (basket > 0).astype(int)
    return basket


def mine_association_rules(basket, min_support=0.05, metric="lift", min_threshold=1.01):
    freq = apriori(basket, min_support=min_support, use_colnames=True)
    if freq.empty:
        return pd.DataFrame()
    rules = association_rules(freq, metric=metric, min_threshold=min_threshold)
    return rules.sort_values("lift", ascending=False)


# =================== Rule engine ===================
def check_row_rules(row: pd.Series, rules: dict) -> dict:
    alerts = []
    med = str(row.get("Medicine_Name", "")).strip()
    med_key = med.lower()
    cond = str(row.get("Health_Condition", "")).lower()
    allergy = str(row.get("Allergy_Info", "")).lower()

    dose = row.get("Dosage_mg", 0) or 0
    freq = row.get("Frequency_per_day", 1) or 1
    total = float(dose) * float(freq)

    # Contraindications
    for m, conds in rules.get("contraindications", {}).items():
        if med_key == m.lower() and any(c in cond for c in conds):
            alerts.append(
                f"Contraindication: {med} not advised with '{row.get('Health_Condition', '')}'"
            )

    # Allergies
    for a, meds in rules.get("allergy_conflicts", {}).items():
        if a in allergy and any(med_key == m.lower() for m in meds):
            alerts.append(f"Allergy conflict: '{a}' & '{med}'")

    # Dose limit
    limit = rules.get("dosage_limits_mg_per_day", {}).get(med_key)
    if limit and total > limit:
        alerts.append(f"Daily dose {total} mg exceeds limit {limit} mg for {med}")

    # Interval
    min_int = rules.get("interval_hours_min", {}).get(med_key)
    if min_int and (24.0 / max(freq, 1)) < min_int:
        alerts.append(
            f"Too frequent: ~{24.0/max(freq,1):.1f}h < {min_int}h min for {med}"
        )

    alts = rules.get("safer_alternatives", {}).get(med_key, [])

    return {"alerts": alerts, "alternatives": alts, "total_mg_day": total}


def batch_advise(dfX: pd.DataFrame, rules: dict) -> pd.DataFrame:
    return pd.json_normalize(dfX.apply(lambda r: check_row_rules(r, rules), axis=1))


# =================== Day-wise expansion ===================
def expand_to_daily(df_raw: pd.DataFrame) -> pd.DataFrame:
    if "Start_Date" not in df_raw.columns or "End_Date" not in df_raw.columns:
        return pd.DataFrame()

    df = df_raw.copy()
    df["Start_Date"] = pd.to_datetime(df["Start_Date"], errors="coerce", dayfirst=True)
    df["End_Date"] = pd.to_datetime(df["End_Date"], errors="coerce", dayfirst=True)

    rows = []
    for _, r in df.iterrows():
        start, end = r["Start_Date"], r["End_Date"]
        if pd.isna(start) or pd.isna(end):
            continue
        try:
            days = pd.date_range(start, end, freq="D")
        except Exception:
            continue

        dose = r.get("Dosage_mg", 0) or 0
        freq = r.get("Frequency_per_day", 1) or 1
        total = float(dose) * float(freq)

        for d in days:
            rows.append({
                "Date": d,
                "Medicine_Name": r.get("Medicine_Name"),
                "Daily_Dose_mg": total,
                "Frequency_per_day": r.get("Frequency_per_day"),
            })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


# =================== Per-patient risky pairs ===================
def find_risky_pairs(df_raw: pd.DataFrame, rules: dict) -> pd.DataFrame:
    risky_pairs = rules.get("risky_pairs", [])
    if not risky_pairs or "Medicine_Name" not in df_raw.columns:
        return pd.DataFrame()

    df = df_raw.copy()
    df["Medicine_norm"] = df["Medicine_Name"].astype(str).str.lower().str.strip()
    
    # Convert dates for overlap checking
    df["Start_Date"] = pd.to_datetime(df["Start_Date"], errors="coerce", dayfirst=True)
    df["End_Date"] = pd.to_datetime(df["End_Date"], errors="coerce", dayfirst=True)

    records = []
    
    # Get all unique medicine courses
    medicine_courses = []
    for _, row in df.iterrows():
        if pd.notna(row["Start_Date"]) and pd.notna(row["End_Date"]):
            medicine_courses.append({
                "medicine": row["Medicine_norm"],
                "original_name": row["Medicine_Name"],
                "start_date": row["Start_Date"],
                "end_date": row["End_Date"],
                "dose": row.get("Dosage_mg", 0),
                "frequency": row.get("Frequency_per_day", 1)
            })
    
    # Check each risky pair from knowledge base against patient's actual medications
    for med_a, med_b in risky_pairs:
        med_a_lower = med_a.lower()
        med_b_lower = med_b.lower()
        
        # Find all courses of medicine A and B in patient's history
        med_a_courses = [course for course in medicine_courses if course["medicine"] == med_a_lower]
        med_b_courses = [course for course in medicine_courses if course["medicine"] == med_b_lower]
        
        # Check for overlapping periods between any A and any B course
        overlapping_combinations = []
        for course_a in med_a_courses:
            for course_b in med_b_courses:
                if course_a["medicine"] != course_b["medicine"]:  # Ensure different medicines
                    latest_start = max(course_a["start_date"], course_b["start_date"])
                    earliest_end = min(course_a["end_date"], course_b["end_date"])
                    
                    # Check if they overlap for at least one day
                    if latest_start <= earliest_end:
                        overlap_days = (earliest_end - latest_start).days + 1
                        if overlap_days > 0:
                            overlapping_combinations.append({
                                "med_a_course": course_a,
                                "med_b_course": course_b,
                                "overlap_start": latest_start,
                                "overlap_end": earliest_end,
                                "overlap_days": overlap_days
                            })
        
        # Create records for each overlapping combination found
        for combo in overlapping_combinations:
            records.append({
                "Medicine_A": combo["med_a_course"]["original_name"],
                "Medicine_B": combo["med_b_course"]["original_name"],
                "Risk_Level": "HIGH",
                "Overlap_Period": f"{combo['overlap_start'].strftime('%d-%m-%Y')} to {combo['overlap_end'].strftime('%d-%m-%Y')}",
                "Overlap_Days": combo["overlap_days"],
                "Recommendation": f"Avoid concurrent use of {combo['med_a_course']['original_name']} and {combo['med_b_course']['original_name']}",
                "Alternative_A": rules.get("safer_alternatives", {}).get(med_a_lower, ["Consult doctor"]),
                "Alternative_B": rules.get("safer_alternatives", {}).get(med_b_lower, ["Consult doctor"])
            })

    if not records:
        # Check if patient has any of the risky medicines (even if not overlapping)
        patient_meds = set(df["Medicine_norm"].unique())
        risky_meds_in_history = []
        for med_a, med_b in risky_pairs:
            if med_a.lower() in patient_meds or med_b.lower() in patient_meds:
                risky_meds_in_history.append(f"{med_a} + {med_b}")
        
        if risky_meds_in_history:
            records.append({
                "Medicine_A": "Multiple",
                "Medicine_B": "Medicines",
                "Risk_Level": "INFO",
                "Overlap_Period": "Not concurrent",
                "Overlap_Days": 0,
                "Recommendation": f"Patient has medicines from known risky pairs: {', '.join(risky_meds_in_history)}. Monitor for interactions.",
                "Alternative_A": ["N/A"],
                "Alternative_B": ["N/A"]
            })

    return pd.DataFrame(records)


# =================== Dosage guidance for alternatives ===================
def get_dosage_guidance(med: str, rules: dict) -> dict | None:
    med_key = med.lower()
    limit = rules.get("dosage_limits_mg_per_day", {}).get(med_key)
    min_interval = rules.get("interval_hours_min", {}).get(med_key)
    if limit is None and min_interval is None:
        return None

    info = {"medicine": med}
    if limit is not None:
        info["max_daily_mg"] = limit
    if min_interval is not None:
        info["min_interval_h"] = min_interval
        max_doses = math.floor(24 / min_interval)
        info["max_doses_per_day"] = max_doses
        if limit is not None and max_doses > 0:
            info["suggested_mg_per_dose"] = round(limit / max_doses)
    return info


# =================== Model training on dm_dataset ===================
@st.cache_resource
def train_model(train_df: pd.DataFrame):
    df = train_df.copy()
    if "Risk_Flag" not in df.columns:
        raise ValueError("Risk_Flag column required in training data.")

    if df["Risk_Flag"].dtype == object:
        df["Risk_Flag"] = df["Risk_Flag"].map({"Yes": 1, "No": 0}).astype(int)

    X_raw = df.drop(columns=["Risk_Flag"])
    y = df["Risk_Flag"]

    X_clean = clean_and_engineer(X_raw)
    num_cols = X_clean.select_dtypes(include="number").columns.tolist()
    cat_cols = X_clean.select_dtypes(exclude="number").columns.tolist()

    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="mean"), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", make_ohe())
        ]), cat_cols),
    ])

    clf = Pipeline([
        ("clean", FunctionTransformer(clean_and_engineer, validate=False)),
        ("prep", pre),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            random_state=0,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )),
    ])

    X_tr, X_va, y_tr, y_va = train_test_split(
        X_raw, y, test_size=0.2, random_state=0, stratify=y
    )
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_va)
    acc = accuracy_score(y_va, y_pred)
    report = classification_report(y_va, y_pred, digits=4)

    assoc_rules = pd.DataFrame()
    try:
        basket = build_transactions(df)
        assoc_rules = mine_association_rules(basket, min_support=0.05, min_threshold=1.01)
    except Exception:
        pass

    return clf, {"accuracy": acc, "report": report}, assoc_rules

# Add these new functions after the existing functions

# =================== Overall Combination Analysis ===================
def analyze_all_combinations(history_df: pd.DataFrame, rules: dict) -> dict:
    """Analyze all possible medicine combinations in patient history"""
    if history_df.empty:
        return {}
    
    # Get unique medicines from history
    medicines = history_df['Medicine_Name'].unique().tolist()
    
    # Convert dates for analysis
    df = history_df.copy()
    df["Start_Date"] = pd.to_datetime(df["Start_Date"], errors="coerce", dayfirst=True)
    df["End_Date"] = pd.to_datetime(df["End_Date"], errors="coerce", dayfirst=True)
    
    results = {
        "total_medicines": len(medicines),
        "risky_combinations": [],
        "safe_combinations": [],
        "overall_risk_level": "LOW",
        "recommendations": [],
        "compatible_alternatives": []
    }
    
    # Check all possible pairs
    for i in range(len(medicines)):
        for j in range(i + 1, len(medicines)):
            med_a = medicines[i]
            med_b = medicines[j]
            
            # Check if this is a known risky pair
            is_risky = any(
                (med_a.lower() == pair[0].lower() and med_b.lower() == pair[1].lower()) or
                (med_a.lower() == pair[1].lower() and med_b.lower() == pair[0].lower())
                for pair in rules.get("risky_pairs", [])
            )
            
            # Check date overlap
            med_a_courses = df[df['Medicine_Name'] == med_a]
            med_b_courses = df[df['Medicine_Name'] == med_b]
            
            overlap_found = False
            overlap_days = 0
            overlap_period = ""
            
            for _, course_a in med_a_courses.iterrows():
                for _, course_b in med_b_courses.iterrows():
                    if (pd.notna(course_a["Start_Date"]) and pd.notna(course_a["End_Date"]) and
                        pd.notna(course_b["Start_Date"]) and pd.notna(course_b["End_Date"])):
                        
                        latest_start = max(course_a["Start_Date"], course_b["Start_Date"])
                        earliest_end = min(course_a["End_Date"], course_b["End_Date"])
                        
                        if latest_start <= earliest_end:
                            overlap_found = True
                            overlap_days = (earliest_end - latest_start).days + 1
                            overlap_period = f"{latest_start.strftime('%d-%m-%Y')} to {earliest_end.strftime('%d-%m-%Y')}"
                            break
                if overlap_found:
                    break
            
            combination_info = {
                "medicine_a": med_a,
                "medicine_b": med_b,
                "is_risky_pair": is_risky,
                "concurrent_use": overlap_found,
                "overlap_days": overlap_days,
                "overlap_period": overlap_period
            }
            
            if is_risky and overlap_found:
                results["risky_combinations"].append(combination_info)
            else:
                results["safe_combinations"].append(combination_info)
    
    # Determine overall risk level
    if results["risky_combinations"]:
        results["overall_risk_level"] = "HIGH"
        results["recommendations"].append("🚨 Immediate action required: Risky medicine combinations detected")
    elif len(medicines) >= 3:
        results["overall_risk_level"] = "MODERATE"
        results["recommendations"].append("⚠ Monitor closely: Multiple medications in use")
    else:
        results["overall_risk_level"] = "LOW"
        results["recommendations"].append("✅ Current regimen appears safe")
    
    # Generate compatible alternatives
    results["compatible_alternatives"] = generate_compatible_alternatives(history_df, rules, results["risky_combinations"])
    
    return results

# =================== Generate Compatible Alternatives ===================
def generate_compatible_alternatives(history_df: pd.DataFrame, rules: dict, risky_combinations: list) -> list:
    """Generate a new compatible medication list"""
    if not risky_combinations:
        return []
    
    current_meds = history_df['Medicine_Name'].unique().tolist()
    risky_meds = set()
    
    # Identify all risky medicines
    for combo in risky_combinations:
        risky_meds.add(combo["medicine_a"])
        risky_meds.add(combo["medicine_b"])
    
    alternatives_list = []
    
    # For each risky medicine, find alternatives and check compatibility
    for risky_med in risky_meds:
        med_alternatives = rules.get("safer_alternatives", {}).get(risky_med.lower(), [])
        
        for alt in med_alternatives:
            # Check if alternative is compatible with all other current medicines
            is_compatible = True
            compatibility_issues = []
            
            for other_med in current_meds:
                if other_med != risky_med:
                    # Check if this alternative + other_med is risky
                    is_risky_pair = any(
                        (alt.lower() == pair[0].lower() and other_med.lower() == pair[1].lower()) or
                        (alt.lower() == pair[1].lower() and other_med.lower() == pair[0].lower())
                        for pair in rules.get("risky_pairs", [])
                    )
                    
                    if is_risky_pair:
                        is_compatible = False
                        compatibility_issues.append(f"Risky with {other_med}")
            
            if is_compatible:
                alternatives_list.append({
                    "replace": risky_med,
                    "with": alt,
                    "compatibility": "FULLY_COMPATIBLE",
                    "issues": []
                })
            else:
                alternatives_list.append({
                    "replace": risky_med,
                    "with": alt,
                    "compatibility": "PARTIALLY_COMPATIBLE",
                    "issues": compatibility_issues
                })
    
    return alternatives_list

# =================== Generate New Medication Plan ===================
def generate_new_medication_plan(history_df: pd.DataFrame, rules: dict, analysis_results: dict) -> dict:
    """Generate a complete new medication plan with compatible alternatives"""
    current_meds = history_df['Medicine_Name'].unique().tolist()
    risky_meds = set(combo["medicine_a"] for combo in analysis_results["risky_combinations"])
    risky_meds.update(combo["medicine_b"] for combo in analysis_results["risky_combinations"])
    
    new_plan = {
        "original_medications": current_meds,
        "risky_medications": list(risky_meds),
        "new_regimen": [],
        "compatibility_score": 0,
        "changes_required": len(risky_meds)
    }
    
    # Start with safe medications
    safe_meds = [med for med in current_meds if med not in risky_meds]
    new_regimen = safe_meds.copy()
    
    # Replace risky medications with compatible alternatives
    replacements_made = []
    
    for risky_med in risky_meds:
        alternatives = rules.get("safer_alternatives", {}).get(risky_med.lower(), [])
        
        # Find the most compatible alternative
        best_alternative = None
        for alt in alternatives:
            # Check if alternative is compatible with all medications in new regimen
            is_fully_compatible = True
            for existing_med in new_regimen:
                is_risky_pair = any(
                    (alt.lower() == pair[0].lower() and existing_med.lower() == pair[1].lower()) or
                    (alt.lower() == pair[1].lower() and existing_med.lower() == pair[0].lower())
                    for pair in rules.get("risky_pairs", [])
                )
                if is_risky_pair:
                    is_fully_compatible = False
                    break
            
            if is_fully_compatible:
                best_alternative = alt
                break
        
        if best_alternative:
            new_regimen.append(best_alternative)
            replacements_made.append({
                "from": risky_med,
                "to": best_alternative,
                "status": "REPLACED"
            })
        else:
            # Keep the original but with warning
            new_regimen.append(risky_med)
            replacements_made.append({
                "from": risky_med,
                "to": risky_med,
                "status": "KEPT_WITH_WARNING",
                "warning": "No fully compatible alternative found"
            })
    
    new_plan["new_regimen"] = new_regimen
    new_plan["replacements"] = replacements_made
    new_plan["compatibility_score"] = len([r for r in replacements_made if r["status"] == "REPLACED"]) / len(risky_meds) if risky_meds else 1.0
    
    return new_plan

# =================== Streamlit UI ===================
st.set_page_config(
    page_title="💊 Medication Risk Assistant", 
    layout="wide",
    page_icon="💊"
)

# Header with gradient
st.markdown("""
<div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            padding: 2rem; 
            border-radius: 10px; 
            color: white;
            margin-bottom: 2rem;">
    <h1 style="color: white; margin: 0;">💊 Medication Monitoring & Risk Prediction Assistant</h1>
    <p style="color: white; margin: 0.5rem 0 0 0; font-size: 1.1rem;">
        Advanced AI-powered medication safety analysis and risk assessment
    </p>
</div>
""", unsafe_allow_html=True)

# Introduction cards
col1, col2 = st.columns(2)
with col1:
    st.markdown("""
    <div class="card">
        <h3>📚 Dataset Training</h3>
        <p>Train machine learning models on your medication dataset to identify global risk patterns and associations.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="card">
        <h3>🧑‍⚕ Patient Analysis</h3>
        <p>Analyze individual patient medication history for personalized risk assessment and safety recommendations.</p>
    </div>
    """, unsafe_allow_html=True)

# Sidebar with improved styling
with st.sidebar:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 1rem; 
                border-radius: 10px; 
                color: white;
                margin-bottom: 1rem;">
        <h3 style="color: white; margin: 0;">⚙ Configuration</h3>
    </div>
    """, unsafe_allow_html=True)
    
    st.header("📁 Load Training Data")
    up = st.file_uploader("Upload dm_dataset.csv", type=["csv"])
    use_local = st.checkbox("Try local dm_dataset.csv", value=True)

    st.markdown("---")
    
    st.header("📋 Medical Rules")
    rules_text = st.text_area(
        "Edit knowledge base if needed",
        value=json.dumps(DEFAULT_RULES, indent=2),
        height=250,
    )
    try:
        RULES = json.loads(rules_text)
    except Exception as e:
        st.markdown(f"""
        <div class="error-card">
            <strong>Invalid JSON</strong><br>
            Using default rules. Error: {e}
        </div>
        """, unsafe_allow_html=True)
        RULES = DEFAULT_RULES

# Load dataset for training
train_df = None
if up is not None:
    train_df = pd.read_csv(up)
elif use_local:
    try:
        train_df = pd.read_csv("dm_dataset.csv")
    except Exception:
        train_df = None

# Tabs with icons
tab1, tab2 = st.tabs(["📚 *Dataset Training", "🧑‍⚕ **Patient Analysis*"])

# =================== TAB 1: Train on Dataset ===================
with tab1:
    if train_df is None:
        st.markdown("""
        <div class="info-card">
            <h3>📥 Data Required</h3>
            <p>Please upload a 'dm_dataset.csv' file or place it in the current directory to begin training.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card">
            <h3>📊 Training Data Overview</h3>
        </div>
        """, unsafe_allow_html=True)
        st.dataframe(train_df.head(), use_container_width=True)

        # Training section
        st.markdown("""
        <div class="card">
            <h3>🤖 Model Training</h3>
            <p>Training Random Forest classifier on your dataset...</p>
        </div>
        """, unsafe_allow_html=True)
        
        with st.spinner("Training model and analyzing patterns..."):
            clf, metrics, assoc = train_model(train_df)
            st.session_state["clf"] = clf

        # Performance metrics
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🎯 Accuracy</h3>
                <h2 style="color: #28a745; margin: 0;">{metrics['accuracy']:.4f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>📈 Performance</h3>
                <p style="margin: 0;">Detailed classification report available below</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <h3>📋 Classification Report</h3>
        </div>
        """, unsafe_allow_html=True)
        st.text(metrics["report"])

        # Association rules
        st.markdown("""
        <div class="card">
            <h3>🔍 Global Risky Patterns</h3>
            <p>Association rules discovered in the dataset:</p>
        </div>
        """, unsafe_allow_html=True)
        
        if assoc is None or assoc.empty:
            st.markdown("""
            <div class="info-card">
                <p>No significant association rules found with current thresholds. Try adjusting support/lift parameters.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.dataframe(assoc.head(20), use_container_width=True)


# =================== TAB 2: New Patient Risk Assistant ===================
with tab2:
    st.markdown("""
    <div class="card">
        <h3>👤 Patient Profile Setup</h3>
        <p>Enter patient details and medication history for personalized risk analysis.</p>
    </div>
    """, unsafe_allow_html=True)

    if "patient_history" not in st.session_state:
        st.session_state["patient_history"] = []

    # Patient details in cards
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="card">
            <h4>👤 Basic Information</h4>
        </div>
        """, unsafe_allow_html=True)
        p_age = st.number_input("Age", 0, 120, 40)
        p_gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        p_country = st.text_input("Country", "India")
        
    with col2:
        st.markdown("""
        <div class="card">
            <h4>🏥 Medical Profile</h4>
        </div>
        """, unsafe_allow_html=True)
        p_nscore = st.number_input("Nscore", 0.0, 10.0, 5.0, 0.1)
        p_imp = st.number_input("Impulsiveness", 0, 10, 3)
        p_allergy = st.text_input("Allergy Information", "None")
        p_condition = st.text_input("Health Condition", "Hypertension")

    st.markdown("---")
    
    # Medicine input form
    st.markdown("""
    <div class="card">
        <h3>💊 Add Medication Course</h3>
        <p>Enter details for each medication the patient is taking or has taken.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("med_add"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("*Medication Details*")
            m_name = st.text_input("Medicine Name", "Ibuprofen")
            m_dose = st.number_input("Dosage (mg per dose)", 0, 5000, 400)
            m_freq = st.number_input("Frequency (per day)", 1, 24, 3)
            
        with col2:
            st.markdown("*Treatment Period*")
            m_start = st.text_input("Start Date (DD-MM-YYYY)", "01-10-2025")
            m_end = st.text_input("End Date (DD-MM-YYYY)", "07-10-2025")
            m_alt = st.text_input("Alternative Medicine", "None")
            
        with col3:
            st.markdown("*Actual Usage*")
            m_actual_dose = st.number_input("Actual Dosage (mg)", 0, 5000, 400)
            m_actual_count = st.number_input("Actual Dosage Count", 0, 100, 1)

        add_btn = st.form_submit_button("➕ Add Medication to History")

    if add_btn:
        try:
            sd = pd.to_datetime(m_start, dayfirst=True, errors="coerce")
            ed = pd.to_datetime(m_end, dayfirst=True, errors="coerce")
            total_days = (ed - sd).days + 1 if pd.notna(sd) and pd.notna(ed) else 0
        except Exception:
            total_days = 0

        rec = {
            "ID": 1,
            "Age": p_age,
            "Gender": p_gender,
            "Country": p_country,
            "Nscore": p_nscore,
            "Impulsiveness": p_imp,
            "Medicine_Name": m_name,
            "Dosage_mg": m_dose,
            "Frequency_per_day": m_freq,
            "Start_Date": m_start,
            "End_Date": m_end,
            "Total_Days": total_days,
            "Risk_Flag": 0,
            "Alternative_Medicine": m_alt,
            "Actual_Dosage (mg)": m_actual_dose,
            "Actual_Dosage (mg).1": m_actual_count,
            "Allergy_Info": p_allergy,
            "Health_Condition": p_condition,
        }
        st.session_state["patient_history"].append(rec)
        st.markdown("""
        <div class="success-card">
            <strong>✅ Success!</strong> Medication added to patient's history.
        </div>
        """, unsafe_allow_html=True)

    # Current history
    history_df = pd.DataFrame(st.session_state["patient_history"])
    if history_df.empty:
        st.markdown("""
        <div class="info-card">
            <h3>📝 No Medications Added</h3>
            <p>Use the form above to add medications to the patient's history.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card">
            <h3>📋 Current Medication History</h3>
        </div>
        """, unsafe_allow_html=True)
        st.dataframe(history_df, use_container_width=True)

    st.markdown("---")
    
    # Analysis section
    st.markdown("""
    <div class="card">
        <h3>🔍 Risk Analysis</h3>
        <p>Comprehensive analysis of medication risks, interactions, and safety recommendations.</p>
    </div>
    """, unsafe_allow_html=True)

    analyze_btn = st.button("🚀 Run Comprehensive Risk Analysis", use_container_width=True)

    if analyze_btn:
        if history_df.empty:
            st.markdown("""
            <div class="error-card">
                <strong>❌ Analysis Failed</strong><br>
                Please add at least one medication to the patient's history first.
            </div>
            """, unsafe_allow_html=True)
        elif "clf" not in st.session_state:
            st.markdown("""
            <div class="error-card">
                <strong>❌ Model Required</strong><br>
                Please train a model in the Dataset Training tab before analyzing patients.
            </div>
            """, unsafe_allow_html=True)
        else:
            with st.spinner("🔬 Analyzing patient risks and generating recommendations..."):
                clf_patient = st.session_state["clf"]

                # Predict per-course risk
                X_hist = history_df.drop(columns=["Risk_Flag"])
                preds = clf_patient.predict(X_hist)
                try:
                    probs = clf_patient.predict_proba(X_hist).max(axis=1)
                except Exception:
                    probs = np.zeros(len(X_hist))

                advice_hist = batch_advise(X_hist, RULES)
                analyzed = history_df.copy()
                analyzed["Predicted_Risk"] = preds
                analyzed["Confidence"] = probs
                analyzed = pd.concat([analyzed, advice_hist], axis=1)

                # Display results
                st.markdown("""
                <div class="card">
                    <h3>📊 Risk Assessment Results</h3>
                </div>
                """, unsafe_allow_html=True)
                st.dataframe(analyzed, use_container_width=True)

                # Summary metrics
                high_risk_rows = int((analyzed["Predicted_Risk"] == 1).sum())
                alert_count = analyzed["alerts"].apply(
                    lambda a: len(a) if isinstance(a, list) else 0
                ).sum()

                if high_risk_rows > 0 or alert_count > 0:
                    st.markdown(f"""
                    <div class="error-card">
                        <h3>🚨 High Risk Detected</h3>
                        <p><strong>{high_risk_rows}</strong> risky course(s) identified<br>
                        <strong>{alert_count}</strong> rule-based alerts triggered</p>
                        <p><em>Please review the recommendations below carefully</em></p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="success-card">
                        <h3>✅ Safe Profile</h3>
                        <p>No high-risk courses detected and no rule-based alerts triggered.</p>
                        <p><em>Current medication regimen appears safe based on analysis</em></p>
                    </div>
                    """, unsafe_allow_html=True)

                # Daily tracking
                st.markdown("""
                <div class="card">
                    <h3>📅 Daily Medication Schedule</h3>
                </div>
                """, unsafe_allow_html=True)
                daily = expand_to_daily(history_df)
                if daily.empty:
                    st.markdown("""
                    <div class="info-card">
                        <p>Could not generate daily schedule. Please check Start_Date and End_Date formats.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.dataframe(daily.head(30), use_container_width=True)
                    fig_daily = px.bar(
                        daily,
                        x="Date",
                        y="Daily_Dose_mg",
                        color="Medicine_Name",
                        title="📊 Daily Total Dose per Medicine",
                        template="plotly_white"
                    )
                    fig_daily.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                    )
                    st.plotly_chart(fig_daily, use_container_width=True)

                # Risky combinations - UPDATED DISPLAY
                st.markdown("""
                <div class="card">
                    <h3>⚠ Risky Medicine Combinations Analysis</h3>
                </div>
                """, unsafe_allow_html=True)
                risky_df = find_risky_pairs(history_df, RULES)
                if risky_df.empty:
                    st.markdown("""
                    <div class="success-card">
                        <h4>✅ No Risky Combinations Found</h4>
                        <p>No concurrent use of known risky medicine pairs detected in patient's history.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    # Display the risky combinations in a user-friendly way
                    for _, row in risky_df.iterrows():
                        if row["Risk_Level"] == "HIGH":
                            st.markdown(f"""
                            <div class="error-card">
                                <h4>🚨 HIGH RISK COMBINATION DETECTED</h4>
                                <p><strong>{row['Medicine_A']} + {row['Medicine_B']}</strong></p>
                                <p><strong>Risk:</strong> Concurrent use for {row['Overlap_Days']} days ({row['Overlap_Period']})</p>
                                <p><strong>Issue:</strong> {row['Recommendation']}</p>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Show alternatives for both medicines
                            col1, col2 = st.columns(2)
                            with col1:
                                st.markdown(f"""
                                <div class="info-card">
                                    <h5>Alternatives for {row['Medicine_A']}:</h5>
                                    <ul>
                                """ + "".join([f"<li>{alt}</li>" for alt in (row['Alternative_A'] if isinstance(row['Alternative_A'], list) else [row['Alternative_A']])]) + """
                                    </ul>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            with col2:
                                st.markdown(f"""
                                <div class="info-card">
                                    <h5>Alternatives for {row['Medicine_B']}:</h5>
                                    <ul>
                                """ + "".join([f"<li>{alt}</li>" for alt in (row['Alternative_B'] if isinstance(row['Alternative_B'], list) else [row['Alternative_B']])]) + """
                                    </ul>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            st.markdown("---")
                        
                        elif row["Risk_Level"] == "INFO":
                            st.markdown(f"""
                            <div class="warning-card">
                                <h4>ℹ POTENTIAL RISK AWARENESS</h4>
                                <p>{row['Recommendation']}</p>
                            </div>
                            """, unsafe_allow_html=True)

                    # Also show the raw dataframe for reference
                    with st.expander("📋 View Detailed Risky Combinations Table"):
                        st.dataframe(risky_df, use_container_width=True)

                # Enhanced Safety Recommendations - REPLACED SECTION
                st.markdown("""
                <div class="card">
                    <h3>💡 Personalized Safety Recommendations</h3>
                </div>
                """, unsafe_allow_html=True)

                # Get medicines that have active alerts
                medicines_with_alerts = set()
                for idx, row in analyzed.iterrows():
                    if isinstance(row["alerts"], list) and row["alerts"]:
                        medicines_with_alerts.add(row["Medicine_Name"])

                # Get medicines involved in risky combinations
                medicines_in_risky_pairs = set()
                if not risky_df.empty:
                    for _, row in risky_df.iterrows():
                        medicines_in_risky_pairs.add(row["Medicine_A"])
                        medicines_in_risky_pairs.add(row["Medicine_B"])

                # Combine all medicines that need attention
                medicines_needing_attention = medicines_with_alerts.union(medicines_in_risky_pairs)

                if not medicines_needing_attention:
                    st.markdown("""
                    <div class="success-card">
                        <h4>✅ All Medications Appear Safe</h4>
                        <p>No significant safety issues detected for current medication regimen.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="warning-card">
                        <h4>📋 Medications Requiring Review</h4>
                        <p>The following medications have potential safety concerns:</p>
                        <ul>
                    """ + "".join([f"<li><strong>{med}</strong></li>" for med in sorted(medicines_needing_attention)]) + """
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Detailed recommendations for each problematic medicine
                    for med in sorted(medicines_needing_attention):
                        st.markdown(f"""
                        <div class="card">
                            <h4>💊 {med} - Safety Review</h4>
                        """, unsafe_allow_html=True)
                        
                        # Show active alerts
                        med_alerts = []
                        for idx, row in analyzed.iterrows():
                            if row["Medicine_Name"] == med and isinstance(row["alerts"], list):
                                med_alerts.extend(row["alerts"])
                        
                        if med_alerts:
                            st.write("*Active Alerts:*")
                            for alert in med_alerts:
                                st.write(f"⚠ {alert}")
                        
                        # Show if involved in risky combinations
                        risky_combos = []
                        if not risky_df.empty:
                            for _, row in risky_df.iterrows():
                                if row["Medicine_A"] == med or row["Medicine_B"] == med:
                                    other_med = row["Medicine_B"] if row["Medicine_A"] == med else row["Medicine_A"]
                                    risky_combos.append(f"Risky combination with {other_med}")
                        
                        if risky_combos:
                            st.write("*Interaction Warnings:*")
                            for combo in risky_combos:
                                st.write(f"🚫 {combo}")
                        
                        # Show alternatives
                        med_key = med.lower()
                        alternatives = RULES.get("safer_alternatives", {}).get(med_key, [])
                        if alternatives:
                            st.write("*Suggested Alternatives:*")
                            for alt in alternatives:
                                alt_info = get_dosage_guidance(alt, RULES)
                                if alt_info:
                                    st.write(f"• *{alt}* - Max {alt_info.get('max_daily_mg', 'N/A')}mg/day, Min {alt_info.get('min_interval_h', 'N/A')}h interval")
                                else:
                                    st.write(f"• *{alt}* (consult healthcare provider for dosage)")
                        
                        st.markdown("</div>")
                        st.write("---")
# Add this after the existing analysis code in the "if analyze_btn:" block

                # Overall Combination Analysis - NEW SECTION
                st.markdown("""
                <div class="card">
                    <h3>🔍 Overall Medication Combination Review</h3>
                </div>
                """, unsafe_allow_html=True)
                
                # Perform comprehensive combination analysis
                combination_analysis = analyze_all_combinations(history_df, RULES)
                
                # Display overall risk assessment
                risk_color = {
                    "HIGH": "error-card",
                    "MODERATE": "warning-card", 
                    "LOW": "success-card"
                }.get(combination_analysis.get("overall_risk_level", "LOW"), "info-card")
                
                st.markdown(f"""
                <div class="{risk_color}">
                    <h4>📊 Overall Risk Assessment: {combination_analysis.get('overall_risk_level', 'LOW')}</h4>
                    <p><strong>Total Medications:</strong> {combination_analysis.get('total_medicines', 0)}</p>
                    <p><strong>Risky Combinations Found:</strong> {len(combination_analysis.get('risky_combinations', []))}</p>
                    <p><strong>Safe Combinations:</strong> {len(combination_analysis.get('safe_combinations', []))}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Display risky combinations
                if combination_analysis["risky_combinations"]:
                    st.markdown("""
                    <div class="error-card">
                        <h4>🚨 Risky Medicine Combinations Found</h4>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    for combo in combination_analysis["risky_combinations"]:
                        st.markdown(f"""
                        <div class="warning-card">
                            <p><strong>{combo['medicine_a']} + {combo['medicine_b']}</strong></p>
                            <p>• Concurrent use: {combo['overlap_days']} days ({combo['overlap_period']})</p>
                            <p>• Known risky pair: Yes</p>
                            <p>• Recommendation: Avoid concurrent use</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                # Display safe combinations
                if combination_analysis["safe_combinations"]:
                    with st.expander("✅ Safe Medicine Combinations"):
                        safe_combos_text = []
                        for combo in combination_analysis["safe_combinations"]:
                            status = "Concurrent use" if combo["concurrent_use"] else "Not concurrent"
                            safe_combos_text.append(f"• {combo['medicine_a']} + {combo['medicine_b']} ({status})")
                        
                        st.write("\n".join(safe_combos_text))
                
                # Generate and display new medication plan
                st.markdown("""
                <div class="card">
                    <h3>💡 Recommended Medication Plan</h3>
                </div>
                """, unsafe_allow_html=True)
                
                new_plan = generate_new_medication_plan(history_df, RULES, combination_analysis)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("""
                    <div class="info-card">
                        <h5>📋 Current Medications</h5>
                    </div>
                    """, unsafe_allow_html=True)
                    for med in new_plan["original_medications"]:
                        status = "⚠ Risky" if med in new_plan["risky_medications"] else "✅ Safe"
                        st.write(f"{status} {med}")
                
                with col2:
                    st.markdown("""
                    <div class="success-card">
                        <h5>💊 Recommended Regimen</h5>
                    </div>
                    """, unsafe_allow_html=True)
                    for med in new_plan["new_regimen"]:
                        st.write(f"✅ {med}")
                
                # Show replacements made
                if new_plan["replacements"]:
                    st.markdown("""
                    <div class="info-card">
                        <h5>🔄 Recommended Changes</h5>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    for replacement in new_plan["replacements"]:
                        if replacement["status"] == "REPLACED":
                            st.write(f"• 🔄 Replace *{replacement['from']}* with *{replacement['to']}*")
                        else:
                            st.write(f"• ⚠ Keep *{replacement['from']}* (no compatible alternative found)")
                
                # Compatibility score
                score_percent = new_plan["compatibility_score"] * 100
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Compatibility Score</h3>
                    <h2 style="color: {'#28a745' if score_percent > 80 else '#ffc107' if score_percent > 50 else '#dc3545'};">
                        {score_percent:.1f}%
                    </h2>
                    <p>{'Excellent' if score_percent > 80 else 'Good' if score_percent > 50 else 'Needs Improvement'}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Final recommendations
                st.markdown("""
                <div class="card">
                    <h3>📝 Final Recommendations</h3>
                </div>
                """, unsafe_allow_html=True)
                
                for recommendation in combination_analysis["recommendations"]:
                    st.write(f"• {recommendation}")
                
                if new_plan["changes_required"] > 0:
                    st.write(f"• Consider implementing the recommended medication changes to improve safety")
                    st.write(f"• Consult with healthcare provider before making any medication changes")