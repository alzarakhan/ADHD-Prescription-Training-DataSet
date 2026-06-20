"""
adhd_training_data.py
=====================
Generates a LABELLED TRAINING DATASET for an ADHD medication-selection model.

This is NOT a prescriber. It produces (features -> label) rows:
  * FEATURES: synthetic demographics, full ASRS v1.1 item responses, ASRS-derived
    endpoint counts, coexisting conditions, cardiovascular/baseline vitals,
    diversion/substance risk, current meds, and practical preferences.
  * LABEL: a guideline-consistent target (drug / line / formulation) produced by a
    programmatic LABELLER that encodes the NICE NG87 pathway + baseline safety gating.

A model trained on this data would still be decision *support* requiring clinician
oversight. All data is invented; dose strings are illustrative of published guidance.

Impairment level is derived ONLY from the ASRS v1.1 result: the number of positive
("shaded-box") endpoints the patient crosses.

Style: snake_case, standard library only.
"""

import csv
import random
from collections import Counter

SEED = 42
random.seed(SEED)
N_PATIENTS = 500

# ---------------------------------------------------------------------------
# ASRS v1.1 scoring
# ---------------------------------------------------------------------------
# Each of the 18 items is rated 0-4: Never=0, Rarely=1, Sometimes=2, Often=3,
# Very Often=4. A response is a positive ("shaded") endpoint when it meets the
# item-specific threshold below (Kessler/WHO/Harvard shaded-box pattern):
#   items 1,2,3 + 9,12,16,18  -> "Sometimes+"  (>= 2)
#   items 4,5,6,7,8,10,11,13,14,15,17 -> "Often+" (>= 3)
ASRS_SHADED_THRESHOLD = {
    1: 2, 2: 2, 3: 2, 4: 3, 5: 3, 6: 3,                 # Part A (screener)
    7: 3, 8: 3, 9: 2, 10: 3, 11: 3, 12: 2,              # Part B
    13: 3, 14: 3, 15: 3, 16: 2, 17: 3, 18: 2,
}
PART_A_ITEMS = range(1, 7)
PART_B_ITEMS = range(7, 19)


def generate_asrs(latent_severity):
    """Sample 18 item responses (0-4) from a per-patient latent symptom severity."""
    responses = {}
    mean = latent_severity * 4.0
    for q in range(1, 19):
        val = int(round(random.gauss(mean, 0.95)))
        responses[q] = max(0, min(4, val))
    return responses


def score_asrs(responses):
    part_a = sum(1 for q in PART_A_ITEMS if responses[q] >= ASRS_SHADED_THRESHOLD[q])
    part_b = sum(1 for q in PART_B_ITEMS if responses[q] >= ASRS_SHADED_THRESHOLD[q])
    total_endpoints = part_a + part_b               # "number of positive endpoints" (0-18)
    screen_positive = part_a >= 4                   # canonical ASRS v1.1 screen rule
    return part_a, part_b, total_endpoints, screen_positive


def impairment_from_endpoints(total_endpoints, screen_positive):
    """Impairment level is a function of the ASRS positive-endpoint count."""
    if not screen_positive:
        return "subthreshold"
    if total_endpoints <= 8:
        return "mild"
    if total_endpoints <= 12:
        return "moderate"
    return "severe"


# ---------------------------------------------------------------------------
# Reference vocab
# ---------------------------------------------------------------------------
PRESENTATIONS = ["predominantly_inattentive", "predominantly_hyperactive_impulsive", "combined"]
STIMULANTS = ["methylphenidate", "lisdexamfetamine", "dexamfetamine"]
NON_STIMULANTS = ["atomoxetine", "guanfacine"]
FORMULATION_PREFS = ["any", "tablet", "capsule", "liquid", "chewable_or_dispersible"]
COVERAGE_PREFS = ["short_school_hours", "full_day", "full_day_plus_evening"]
SIDE_EFFECTS_TO_AVOID = ["appetite_suppression", "insomnia", "mood_lability", "headache",
                         "raised_heart_rate", "weight_loss", "sedation", "none_specified"]
INSURANCE_TIERS = ["full_cover", "partial_cover_generic_only", "self_pay_limited_budget"]
AVAILABILITY = ["all_formulations_available", "long_acting_short_supply", "generic_only"]
OUT_OF_POCKET_COST_BAND = ["low", "moderate", "high"]

# Diverse synthetic name pools (invented patients). Combined and de-duplicated so
# 400 patients get distinct names.
FIRST_NAMES = [
    "Aiden", "Sofia", "Mateo", "Aaliyah", "Liam", "Priya", "Noah", "Zara", "Ethan", "Mei",
    "Omar", "Olivia", "Hiro", "Amara", "Lucas", "Fatima", "Elena", "Kofi", "Maya", "Diego",
    "Anya", "Yusuf", "Chloe", "Rohan", "Isabella", "Tariq", "Nadia", "Caleb", "Leila", "Sven",
    "Imani", "Hugo", "Sana", "Marcus", "Aria", "Jamal", "Freya", "Dev", "Camila", "Niko",
    "Tess", "Arjun", "Lina", "Felix", "Yara", "Cole", "Mira", "Bram", "Esther", "Rafael",
]
LAST_NAMES = [
    "Okafor", "Nguyen", "Patel", "Garcia", "Kim", "Haddad", "Larsson", "Mwangi", "Rossi", "Cohen",
    "Silva", "Tanaka", "Abadi", "Novak", "Reyes", "Khan", "Andersen", "Diallo", "Singh", "Moreau",
    "Costa", "Yamamoto", "Bauer", "Osei", "Romano", "Farah", "Lindqvist", "Banerjee", "Vega", "Acosta",
    "Mensah", "Petrov", "Suzuki", "Hassan", "Schmidt", "Adeyemi", "Castro", "Ivanov", "Park", "Dubois",
]


def _build_names(n):
    """Realistic names via Faker (seeded). Falls back to local pools if Faker
    is unavailable. At large N names may repeat, as in a real population;
    patient_id stays the unique key."""
    try:
        from faker import Faker
        Faker.seed(SEED)
        fake = Faker()
        return [f"{fake.first_name()} {fake.last_name()}" for _ in range(n)]
    except ImportError:
        combos = [f"{f} {l}" for f in FIRST_NAMES for l in LAST_NAMES]
        if n <= len(combos):
            random.shuffle(combos)
            return combos[:n]
        return [f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}" for _ in range(n)]


def _age_band(age):
    if age < 13:
        return "child"
    if age < 18:
        return "adolescent"
    return "adult"


def _make_prior_trial(drug):
    benefit = random.choice(["none", "partial", "good"])
    adequate = random.random() < 0.7
    weeks = random.choice([2, 4, 6, 8, 12]) if adequate else random.choice([1, 2, 3])
    dose = {
        "methylphenidate": random.choice(["18mg", "27mg", "36mg", "54mg"]),
        "lisdexamfetamine": random.choice(["30mg", "50mg", "70mg"]),
        "dexamfetamine": random.choice(["5mg", "10mg", "20mg"]),
        "atomoxetine": random.choice(["40mg", "80mg", "100mg"]),
        "guanfacine": random.choice(["1mg", "2mg", "4mg"]),
    }[drug]
    adverse = random.choice(["none", "appetite_loss", "insomnia", "headache",
                             "raised_pulse", "mood_lability", "nausea", "not_tolerated"])
    return {"drug": drug, "dose": dose, "duration_weeks": weeks,
            "adequate_trial": adequate, "benefit": benefit, "adverse_effect": adverse}


# ---------------------------------------------------------------------------
# Feature generation (one synthetic patient)
# ---------------------------------------------------------------------------
def generate_patient(pid, name):
    age = random.randint(6, 55)
    band = _age_band(age)

    # ASRS drives impairment. Skew latent severity high (an ADHD-referred cohort)
    # but keep a tail of subthreshold/negative screens for label realism.
    latent = min(0.98, random.betavariate(3.0, 2.0))
    asrs = generate_asrs(latent)
    part_a, part_b, total_endpoints, screen_pos = score_asrs(asrs)
    impairment = impairment_from_endpoints(total_endpoints, screen_pos)

    presentation = random.choice(PRESENTATIONS)

    n_prior = random.choices([0, 1, 2], weights=([7, 2, 1] if band != "adult" else [5, 3, 2]))[0]
    prior_pool = STIMULANTS + NON_STIMULANTS
    prior_trials = [_make_prior_trial(random.choice(prior_pool)) for _ in range(n_prior)]

    sleep = random.choice(["normal", "delayed_onset", "poor"])
    appetite = random.choice(["normal", "reduced"])
    weight_kg = round(random.uniform(20, 45), 1) if band != "adult" else round(random.uniform(50, 100), 1)
    growth_concern = (band != "adult") and (random.random() < 0.15)

    pulse = random.randint(58, 104)
    bp_sys = random.randint(98, 150)
    bp_dia = random.randint(60, 96)
    cv_history = random.choices(
        ["none", "family_history_sudden_death", "arrhythmia", "structural_defect", "hypertension"],
        weights=[80, 6, 5, 3, 6])[0]

    coexist = {
        "anxiety": random.random() < 0.30, "depression": random.random() < 0.22,
        "bipolar": random.random() < 0.06, "psychosis": random.random() < 0.03,
        "autism": random.random() < 0.18, "tics": random.random() < 0.12,
        "epilepsy": random.random() < 0.05,
    }
    bipolar_stabilised = random.random() < 0.5 if coexist["bipolar"] else True

    base_risk = 0.05 if band == "child" else (0.18 if band == "adolescent" else 0.22)
    substance_risk = random.choices(["low", "moderate", "high"],
                                    weights=[1 - base_risk, base_risk * 0.6, base_risk * 0.4])[0]
    diversion_risk = random.choices(["low", "moderate", "high"],
                                    weights=[1 - base_risk, base_risk * 0.6, base_risk * 0.4])[0]

    current_meds = random.choice(["none", "ssri", "maoi", "antipsychotic", "antiepileptic", "asthma_inhaler"])
    interaction_flag = current_meds == "maoi"

    coverage = random.choice(COVERAGE_PREFS)
    swallow_difficulty = random.random() < 0.20
    formulation_pref = random.choice(FORMULATION_PREFS)
    if band == "child":
        schedule = random.choice(["primary_school", "secondary_school"])
    elif band == "adolescent":
        schedule = random.choice(["secondary_school", "college"])
    else:
        schedule = random.choice(["college", "shift_work", "office_9_5", "unemployed_irregular"])
    avoid = random.choice(SIDE_EFFECTS_TO_AVOID)
    insurance = random.choice(INSURANCE_TIERS)
    availability = random.choice(AVAILABILITY)
    out_of_pocket_cost = random.choice(OUT_OF_POCKET_COST_BAND)

    p = {
        "patient_id": pid, "name": name, "age": age, "age_band": band, "presentation": presentation,
    }
    for q in range(1, 19):
        p[f"asrs_q{q}"] = asrs[q]
    p.update({
        "asrs_part_a_shaded": part_a, "asrs_part_b_shaded": part_b,
        "asrs_positive_endpoints": total_endpoints, "asrs_screen_positive": screen_pos,
        "impairment": impairment,
        "sleep": sleep, "appetite": appetite, "weight_kg": weight_kg, "growth_concern": growth_concern,
        "pulse": pulse, "bp": f"{bp_sys}/{bp_dia}", "bp_sys": bp_sys, "bp_dia": bp_dia,
        "cv_history": cv_history,
        "anxiety": coexist["anxiety"], "depression": coexist["depression"],
        "bipolar": coexist["bipolar"], "bipolar_stabilised": bipolar_stabilised,
        "psychosis": coexist["psychosis"], "autism": coexist["autism"],
        "tics": coexist["tics"], "epilepsy": coexist["epilepsy"],
        "substance_risk": substance_risk, "diversion_risk": diversion_risk,
        "current_meds": current_meds, "interaction_flag": interaction_flag,
        "coverage_pref": coverage, "swallow_difficulty": swallow_difficulty,
        "formulation_pref": formulation_pref, "schedule": schedule, "avoid_side_effect": avoid,
        "insurance": insurance, "availability": availability,
        "out_of_pocket_cost": out_of_pocket_cost, "prior_trials": prior_trials,
    })
    return p


# ---------------------------------------------------------------------------
# LABELLER: NICE NG87 + baseline safety gating -> training target
# ---------------------------------------------------------------------------
def _prior_adequate_insufficient(prior_trials, drug):
    return any(t["drug"] == drug and t["adequate_trial"] and t["duration_weeks"] >= 6
               and t["benefit"] in ("none", "partial") for t in prior_trials)


def _not_tolerated(prior_trials, drug):
    return any(t["drug"] == drug and t["adverse_effect"] in ("not_tolerated", "mood_lability", "raised_pulse")
               for t in prior_trials)


def label_for(p):
    flags, safety = [], []
    stimulant_blocked = False
    prefer_prodrug = False

    # Screen-negative / subthreshold -> no pharmacotherapy label
    if not p["asrs_screen_positive"]:
        return {"label_drug": "none_screen_negative", "label_line": "no_pharmacotherapy_reassess",
                "label_formulation": "n/a", "label_starting_point": "n/a",
                "label_safety_actions": "ASRS Part A < 4: re-evaluate diagnosis before any medication",
                "label_rationale": "ASRS v1.1 screen negative -> medication not indicated"}

    # Mild impairment -> non-pharmacological first (NICE reserves meds for moderate/severe)
    if p["impairment"] == "mild":
        return {"label_drug": "none_non_pharmacological", "label_line": "non_pharmacological_first_line",
                "label_formulation": "n/a", "label_starting_point": "n/a",
                "label_safety_actions": "baseline review; environmental/behavioural support first",
                "label_rationale": "Mild impairment by ASRS endpoints -> behavioural/educational support before medication"}

    # ---- Baseline safety gating (NG87 baseline review) ----
    cv_concern = (p["cv_history"] in ("arrhythmia", "structural_defect", "family_history_sudden_death")
                  or p["bp_sys"] >= 140 or p["bp_dia"] >= 90 or p["pulse"] >= 100)
    if cv_concern:
        safety.append("Cardiovascular review/cardiology referral before stimulant; recheck BP & pulse")
        if p["cv_history"] in ("arrhythmia", "structural_defect"):
            stimulant_blocked = True
    if p["psychosis"] or (p["bipolar"] and not p["bipolar_stabilised"]):
        safety.append("Active mood/psychotic instability — stabilise & specialist review before stimulant")
        stimulant_blocked = True
    if p["interaction_flag"]:
        safety.append("Concurrent MAOI — stimulant contraindicated until washout")
        stimulant_blocked = True
    if p["diversion_risk"] == "high" or p["substance_risk"] == "high":
        prefer_prodrug = True
        flags.append("High diversion/substance risk: favour prodrug (lisdexamfetamine) or non-stimulant; avoid immediate-release")
    if p["tics"]:
        flags.append("Tics: monitor; consider non-stimulant if worsened")
    if p["epilepsy"]:
        flags.append("Epilepsy: stimulants usually acceptable if controlled — monitor")

    # ---- Line of treatment from prior trials ----
    mph_failed = _prior_adequate_insufficient(p["prior_trials"], "methylphenidate") or _not_tolerated(p["prior_trials"], "methylphenidate")
    lis_failed = _prior_adequate_insufficient(p["prior_trials"], "lisdexamfetamine") or _not_tolerated(p["prior_trials"], "lisdexamfetamine")
    both_stim_failed = mph_failed and lis_failed

    if both_stim_failed:
        drug = "atomoxetine" if (p["anxiety"] or p["tics"] or prefer_prodrug) else "guanfacine"
        line = "third_line_non_stimulant"
        flags.append("Both stimulants inadequate/not tolerated -> non-stimulant")
    elif stimulant_blocked:
        drug, line = "atomoxetine", "non_stimulant_due_to_stimulant_caution"
        flags.append("Stimulant gated by safety review -> non-stimulant pending clearance")
    elif p["age_band"] in ("child", "adolescent"):
        if mph_failed:
            drug, line = "lisdexamfetamine", "second_line"
            flags.append("Child/YP: methylphenidate inadequate -> lisdexamfetamine (NG87)")
        else:
            drug, line = "methylphenidate", "first_line"
            flags.append("Child/YP: methylphenidate first-line (NG87)")
    else:  # adult
        if mph_failed and not lis_failed:
            drug, line = "lisdexamfetamine", "second_line"
            flags.append("Adult: methylphenidate inadequate -> lisdexamfetamine (NG87)")
        elif lis_failed and not mph_failed:
            drug, line = "methylphenidate", "second_line"
            flags.append("Adult: lisdexamfetamine inadequate -> methylphenidate (NG87)")
        else:
            drug = "lisdexamfetamine" if prefer_prodrug else "methylphenidate"
            line = "first_line"
            flags.append("Adult first-line: methylphenidate OR lisdexamfetamine (NG87); tie broken on risk/coverage")

    formulation = _choose_formulation(p, drug, prefer_prodrug)
    if p["insurance"] == "self_pay_limited_budget" or p["availability"] == "generic_only" or p["out_of_pocket_cost"] == "high":
        flags.append("Cost/availability: favour generic methylphenidate where clinically equivalent")

    return {
        "label_drug": drug, "label_line": line, "label_formulation": formulation,
        "label_starting_point": _starting_point(drug, p["age_band"]),
        "label_safety_actions": "; ".join(safety) if safety else "baseline review within normal limits",
        "label_rationale": "; ".join(flags),
    }


def _choose_formulation(p, drug, prefer_prodrug):
    if drug == "lisdexamfetamine":
        base = "capsule_can_be_dissolved_in_water"
    elif drug == "methylphenidate":
        if prefer_prodrug or p["coverage_pref"] in ("full_day", "full_day_plus_evening"):
            base = "modified_release"
        elif p["coverage_pref"] == "short_school_hours":
            base = "immediate_release"
        else:
            base = "modified_release"
        if p["swallow_difficulty"]:
            base += "_openable_capsule_or_liquid"
    elif drug == "atomoxetine":
        base = "liquid_if_available" if p["swallow_difficulty"] else "capsule_once_daily"
    elif drug == "guanfacine":
        base = "prolonged_release_tablet"
    else:
        base = "clinician_choice"
    if p["formulation_pref"] == "liquid" and "liquid" not in base:
        base += "_consider_liquid_preference"
    return base


def _starting_point(drug, band):
    mph = ("MR ~18mg od start, titrate per BNF; review at 6 wks" if band != "adult"
           else "MR start, titrate per BNF; review at 6 wks")
    return {
        "methylphenidate": mph,
        "lisdexamfetamine": "30mg od am; titrate per BNF; review at 6 wks",
        "dexamfetamine": "low divided dose; specialist titration",
        "atomoxetine": "weight-based start then build to target per BNF",
        "guanfacine": "1mg od, increase by <=1mg/week per BNF",
    }.get(drug, "specialist titration")


# ---------------------------------------------------------------------------
# Build dataset
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Medication reference: corresponding data for the recommended drug
# ---------------------------------------------------------------------------
# Illustrative reference drawn from standard pharmacology / BNF-level guidance.
# `common_side_effects` is also used to flag conflicts with the patient's
# `avoid_side_effect`. Not a substitute for the SmPC/BNF.
MED_REFERENCE = {
    "methylphenidate": {
        "rx_drug_class": "stimulant_methylphenidate_class",
        "rx_mechanism": "dopamine_noradrenaline_reuptake_inhibitor",
        "rx_is_prodrug": False,
        "rx_controlled_schedule": "schedule_2_class_B",
        "rx_typical_duration": "IR ~3-4h; MR ~8-12h",
        "rx_common_side_effects": "appetite_suppression;insomnia;headache;raised_heart_rate;mood_lability;weight_loss",
        "rx_key_cautions": "cardiovascular disease; uncontrolled hypertension; psychosis/bipolar; monitor growth in children",
    },
    "lisdexamfetamine": {
        "rx_drug_class": "stimulant_amphetamine_class_prodrug",
        "rx_mechanism": "prodrug_of_dexamfetamine_catecholamine_release",
        "rx_is_prodrug": True,
        "rx_controlled_schedule": "schedule_2_class_B",
        "rx_typical_duration": "~13h once daily",
        "rx_common_side_effects": "appetite_suppression;weight_loss;insomnia;headache;raised_heart_rate;mood_lability",
        "rx_key_cautions": "cardiovascular disease; psychosis/bipolar; lower abuse liability than IR but still controlled",
    },
    "dexamfetamine": {
        "rx_drug_class": "stimulant_amphetamine_class",
        "rx_mechanism": "catecholamine_releaser_reuptake_inhibitor",
        "rx_is_prodrug": False,
        "rx_controlled_schedule": "schedule_2_class_B",
        "rx_typical_duration": "~4-6h short acting",
        "rx_common_side_effects": "appetite_suppression;weight_loss;insomnia;headache;raised_heart_rate;mood_lability",
        "rx_key_cautions": "cardiovascular disease; higher diversion potential than prodrug; psychosis/bipolar",
    },
    "atomoxetine": {
        "rx_drug_class": "non_stimulant_SNRI",
        "rx_mechanism": "selective_noradrenaline_reuptake_inhibitor",
        "rx_is_prodrug": False,
        "rx_controlled_schedule": "not_controlled",
        "rx_typical_duration": "full_day; full effect over several weeks",
        "rx_common_side_effects": "appetite_suppression;weight_loss;raised_heart_rate;headache;sedation",
        "rx_key_cautions": "hepatic impairment; cardiovascular; monitor for suicidal ideation in young people",
    },
    "guanfacine": {
        "rx_drug_class": "non_stimulant_alpha2A_agonist",
        "rx_mechanism": "selective_alpha_2A_adrenergic_agonist",
        "rx_is_prodrug": False,
        "rx_controlled_schedule": "not_controlled",
        "rx_typical_duration": "once daily prolonged release",
        "rx_common_side_effects": "sedation;headache",
        "rx_key_cautions": "hypotension; bradycardia; syncope; sedation; do not stop abruptly; monitor BP & pulse",
    },
    "none_screen_negative": {
        "rx_drug_class": "none", "rx_mechanism": "n/a", "rx_is_prodrug": False,
        "rx_controlled_schedule": "n/a", "rx_typical_duration": "n/a",
        "rx_common_side_effects": "n/a",
        "rx_key_cautions": "no pharmacotherapy — re-evaluate diagnosis",
    },
    "none_non_pharmacological": {
        "rx_drug_class": "non_pharmacological", "rx_mechanism": "parent_training_CBT_environmental",
        "rx_is_prodrug": False, "rx_controlled_schedule": "n/a", "rx_typical_duration": "n/a",
        "rx_common_side_effects": "n/a",
        "rx_key_cautions": "behavioural/educational support first-line for mild impairment",
    },
}


def medication_profile(drug, avoid_side_effect):
    """Return reference columns for the recommended drug + a conflict flag."""
    ref = dict(MED_REFERENCE[drug])
    se_set = set(ref["rx_common_side_effects"].split(";")) if ref["rx_common_side_effects"] != "n/a" else set()
    ref["rx_conflicts_with_avoided_se"] = (
        avoid_side_effect != "none_specified" and avoid_side_effect in se_set
    )
    return ref


def _flatten(p, label):
    row = {k: v for k, v in p.items() if k != "prior_trials"}
    row["prior_trials"] = " | ".join(
        f"{t['drug']}:{t['dose']}/{t['duration_weeks']}wk/benefit={t['benefit']}/ae={t['adverse_effect']}"
        for t in p["prior_trials"]) or "none"
    row.update(label)
    row.update(medication_profile(label["label_drug"], p["avoid_side_effect"]))
    return row


def main(n_patients=N_PATIENTS, out_path="/mnt/user-data/outputs/adhd_training_data.csv"):
    names = _build_names(n_patients)
    patients = [generate_patient(i + 1, names[i]) for i in range(n_patients)]
    rows = [_flatten(p, label_for(p)) for p in patients]

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} labelled training rows -> {out_path}\n")
    print("Impairment (ASRS-endpoint-derived):", dict(Counter(r["impairment"] for r in rows)))
    print("Label drug:", dict(Counter(r["label_drug"] for r in rows)))
    print("\nASRS endpoint count vs impairment (first 8 rows):")
    print(f"  {'pid':>3} {'name':<20} {'partA':>5} {'endpoints':>9} {'screen+':>7}  impairment   -> label_drug")
    for r in rows[:8]:
        print(f"  {r['patient_id']:>3} {r['name']:<20} {r['asrs_part_a_shaded']:>5} {r['asrs_positive_endpoints']:>9} "
              f"{str(r['asrs_screen_positive']):>7}  {r['impairment']:<11}  -> {r['label_drug']}")


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_PATIENTS
    path = sys.argv[2] if len(sys.argv) > 2 else "/mnt/user-data/outputs/adhd_training_data.csv"
    main(n, path)
