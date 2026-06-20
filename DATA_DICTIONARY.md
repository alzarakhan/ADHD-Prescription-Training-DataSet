# ADHD Medication-Selection Training Dataset — Data Dictionary

Synthetic, fully invented data. 500 rows, one per simulated patient. Intended as
**training data** for a supervised model that predicts a guideline-consistent
medication target. A model trained on this is decision *support* requiring
clinician oversight — not an autonomous prescriber.

## Features

| Column | Type | Meaning |
|---|---|---|
| `patient_id` | int | Row id |
| `name` | str | Synthetic patient name (invented; unique per row) |
| `age`, `age_band` | int / cat | Age; band = child (<13), adolescent (13–17), adult (18+) |
| `presentation` | cat | inattentive / hyperactive_impulsive / combined |
| `asrs_q1` … `asrs_q18` | int 0–4 | ASRS v1.1 item responses (Never=0 … Very Often=4) |
| `asrs_part_a_shaded` | int 0–6 | Part A items meeting their shaded-box threshold |
| `asrs_part_b_shaded` | int 0–12 | Part B items meeting their shaded-box threshold |
| `asrs_positive_endpoints` | int 0–18 | **Total** positive endpoints across all 18 items |
| `asrs_screen_positive` | bool | True when `asrs_part_a_shaded >= 4` (canonical ASRS v1.1 screen) |
| `impairment` | cat | Derived from ASRS only (see below) |
| `sleep`, `appetite`, `weight_kg`, `growth_concern` | mixed | Monitoring baselines |
| `pulse`, `bp`, `bp_sys`, `bp_dia`, `cv_history` | mixed | Cardiovascular baseline |
| `anxiety` … `epilepsy`, `bipolar_stabilised` | bool | Coexisting conditions |
| `substance_risk`, `diversion_risk` | cat | low / moderate / high |
| `current_meds`, `interaction_flag` | mixed | `interaction_flag` flags MAOI |
| `coverage_pref`, `swallow_difficulty`, `formulation_pref`, `schedule` | mixed | Practical fit |
| `avoid_side_effect` | cat | Side effect the patient most wants to avoid |
| `insurance`, `availability` | cat | Access constraints |
| `out_of_pocket_cost` | cat | Patient cost burden: low / moderate / high |
| `prior_trials` | str | `drug:dose/weeks/benefit/adverse` entries, `\|`-separated |

## Labels (targets)

| Column | Meaning |
|---|---|
| `label_drug` | Target drug, or `none_screen_negative` / `none_non_pharmacological` |
| `label_line` | first / second / third line, or no-pharmacotherapy reason |
| `label_formulation` | Target formulation |
| `label_starting_point` | Illustrative starting approach (per BNF/guideline) |
| `label_safety_actions` | Baseline-review actions that gated the choice |
| `label_rationale` | Human-readable reason trace (useful for audit / explainability) |

## Recommended-medication reference (`rx_*`)

Corresponding data for the drug named in `label_drug`. For the two no-medication
labels these are `n/a` / `none`. Illustrative, BNF-level; not a substitute for the SmPC.

| Column | Meaning |
|---|---|
| `rx_drug_class` | e.g. stimulant_methylphenidate_class, non_stimulant_SNRI, non_stimulant_alpha2A_agonist |
| `rx_mechanism` | Mechanism of action |
| `rx_is_prodrug` | bool (only lisdexamfetamine = True) |
| `rx_controlled_schedule` | UK controlled-drug status (stimulants = schedule_2_class_B; non-stimulants = not_controlled) |
| `rx_typical_duration` | Approx duration of action / coverage |
| `rx_common_side_effects` | `;`-separated common effects |
| `rx_key_cautions` | Key cautions/contraindications |
| `rx_conflicts_with_avoided_se` | bool — True when the recommended drug commonly causes the patient's `avoid_side_effect` |

`rx_conflicts_with_avoided_se` is a deliberate signal: the guideline-first labeller
does not override the pathway for patient side-effect preference, so this flag marks
rows where the guideline pick clashes with what the patient wanted to avoid — a candidate
trade-off for a more nuanced model to weigh.

## ASRS v1.1 scoring (how impairment is derived)

Item is a **positive endpoint** when its response meets the item-specific
shaded-box threshold:

- "Sometimes+" (≥2): items 1, 2, 3, 9, 12, 16, 18
- "Often+" (≥3): items 4, 5, 6, 7, 8, 10, 11, 13, 14, 15, 17

Then:

1. **Screen gate** — `asrs_part_a_shaded >= 4` ⇒ screen positive (the canonical
   WHO/Harvard rule). If not positive ⇒ `impairment = subthreshold`, regardless of
   Part B. (So a high *total* endpoint count can still be subthreshold if Part A < 4.)
2. **Severity bin** (positive screens) by total positive endpoints:
   - ≤ 8 ⇒ mild
   - 9–12 ⇒ moderate
   - ≥ 13 ⇒ severe

## Labelling logic (NICE NG87 + baseline safety)

- subthreshold ⇒ no pharmacotherapy, reassess.
- mild ⇒ non-pharmacological first-line (NICE reserves medication for moderate/severe).
- moderate/severe ⇒ enter the pathway, after safety gating:
  - CV (arrhythmia/structural defect, or BP ≥140/90, or pulse ≥100), unstable
    mood/psychosis, or MAOI ⇒ stimulant gated → non-stimulant pending clearance.
  - High diversion/substance risk ⇒ prefer prodrug (lisdexamfetamine) or non-stimulant.
  - Children/adolescents: methylphenidate → lisdexamfetamine → atomoxetine/guanfacine.
  - Adults: methylphenidate **or** lisdexamfetamine first-line, then switch, then atomoxetine.

## Caveats

- The ASRS v1.1 is validated for **adults**. For under-18s a child instrument
  (Vanderbilt, Conners, SNAP-IV) would be used in practice; ASRS values for minors
  here exist only to keep one uniform synthetic schema. Swap the scoring block if you
  need age-appropriate instruments.
- NG87 is the England/Wales pathway. For a US target, re-encode the labeller (AAP /
  adult US conventions) — the feature schema stays the same.
- Class balance is tunable via the `betavariate` severity parameter and the endpoint bins.
