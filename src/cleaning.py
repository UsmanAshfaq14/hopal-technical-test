"""Task 1: clean the raw ED journal into a pm4py event log.

Run with: .venv\\Scripts\\python.exe -m src.cleaning
"""
import json
from pathlib import Path

import pandas as pd
import pm4py
from scipy.stats import chi2_contingency

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "urgences_journal.csv"
OUT_DIR = PROJECT_ROOT / "outputs"
CLEAN_LOG_PATH = OUT_DIR / "cleaned_log.csv"

CASE, ACT, TS, RES, CCMU = "sejour_id", "activite", "horodatage", "ressource", "ccmu"
KEY = [CASE, ACT, TS]

ACTIVITY_MAP = {
    "Tri IAO ": "Tri IAO", "tri iao": "Tri IAO", "TRI_IAO": "Tri IAO", "Triage": "Tri IAO",
    "Consult. médicale": "Consultation médicale", "Consultation medicale": "Consultation médicale",
    "IMAGERIE": "Imagerie", "imagerie": "Imagerie", "Radiologie": "Imagerie",
    "Bio": "Biologie", "Prélèvement biologie": "Biologie",
}
START_ACTIVITY = "Enregistrement accueil"
EXAM_ACTIVITIES = ["Imagerie", "Biologie", "Avis spécialiste"]
END_ACTIVITIES = ["Sortie domicile", "Hospitalisation", "Transfert autre établissement", "Départ sans avis"]
CANONICAL_ACTIVITIES = {
    START_ACTIVITY, "Tri IAO", "Attente box", "Consultation médicale", "Biologie", "Imagerie",
    "Avis spécialiste", "Réévaluation médicale", *END_ACTIVITIES,
}
TEST_ACTIVITY, TEST_RESOURCE = "TEST_SYSTEME", "ADMIN_SIH"
TS_FORMATS = ["%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M"]

# RADIO_2 clock is about 60 min late on these days (see radiology_delay_by_day and
# estimate_radio2_offset). RADIO_1 is fine.
RADIO2_RESOURCE = "RADIO_2"
RADIO2_WINDOW = (pd.Timestamp("2026-01-20 00:00"), pd.Timestamp("2026-01-23 00:00"))
RADIO2_SHIFT = pd.Timedelta(minutes=60)
# high-median days outside the window, then the window days for comparison
SENSITIVITY_DAYS = ["2026-01-07", "2026-01-15", "2026-01-19", "2026-01-23", "2026-01-27",
                    "2026-01-20", "2026-01-21", "2026-01-22"]

UNKNOWN_RESOURCE = "INCONNU"
PM4PY_COLUMNS = {CASE: "case:concept:name", ACT: "concept:name", TS: "time:timestamp",
                 RES: "org:resource", CCMU: "case:ccmu"}


def load_raw(path=RAW_PATH):
    raw = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False, encoding="utf-8")
    return raw.replace("", pd.NA)


# Each step returns (df, info) so the effect of every anomaly can be counted.

def strip_case_ids(df):
    stripped = df[CASE].str.strip()
    modified = int((stripped != df[CASE]).sum())
    return df.assign(**{CASE: stripped}), {"rows_modified": modified}


def normalise_activities(df):
    mapped = df[ACT].replace(ACTIVITY_MAP)
    unexpected = set(mapped) - CANONICAL_ACTIVITIES - {TEST_ACTIVITY}
    assert not unexpected, f"unmapped activity labels: {unexpected}"
    return df.assign(**{ACT: mapped}), {"rows_modified": int((mapped != df[ACT]).sum())}


def remove_test_events(df):
    is_test = (df[ACT] == TEST_ACTIVITY) & (df[RES] == TEST_RESOURCE)
    assert (df[ACT] == TEST_ACTIVITY).sum() == is_test.sum(), "TEST_SYSTEME with another resource"
    return df[~is_test], {"rows_removed": int(is_test.sum())}


def parse_timestamps(df):
    fmt1 = pd.to_datetime(df[TS], format=TS_FORMATS[0], errors="coerce")
    fmt2 = pd.to_datetime(df[TS], format=TS_FORMATS[1], errors="coerce")
    unparsed = df[TS].notna() & fmt1.isna() & fmt2.isna()
    if unparsed.any():
        raise ValueError(f"unknown timestamp format: {df.loc[unparsed, TS].unique()[:5]}")
    info = {"format_iso": int(fmt1.notna().sum()), "format_dmy": int(fmt2.notna().sum()),
            "empty": int(df[TS].isna().sum()), "rows_modified": int(fmt2.notna().sum())}
    return df.assign(**{TS: fmt1.fillna(fmt2)}), info


def remove_duplicates(df, raw_df):
    # keep the most complete row of each (case, activity, timestamp) group
    completeness = df[[RES, CCMU]].notna().sum(axis=1)
    ordered = df.loc[completeness.sort_values(ascending=False, kind="stable").index]
    is_dup = ordered.duplicated(KEY, keep="first")
    # groups whose rows disagree on a non-missing value (should be 0)
    conflicts = int((ordered.groupby(KEY, dropna=False)[[RES, CCMU]].nunique() > 1).any(axis=1).sum())
    exact = int(raw_df.loc[df.index].duplicated().sum())
    removed = int(is_dup.sum())
    info = {"rows_removed": removed, "exact_raw_duplicates": exact,
            "near_duplicates": removed - exact, "conflicting_groups": conflicts}
    return ordered[~is_dup].sort_index(), info


def drop_cases_with_missing_timestamp(df):
    # drop the whole case, dropping only the event would leave an incomplete trace
    missing = df[df[TS].isna()]
    bad_cases = set(missing[CASE])
    info = {"rows_removed": int(df[CASE].isin(bad_cases).sum()), "cases_removed": len(bad_cases),
            "events_without_timestamp": len(missing),
            "missing_start_event": int((missing[ACT] == START_ACTIVITY).sum()),
            "missing_end_event": int(missing[ACT].isin(END_ACTIVITIES).sum()),
            "bias_check": dropped_vs_kept_bias(df, bad_cases),
            "missing_profile": missing_timestamp_profile(df, bad_cases)}
    return df[~df[CASE].isin(bad_cases)], info


def missing_timestamp_profile(df, bad_cases):
    # if events go missing at random with rate p, a trace of n events is dropped with prob 1-(1-p)^n
    p = df[TS].isna().mean()
    by_activity = df.groupby(ACT)[TS].apply(lambda s: s.isna().mean())
    per_case = df.groupby(CASE).agg(n=(ACT, "size"), hosp=(ACT, lambda a: "Hospitalisation" in set(a)))
    per_case["dropped"] = per_case.index.isin(bad_cases)
    by_length = per_case.groupby("n")["dropped"].agg(cases="size", observed="mean")
    by_length["expected"] = 1 - (1 - p) ** by_length.index
    kept = per_case[~per_case["dropped"]]
    return {"event_missing_rate": round(float(p), 4),
            "missing_rate_by_activity": by_activity.round(4).to_dict(),
            "drop_rate_by_trace_length": by_length.round(3).reset_index().to_dict("records"),
            "bonferroni_threshold": 0.05 / 2,  # 2 tests: ccmu and end activity
            "hospitalisation_share_all": round(float(per_case["hosp"].mean()), 4),
            "hospitalisation_share_kept": round(float(kept["hosp"].mean()), 4)}


def dropped_vs_kept_bias(df, bad_cases):
    per_case = df.groupby(CASE).agg(
        ccmu=(CCMU, "first"),  # first() skips NA
        end=(ACT, lambda a: next((x for x in a if x in END_ACTIVITIES), "none")))
    per_case["group"] = per_case.index.isin(bad_cases)
    per_case["group"] = per_case["group"].map({True: "dropped", False: "kept"})
    result = {}
    for col in ["ccmu", "end"]:
        table = pd.crosstab(per_case[col], per_case["group"])
        result[col] = {"crosstab": table.to_dict(), "p_value": float(chi2_contingency(table).pvalue)}
    return result


def fix_radio2_clock(df):
    in_window = ((df[RES] == RADIO2_RESOURCE) & (df[TS] >= RADIO2_WINDOW[0])
                 & (df[TS] < RADIO2_WINDOW[1]))
    fixed = df.copy()
    fixed.loc[in_window, TS] -= RADIO2_SHIFT
    return fixed, {"rows_modified": int(in_window.sum()),
                   "cases_affected": int(df.loc[in_window, CASE].nunique())}


def impute_resources(df):
    # only activities that are always done by one resource get a real value
    mapping = single_resource_activities(df)
    deterministic = df[RES].isna() & df[ACT].isin(mapping)
    unknown = df[RES].isna() & ~df[ACT].isin(mapping)
    filled = df[RES].fillna(df[ACT].map(mapping)).fillna(UNKNOWN_RESOURCE)
    return df.assign(**{RES: filled}), {"rows_modified": int(deterministic.sum() + unknown.sum()),
                                        "deterministic": int(deterministic.sum()),
                                        "unknown": int(unknown.sum()), "mapping": mapping}


def single_resource_activities(df):
    n_resources = df.dropna(subset=[RES]).groupby(ACT)[RES].agg(["nunique", "first"])
    return n_resources.loc[n_resources["nunique"] == 1, "first"].to_dict()


def fill_ccmu(df):
    # ccmu is a case attribute, copy it from the other rows of the case
    per_case = df.groupby(CASE)[CCMU].nunique()
    assert (per_case > 1).sum() == 0, "ccmu varies within a case"
    assert (per_case == 0).sum() == 0, "a case has no ccmu at all"
    filled = df.groupby(CASE)[CCMU].transform("first")
    return df.assign(**{CCMU: filled.astype(int)}), {"rows_modified": int(df[CCMU].isna().sum())}


def to_pm4py_format(df):
    out = df.rename(columns=PM4PY_COLUMNS)[list(PM4PY_COLUMNS.values())]
    out = out.sort_values(["case:concept:name", "time:timestamp"], kind="stable")
    return out.reset_index(drop=True), {"rows_modified": 0}


def clean_log(raw_df, fix_radio2=True):
    """Returns (log, infos per step, waterfall, log just before the RADIO_2 fix)."""
    steps = [("strip_case_ids", strip_case_ids),
             ("normalise_activities", normalise_activities),
             ("remove_test_events", remove_test_events),
             ("parse_timestamps", parse_timestamps),
             ("remove_duplicates", lambda d: remove_duplicates(d, raw_df)),
             ("drop_cases_with_missing_timestamp", drop_cases_with_missing_timestamp),
             ("fix_radio2_clock", fix_radio2_clock),
             ("impute_resources", impute_resources),
             ("fill_ccmu", fill_ccmu),
             ("to_pm4py_format", to_pm4py_format)]
    if not fix_radio2:
        steps = [s for s in steps if s[0] != "fix_radio2_clock"]
    df, infos = raw_df, {}
    waterfall = [{"step": "raw", "rows": len(raw_df), "cases": raw_df[CASE].nunique(), "rows_modified": 0}]
    for name, step in steps:
        if name == "fix_radio2_clock":
            before_fix = df
        df, infos[name] = step(df)
        case_col = CASE if CASE in df.columns else PM4PY_COLUMNS[CASE]  # renamed in the last step
        waterfall.append({"step": name, "rows": len(df), "cases": df[case_col].nunique(),
                          "rows_modified": infos[name].get("rows_modified", 0)})
    return df, infos, pd.DataFrame(waterfall), (before_fix if fix_radio2 else None)


def order_violations(df, case=CASE, act=ACT, ts=TS):
    # (i) event after the end activity, (ii) Imagerie after Réévaluation,
    # (iii) exam before the consultation (catches a shift applied where it shouldn't be)
    df = df.sort_values([case, ts], kind="stable")
    position = df.groupby(case).cumcount()
    last_position = df.groupby(case)[act].transform("size") - 1
    after_end = set(df[df[act].isin(END_ACTIVITIES) & (position < last_position)][case])
    first_reeval = df[df[act] == "Réévaluation médicale"].groupby(case)[ts].min()
    last_imaging = df[df[act] == "Imagerie"].groupby(case)[ts].max()
    both = first_reeval.index.intersection(last_imaging.index)
    imaging_late = set(both[last_imaging[both] > first_reeval[both]])
    first_consult = df[df[act] == "Consultation médicale"].groupby(case)[ts].min()
    first_exam = df[df[act].isin(EXAM_ACTIVITIES)].groupby(case)[ts].min()
    both = first_consult.index.intersection(first_exam.index)
    exam_early = set(both[first_exam[both] < first_consult[both]])
    return {"after_end": after_end, "imaging_after_reeval": imaging_late,
            "exam_before_consult": exam_early, "any": after_end | imaging_late | exam_early}


def radio2_shift_sensitivity(before_fix, days):
    # shift RADIO_2 on one day at a time and count the violations it creates
    rows = []
    for day in days:
        day = pd.Timestamp(day)
        on_day = ((before_fix[RES] == RADIO2_RESOURCE) & (before_fix[TS] >= day)
                  & (before_fix[TS] < day + pd.Timedelta(days=1)))
        shifted = before_fix.copy()
        shifted.loc[on_day, TS] -= RADIO2_SHIFT
        v = order_violations(shifted)
        rows.append({"day": day.date(), "radio2_events": int(on_day.sum()),
                     "exam_before_consult": len(v["exam_before_consult"]), "any_violation": len(v["any"])})
    return pd.DataFrame(rows)


def directly_follows(df, case=CASE, act=ACT, ts=TS):
    df = df.sort_values([case, ts], kind="stable")
    nxt = df.groupby(case)[act].shift(-1)
    return pd.DataFrame({case: df[case], "a": df[act], "b": nxt}).dropna()


def radiology_delay_by_day(df):
    # median minutes from the consultation to each imaging exam, per day and workstation
    consult = df[df[ACT] == "Consultation médicale"].groupby(CASE)[TS].min()
    imaging = df[(df[ACT] == "Imagerie") & df[RES].notna()].copy()
    imaging["delay_min"] = (imaging[TS] - imaging[CASE].map(consult)).dt.total_seconds() / 60
    imaging["day"] = imaging[TS].dt.date
    return imaging.pivot_table(index="day", columns=RES, values="delay_min", aggfunc="median")


def estimate_radio2_offset(df):
    # median delay inside the window minus outside, RADIO_1 as a control
    consult = df[df[ACT] == "Consultation médicale"].groupby(CASE)[TS].min()
    imaging = df[df[ACT] == "Imagerie"].copy()
    imaging["delay_min"] = (imaging[TS] - imaging[CASE].map(consult)).dt.total_seconds() / 60
    inside = (imaging[TS] >= RADIO2_WINDOW[0]) & (imaging[TS] < RADIO2_WINDOW[1])
    result = {}
    for res in ["RADIO_1", RADIO2_RESOURCE]:
        own = imaging[RES] == res
        result[res] = float(imaging.loc[own & inside, "delay_min"].median()
                            - imaging.loc[own & ~inside, "delay_min"].median())
    return result


def radio2_report(before_fix):
    after_fix = fix_radio2_clock(before_fix)[0]
    before = order_violations(before_fix)
    after = order_violations(after_fix)
    in_window = ((before_fix[RES] == RADIO2_RESOURCE) & (before_fix[TS] >= RADIO2_WINDOW[0])
                 & (before_fix[TS] < RADIO2_WINDOW[1]))
    radio2_cases = set(before_fix.loc[in_window, CASE])
    edges_before = directly_follows(before_fix).value_counts(["a", "b"])
    cr_edge = ("Consultation médicale", "Réévaluation médicale")
    df_after = directly_follows(after_fix)
    cr = df_after[(df_after["a"] == cr_edge[0]) & (df_after["b"] == cr_edge[1])]
    cr_cases = after_fix[after_fix[CASE].isin(cr[CASE])]
    late_imaging = before_fix[before_fix[CASE].isin(before["imaging_after_reeval"])
                              & (before_fix[ACT] == "Imagerie")]
    return {
        "violating_cases_before": len(before["any"]), "violating_cases_after": len(after["any"]),
        "after_end_before": len(before["after_end"]),
        "imaging_after_reeval_before": len(before["imaging_after_reeval"]),
        "exam_before_consult_before": len(before["exam_before_consult"]),
        "exam_before_consult_after": len(after["exam_before_consult"]),
        "all_violations_involve_radio2_window": before["any"] <= radio2_cases,
        "violating_imaging_span": [str(late_imaging[TS].min()), str(late_imaging[TS].max())],
        "violating_imaging_resources": late_imaging[RES].value_counts().to_dict(),
        "sensitivity": radio2_shift_sensitivity(before_fix, SENSITIVITY_DAYS).to_dict("records"),
        "suspicious_edges_before": {f"{a} -> {b}": int(edges_before.get((a, b), 0)) for a, b in [
            ("Sortie domicile", "Imagerie"), ("Réévaluation médicale", "Imagerie"),
            ("Imagerie", "Hospitalisation")]},
        "consult_to_reeval_edges_before": int(edges_before.get(cr_edge, 0)),
        "consult_to_reeval_edges_after": len(cr),
        "consult_to_reeval_cases_with_exam": int(cr_cases[cr_cases[ACT].isin(["Biologie", "Imagerie"])][CASE].nunique()),
        "estimated_offset_min": estimate_radio2_offset(before_fix),
    }


def validate_clean_log(log):
    case, act, ts = "case:concept:name", "concept:name", "time:timestamp"
    first = log.groupby(case)[act].first()
    last = log.groupby(case)[act].last()
    n_end = log[log[act].isin(END_ACTIVITIES)].groupby(case).size().reindex(first.index, fill_value=0)
    return {
        "missing_values": int(log.isna().sum().sum()),
        "duplicate_events": int(log.duplicated([case, act, ts]).sum()),
        "tied_timestamps_in_case": int(log.duplicated([case, ts]).sum()),
        "cases_not_starting_with_accueil": int((first != START_ACTIVITY).sum()),
        "cases_without_exactly_one_end_last": int(((n_end != 1) | ~last.isin(END_ACTIVITIES)).sum()),
        "cases_with_order_violations": len(order_violations(log, case, act, ts)["any"]),
    }


def describe_log(log):
    case, act, ts = "case:concept:name", "concept:name", "time:timestamp"
    per_case = log.groupby(case).agg(n=(act, "size"), start=(ts, "min"), end=(ts, "max"),
                                     ccmu=("case:ccmu", "first"), outcome=(act, "last"))
    los_h = (per_case["end"] - per_case["start"]).dt.total_seconds() / 3600  # length of stay
    return {
        "cases": int(len(per_case)), "events": int(len(log)), "activities": int(log[act].nunique()),
        "variants": len(pm4py.get_variants(log, activity_key=act, case_id_key=case, timestamp_key=ts)),
        "events_per_case": {"min": int(per_case["n"].min()), "median": float(per_case["n"].median()),
                            "max": int(per_case["n"].max())},
        "length_of_stay_h": {"median": round(float(los_h.median()), 2), "mean": round(float(los_h.mean()), 2),
                             "q1": round(float(los_h.quantile(0.25)), 2), "q3": round(float(los_h.quantile(0.75)), 2),
                             "max": round(float(los_h.max()), 2)},
        "median_los_h_by_ccmu": {int(k): round(float(v), 2)
                                 for k, v in los_h.groupby(per_case["ccmu"]).median().items()},
        "end_activities": per_case["outcome"].value_counts().to_dict(),
    }


def build_anomaly_table(raw, infos, final_rows):
    # counts are on the raw file, after ID/label normalisation where the rule needs it
    norm = normalise_activities(strip_case_ids(raw)[0])[0]
    patient = norm[norm[ACT] != TEST_ACTIVITY]
    ts = parse_timestamps(patient)[0]
    radio2 = ((ts[RES] == RADIO2_RESOURCE) & (ts[TS] >= RADIO2_WINDOW[0]) & (ts[TS] < RADIO2_WINDOW[1]))
    mapping = infos["impute_resources"]["mapping"]
    no_res = patient[RES].isna()
    det, unk = no_res & patient[ACT].isin(mapping), no_res & ~patient[ACT].isin(mapping)
    dup, drop = infos["remove_duplicates"], infos["drop_cases_with_missing_timestamp"]

    rows = [
        ("trailing space in sejour_id", "id != id.strip()", raw[CASE] != raw[CASE].str.strip(),
         "correct", 0, "same stay written two ways; strip() merges 2,040 IDs into 2,000"),
        ("activity label variants", "label in ACTIVITY_MAP", raw[ACT].isin(ACTIVITY_MAP),
         "correct", 0, "case/spelling/synonym variants of the 12 canonical activities"),
        ("test events", "activite == TEST_SYSTEME and ressource == ADMIN_SIH", norm[ACT] == TEST_ACTIVITY,
         "delete", infos["remove_test_events"]["rows_removed"], "system test rows, not patient events"),
        ("day-first timestamp format", "matches %d/%m/%Y %H:%M", pd.to_datetime(raw[TS], format=TS_FORMATS[1], errors="coerce").notna(),
         "correct", 0, "unambiguous second format (minute precision); parsed explicitly"),
        ("exact duplicate rows", "identical raw row (patient events)", raw.duplicated() & (norm[ACT] != TEST_ACTIVITY),
         "delete", dup["exact_raw_duplicates"], "same event recorded twice"),
        ("near-duplicate rows", "same (case, activity, timestamp), rows differ", None,
         "delete", dup["near_duplicates"], "same event; the most complete row is kept"),
        ("missing timestamp", "horodatage empty", patient[TS].isna(),
         "delete", drop["rows_removed"], "whole case dropped: event order cannot be known"),
        ("RADIO_2 clock offset", "RADIO_2 event inside RADIO2_WINDOW", radio2,
         "correct", 0, "clock ~60 min late; shifted back by RADIO2_SHIFT"),
        ("missing resource (deterministic)", "activity has a single known resource", det,
         "correct", 0, "only one resource ever performs this activity"),
        ("missing resource (unknown)", "activity has several resources", unk,
         "keep", 0, f"filled with {UNKNOWN_RESOURCE}; not needed for control-flow discovery"),
        ("missing ccmu", "ccmu empty, patient rows (the 13 TEST rows also lack ccmu)", patient[CCMU].isna(),
         "correct", 0, "ccmu is constant within a case; copied from the case"),
    ]
    table = []
    for name, rule, mask, treatment, removed, reason in rows:
        if mask is None:  # near-duplicates are only known inside the pipeline
            affected, cases = dup["near_duplicates"], None
        else:
            affected = int(mask.sum())
            cases = int(norm.loc[mask.reindex(norm.index, fill_value=False), CASE].nunique())
        table.append({"anomaly": name, "detection_rule": rule, "rows_affected_raw": affected,
                      "cases_affected": cases, "treatment": treatment, "rows_removed": removed,
                      "reason": reason})
    table = pd.DataFrame(table).astype({"cases_affected": "Int64"})
    reconciliation = {"raw_rows": len(raw), "rows_removed_total": int(table["rows_removed"].sum()),
                      "expected_final_rows": len(raw) - int(table["rows_removed"].sum()),
                      "actual_final_rows": final_rows}
    return table, reconciliation


def main():
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 60)
    raw = load_raw()
    log, infos, waterfall, before_fix = clean_log(raw)
    log_no_fix = clean_log(raw, fix_radio2=False)[0]
    anomalies, reconciliation = build_anomaly_table(raw, infos, len(log))
    radio2 = radio2_report(before_fix)
    checks = validate_clean_log(log)
    stats = {"before_radio2_fix": describe_log(log_no_fix), "after_radio2_fix": describe_log(log)}

    print("\n== Anomaly table ==\n", anomalies.drop(columns="reason").to_string(index=False))
    print("\n== Waterfall ==\n", waterfall.to_string(index=False))
    print("\n== Reconciliation ==\n", reconciliation)
    print("\n== Duplicates ==\n", infos["remove_duplicates"])
    drop = infos["drop_cases_with_missing_timestamp"]
    print("\n== Missing timestamps ==\n",
          {k: v for k, v in drop.items() if k not in ("bias_check", "missing_profile")})
    for col, res in drop["bias_check"].items():
        print(f"bias check on {col}: p = {res['p_value']:.3f}\n", pd.DataFrame(res["crosstab"]))
    print("missing-timestamp profile:\n", json.dumps(drop["missing_profile"], indent=1, ensure_ascii=False))
    print("\n== Resource imputation ==\n", infos["impute_resources"])
    print("\n== RADIO_2: median Consultation->Imagerie delay (min) per day ==\n",
          radiology_delay_by_day(before_fix).round(0).to_string())
    print("\n== RADIO_2 report ==\n", json.dumps(radio2, indent=2, ensure_ascii=False, default=str))
    print("\n== Validation checks (all should be 0) ==\n", checks)
    print("\n== Statistics ==\n", json.dumps(stats, indent=2, ensure_ascii=False))

    OUT_DIR.mkdir(exist_ok=True)
    # "\n" line endings so the outputs are identical on every OS
    log.to_csv(CLEAN_LOG_PATH, index=False, lineterminator="\n")
    pm4py.write_xes(log, str(OUT_DIR / "cleaned_log.xes"), case_id_key="case:concept:name")
    anomalies.to_csv(OUT_DIR / "anomaly_report.csv", index=False, lineterminator="\n")
    waterfall.to_csv(OUT_DIR / "cleaning_steps.csv", index=False, lineterminator="\n")
    summary = {"reconciliation": reconciliation, "checks": checks, "statistics": stats,
               "radio2": radio2, "duplicates": infos["remove_duplicates"],
               "missing_timestamps": drop, "resource_imputation": infos["impute_resources"]}
    with open(OUT_DIR / "log_stats.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nOutputs written to {OUT_DIR}")


def load_clean_log():
    # shared by the notebook, the app and the benchmark
    if not CLEAN_LOG_PATH.exists():
        main()
    log = pd.read_csv(CLEAN_LOG_PATH, dtype={"case:concept:name": str, "concept:name": str,
                                             "org:resource": str})
    log["time:timestamp"] = pd.to_datetime(log["time:timestamp"], format="%Y-%m-%d %H:%M:%S")
    log["case:ccmu"] = log["case:ccmu"].astype(int)
    return log


if __name__ == "__main__":
    main()
