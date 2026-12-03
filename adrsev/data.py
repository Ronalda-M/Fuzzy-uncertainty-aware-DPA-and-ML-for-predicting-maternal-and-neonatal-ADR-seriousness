"""Loading, cleaning, outcome-code parsing, label derivation, pseudo-report grouping, audit."""
from __future__ import annotations

import re
import logging
import numpy as np
import pandas as pd

log = logging.getLogger("adrsev")

CODES = ["DE", "LT", "HO", "DS", "CA", "RI", "OT", "NS"]
CODE_PATTERNS = {
    "DE": r"\bdied\b|\bdeath\b|\bfatal\b|\bde\b",
    "LT": r"life[\s_-]*threat|\blt\b",
    "HO": r"hospital|\bho\b",
    "DS": r"disab|\bds\b",
    "CA": r"congenital|\bca\b",
    "RI": r"required[\s_-]*intervention|\bintervention\b|\bri\b",
    "OT": r"(?<![a-z])other|\bot\b",
    "NS": r"non[\s_-]*serious",
}
MISSING_TOKENS = {"", "nan", "none", "null", "not specified", "not specifed", "unknown", "na", "n/a"}


# --------------------------------------------------------------------------- loading
def _clean_str(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.mask(s.str.lower().isin(MISSING_TOKENS))


def load(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    df = pd.read_csv(d["path"], low_memory=False)
    log.info("Loaded %s rows x %s cols from %s", f"{len(df):,}", df.shape[1], d["path"])
    for c in [d["drug_col"], d["adr_col"], d["reason_col"], d["outcome_text_col"], d["sex_col"],
              d["age_raw_col"], d["weight_raw_col"]]:
        if c in df:
            df[c] = _clean_str(df[c])
    for c in [d["age_days_col"], d["weight_kg_col"]]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df[d["drug_col"]].notna() & df[d["adr_col"]].notna()].reset_index(drop=True)
    df[d["drug_col"]] = df[d["drug_col"]].str.upper()
    df[d["adr_col"]] = df[d["adr_col"]].str.title()
    return df


# --------------------------------------------------------------------------- outcome codes
def _detect_flag_columns(df: pd.DataFrame, explicit: dict) -> dict:
    if explicit:
        return {k: v for k, v in explicit.items() if v in df}
    found = {}
    cand = [c for c in df.columns if c.lower().startswith("outcome_")]
    for code, pat in CODE_PATTERNS.items():
        hits = [c for c in cand if re.search(pat, c.lower().replace("outcome_", " "))]
        if len(hits) == 1:
            found[code] = hits[0]
    return found


def outcome_code_matrix(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Boolean DataFrame (rows x 7 FAERS codes). Uses flag columns if all 7 are found,
    otherwise parses the free-text outcome field. Reports agreement when both exist."""
    d = cfg["data"]
    flags = _detect_flag_columns(df, d.get("outcome_flag_columns") or {})
    text = df[d["outcome_text_col"]].fillna("").str.lower() if d["outcome_text_col"] in df else None
    from_text = None
    if text is not None:
        from_text = pd.DataFrame({c: text.str.contains(p, regex=True) for c, p in CODE_PATTERNS.items()})
    if len(flags) == len(CODES):
        m = pd.DataFrame({c: pd.to_numeric(df[flags[c]], errors="coerce").fillna(0).astype(int) > 0 for c in CODES})
        log.info("Outcome codes taken from flag columns: %s", flags)
        if from_text is not None:
            agree = (m.values == from_text.values).all(axis=1).mean()
            log.info("Flag-vs-text outcome agreement: %.2f%% of rows", 100 * agree)
        return m
    if from_text is None:
        raise ValueError("Neither the 7 outcome flag columns nor an outcome text column could be found.")
    log.info("Outcome codes parsed from text column '%s' (flag columns found: %s)", d["outcome_text_col"], flags)
    return from_text


def derive_tiers(codes: pd.DataFrame, scheme: dict) -> pd.Series:
    """Tier = max tier over the outcome codes present (hierarchical assignment). NaN if none."""
    tiers = np.full(len(codes), -1, dtype=int)
    for code, t in scheme.items():
        if code not in codes:
            continue
        tiers = np.where(codes[code].values & (t > tiers), t, tiers)
    s = pd.Series(tiers, index=codes.index, dtype="float")
    return s.mask(s < 0)


def task_targets(tier: pd.Series, cfg: dict) -> dict:
    """Return {task_name: (y (int ndarray), class_names)} for the configured tasks."""
    out = {}
    lab = cfg["labels"]
    for name, spec in lab["tasks"].items():
        if spec["type"] == "binary":
            y = (tier >= spec["positive_min_tier"]).astype(int).values
            out[name] = (y, ["Negative", "Positive"])
        else:
            merge = {int(k): int(v) for k, v in spec["merge"].items()}
            y = tier.astype(int).map(merge).values
            out[name] = (y, spec["class_names"])
    if lab.get("include_legacy_5class"):
        out["legacy5"] = (tier.astype(int).values, [lab["tier_names"][i] for i in range(5)])
    return out


# --------------------------------------------------------------------------- grouping
def reconstruct_groups(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Pseudo report IDs for an expanded file without Case IDs (see config `groups`).

    1. A new block starts whenever any key column changes between consecutive rows
       (the expanded file is written report by report).
    2. Optionally (split_on_pair_repeat) a block is also cut when an identical (drug, adr)
       pair re-appears. OFF by default: on the real file this rule wrongly splits reports
       whose drug list contains the same normalised ingredient twice.
    3. Blocks with an identical signature (key columns + set of drug-ADR pairs) are merged,
       so duplicate submissions of one report can never fall in different folds.
    Any over-merging is conservative (it can only reduce leakage).
    """
    d, g = cfg["data"], cfg["groups"]
    keys = [c for c in g["key_cols"] if c in df]
    k = df[keys].astype("string").fillna("<NA>")
    changed = np.zeros(len(df), dtype=bool)
    changed[0] = True
    for c in keys:
        v = k[c].to_numpy(object)
        changed[1:] |= v[1:] != v[:-1]
    drug = df[d["drug_col"]].to_numpy(object)
    adr = df[d["adr_col"]].to_numpy(object)
    if g.get("split_on_pair_repeat", False):
        gid = np.empty(len(df), dtype=np.int64)
        cur, seen = -1, set()
        for i in range(len(df)):
            pair = (drug[i], adr[i])
            if changed[i] or pair in seen:
                cur += 1
                seen = set()
            seen.add(pair)
            gid[i] = cur
    else:
        gid = np.cumsum(changed) - 1
    n_blocks = int(gid.max() + 1)
    if g.get("merge_identical_reports", True):
        pairs = pd.Series(pd.Series(drug).astype(str) + "\t" + pd.Series(adr).astype(str))
        kv = k.astype(str).agg("\x1f".join, axis=1)
        sig = (pd.DataFrame({"g": gid, "p": pairs, "k": kv}).drop_duplicates(["g", "p"])
               .sort_values(["g", "p"]).groupby("g")
               .agg(k=("k", "first"), p=("p", lambda x: hash("\n".join(x)))))
        sig_id = pd.factorize(sig["k"] + "|" + sig["p"].astype(str))[0]
        gid = sig_id[gid]
    n = int(gid.max() + 1)
    exp = g.get("expected_reports")
    log.info("Pseudo-reports: %s contiguous blocks -> %s after merging identical reports (expected ~%s). "
             "Median pairs/report = %.0f", f"{n_blocks:,}", f"{n:,}", f"{exp:,}" if exp else "n/a",
             np.median(np.bincount(gid)))
    return gid


def dedupe_within_report(df: pd.DataFrame, gid: np.ndarray, cfg: dict):
    """Drop rows that repeat a (report, drug, ADR) already present. Returns (df, gid, n_dropped)."""
    d = cfg["data"]
    dup = pd.DataFrame({"g": gid, "d": df[d["drug_col"]].values, "a": df[d["adr_col"]].values}).duplicated().values
    return df[~dup].reset_index(drop=True), gid[~dup], int(dup.sum())


def expand_raw_reports(cfg: dict) -> pd.DataFrame:
    """Optional: re-expand the one-row-per-report file to attach a TRUE report_id."""
    d = cfg["data"]
    raw = pd.read_csv(d["raw_reports_path"], low_memory=False).reset_index(names="report_id")
    sep = d.get("raw_multi_value_sep", ";")
    raw[d["drug_col"]] = raw[d["drug_col"]].astype(str).str.split(sep)
    raw[d["adr_col"]] = raw[d["adr_col"]].astype(str).str.split(sep)
    raw = raw.explode(d["drug_col"]).explode(d["adr_col"])
    for c in [d["drug_col"], d["adr_col"]]:
        raw[c] = raw[c].str.strip()
    log.info("Re-expanded raw reports to %s pairs", f"{len(raw):,}")
    return raw.reset_index(drop=True)


# --------------------------------------------------------------------------- derived row attributes
def row_attributes(df: pd.DataFrame, gid: np.ndarray, cfg: dict) -> pd.DataFrame:
    d, f = cfg["data"], cfg["features"]
    sex = df[d["sex_col"]].fillna("").str.lower()
    age = df[d["age_days_col"]]
    wt = df[d["weight_kg_col"]]
    wt = wt.where((wt > 0.2) & (wt < 30))  # implausible weights -> missing (documented in audit)
    text = (df[d["adr_col"]].fillna("") + " | " + df[d["reason_col"]].fillna("")).str.lower()
    a = pd.DataFrame({
        "sex_male": (sex.str.startswith("m")).astype(np.int8),
        "sex_female": (sex.str.startswith("f")).astype(np.int8),
        "sex_missing": (~sex.str.match(r"^[mf]")).astype(np.int8),
        "age_days": age,
        "age_missing": age.isna().astype(np.int8),
        "weight_kg": wt,
        "weight_missing": wt.isna().astype(np.int8),
        "age_le_28d": (age <= f["neonate_max_days"]).astype(np.int8),
        "maternal_exposure": text.str.contains(f["maternal_regex"], regex=True).astype(np.int8),
    })
    g = pd.Series(gid)
    a["report_n_drugs"] = g.map(df.groupby(gid)[d["drug_col"]].nunique()).values
    a["report_n_adrs"] = g.map(df.groupby(gid)[d["adr_col"]].nunique()).values
    return a


def subgroup_labels(attrs: pd.DataFrame) -> pd.DataFrame:
    age_grp = np.where(attrs["age_missing"] == 1, "Age unknown",
                       np.where(attrs["age_le_28d"] == 1, "Neonate (<=28 d)", "Infant (>28 d)"))
    route = np.where(attrs["maternal_exposure"] == 1, "Maternal/foetal exposure term", "No maternal term")
    return pd.DataFrame({"age_group": age_grp, "exposure_route": route})


# --------------------------------------------------------------------------- audit
def audit(df: pd.DataFrame, codes: pd.DataFrame, tiers: dict, gid: np.ndarray, attrs: pd.DataFrame,
          cfg: dict) -> dict:
    d = cfg["data"]
    out = {}
    n_groups = int(gid.max() + 1)
    pairs = df[[d["drug_col"], d["adr_col"]]].assign(g=gid).drop_duplicates()
    pair_counts = pairs.groupby([d["drug_col"], d["adr_col"]]).size()
    out["cohort"] = pd.DataFrame({
        "Quantity": ["Drug-ADR rows (expanded)", "Pseudo-reports (reconstructed)", "Unique drugs", "Unique ADR terms",
                     "Unique drug-ADR pairs", "Pairs reported in >=3 reports", "Pairs reported once",
                     "Rows with no recognised outcome code", "Rows with age missing", "Rows with weight missing",
                     "Rows age <= 28 d", "Rows with maternal/foetal exposure term"],
        "Value": [len(df), n_groups, df[d["drug_col"]].nunique(), df[d["adr_col"]].nunique(), len(pair_counts),
                  int((pair_counts >= 3).sum()), int((pair_counts == 1).sum()),
                  int((~codes.any(axis=1)).sum()), int(attrs["age_missing"].sum()), int(attrs["weight_missing"].sum()),
                  int(attrs["age_le_28d"].sum()), int(attrs["maternal_exposure"].sum())],
    })
    # class distribution under each scheme (reproduces / replaces manuscript Table 12)
    rows = []
    names = cfg["labels"]["tier_names"]
    for scheme, t in tiers.items():
        vc = t.value_counts().reindex(range(5), fill_value=0)
        for k in range(4, -1, -1):
            rows.append({"Scheme": scheme, "Tier": k, "Tier name": names[k], "N": int(vc[k]),
                         "%": round(100 * vc[k] / t.notna().sum(), 2)})
    out["class_distribution"] = pd.DataFrame(rows)
    # code co-occurrence (how often reports carry several outcome codes)
    out["outcome_codes"] = pd.DataFrame({"Code": CODES, "Rows flagged": [int(codes[c].sum()) for c in CODES]})
    # cross-check against the file's existing severity_score (strict scheme)
    sc = d.get("existing_score_col")
    if sc and sc in df and "strict" in tiers:
        ex = pd.to_numeric(df[sc], errors="coerce")
        ok = ex.notna() & tiers["strict"].notna()
        out["label_check_agreement_pct"] = float(100 * (ex[ok] == tiers["strict"][ok]).mean())
        log.info("Derived strict tier agrees with existing '%s' on %.2f%% of rows", sc, out["label_check_agreement_pct"])
    sizes = np.bincount(gid)
    out["group_sizes"] = pd.Series(sizes).describe().to_frame("pairs per pseudo-report")
    return out
