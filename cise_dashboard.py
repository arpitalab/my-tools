"""CISE program dashboard: results of the CISE program-fit pass (pdf_batch_extract.py with
a CISE program rubric), one row per proposal.

Scores: the r03 rubric gives each of the 13 programs two 0-3 scores, `serves` (whose
research the dataset's content and users belong to) and `builds` (how much the proposal's
own computing work advances that program). The sidebar slider sets the weight:
    combined fit = w x serves + (1 - w) x builds        (default w = 0.5)
Primary program = highest combined fit (ties: the model's own pick, else higher serves);
secondary = other programs with combined fit >= 2. r01/r02 results (one score per
program) are read too, with that score used as the combined fit.

The call is the rubric's rules applied to the combined fit, in order:
    every program < 1.5                               -> no_cise_home
    role applies_existing and primary is not OAC      -> domain_lead_likely
    primary OAC with fit >= 2                         -> oac
    primary fit >= 2.5 and role research_advance/mixed -> cise_core
    otherwise                                         -> unclear

The "Checks" column flags proposals to read yourself:
  - model_primary_differs / model_call_differs: the model's own pick differs from the
    weighted one (expected sometimes when you move the slider)
  - role_vs_primary: primary OAC with role research_advance, or role
    infrastructure_service with a primary other than OAC

    streamlit run cise_dashboard.py
    streamlit run cise_dashboard.py -- --results output/cise_prog \
        --pool output/ai_datasets_r08/final_pool.csv

--results is the pdf_batch_extract --out folder (every <id>.json in it is read, so runs
that appended IDs all show up) or an all.jsonl file. --pool is optional and only used for
titles, PIs and institutions.

Local only: shows quotes from proposals. Nothing is written except what you download.
"""

import argparse
import io
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP_VERSION = "2.0"

PROGRAMS = {
    "AF": "Algorithmic Foundations",
    "CIF": "Communications & Information Foundations",
    "CSR": "Computer Systems Research",
    "CER": "Computing Education Research",
    "CPS": "Cyber-Physical Systems",
    "FET": "Foundations of Emerging Technologies",
    "HCC": "Human-Centered Computing",
    "III": "Information Integration & Informatics",
    "NeTS": "Networking Technology & Systems",
    "RI": "Robust Intelligence",
    "SHF": "Software & Hardware Foundations",
    "FRR": "Foundational Research in Robotics",
    "OAC": "Office of Advanced Cyberinfrastructure",
}
KEYS = list(PROGRAMS)
CALLS = ["cise_core", "oac", "domain_lead_likely", "no_cise_home", "unclear"]
ROLES = ["research_advance", "infrastructure_service", "applies_existing", "mixed"]
BAR = "#2a6fdb"


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="output/cise_prog",
                    help="pdf_batch_extract --out folder, or an all.jsonl file")
    ap.add_argument("--pool", default="output/ai_datasets_r08/final_pool.csv",
                    help="optional CSV with id and title (PI, institution) columns")
    a, _ = ap.parse_known_args()
    return a


def _get(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict):
            return default
        d = d.get(p)
    return default if d is None else d


def _list(v):
    return [str(x) for x in v] if isinstance(v, list) else ([str(v)] if v else [])


def _int(v):
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return None


def _records(path: Path):
    if path.is_dir():
        for f in sorted(path.glob("*.json")):
            try:
                r = json.loads(f.read_text(errors="replace"))
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict):
                r.setdefault("file", f.stem)
                yield r
    elif path.is_file():
        for line in path.read_text(errors="replace").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict):
                yield r


def _stamp(path: Path) -> float:
    if path.is_dir():
        return max([f.stat().st_mtime for f in path.glob("*.json")] or [0.0])
    return path.stat().st_mtime if path.is_file() else 0.0


def rule_call(fit: dict, role: str, primary: str) -> str:
    """The rubric's rules on combined fit (0-3; for r01/r02 results this is the plain score)."""
    vals = [v for v in fit.values() if v is not None]
    if not vals or max(vals) < 1.5:
        return "no_cise_home"
    if role == "applies_existing" and primary != "OAC":
        return "domain_lead_likely"
    ps = fit.get(primary) or 0
    if primary == "OAC" and ps >= 2:
        return "oac"
    if ps >= 2.5 and role in ("research_advance", "mixed"):
        return "cise_core"
    return "unclear"


def _pair(v):
    """r03: {"serves": s, "builds": b}; r01/r02: one integer, used for both."""
    if isinstance(v, dict):
        return _int(v.get("serves")), _int(v.get("builds"))
    x = _int(v)
    return x, x


@st.cache_data(show_spinner="Reading results…")
def load(path_str: str, stamp: float):
    """Raw model output, one row per proposal (weight-independent)."""
    rows, detail = [], {}
    for r in _records(Path(path_str)):
        pid = Path(str(r.get("file", ""))).stem
        row = {"id": pid,
               "model_primary": str(_get(r, "primary_program", "program", default="") or ""),
               "model_secondary": ", ".join(_list(r.get("secondary_programs"))),
               "model_call": str(_get(r, "provisional_call", "call", default="") or ""),
               "role": str(_get(r, "cise_role", "level", default="") or ""),
               "oac_track": str(r.get("oac_track") or ""),
               "contribution": str(r.get("computing_contribution") or ""),
               "summary": str(_get(r, "provisional_call", "summary", default="") or ""),
               "split": False}
        for k in KEYS:
            raw = _get(r, "program_scores", k)
            row["split"] |= isinstance(raw, dict)
            row[f"{k}_s"], row[f"{k}_b"] = _pair(raw)
        rows.append(row)
        detail[pid] = r
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates("id", keep="last").sort_values("id").reset_index(drop=True)
    return df, detail


def derive(raw: pd.DataFrame, w: float) -> pd.DataFrame:
    """Combined fit per program = w*serves + (1-w)*builds; primary, secondaries, call and
    checks follow from it."""
    df = raw.copy()
    for k in KEYS:
        s, b = df[f"{k}_s"].astype(float), df[f"{k}_b"].astype(float)
        df[k] = (w * s.fillna(0) + (1 - w) * b.fillna(0)).round(2).where(s.notna() | b.notna())
    out = {"primary": [], "primary_score": [], "secondary": [], "call": [], "top_score": [], "checks": []}
    for _, r in df.iterrows():
        fit = {k: (None if pd.isna(r[k]) else float(r[k])) for k in KEYS}
        top = max([v for v in fit.values() if v is not None] or [0.0])
        best = [k for k in KEYS if fit[k] is not None and fit[k] == top]
        if r["model_primary"] in best:
            primary = r["model_primary"]
        else:  # tie-break toward the data's own area, as the rubric says
            primary = max(best, key=lambda k: r[f"{k}_s"] or 0) if best else ""
        sec = sorted((k for k in KEYS if k != primary and (fit[k] or 0) >= 2), key=lambda k: -fit[k])
        call = rule_call(fit, r["role"], primary)
        checks = []
        if r["model_primary"] and r["model_primary"] != primary:
            checks.append(f"model_primary_differs (model: {r['model_primary']})")
        if r["model_call"] and r["model_call"] != call:
            checks.append(f"model_call_differs (model: {r['model_call']})")
        if primary == "OAC" and r["role"] == "research_advance":
            checks.append("role_vs_primary (OAC but research_advance)")
        elif r["role"] == "infrastructure_service" and primary and primary != "OAC":
            checks.append(f"role_vs_primary (infrastructure_service but {primary})")
        out["primary"].append(primary)
        out["primary_score"].append(fit.get(primary))
        out["secondary"].append(", ".join(sec))
        out["call"].append(call)
        out["top_score"].append(top)
        out["checks"].append("; ".join(checks))
    for c, vals in out.items():
        df[c] = vals
    return df


@st.cache_data(show_spinner=False)
def load_pool(path_str: str, stamp: float):
    p = Path(path_str)
    if not p.is_file():
        return pd.DataFrame(columns=["id"])
    df = pd.read_csv(p, dtype=str).fillna("")
    keep = [c for c in ("id", "title", "PI", "institution") if c in df.columns]
    return df[keep].drop_duplicates("id", keep="last") if "id" in keep else pd.DataFrame(columns=["id"])


def hbar(counts: pd.Series, label: str, order=None):
    d = counts.rename_axis(label).reset_index(name="proposals")
    sort = order if order is not None else "-x"
    return alt.Chart(d).mark_bar(color=BAR, cornerRadiusEnd=4, height={"band": 0.7}).encode(
        x=alt.X("proposals:Q", title="Proposals"),
        y=alt.Y(f"{label}:N", sort=sort, title=None),
        tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip("proposals:Q")],
    ).properties(height=max(120, 26 * len(d)))


def to_xlsx(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="all", index=False)
        for k in KEYS:
            part = df[df["primary"] == k]
            if len(part):
                part.to_excel(xw, sheet_name=k, index=False)
    return buf.getvalue()


def main():
    st.set_page_config(page_title="CISE programs", layout="wide")
    a = cli()
    res_p = Path(a.results)
    raw, detail = load(str(res_p), _stamp(res_p))
    split = bool(len(raw)) and bool(raw["split"].any())
    with st.sidebar:
        st.header("Weighting")
        if split:
            w = st.slider("Weight on serves (whose research the data serves); the rest goes to builds "
                          "(the proposal's own computing work)", 0.0, 1.0, 0.5, 0.05)
            st.caption(f"combined fit = {w:.2f} × serves + {1 - w:.2f} × builds")
        else:
            w = 0.5
            st.caption("These results have one score per program (r01/r02 rubric), so there is nothing to weight.")
        st.divider()
    df = derive(raw, w) if len(raw) else raw
    pool = load_pool(a.pool, _stamp(Path(a.pool)))
    if len(df) and len(pool) > 0:
        df = df.merge(pool, on="id", how="left")
    for c in ("title", "PI", "institution"):
        if c not in df.columns:
            df[c] = ""
    df[["title", "PI", "institution"]] = df[["title", "PI", "institution"]].fillna("")

    st.title("CISE program fit")
    if df.empty:
        st.warning(f"No results found in {res_p}. Pass --results <pdf_batch_extract --out folder>.")
        return

    with st.sidebar:
        st.header("Filter")
        f_primary = st.multiselect("Primary program", KEYS)
        f_call = st.multiselect("Call", CALLS)
        f_role = st.multiselect("Role of computing", ROLES)
        f_prog = st.selectbox("Program queue: any proposal scoring at least…", ["(none)"] + KEYS)
        f_min = st.slider("…this combined fit in that program", 1.0, 3.0, 2.0, 0.5, disabled=f_prog == "(none)")
        f_checks = st.checkbox("Only proposals with a consistency flag", False)
        f_text = st.text_input("Search title / summary / contribution")
        st.divider()
        st.caption(f"results: {res_p} ({len(df)})\n\npool: {a.pool} ({len(pool)})")
        st.caption(f"version {APP_VERSION}")

    v = df
    if f_primary:
        v = v[v["primary"].isin(f_primary)]
    if f_call:
        v = v[v["call"].isin(f_call)]
    if f_role:
        v = v[v["role"].isin(f_role)]
    if f_prog != "(none)":
        v = v[v[f_prog].fillna(0) >= f_min].sort_values(f_prog, ascending=False)
    if f_checks:
        v = v[v["checks"] != ""]
    if f_text:
        t = f_text.lower()
        v = v[(v["title"] + " " + v["summary"] + " " + v["contribution"]).str.lower().str.contains(t, regex=False)]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Proposals", len(v))
    c2.metric("cise_core", int((v["call"] == "cise_core").sum()))
    c3.metric("oac", int((v["call"] == "oac").sum()))
    c4.metric("domain lead likely / no CISE home",
              int(v["call"].isin(["domain_lead_likely", "no_cise_home"]).sum()))
    c5.metric("Consistency flags", int((v["checks"] != "").sum()))

    tabs = st.tabs(["Overview", "Table", "Proposal", "Export", "How to read this"])

    with tabs[0]:
        if v.empty:
            st.info("No proposals match the filters.")
        else:
            l, r = st.columns(2)
            with l:
                st.subheader("Primary program")
                st.altair_chart(hbar(v["primary"].replace("", "(none)").value_counts(), "program"),
                                use_container_width=True)
            with r:
                st.subheader("Programs with combined fit 2 or more (primary or secondary)")
                st.altair_chart(hbar(pd.Series({k: int((v[k].fillna(0) >= 2).sum()) for k in KEYS}), "program"),
                                use_container_width=True)
            l, r = st.columns(2)
            with l:
                st.subheader("Call")
                st.altair_chart(hbar(v["call"].replace("", "(none)").value_counts(), "call"),
                                use_container_width=True)
            with r:
                st.subheader("Role of computing")
                st.altair_chart(hbar(v["role"].replace("", "(none)").value_counts(), "role"),
                                use_container_width=True)
            st.subheader("Primary program × call")
            st.dataframe(pd.crosstab(v["primary"], v["call"], margins=True, margins_name="total"),
                         use_container_width=True)
            st.subheader("Primary × secondary (how often programs share a proposal)")
            pairs = [(p, s.strip()) for p, sec in zip(v["primary"], v["secondary"])
                     for s in sec.split(",") if s.strip()]
            if pairs:
                pp = pd.DataFrame(pairs, columns=["primary", "secondary"])
                st.dataframe(pd.crosstab(pp["primary"], pp["secondary"]), use_container_width=True)
            else:
                st.caption("No secondary programs listed.")
            ot = v[v["oac_track"].isin(["ACSS", "IDSS", "CSSI", "CICI", "FAIROS"])]
            if len(ot):
                st.subheader("OAC track (where OAC scored 2 or more)")
                st.altair_chart(hbar(ot["oac_track"].value_counts(), "track"), use_container_width=True)

    with tabs[1]:
        cols = ["id", "title", "primary", "primary_score", "secondary", "call", "role", "oac_track",
                *KEYS, "summary", "checks"]
        if split and st.checkbox("Show serves / builds for each program", False):
            cols += [f"{k}_{x}" for k in KEYS for x in ("s", "b")]
        st.dataframe(v[cols], use_container_width=True, hide_index=True, height=600,
                     column_config={k: st.column_config.NumberColumn(k, width="small", format="%.2f") for k in KEYS})

    with tabs[2]:
        if v.empty:
            st.info("No proposals match the filters.")
        else:
            labels = {pid: f"{pid} · {t[:80]}" if t else pid for pid, t in zip(v["id"], v["title"])}
            pid = st.selectbox("Proposal", list(labels), format_func=labels.get)
            row = v[v["id"] == pid].iloc[0]
            r = detail.get(pid, {})
            st.markdown(f"### {row['title'] or pid}")
            if row["PI"] or row["institution"]:
                st.caption(f"{row['PI']} · {row['institution']}")
            st.markdown(f"**Call:** `{row['call']}` · **Primary:** {row['primary']} "
                        f"({PROGRAMS.get(row['primary'], '?')}) · **Secondary:** {row['secondary'] or 'none'} · "
                        f"**OAC track:** {row['oac_track'] or 'none'}")
            if row["checks"]:
                st.warning("Consistency: " + row["checks"])
            st.markdown(f"**Summary:** {row['summary']}")
            st.markdown(f"**Computing contribution:** {row['contribution']}")
            if split:
                sb = pd.DataFrame([{"program": k, "score": "serves", "value": row[f"{k}_s"] or 0} for k in KEYS] +
                                  [{"program": k, "score": "builds", "value": row[f"{k}_b"] or 0} for k in KEYS] +
                                  [{"program": k, "score": "combined", "value": row[k] or 0} for k in KEYS])
                st.altair_chart(alt.Chart(sb).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X("value:Q", title="Score (0-3)", scale=alt.Scale(domain=[0, 3])),
                    y=alt.Y("program:N", sort=KEYS, title=None),
                    yOffset=alt.YOffset("score:N", sort=["serves", "builds", "combined"]),
                    color=alt.Color("score:N", sort=["serves", "builds", "combined"],
                                    scale=alt.Scale(range=["#2a6fdb", "#e08a2e", "#5b6474"]),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=["program", "score", "value"],
                ).properties(height=13 * 3 * 4 * 2), use_container_width=True)
            else:
                sc = pd.Series({k: row[k] for k in KEYS}).fillna(0)
                st.altair_chart(hbar(sc, "program", order=KEYS).encode(
                    x=alt.X("proposals:Q", title="Score (0-3)", scale=alt.Scale(domain=[0, 3]))),
                    use_container_width=True)
            st.caption(f"Model's own pick: primary {row['model_primary'] or '?'}, secondary "
                       f"{row['model_secondary'] or 'none'}, call {row['model_call'] or '?'}")
            l, r2 = st.columns(2)
            with l:
                st.markdown(f"**Role of computing:** `{row['role']}`")
                st.write(_get(r, "cise_role", "reason", default=""))
                for q in _list(_get(r, "cise_role", "evidence")):
                    st.markdown(f"> {q}")
            with r2:
                st.markdown("**Why the primary program**")
                st.write(_get(r, "primary_program", "reason", default=""))
                for q in _list(_get(r, "primary_program", "evidence")):
                    st.markdown(f"> {q}")
            oos = _list(r.get("out_of_scope_signals"))
            if oos:
                st.markdown("**Out-of-scope signals:** " + "; ".join(oos))
            dm = r.get("data_and_methods") or {}
            st.caption("Data: " + ", ".join(_list(dm.get("data_types"))) +
                       " · Domains: " + ", ".join(_list(dm.get("domains"))) +
                       f" · rule: {_get(r, 'provisional_call', 'rule', default='')}")
            with st.expander("Raw JSON"):
                st.json(r)

    with tabs[3]:
        out = v.drop(columns=["top_score", "split"])
        st.download_button("CSV (filtered rows)", out.to_csv(index=False).encode(),
                           "cise_programs.csv", "text/csv")
        try:
            xbytes = to_xlsx(out)
        except ImportError:
            st.caption("Excel export needs openpyxl (`pip install openpyxl`); CSV works without it.")
        else:
            st.download_button("Excel (all + one sheet per primary program)", xbytes, "cise_programs.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    with tabs[4]:
        st.markdown(
            "- **Scores** are 0-3 per program: 3 = squarely its area, 2 = substantial part, 1 = touches it, "
            "0 = none. With the r03 rubric each program has `serves` (the data's content and users) and "
            "`builds` (the proposal's own computing work); the slider in the sidebar weights them into the "
            "combined fit shown in the table.\n"
            "- **Program queue** (sidebar) lists every proposal scoring at least N in one program, "
            "primary or not: the list to hand that program's officers.\n"
            "- **Role of computing**: `research_advance` (new computing knowledge), "
            "`infrastructure_service` (portal, data commons, FAIR service; points to OAC), "
            "`applies_existing` (existing methods applied to another field; domain directorate likely), `mixed`.\n"
            "- **Checks** compare the model's call and primary with its own scores; a flag means "
            "read that one yourself.\n"
            "- This is a provisional sort for a program officer, not a decision.\n\n"
            "Programs: " + " · ".join(f"**{k}** {n}" for k, n in PROGRAMS.items()))


if __name__ == "__main__":
    main()
