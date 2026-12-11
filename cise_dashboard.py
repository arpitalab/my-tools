"""CISE program dashboard: results of the CISE program-fit pass (pdf_batch_extract.py with
a CISE program rubric), one row per proposal.

Shows, for each proposal: the primary CISE program, secondary programs, a 0-3 score for
each of the 13 programs, the role of computing (research advance / infrastructure service /
applies existing methods / mixed), the OAC track and the provisional call.

Checks the model's own consistency, in the "Checks" column:
  - primary_not_top: the primary program is not one of the highest-scoring programs
  - call_vs_rules: the call differs from the rubric's rules re-applied to the model's
    own scores and role, in order:
        every score <= 1                                 -> no_cise_home
        role applies_existing and primary is not OAC     -> domain_lead_likely
        primary OAC with score >= 2                      -> oac
        primary score 3 and role research_advance/mixed  -> cise_core
        otherwise                                        -> unclear
  - role_vs_primary: primary OAC with role research_advance, or role
    infrastructure_service with a primary other than OAC (the rules allow both; read them)
  - secondary_low: a listed secondary program scores below 2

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

APP_VERSION = "1.1"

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


def rule_call(scores: dict, role: str, primary: str) -> str:
    vals = [v for v in scores.values() if v is not None]
    if not vals or max(vals) <= 1:
        return "no_cise_home"
    if role == "applies_existing" and primary != "OAC":
        return "domain_lead_likely"
    ps = scores.get(primary)
    if primary == "OAC" and (ps or 0) >= 2:
        return "oac"
    if ps == 3 and role in ("research_advance", "mixed"):
        return "cise_core"
    return "unclear"


@st.cache_data(show_spinner="Reading results…")
def load(path_str: str, stamp: float):
    rows, detail = [], {}
    for r in _records(Path(path_str)):
        pid = Path(str(r.get("file", ""))).stem
        scores = {k: _int(_get(r, "program_scores", k)) for k in KEYS}
        primary = str(_get(r, "primary_program", "program", default="") or "")
        role = str(_get(r, "cise_role", "level", default="") or "")
        call = str(_get(r, "provisional_call", "call", default="") or "")
        secondary = _list(r.get("secondary_programs"))
        top = max([v for v in scores.values() if v is not None] or [0])

        checks = []
        if primary and scores.get(primary) is not None and scores[primary] < top:
            checks.append("primary_not_top")
        expected = rule_call(scores, role, primary)
        if call and call != expected:
            checks.append(f"call_vs_rules (rules say {expected})")
        if primary == "OAC" and role == "research_advance":
            checks.append("role_vs_primary (OAC but research_advance)")
        elif role == "infrastructure_service" and primary and primary != "OAC":
            checks.append(f"role_vs_primary (infrastructure_service but {primary})")
        low = [s for s in secondary if (scores.get(s) or 0) < 2]
        if low:
            checks.append("secondary_low: " + ", ".join(low))

        rows.append({
            "id": pid,
            "primary": primary,
            "primary_score": scores.get(primary),
            "secondary": ", ".join(secondary),
            "call": call,
            "role": role,
            "oac_track": str(r.get("oac_track") or ""),
            "top_score": top,
            **scores,
            "contribution": str(r.get("computing_contribution") or ""),
            "summary": str(_get(r, "provisional_call", "summary", default="") or ""),
            "checks": "; ".join(checks),
        })
        detail[pid] = r
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates("id", keep="last").sort_values("id").reset_index(drop=True)
    return df, detail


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
    df, detail = load(str(res_p), _stamp(res_p))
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
        f_min = st.slider("…this score in that program", 1, 3, 2, disabled=f_prog == "(none)")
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
                st.subheader("Programs scored 2 or 3 (primary or secondary)")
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
        st.dataframe(v[cols], use_container_width=True, hide_index=True, height=600,
                     column_config={k: st.column_config.NumberColumn(k, width="small") for k in KEYS})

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
            sc = pd.Series({k: row[k] for k in KEYS}).fillna(0).astype(int)
            st.altair_chart(hbar(sc, "program", order=KEYS).encode(
                x=alt.X("proposals:Q", title="Score (0-3)", scale=alt.Scale(domain=[0, 3]))),
                use_container_width=True)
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
        out = v.drop(columns=["top_score"])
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
            "- **Scores** are the model's 0-3 fit for each program: 3 = a natural submission to it, "
            "2 = credible secondary home, 1 = touches its topics, 0 = none.\n"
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
