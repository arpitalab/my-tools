"""NIH dashboard: the proposals we marked for NIH (or another health agency), with a
likely NIH institute for each from keyword matching. No LLM.

Which proposals count as "marked for NIH" (choose in the sidebar; any match counts):
  - handoff_to or note in final_pool.csv / final_decisions.csv names NIH or a health agency
  - your comment in bio_flags.csv names NIH (or says biomedical / clinical / hand off)
  - optional: the r08 model's other-agency call named NIH/HHS (partial or strong)
  - optional: the bio-role pass called it hand_off_biomedical, or human/clinical central

Likely institute: each institute has its name and acronym (strong evidence, e.g.
"National Cancer Institute", "NCI") and a list of topic words (weak evidence, e.g.
cancer, tumor). Each proposal's description is scored as
    5 x name/acronym mentions + 3 x topic words in the title + topic words in the text
and the top score wins when it is at least 3, otherwise "unclear". This is a pointer,
not a decision: check the snippets in the Proposal tab.

    streamlit run nih_dashboard.py
    streamlit run nih_dashboard.py -- --pool output/ai_datasets_r08/final_pool.csv \
        --results output/ai_datasets_r08/all.jsonl --desc solr_descriptions/descriptions

Local only: shows proposal text. Nothing is written except what you download.
"""

import argparse
import io
import json
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP_VERSION = "2026-12-01a"

# institute: (names/acronyms, topic words). Acronyms are matched in capitals only;
# names and topic words in any case, from the start of a word.
INSTITUTES = {
    "NCI (cancer)": (r"\bNCI\b|(?i:national cancer institute)",
                     r"cancer|tumou?r|oncolog|carcinoma|leukemi|lymphoma|melanoma|metasta|chemotherap"),
    "NHLBI (heart, lung, blood, sleep)": (r"\bNHLBI\b|(?i:heart,? lung,? and blood)",
                                          r"cardiac|cardiovascular|cardiolog|heart (?:disease|failure)|pulmonary|"
                                          r"asthma|COPD|hypertension|sleep apnea|ECG|EKG|atheroscler|anemi"),
    "NIDDK (diabetes, kidney, digestive)": (r"\bNIDDK\b|(?i:diabetes and digestive and kidney)",
                                            r"diabet|obesity|kidney|renal|liver disease|hepati|gastrointestinal|"
                                            r"digestive|metabolic (?:disease|syndrome)|insulin"),
    "NIAID (infection, immunity)": (r"\bNIAID\b|(?i:allergy and infectious)",
                                    r"infectious disease|pathogen|vaccin|HIV|tuberculosis|malaria|COVID|"
                                    r"SARS-CoV|antimicrobial resistance|antibiotic resistance|allerg|"
                                    r"immunolog|epidemic|pandemic"),
    "NIMH (mental health)": (r"\bNIMH\b|(?i:national institute of mental health)",
                             r"mental health|mental illness|psychiatr|depressi|anxiety|schizophren|bipolar|"
                             r"autism|PTSD|suicid"),
    "NINDS (neurological disorders)": (r"\bNINDS\b|(?i:neurological disorders and stroke)",
                                       r"neurological disorder|neurolog|stroke|epilep|seizure|Parkinson|"
                                       r"multiple sclerosis|neurodegenerat|brain injur|concussion"),
    "NIA (aging, Alzheimer's)": (r"\bNIA\b|(?i:national institute on aging)",
                                 r"aging|ageing|older adults|elderly|Alzheimer|dementia|frailty|cognitive decline"),
    "NIDA (drugs, tobacco)": (r"\bNIDA\b|(?i:national institute on drug abuse)",
                              r"substance use|drug abuse|drug use|addiction|opioid|overdose|tobacco|nicotine|"
                              r"smoking|cannabis|vaping"),
    "NIAAA (alcohol)": (r"\bNIAAA\b|(?i:alcohol abuse and alcoholism)", r"alcohol"),
    "NICHD (child health, pregnancy)": (r"\bNICHD\b|(?i:child health and human development|eunice kennedy shriver)",
                                        r"pediatric|paediatric|infant|neonat|newborn|pregnan|maternal|prenatal|"
                                        r"preterm|childhood|children's health|developmental disab"),
    "NIDCD (hearing, speech, language)": (r"\bNIDCD\b|(?i:deafness and other communication)",
                                          r"hearing loss|hearing|deaf|speech|language disorder|stutter|"
                                          r"cochlear|communication disorder|aphasia|voice disorder"),
    "NEI (eye, vision)": (r"\bNEI\b|(?i:national eye institute)",
                          r"retina|retinal|ophthalm|glaucoma|macular|vision loss|visual impairment|eye disease"),
    "NIEHS (environmental health)": (r"\bNIEHS\b|(?i:environmental health sciences)",
                                     r"environmental health|toxicolog|toxic exposure|chemical exposure|exposome|"
                                     r"air pollution|pesticide|endocrine disrupt|PFAS|heavy metal"),
    "NHGRI (human genomics)": (r"\bNHGRI\b|(?i:human genome research institute)",
                               r"human genom|genomic medicine|GWAS|genome-wide association|polygenic|"
                               r"variant interpretation|pathogenic variant|clinical genom|ELSI"),
    "NIBIB (imaging, devices, sensors)": (r"\bNIBIB\b|(?i:biomedical imaging and bioengineering)",
                                          r"medical imag|biomedical imag|radiolog|MRI|fMRI|CT scan|computed tomograph|"
                                          r"ultrasound|PET scan|medical device|wearable|biosensor"),
    "NLM (biomedical informatics)": (r"\bNLM\b|(?i:national library of medicine)",
                                     r"electronic health record|EHR|EMR|clinical notes|clinical text|"
                                     r"biomedical informatics|health informatics|PubMed|MEDLINE|UMLS|SNOMED|"
                                     r"clinical terminolog|biomedical literature"),
    "NIGMS (general medical sciences)": (r"\bNIGMS\b|(?i:general medical sciences)",
                                         r"pharmacolog|drug discovery|drug design|sepsis|anesthesi|"
                                         r"wound healing|biomedical research"),
    "NIDCR (dental, craniofacial)": (r"\bNIDCR\b|(?i:dental and craniofacial)",
                                     r"dental|oral health|craniofacial|periodont|caries|orthodont"),
    "NIAMS (arthritis, bone, skin)": (r"\bNIAMS\b|(?i:arthritis and musculoskeletal)",
                                      r"arthritis|musculoskeletal|osteopor|bone density|dermatolog|skin disease|"
                                      r"psoriasis|lupus"),
    "NINR (nursing, caregiving)": (r"\bNINR\b|(?i:national institute of nursing research)",
                                   r"nursing|nurses|caregiver|caregiving|palliative|symptom management"),
    "NIMHD (health disparities)": (r"\bNIMHD\b|(?i:minority health and health disparities)",
                                   r"health disparit|health equity|minority health|social determinants of health|"
                                   r"medically underserved"),
    "NIH Common Fund / OD (Bridge2AI, AIM-AHEAD)": (r"(?i:bridge2ai|aim-ahead|common fund|office of data science "
                                                    r"strategy)|\bODSS\b",
                                                    r"All of Us|Bridge2AI|AIM-AHEAD"),
}
OTHER_HEALTH = {"CDC": r"\bCDC\b|(?i:centers for disease control)", "FDA": r"\bFDA\b|(?i:food and drug administration)",
                "ARPA-H": r"\bARPA-H\b", "AHRQ": r"\bAHRQ\b", "VA": r"\bVA\b|(?i:veterans affairs)",
                "CMS": r"\bCMS\b|(?i:centers for medicare)", "HHS": r"\bHHS\b|(?i:health and human services)",
                "NIH (any)": r"\bNIH\b|(?i:national institutes? of health)"}
RESOURCES = {"TCGA": r"\bTCGA\b|(?i:cancer genome atlas)", "dbGaP": r"(?i:\bdbgap\b)",
             "All of Us": r"All of Us", "UK Biobank": r"(?i:uk biobank)", "MIMIC": r"\bMIMIC(?:-I[IV]+)?\b",
             "eICU": r"\beICU\b", "PhysioNet": r"(?i:physionet)", "NHANES": r"\bNHANES\b", "N3C": r"\bN3C\b",
             "ADNI": r"\bADNI\b", "ABCD study": r"\bABCD\b", "Human Connectome": r"(?i:human connectome)",
             "GTEx": r"\bGTEx\b", "TCIA": r"\bTCIA\b|(?i:cancer imaging archive)", "Kids First": r"(?i:kids first)",
             "ClinicalTrials.gov": r"(?i:clinicaltrials\.gov)", "Epic / Cerner": r"\bEpic\b|\bCerner\b",
             "OMOP / OHDSI": r"\bOMOP\b|\bOHDSI\b", "FHIR": r"\bFHIR\b", "DANDI / BRAIN Initiative":
             r"\bDANDI\b|(?i:brain initiative)", "ImmPort": r"(?i:immport)", "GEO": r"(?i:gene expression omnibus)",
             "UniProt / PDB": r"\bUniProt\b|\bPDB\b|(?i:protein data bank)"}
DATA_KINDS = {"EHR / clinical records": r"(?i:electronic health record|\bEHRs?\b|\bEMRs?\b|clinical records?|"
                                        r"medical records?|patient records?)",
              "Clinical notes / text": r"(?i:clinical notes?|clinical text|discharge summar|radiology reports?)",
              "Medical imaging": r"(?i:medical imag|radiolog|\bMRI\b|\bCT\b scans?|histopatholog|pathology slides?|"
                                 r"whole.slide|x-rays?\b|mammogra)",
              "Human genomics / omics": r"(?i:human genom|whole.genome sequencing of (?:patients|participants)|"
                                        r"\bGWAS\b|single.cell .*human|transcriptom.{0,40}(?:patient|tumou?r))",
              "Wearables / mobile sensing": r"(?i:wearables?|smartwatch|actigraph|mobile health|\bmHealth\b)",
              "Physiological signals": r"(?i:\bECG\b|\bEKG\b|\bEEG\b|\bEMG\b|physiological signals?|vital signs)",
              "Speech / audio / video of people": r"(?i:speech recordings?|voice recordings?|video of (?:patients|"
                                                  r"participants|children)|audio recordings?)",
              "Surveys / behavioral": r"(?i:surveys?|questionnaires?|ecological momentary|behavioral data)",
              "Claims / billing": r"(?i:claims data|insurance claims|billing data|medicare)",
              "Trials": r"(?i:clinical trials?)"}
HUMAN_SUBJECTS = r"(?i:\bIRB\b|institutional review board|\bHIPAA\b|de-?identif|\bPHI\b|informed consent|" \
                 r"human subjects|protected health information)"
NIH_MARK_RE = re.compile(r"(?i)\b(?:NIH|NCI|NIGMS|NHGRI|NLM|NIBIB|NIMH|NIA|NIAID|NHLBI|NIDDK|NICHD|NIDA|NINDS|"
                         r"HHS|CDC|FDA|ARPA-H|AHRQ|VA|biomed\w*|clinical|medical|health)\b")
COMMENT_NIH_RE = re.compile(r"(?i)\b(?:NIH|NCI|NIGMS|NHGRI|NLM|NIBIB|NIMH|NIA|NIAID|NHLBI|NIDDK|NICHD|NIDA|NINDS|"
                            r"HHS|ARPA-H|biomed\w*|clinical|medical|hand\s*off|handoff)\b")
AGENCY_RE = re.compile(r"(?i)\b(?:NIH|HHS|NCI|NIGMS|NHGRI|NLM|NIBIB|NIMH|NIA|NIAID|CDC|FDA|ARPA-H|AHRQ|VA)\b")

C_INST = {k: (re.compile(n), re.compile(rf"(?i)\b(?:{t})")) for k, (n, t) in INSTITUTES.items()}
C_OTHER = {k: re.compile(v) for k, v in OTHER_HEALTH.items()}
C_RES = {k: re.compile(v) for k, v in RESOURCES.items()}
C_KIND = {k: re.compile(v) for k, v in DATA_KINDS.items()}
C_HS = re.compile(HUMAN_SUBJECTS)
BAR = "#2a6fdb"


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="output/ai_datasets_r08/final_pool.csv")
    ap.add_argument("--results", default="output/ai_datasets_r08/all.jsonl")
    ap.add_argument("--bio-role", default=None, help="default: newest output/bio_role*/all.jsonl")
    ap.add_argument("--desc", default="solr_descriptions/descriptions")
    a, _ = ap.parse_known_args()
    if a.bio_role is None:
        found = sorted(Path("output").glob("bio_role*/all.jsonl"), key=lambda p: p.stat().st_mtime) \
            if Path("output").is_dir() else []
        a.bio_role = str(found[-1]) if found else ""
    return a


def _get(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict):
            return default
        d = d.get(p)
    return default if d is None else d


def _join(v):
    return "; ".join(map(str, v)) if isinstance(v, list) else (v or "")


def _jsonl(path):
    for line in Path(path).read_text(errors="replace").splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def _csv(path) -> pd.DataFrame:
    p = Path(path)
    return pd.read_csv(p, dtype=str).fillna("") if p.is_file() else pd.DataFrame(columns=["id"])


def _mtime(path) -> float:
    p = Path(path)
    return p.stat().st_mtime if p.is_file() else 0.0


@st.cache_data(show_spinner=False)
def load_results(path, mtime):
    if not Path(path).is_file():
        return pd.DataFrame(columns=["id"])
    rows = [{"id": Path(str(r.get("file", ""))).stem,
             "model_type": r.get("proposal_type") or "",
             "overall": _get(r, "overall_score", "score"),
             "field": _get(r, "domain", "field", default="") or "",
             "summary": r.get("summary", "") or "",
             "agency_level": _get(r, "agency_alignment", "level", default="") or "",
             "agencies": _join(_get(r, "agency_alignment", "agencies", default=[])),
             "agency_just": _get(r, "agency_alignment", "justification", default="") or ""}
            for r in _jsonl(path)]
    return pd.DataFrame(rows).drop_duplicates("id", keep="last")


@st.cache_data(show_spinner=False)
def load_bio_role(path, mtime):
    if not path or not Path(path).is_file():
        return pd.DataFrame(columns=["id"])
    rows = [{"id": Path(str(r.get("file", ""))).stem,
             "prov_call": _get(r, "provisional_call", "call", default="") or "",
             "prov_summary": _get(r, "provisional_call", "summary", default="") or "",
             "human_clinical": _get(r, "human_clinical", "level", default="") or "",
             "organisms": _join(_get(r, "biological_data", "organisms_or_systems")),
             "data_types": _join(_get(r, "biological_data", "data_types"))} for r in _jsonl(path)]
    return pd.DataFrame(rows).drop_duplicates("id", keep="last")


def norm_call(c: str) -> str:
    c = (c or "").lower()
    if "biomed" in c or "hand" in c:
        return "hand_off_biomedical"
    if "keep" in c:
        return "keep_bio"
    if "use_case" in c or "use case" in c:
        return "bio_as_use_case"
    return "unclear" if c else ""


def _snip(text, m, w=110):
    a, b = max(0, m.start() - w), min(len(text), m.end() + w)
    return ("…" if a else "") + text[a:m.start()] + "**" + m.group(0) + "**" + text[m.end():b] + \
        ("…" if b < len(text) else "")


@st.cache_data(show_spinner="Reading descriptions…")
def scan(desc_dir: str, ids: tuple, titles: tuple, mtime: float):
    """Keyword scores and snippets for each proposal. -> (rows DataFrame, {id: {institute: [snippets]}})"""
    rows, snips = [], {}
    d = Path(desc_dir)
    for pid, title in zip(ids, titles):
        f = d / f"{pid}.txt"
        text = re.sub(r"\s+", " ", f.read_text(errors="replace")) if f.is_file() else ""
        row = {"id": pid, "has_text": bool(text)}
        sn = {}
        scores = {}
        for inst, (name_re, topic_re) in C_INST.items():
            names = list(name_re.finditer(text))
            topics = list(topic_re.finditer(text))
            in_title = len(topic_re.findall(title or "")) + len(name_re.findall(title or ""))
            s = 5 * len(names) + 3 * in_title + len(topics)
            scores[inst] = s
            row[f"named::{inst}"] = len(names)
            if s:
                sn[inst] = [_snip(text, m) for m in (names[:3] + topics[:4])]
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        top, top_s = ranked[0]
        row["likely_institute"] = top if top_s >= 3 else "unclear"
        row["institute_score"] = top_s
        row["also"] = "; ".join(k for k, s in ranked[1:4] if s >= 3 and s >= 0.5 * top_s)
        row["top3"] = "; ".join(f"{k.split(' ')[0]} {s}" for k, s in ranked[:3] if s)
        row["institutes_named"] = "; ".join(k.split(" ")[0] for k in C_INST if row[f"named::{k}"])
        row["agencies_named"] = "; ".join(k for k, r in C_OTHER.items() if r.search(text))
        row["resources"] = "; ".join(k for k, r in C_RES.items() if r.search(text))
        row["data_kinds"] = "; ".join(k for k, r in C_KIND.items() if r.search(text))
        hs = list(C_HS.finditer(text))
        row["human_subjects_terms"] = len(hs)
        if hs:
            sn["Human-subjects terms"] = [_snip(text, m) for m in hs[:4]]
        for k, r in C_RES.items():
            ms = list(r.finditer(text))
            if ms:
                sn[f"Resource: {k}"] = [_snip(text, m) for m in ms[:2]]
        rows.append(row)
        snips[pid] = sn
    return pd.DataFrame(rows), snips


def hbar(series: pd.Series, title: str, height_per=22):
    s = series[series > 0].sort_values(ascending=False)
    if s.empty:
        st.caption(f"{title}: none")
        return
    df = s.rename_axis("label").reset_index(name="n")
    ch = alt.Chart(df).mark_bar(color=BAR, cornerRadiusEnd=4, height=14).encode(
        x=alt.X("n:Q", title="proposals", axis=alt.Axis(tickMinStep=1, grid=True, gridOpacity=0.3)),
        y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        tooltip=[alt.Tooltip("label:N", title=title), alt.Tooltip("n:Q", title="proposals")],
    ).properties(title=title, height=max(80, height_per * len(df)))
    text = ch.mark_text(align="left", dx=4, color="gray").encode(text="n:Q")
    st.altair_chart(ch + text, use_container_width=True)


def explode_count(s: pd.Series) -> pd.Series:
    return s.fillna("").str.split("; ").explode().loc[lambda x: x != ""].value_counts()


def main():
    st.set_page_config(page_title="NIH proposals", layout="wide")
    a = cli()
    pool_p = Path(a.pool)
    flags_p, dec_p = pool_p.parent / "bio_flags.csv", pool_p.parent / "final_decisions.csv"

    pool = _csv(pool_p)
    dec = _csv(dec_p)
    flags = _csv(flags_p).reindex(columns=["id", "my_flag", "comment"], fill_value="").drop_duplicates("id", keep="last")
    res = load_results(a.results, _mtime(a.results))
    br = load_bio_role(a.bio_role, _mtime(a.bio_role))

    with st.sidebar:
        st.header("Which proposals")
        use_pool = st.checkbox("handoff_to / note names NIH or health (final pool)", True)
        use_comment = st.checkbox("my comment names NIH / biomedical / clinical / hand off", True)
        use_model = st.checkbox("r08 model: other agency NIH/HHS (partial or strong)", False)
        use_role = st.checkbox("bio-role pass: hand_off_biomedical or human/clinical central", False)
        st.divider()
        st.caption(f"pool: {pool_p} ({len(pool)} rows)\n\ndecisions: {dec_p.name} ({len(dec)})\n\n"
                   f"flags: {flags_p.name} ({len(flags)})\n\nresults: {a.results} ({len(res)})\n\n"
                   f"bio-role: {a.bio_role or 'none'} ({len(br)})\n\ndescriptions: {a.desc}")
        st.caption(f"version {APP_VERSION}")

    # every proposal we know about
    base = pd.DataFrame({"id": pd.concat([pool["id"], dec["id"], flags["id"], res.get("id", pd.Series(dtype=str)),
                                          br.get("id", pd.Series(dtype=str))]).dropna().unique()})
    base = base[base["id"].str.fullmatch(r"\d{7}")]
    keep_pool = [c for c in ("id", "title", "PI", "institution", "final_directorate", "basis", "handoff_to",
                             "ours", "theirs", "note") if c in pool.columns]
    d = base.merge(pool[keep_pool], on="id", how="left")
    if len(dec):
        dd = dec.reindex(columns=["id", "handoff_to", "note"], fill_value="").rename(
            columns={"handoff_to": "dec_handoff", "note": "dec_note"})
        d = d.merge(dd, on="id", how="left")
    d = d.merge(flags, on="id", how="left").merge(res, on="id", how="left").merge(br, on="id", how="left")
    for c in ("title", "PI", "institution", "final_directorate", "handoff_to", "note", "dec_handoff", "dec_note",
              "my_flag", "comment", "agency_level", "agencies", "agency_just", "prov_call", "human_clinical",
              "model_type", "summary", "field", "ours", "theirs", "prov_summary", "organisms", "data_types"):
        if c not in d.columns:
            d[c] = ""
    d = d.fillna("")
    d["prov_call"] = d["prov_call"].map(norm_call)
    d["overall"] = pd.to_numeric(d.get("overall", ""), errors="coerce")

    marked_text = d["handoff_to"] + " " + d["note"] + " " + d["dec_handoff"] + " " + d["dec_note"]
    src = pd.DataFrame({
        "final pool": marked_text.str.contains(NIH_MARK_RE),
        "comment": d["comment"].str.contains(COMMENT_NIH_RE),
        "model agency": d["agency_level"].isin(["partial", "strong"]) & d["agencies"].str.contains(AGENCY_RE),
        "bio-role": d["prov_call"].eq("hand_off_biomedical") | d["human_clinical"].eq("central"),
    })
    d["marked_by"] = src.apply(lambda r: ", ".join(k for k, v in r.items() if v), axis=1)
    sel = (src["final pool"] & use_pool) | (src["comment"] & use_comment) | \
          (src["model agency"] & use_model) | (src["bio-role"] & use_role)
    d = d[sel].copy()

    st.title("Proposals marked for NIH / health agencies")
    if d.empty:
        st.warning("No proposals match. Check the files in the sidebar and the 'Which proposals' boxes. "
                   "If you marked NIH somewhere else (e.g. a different column), tell me where.")
        return

    # titles for rows not in the pool
    desc = Path(a.desc)
    for i in d.index[d["title"].eq("")]:
        f = desc / f"{d.at[i, 'id']}.txt"
        if f.is_file():
            with open(f, errors="replace") as fh:
                d.at[i, "title"] = re.sub(r"^Proposal \d+:\s*", "", fh.readline().strip())
    d["track"] = d.apply(lambda r: "Planning" if re.match(r"(?i)\s*planning\s*:", r["title"])
                         else (r["model_type"] or "Unclear"), axis=1)

    kw, snips = scan(str(desc), tuple(d["id"]), tuple(d["title"]), _mtime(desc / "."))
    d = d.merge(kw, on="id", how="left")

    with st.sidebar:
        st.header("Filter")
        inst_opts = sorted(d["likely_institute"].unique())
        inst_f = st.multiselect("Likely institute", inst_opts)
        track_f = st.multiselect("Track", sorted(d["track"].unique()))
        q = st.text_input("Search title / comment / summary")
    f = d
    if inst_f:
        f = f[f["likely_institute"].isin(inst_f)]
    if track_f:
        f = f[f["track"].isin(track_f)]
    if q:
        f = f[(f["title"] + " " + f["comment"] + " " + f["summary"]).str.contains(q, case=False, regex=False)]

    tabs = st.tabs(["Overview", "Table", "Proposal", "Export", "How institutes are guessed"])
    with tabs[0]:
        k = st.columns(5)
        k[0].metric("Proposals", len(f))
        k[1].metric("Institute guessed", int((f["likely_institute"] != "unclear").sum()))
        k[2].metric("Name an NIH institute", int((f["institutes_named"] != "").sum()))
        k[3].metric("Human-subjects terms", int((f["human_subjects_terms"] > 0).sum()))
        k[4].metric("Planning", int((f["track"] == "Planning").sum()))
        c1, c2 = st.columns(2)
        with c1:
            hbar(f["likely_institute"].value_counts(), "Likely institute (keyword guess)")
            hbar(explode_count(f["institutes_named"]), "Institutes named in the text")
            hbar(f["marked_by"].value_counts(), "Marked by")
        with c2:
            hbar(explode_count(f["data_kinds"]), "Kinds of human/health data")
            hbar(explode_count(f["resources"]), "Health data resources mentioned")
            hbar(explode_count(f["agencies_named"]), "Health agencies named in the text")
        st.markdown("**Track × our flag**")
        st.dataframe(pd.crosstab(f["track"], f["my_flag"].replace("", "(recommended)"), margins=True),
                     use_container_width=False)
        if "institution" in f and f["institution"].ne("").any():
            hbar(f["institution"].value_counts().head(15), "Top institutions")

    show = ["id", "title", "likely_institute", "institute_score", "also", "top3", "institutes_named", "track", "my_flag", "comment",
            "marked_by", "handoff_to", "final_directorate", "data_kinds", "resources", "agencies_named",
            "human_subjects_terms", "human_clinical", "prov_call", "overall", "PI", "institution", "field",
            "summary", "agency_just", "note"]
    show = [c for c in show if c in f.columns]
    with tabs[1]:
        st.caption(f"{len(f)} proposals. Click a column header to sort.")
        st.dataframe(f[show].sort_values(["likely_institute", "institute_score"], ascending=[True, False]),
                     hide_index=True, use_container_width=True, height=650,
                     column_config={"title": st.column_config.TextColumn(width="large"),
                                    "summary": st.column_config.TextColumn(width="large"),
                                    "agency_just": st.column_config.TextColumn("model's agency reason",
                                                                               width="large")})

    with tabs[2]:
        opts = (f["id"] + " · " + f["title"].str.slice(0, 90)).tolist()
        pick = st.selectbox("Proposal", opts) if opts else None
        if pick:
            pid = pick.split(" · ")[0]
            r = f[f["id"] == pid].iloc[0]
            st.subheader(r["title"])
            st.markdown(f"**{pid}** · {r['PI']} · {r['institution']} · track **{r['track']}** · "
                        f"marked by **{r['marked_by']}**")
            st.markdown(f"**Likely institute:** {r['likely_institute']} (score {r['institute_score']})"
                        + (f" · also {r['also']}" if r["also"] else "") + f" · scores: {r['top3']}")
            if r["comment"]:
                st.info(f"Your comment: {r['comment']}" + (f" (flag {r['my_flag']})" if r["my_flag"] else ""))
            for lab, c in (("Model summary", "summary"), ("Model's agency reason", "agency_just"),
                           ("Bio-role summary", "prov_summary"), ("Handoff / note", "handoff_to")):
                if r[c]:
                    st.markdown(f"**{lab}:** {r[c]}")
            st.markdown(f"**Data kinds:** {r['data_kinds'] or '—'} · **Resources:** {r['resources'] or '—'} · "
                        f"**Agencies named:** {r['agencies_named'] or '—'}")
            if not r["has_text"]:
                st.warning(f"No description found at {desc / (pid + '.txt')}")
            for lab, lst in snips.get(pid, {}).items():
                with st.expander(f"{lab} ({len(lst)} snippets)", expanded=lab == r["likely_institute"]):
                    for s in lst:
                        st.markdown(f"- {s}")

    with tabs[3]:
        out = f[show].sort_values(["likely_institute", "institute_score"], ascending=[True, False])
        st.download_button("Download CSV", out.to_csv(index=False), "nih_proposals.csv", "text/csv")
        try:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf) as xw:
                out.to_excel(xw, sheet_name="All", index=False)
                for inst, g in out.groupby("likely_institute"):
                    g.to_excel(xw, sheet_name=re.sub(r"[\[\]:*?/\\]", "", inst)[:31], index=False)
            st.download_button("Download Excel (a sheet per institute)", buf.getvalue(), "nih_proposals.xlsx")
        except ImportError:
            st.caption("Install openpyxl for the Excel download.")
        st.caption("Contains proposal titles and summaries: keep it local.")

    with tabs[4]:
        st.markdown("Score = 5 × name or acronym mentions + 3 × topic words in the title + topic words in "
                    "the text. Top score ≥ 3 → likely institute, else *unclear*. 'also' lists institutes "
                    "scoring at least half the top. Acronyms match in capitals only.")
        st.dataframe(pd.DataFrame([{"institute": k, "names / acronyms": n, "topic words": t}
                                   for k, (n, t) in INSTITUTES.items()]), hide_index=True,
                     use_container_width=True)


main()
