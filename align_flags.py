"""Line our flags up with the master sheet, ready to copy and paste.

Reads the master Excel sheet (all proposals, in its own order) and our flags (as
bio_triage_app.py shows them), and writes three columns, proposal ID, our flag and
your comment (from bio_flags.csv), with exactly one row per master row in the
master's order. Master rows we didn't
flag get an empty flag, so a single paste lines up row for row. The master is only
read, never changed.

    # flags as the triage app shows them (recommendation + your overrides in bio_flags.csv)
    python align_flags.py master.xlsx
    python align_flags.py master.xlsx --sheet "All proposals" --id-col "Proposal ID"

    # or from a file exported with the app's Download button
    python align_flags.py master.xlsx bio_triage.csv

Writes output/aligned_flags.xlsx and .csv (local), and prints:
  - which master row the first output row belongs to (where to start pasting)
  - flagged proposals that are NOT in the master (they need adding by hand)
  - master IDs that appear more than once

Paste with any filters in the master turned off, or Excel will skip hidden rows.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ID_RE = re.compile(r"\d{7}")


def clean_id(v) -> str | None:
    s = str(v).strip()
    if re.fullmatch(r"\d{7}\.0+", s):
        s = s.split(".")[0]
    return s if ID_RE.fullmatch(s) else None


def read_table(path: Path, sheet=None, header=0) -> dict[str, pd.DataFrame]:
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=sheet if sheet is not None else None, header=header, dtype=str)
    return {path.name: pd.read_csv(path, dtype=str, header=header)}


def load_master(path: Path, sheet, id_col):
    """-> (list of master IDs, one per sheet row from the first data row on; Excel row of the first)."""
    sheets = read_table(path, sheet, header=None)
    name, raw = (sheet, sheets) if isinstance(sheets, pd.DataFrame) else max(
        sheets.items(), key=lambda kv: kv[1].map(lambda v: clean_id(v) is not None).sum().max())
    if not isinstance(raw, pd.DataFrame):
        raw = raw[name]
    if id_col is not None:
        hdr_hits = [(r, c) for r in range(min(20, len(raw))) for c in raw.columns
                    if str(raw.iat[r, c]).strip().lower() == str(id_col).strip().lower()]
        if hdr_hits:
            col = hdr_hits[0][1]
        elif str(id_col).isdigit():
            col = int(id_col) - 1
        else:
            sys.exit(f"--id-col {id_col!r} not found in the first 20 rows of sheet {name!r}")
    else:
        col = raw.map(lambda v: clean_id(v) is not None).sum().idxmax()
    ids = raw[col].map(clean_id)
    first = ids.first_valid_index()
    if first is None:
        sys.exit(f"no 7-digit proposal IDs found in sheet {name!r}")
    last = ids.last_valid_index()
    body = raw[col].iloc[first:last + 1]
    header = str(raw.iat[first - 1, col]) if first > 0 else "(none)"
    return name, header, first + 1, [clean_id(v) or "" for v in body], [str(v) if pd.notna(v) else "" for v in body]


def load_flags(path: Path, flag_col: str) -> tuple[dict, dict]:
    flags, comments = {}, {}
    for name, df in read_table(path).items():
        cols = {c.lower(): c for c in df.columns}
        idc = cols.get("id") or cols.get("proposal_id") or next(
            (c for c in df.columns if df[c].map(lambda v: clean_id(v) is not None).mean() > 0.5), None)
        fc = cols.get(flag_col.lower())
        cc = cols.get("comment")
        if idc is None or fc is None:
            continue  # e.g. a notes sheet
        for i, f, c in zip(df[idc], df[fc], df[cc] if cc else [""] * len(df)):
            pid = clean_id(i)
            if pid and isinstance(f, str) and f.strip():
                flags[pid] = f.strip()
            if pid and isinstance(c, str) and c.strip():
                comments[pid] = c.strip()
    if not flags:
        sys.exit(f"no id + '{flag_col}' columns with values found in {path}")
    return flags, comments


def flags_from_app(pool: Path) -> tuple[dict, dict]:
    """The triage app's final flags: its recommendation for every BIO-relevant
    proposal, then your overrides from bio_flags.csv (which stores only overrides)."""
    import logging
    logging.getLogger("streamlit").setLevel(logging.ERROR)  # "no runtime" warnings outside streamlit
    src = (Path(__file__).resolve().parent / "bio_triage_app.py").read_text().rsplit("\nmain()", 1)[0]
    ns: dict = {}
    exec(compile(src, "bio_triage_app.py", "exec"), ns)  # its functions only; the app isn't started
    if not pool.is_file():
        sys.exit(f"{pool} not found (write it from the dashboard's Final pool tab, or give --pool)")
    d = pd.read_csv(pool, dtype=str).fillna("")
    res = pool.parent / "all.jsonl"
    if res.is_file():
        d = d.merge(ns["load_results"](str(res), res.stat().st_mtime), on="id", how="left")
    found = sorted(Path("output").glob("bio_role*/all.jsonl"), key=lambda p: p.stat().st_mtime)
    if found:
        br = ns["load_bio_role"](str(found[-1]), found[-1].stat().st_mtime)
        d = d.drop(columns=[c for c in br.columns if c != "id" and c in d.columns]).merge(br, on="id", how="left")
        print(f"bio-role results: {found[-1]}")
    for c in ("title", "final_directorate", "basis", "ours", "theirs", "prov_call", "human_clinical",
              "organisms", "bio_questions"):
        if c not in d.columns:
            d[c] = ""
    d = d.fillna("")
    d["prov_call"] = d["prov_call"].map(ns["norm_call"])
    rel = (d["final_directorate"] == "BIO") | d["ours"].map(ns["has_bio"]) | d["theirs"].map(ns["has_bio"]) | \
        d["prov_call"].ne("")
    d = d[rel]
    flags = dict(zip(d["id"], d.apply(ns["recommend"], axis=1).map(lambda t: t[0])))
    fp = pool.parent / "bio_flags.csv"
    n_over, comments = 0, {}
    if fp.is_file():
        for _, r in pd.read_csv(fp, dtype=str).fillna("").iterrows():
            pid = clean_id(r.get("id", ""))
            if not pid:
                continue
            if r.get("my_flag") in ("1", "2", "x"):
                flags[pid] = r["my_flag"]
                n_over += 1
            if str(r.get("comment", "")).strip():
                comments[pid] = str(r["comment"]).strip()
    print(f"flags rebuilt as in the triage app: {len(flags)} proposals ({n_over} overridden by you, "
          f"{len(comments)} with comments, from {fp if fp.is_file() else 'no bio_flags.csv'})")
    return flags, comments


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("master", help="the master Excel sheet (read only)")
    ap.add_argument("flags", nargs="?",
                    help="optional: a bio_triage.csv/.xlsx export from the app. Default: rebuild the flags "
                         "from final_pool.csv + bio_flags.csv exactly as the app shows them")
    ap.add_argument("--pool", default="output/ai_datasets_r08/final_pool.csv",
                    help="final_pool.csv; bio_flags.csv is read from the same folder")
    ap.add_argument("--sheet", help="master sheet name (default: the sheet with the most proposal IDs)")
    ap.add_argument("--id-col", help="master ID column: its header text, or its number (1 = column A). "
                                     "Default: the column with the most 7-digit IDs")
    ap.add_argument("--flag-col", default="flag", help="flag column in the flags file (default: flag)")
    ap.add_argument("--blank", default="", help="what to write for master rows we didn't flag (default: empty)")
    ap.add_argument("--out", default="output/aligned_flags")
    args = ap.parse_args()

    fp = Path(args.flags) if args.flags else None
    if fp and fp.name.startswith("bio_flags"):  # overrides only: rebuild the full set from that folder
        print(f"{fp.name} holds only your overrides; rebuilding every flag as the triage app does")
        args.pool = str(fp.parent / "final_pool.csv")
        fp = None
    flags, comments = load_flags(fp, args.flag_col) if fp else flags_from_app(Path(args.pool))

    sheet, header, first_row, ids, raw = load_master(Path(args.master), args.sheet, args.id_col)
    out_rows = [(pid or raw_v, flags.get(pid, args.blank) if pid else "", comments.get(pid, "") if pid else "")
                for pid, raw_v in zip(ids, raw)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(out_rows, columns=["proposal_id", "our_flag", "comment"])
    df.to_csv(out.with_suffix(".csv"), index=False)
    try:
        df.to_excel(out.with_suffix(".xlsx"), index=False)
        wrote = f"{out.with_suffix('.xlsx')} and {out.with_suffix('.csv')}"
    except ImportError:
        wrote = f"{out.with_suffix('.csv')} (no openpyxl, so no .xlsx)"

    in_master = {p for p in ids if p}
    missing = sorted(p for p in flags if p not in in_master)
    dups = sorted({p for p in ids if p and ids.count(p) > 1})
    counts = pd.Series([f for _, f, _ in out_rows if f]).value_counts()
    lost_comments = sorted(p for p in comments if p not in in_master and p not in flags)
    print(f"master: sheet {sheet!r}, ID column header {header!r}, {len(ids)} rows "
          f"(Excel rows {first_row}-{first_row + len(ids) - 1}), {len(in_master)} distinct IDs")
    print(f"flags: {len(flags)} proposals; matched in master: {len(flags) - len(missing)}; "
          f"written: " + ", ".join(f"{k} = {v}" for k, v in counts.items()))
    if missing:
        print(f"! {len(missing)} flagged proposals are NOT in the master: {', '.join(missing[:20])}"
              + (" ..." if len(missing) > 20 else ""))
    n_com = sum(1 for _, _, c in out_rows if c)
    print(f"comments written: {n_com} rows")
    if lost_comments:
        print(f"! {len(lost_comments)} commented (unflagged) proposals are NOT in the master: "
              f"{', '.join(lost_comments[:20])}" + (" ..." if len(lost_comments) > 20 else ""))
    if dups:
        print(f"! {len(dups)} IDs appear more than once in the master (each copy gets the flag): "
              f"{', '.join(dups[:10])}" + (" ..." if len(dups) > 10 else ""))
    blanks = sum(1 for p in ids if not p)
    if blanks:
        print(f"  {blanks} master rows in that range have no ID; their flag is left empty")
    print(f"wrote {wrote}")
    print(f"paste: copy the our_flag and comment columns (without headers) into the master starting at row {first_row}, "
          "with filters off. Check a few rows: proposal_id should match the master's ID on the same row.")


if __name__ == "__main__":
    main()
