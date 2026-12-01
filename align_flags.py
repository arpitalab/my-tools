"""Line up bio_flags.csv with the master sheet, ready to copy and paste.

Reads the proposal IDs in column A of the master Excel sheet (read only, never
changed) and writes three columns in the master's row order:

    proposal_id | our_flag (my_flag from bio_flags.csv) | comment (from bio_flags.csv)

Master proposals with no row in bio_flags.csv are left blank.

    python align_flags.py master.xlsx                         # bio_flags.csv from output/ai_datasets_r08/
    python align_flags.py master.xlsx path/to/bio_flags.csv --sheet "All proposals"

Writes output/aligned_flags.xlsx and .csv (local). Paste with filters off.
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


def read_flags_file(path: Path, fill_from_app: bool) -> tuple[dict, dict]:
    """flags + comments straight from bio_flags.csv (my_flag, comment). With
    fill_from_app, proposals whose my_flag is empty get the app's recommendation."""
    if not path.is_file():
        sys.exit(f"{path} not found")
    df = pd.read_csv(path, dtype=str).fillna("")
    cols = {c.lower(): c for c in df.columns}
    fc = cols.get("my_flag") or cols.get("flag")
    cc = cols.get("comment")
    idc = cols.get("id") or cols.get("proposal_id")
    if idc is None or fc is None:
        sys.exit(f"{path} needs an id column and a my_flag (or flag) column; it has {list(df.columns)}")
    flags, comments = {}, {}
    if fill_from_app:
        flags, _ = flags_from_app(path.parent / "final_pool.csv")
    for _, r in df.iterrows():
        pid = clean_id(r[idc])
        if not pid:
            continue
        if r[fc].strip():
            flags[pid] = r[fc].strip()
        if cc and r[cc].strip():
            comments[pid] = r[cc].strip()
    return flags, comments


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("master", help="the master Excel sheet (read only); proposal IDs are read from column A")
    ap.add_argument("flags", nargs="?", default="output/ai_datasets_r08/bio_flags.csv",
                    help="bio_flags.csv (default: output/ai_datasets_r08/bio_flags.csv)")
    ap.add_argument("--sheet", help="master sheet name (default: the first sheet)")
    ap.add_argument("--fill-recommended", action="store_true",
                    help="where bio_flags.csv has no flag, use the triage app's recommendation "
                         "(default: leave it blank)")
    ap.add_argument("--out", default="output/aligned_flags")
    args = ap.parse_args()

    flags, comments = read_flags_file(Path(args.flags), args.fill_recommended)

    mp = Path(args.master)
    if mp.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        raw = pd.read_excel(mp, sheet_name=args.sheet if args.sheet else 0, header=None, dtype=str, usecols=[0])
    else:
        raw = pd.read_csv(mp, header=None, dtype=str, usecols=[0])
    col = raw.iloc[:, 0]
    ids = col.map(clean_id)
    first, last = ids.first_valid_index(), ids.last_valid_index()
    if first is None:
        sys.exit("no 7-digit proposal IDs found in column A of the master")
    body = col.iloc[first:last + 1]
    out_rows = []
    for v in body:
        pid = clean_id(v)
        if pid:
            out_rows.append((pid, flags.get(pid, ""), comments.get(pid, "")))
        else:
            out_rows.append((str(v) if pd.notna(v) else "", "", ""))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(out_rows, columns=["proposal_id", "our_flag", "comment"])
    df.to_csv(out.with_suffix(".csv"), index=False)
    try:
        df.to_excel(out.with_suffix(".xlsx"), index=False)
        wrote = f"{out.with_suffix('.xlsx')} and {out.with_suffix('.csv')}"
    except ImportError:
        wrote = f"{out.with_suffix('.csv')} (no openpyxl, so no .xlsx)"

    in_master = {r[0] for r in out_rows if clean_id(r[0])}
    ours = set(flags) | set(comments)
    missing = sorted(ours - in_master)
    first_row = first + 1
    print(f"master column A: {len(out_rows)} rows (Excel rows {first_row}-{first_row + len(out_rows) - 1}), "
          f"{len(in_master)} distinct IDs")
    print(f"{args.flags}: {len(flags)} flags, {len(comments)} comments")
    print(f"written: {sum(1 for r in out_rows if r[1])} rows with a flag, "
          f"{sum(1 for r in out_rows if r[2])} with a comment; the rest are blank")
    if missing:
        print(f"! {len(missing)} proposals in {Path(args.flags).name} are NOT in the master: "
              f"{', '.join(missing[:20])}" + (" ..." if len(missing) > 20 else ""))
    print(f"wrote {wrote}")
    print(f"paste: copy our_flag and comment (without headers) into the master starting at row {first_row}, "
          "with filters off.")


if __name__ == "__main__":
    main()
