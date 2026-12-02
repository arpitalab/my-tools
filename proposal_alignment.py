"""Score proposals for alignment with a priority area (e.g. Foundations of Biological
Design) using a rubric with decimal 0-1 scores, a weighted overall score and caps.

Two steps:

1. run: score each proposal with the local model. This is pdf_batch_extract.py
   unchanged (same options: --ids, --out, --instructions, --schema, --format,
   --limit ...); the only difference is that the schema check also accepts
   decimal scores ("type": "number", checked against its minimum/maximum).

    caffeinate -i python proposal_alignment.py run solr_descriptions/descriptions --ids ids.txt \\
        --out output/fobd_r01 --instructions _fobd-r01-rubric.md --schema _fobd-r01-schema.json \\
        --format json 2>&1 | tee -a fobd.log

2. score: collect the results into one table, and recompute the overall score
   from the rubric's own rule, because the model's arithmetic isn't reliable. The
   weights (e.g. "D1 = 40%") and caps (e.g. "overall score <= D1 + 0.30",
   "If D1 <= 0.20, overall score <= 0.30") are read from the rubric's text; check
   the printed rule before trusting the numbers.

    python proposal_alignment.py score output/fobd_r01 --rubric _fobd-r01-rubric.md

   Writes <out>/alignment_scores.csv and .xlsx (local: quotes proposal text):
   id, title, D1..Dn, model's overall, computed overall, the cap that applied,
   the difference, the summary and every justification. Sorted by computed overall.

Make the schema with: python schema_from_rubric.py <rubric>.md --continuous
"""

import argparse
import json
import re
import sys
from pathlib import Path


# ---------------------------------------------------------------- run
def run(argv):
    import pdf_batch_extract as pbe

    orig = pbe.schema_problems

    def schema_problems(obj, schema, path=""):
        if schema.get("type") == "number":
            where = path or "top level"
            if not (isinstance(obj, (int, float)) and not isinstance(obj, bool)):
                return [f"{where}: expected a number"]
            lo, hi = schema.get("minimum"), schema.get("maximum")
            if (lo is not None and obj < lo) or (hi is not None and obj > hi):
                return [f"{where}: {obj} is outside {lo}-{hi}"]
            return []
        return orig(obj, schema, path)

    pbe.schema_problems = schema_problems  # the recursive calls look the name up here too
    sys.argv = ["pdf_batch_extract.py"] + argv
    pbe.main()


# ---------------------------------------------------------------- score
def parse_rule(rubric_text: str):
    t = rubric_text.replace("**", "").replace("<=", "≤")
    weights = {d.upper(): float(w) / 100 for d, w in re.findall(r"\b(D\d+)\s*=\s*(\d+(?:\.\d+)?)\s*%", t)}
    if not weights:
        sys.exit("no weights like 'D1 = 30%' found in the rubric")
    margin = re.search(r"overall score\s*≤\s*(D\d+)\s*\+\s*(\d+(?:\.\d+)?)", t, re.I)
    ranges = re.findall(r"If\s+(?:(\d+(?:\.\d+)?)\s*<\s*)?(D\d+)\s*≤\s*(\d+(?:\.\d+)?)\s*,\s*overall score\s*≤\s*(\d+(?:\.\d+)?)", t, re.I)
    caps = []
    if margin:
        caps.append(("margin", margin.group(1).upper(), float(margin.group(2))))
    for lo, d, hi, ceil in ranges:
        caps.append(("range", d.upper(), (float(lo) if lo else None, float(hi), float(ceil))))
    return weights, caps


def describe_rule(weights, caps):
    s = "overall = " + " + ".join(f"{w:.2f}*{d}" for d, w in weights.items())
    if abs(sum(weights.values()) - 1) > 0.01:
        s += f"   (! weights add up to {sum(weights.values()):.2f})"
    for kind, d, v in caps:
        if kind == "margin":
            s += f"\n  cap: overall <= {d} + {v:.2f}"
        else:
            lo, hi, ceil = v
            s += f"\n  cap: if {'' if lo is None else f'{lo:.2f} < '}{d} <= {hi:.2f}, overall <= {ceil:.2f}"
    return s + "\n  the lowest ceiling applies; rounded to 2 decimals"


def compute(scores: dict, weights, caps):
    if any(scores.get(d) is None for d in weights):
        return None, "missing a dimension"
    raw = sum(w * scores[d] for d, w in weights.items())
    ceiling, why = 1.0, ""
    for kind, d, v in caps:
        x = scores.get(d)
        if x is None:
            continue
        if kind == "margin":
            c, lab = x + v, f"{d}+{v:.2f}"
        else:
            lo, hi, ceil = v
            if not ((lo is None or x > lo) and x <= hi):
                continue
            c, lab = ceil, f"{d}<={hi:.2f}"
        if c < ceiling:
            ceiling, why = c, lab
    final = round(min(raw, ceiling), 2)
    return final, (f"capped by {why} (weighted {raw:.2f})" if raw > ceiling + 1e-9 else "")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def titles_from(desc: Path) -> dict:
    import csv
    t = {}
    for name in ("pdf_manifest.csv", "manifest.csv"):
        m = desc.parent / name
        if m.is_file():
            with open(m, newline="", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    if r.get("id") and r.get("title"):
                        t[r["id"]] = r["title"]
    return t


def score(argv):
    ap = argparse.ArgumentParser(prog="proposal_alignment.py score")
    ap.add_argument("results", help="the --out folder of the run (its *.json files)")
    ap.add_argument("--rubric", required=True, help="the rubric .md the run used (weights and caps are read from it)")
    ap.add_argument("--desc", default="solr_descriptions/descriptions", help="for titles")
    ap.add_argument("--flag-diff", type=float, default=0.10,
                    help="report proposals where the model's overall differs from the computed one by more")
    a = ap.parse_args(argv)

    import pandas as pd

    weights, caps = parse_rule(Path(a.rubric).read_text(errors="replace"))
    print(describe_rule(weights, caps))

    res = Path(a.results)
    files = sorted(p for p in res.glob("*.json") if not p.name.startswith("_"))
    if not files:
        sys.exit(f"no .json results in {res}")
    desc = Path(a.desc)
    titles = titles_from(desc)
    rows, labels = [], {}
    for f in files:
        try:
            r = json.loads(f.read_text(errors="replace"))
        except json.JSONDecodeError:
            continue
        pid = Path(str(r.get("file", f.stem))).stem
        title = titles.get(pid, "")
        if not title and (desc / f"{pid}.txt").is_file():
            with open(desc / f"{pid}.txt", errors="replace") as fh:
                title = re.sub(r"^Proposal \d+:\s*", "", fh.readline().strip())
        row = {"id": pid, "title": title}
        dims = {}
        for k, v in (r.get("dimension_scores") or {}).items():
            m = re.match(r"(?i)(D\d+)", k)
            if m and isinstance(v, dict):
                d = m.group(1).upper()
                labels.setdefault(d, k)
                dims[d] = _num(v.get("score"))
                row[f"{d}_why"] = v.get("justification", "")
        for d in sorted(set(weights) | set(dims), key=lambda x: int(x[1:])):
            row[d] = dims.get(d)
        ov = r.get("overall_score") or {}
        row["model_overall"] = _num(ov.get("score") if isinstance(ov, dict) else ov)
        row["overall"], row["cap"] = compute(dims, weights, caps)
        row["diff"] = None if row["overall"] is None or row["model_overall"] is None else \
            round(row["model_overall"] - row["overall"], 2)
        row["summary"] = r.get("summary", "")
        if isinstance(ov, dict):
            row["overall_fit_to_dimension"] = ov.get("fit_to_dimension", "")
            row["overall_why"] = ov.get("justification", "")
        rows.append(row)

    df = pd.DataFrame(rows)
    dcols = sorted([c for c in df.columns if re.fullmatch(r"D\d+", c)], key=lambda x: int(x[1:]))
    first = ["id", "title"] + dcols + ["overall", "model_overall", "diff", "cap", "summary"]
    df = df[first + [c for c in df.columns if c not in first]].sort_values("overall", ascending=False)

    out = res / "alignment_scores"
    df.to_csv(out.with_suffix(".csv"), index=False)
    try:
        with pd.ExcelWriter(out.with_suffix(".xlsx")) as xw:
            df.to_excel(xw, sheet_name="scores", index=False)
            pd.DataFrame([{"dimension": d, "key in results": labels.get(d, ""), "weight": weights.get(d)}
                          for d in dcols]).to_excel(xw, sheet_name="rule", index=False)
        wrote = f"{out.with_suffix('.csv')} and .xlsx"
    except ImportError:
        wrote = f"{out.with_suffix('.csv')} (no openpyxl, so no .xlsx)"

    ok = df["overall"].notna()
    print(f"\n{len(df)} proposals ({(~ok).sum()} missing a dimension score)")
    if ok.any():
        bins = pd.cut(df.loc[ok, "overall"], [-0.01, 0.25, 0.5, 0.75, 1.0],
                      labels=["0-0.25", "0.26-0.50", "0.51-0.75", "0.76-1"]).value_counts().sort_index()
        print("computed overall: " + ", ".join(f"{k}: {v}" for k, v in bins.items()))
        print("mean by dimension: " + ", ".join(f"{d} {df[d].mean():.2f}" for d in dcols))
        print(f"capped: {(df['cap'] != '').sum()}")
    big = df[df["diff"].abs() > a.flag_diff]
    if len(big):
        print(f"! {len(big)} proposals where the model's own overall differs by more than {a.flag_diff} "
              f"(the table uses the computed one): " + ", ".join(big["id"].head(15))
              + (" ..." if len(big) > 15 else ""))
    print(f"wrote {wrote}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "score"):
        print(__doc__)
        sys.exit(1)
    (run if sys.argv[1] == "run" else score)(sys.argv[2:])


if __name__ == "__main__":
    main()
