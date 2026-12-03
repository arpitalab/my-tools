"""List proposal IDs from SOLR whose title (or other fields) contains a keyword, as an
ids.txt for solr_fetch_descriptions.py and pdf_batch_extract.py --ids.

Needs the NSF VPN.

    python solr_keyword_ids.py "biological design"
    python solr_keyword_ids.py "biological design" "biodesign" --year 2026        # either phrase
    python solr_keyword_ids.py "synthetic" "biology" --all                         # both words
    python solr_keyword_ids.py "biodesign*" --dir BIO --status pending --out bd_ids.txt
    python solr_keyword_ids.py "biological design" --in title summary              # title or summary

Each keyword is matched as a phrase in the title, in any case. A trailing * is a
prefix wildcard (design* matches design, designer, designing). Several keywords
match any of them, or all of them with --all.

Collaborative proposals (one SOLR record per institution, same title) are reduced
to one ID by default: the first by ID, with the others in the CSV's collab_ids
column. Use --keep-collab to list every part.

Writes --out (default output/keyword_ids.txt, one ID per line) and a .csv next to
it with id, title, PI, institution, year, status, directorate, division.
Then:
    python solr_fetch_descriptions.py output/keyword_ids.txt
"""

import argparse
import csv
import re
import sys
from pathlib import Path

SOLR_URL = "http://dis-checker-a01.ad.nsf.gov/solr/proposals/"
STATUS = {
    "awarded": '("Proposal has been awarded" OR "Pending, PM recommends award" OR "Recommended for award, DDConcurred")',
    "declined": '("Decline, DDConcurred" OR "Pending, PM recommends decline")',
    "pending": '("Pending, Review Package Produced" OR "Pending, Assigned to PM")',
}
FIELDS = "id,title,pi_name,inst,received_year,status,directorate,division"
COLLAB_RE = re.compile(r"^\s*(collaborative research|collaborative)\s*[:\-]\s*", re.I)


def term_clause(term: str, fields: list[str]) -> str:
    t = term.strip()
    if t.endswith("*") and " " not in t:  # prefix wildcard on a single word
        q = re.sub(r'([+\-&|!(){}\[\]^"~?:\\/])', r"\\\1", t[:-1].lower()) + "*"
    else:
        q = '"' + t.replace('"', '\\"') + '"'
    return "(" + " OR ".join(f"{f}:{q}" for f in fields) + ")"


def build_query(a) -> str:
    joiner = " AND " if a.all else " OR "
    clauses = ["(" + joiner.join(term_clause(t, a.in_fields) for t in a.keywords) + ")"]
    if a.dir:
        clauses.append(f"directorate:{a.dir.upper()}")
    if a.year:
        lo, _, hi = a.year.partition("-")
        clauses.append(f"received_year:[{lo} TO {hi or lo}]")
    if a.status:
        clauses.append("status:" + STATUS.get(a.status.lower(), f'"{a.status}"'))
    if a.extra:
        clauses.append(f"({a.extra})")
    return " AND ".join(clauses)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("keywords", nargs="+", help="words or phrases to find")
    ap.add_argument("--all", action="store_true", help="require every keyword (default: any of them)")
    ap.add_argument("--in", dest="in_fields", nargs="+", default=["title"],
                    help="fields to search (default: title; e.g. --in title summary)")
    ap.add_argument("--dir", help="directorate, e.g. BIO")
    ap.add_argument("--year", help="received year, or a range like 2024-2026")
    ap.add_argument("--status", help="awarded | declined | pending, or an exact SOLR status string")
    ap.add_argument("--extra", help='raw SOLR clause added with AND, e.g. \'division:"MCB"\'')
    ap.add_argument("--keep-collab", action="store_true", help="list every part of collaborative proposals")
    ap.add_argument("--max", type=int, default=5000, help="stop after this many records (default 5000)")
    ap.add_argument("--out", default="output/keyword_ids.txt")
    ap.add_argument("--timeout", type=int, default=60)
    a = ap.parse_args()

    import pysolr

    q = build_query(a)
    print(f"query: {q}")
    solr = pysolr.Solr(SOLR_URL, timeout=a.timeout)
    docs, start, page = [], 0, 500
    try:
        while True:
            res = solr.search(q, fl=FIELDS, rows=page, start=start, sort="id asc")
            docs += list(res)
            start += page
            if start >= min(res.hits, a.max):
                break
    except (pysolr.SolrError, OSError) as e:
        sys.exit(f"SOLR error (on the VPN?): {e}")
    print(f"{res.hits} SOLR records" + (f" (stopped at --max {a.max})" if res.hits > a.max else ""))

    def val(d, k):
        v = d.get(k, "")
        return "; ".join(map(str, v)) if isinstance(v, list) else str(v)

    rows = {}
    for d in sorted(docs, key=lambda d: str(d.get("id"))):
        key = str(d.get("id")) if a.keep_collab else COLLAB_RE.sub("", val(d, "title")).strip().lower()
        if key in rows:
            rows[key]["collab_ids"].append(str(d.get("id")))
            continue
        rows[key] = {"id": str(d.get("id")), "title": val(d, "title"), "PI": val(d, "pi_name"),
                     "institution": val(d, "inst"), "year": val(d, "received_year"), "status": val(d, "status"),
                     "directorate": val(d, "directorate"), "division": val(d, "division"), "collab_ids": []}

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(r["id"] + "\n" for r in rows.values()))
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(next(iter(rows.values()), {"id": ""}).keys()) or ["id"])
        w.writeheader()
        for r in rows.values():
            w.writerow({**r, "collab_ids": "; ".join(r["collab_ids"])})
    n_collab = sum(1 for r in rows.values() if r["collab_ids"])
    print(f"{len(rows)} proposals" + ("" if a.keep_collab else f" ({n_collab} collaborative sets reduced to one ID)"))
    for r in list(rows.values())[:10]:
        print(f"  {r['id']}  {r['year']}  {r['title'][:90]}")
    if len(rows) > 10:
        print("  ...")
    print(f"wrote {out} and {out.with_suffix('.csv')}\nnext: python solr_fetch_descriptions.py {out}")


if __name__ == "__main__":
    main()
