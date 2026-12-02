"""Build a JSON schema (for pdf_batch_extract.py --schema) from the output-format
example in a rubric .md, so the schema always matches the rubric's own keys.

    python schema_from_rubric.py my-rubric.md                     # writes my-rubric-schema.json
    python schema_from_rubric.py my-rubric.md --dim-max 4 --overall-max 5 --out my-schema.json

It reads the last ```json block in the rubric (like "Part C - Required output format"
in the r08 rubric) and turns each placeholder into a type:
    <score>                         integer; 0..--dim-max inside dimension_scores, 0..--overall-max elsewhere
                                    (with --continuous: a number from 0 to 1)
    <true | false>                  boolean
    "<A | B | C>"                   one of A, B, C
    "<one of: A, B, C>"             one of A, B, C
    ["<zero or more of: A, B>"]     a list of A/B
    any other "<...>" text          string
Every key in the example is required. Check the printed summary, then run 3-5 proposals
before a full run.
"""

import argparse
import json
import re
import sys
from pathlib import Path


def find_block(md: str) -> str:
    blocks = re.findall(r"```json\s*\n(.*?)```", md, re.S)
    if not blocks:
        sys.exit("no ```json block found in the rubric")
    return blocks[-1]


def to_json(block: str):
    # unquoted placeholders such as <score> or <true | false> -> quoted markers
    out, i, in_str = [], 0, False
    while i < len(block):
        ch = block[i]
        if in_str:
            out.append(ch)
            if ch == "\\":
                out.append(block[i + 1:i + 2])
                i += 1
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
            out.append(ch)
        elif ch == "<" and ">" in block[i:]:
            j = block.index(">", i)
            out.append('"@@RAW@@' + block[i + 1:j].replace('"', "'") + '"')
            i = j
        else:
            out.append(ch)
        i += 1
    fixed = "".join(out)
    fixed = re.sub(r",(\s*[}\]])", r"\1", fixed)  # trailing commas
    try:
        return json.loads(fixed)
    except json.JSONDecodeError as e:
        sys.exit(f"couldn't read the ```json block as JSON ({e}). Near: {fixed[max(0, e.pos - 80):e.pos + 40]!r}")


def options(text: str):
    """'A | B | C' or 'one of: A, B, C' -> [A, B, C], else None."""
    t = text.strip()
    m = re.match(r"(?i)(?:zero|one|two)?\s*(?:or more|to \w+)?\s*(?:of the same codes.*)?\s*of\s*:\s*(.+)$", t) or \
        re.match(r"(?i)one of\s*:\s*(.+)$", t)
    if m:
        opts = [o.strip() for o in m.group(1).split(",")]
    elif "|" in t:
        opts = [o.strip() for o in t.split("|")]
    else:
        return None
    if len(opts) < 2 or any(not o or len(o) > 40 for o in opts):
        return None
    return opts


def schema_for(v, path, a):
    if isinstance(v, dict):
        return {"type": "object", "properties": {k: schema_for(x, path + [k], a) for k, x in v.items()},
                "required": list(v)}
    if isinstance(v, list):
        item = v[0] if v else ""
        if isinstance(item, str):
            inner = re.fullmatch(r"<(.*)>", item.strip(), re.S)
            opts = options(inner.group(1)) if inner else None
            return {"type": "array", "items": {"type": "string", "enum": opts} if opts else {"type": "string"}}
        return {"type": "array", "items": schema_for(item, path + ["[]"], a)}
    if isinstance(v, bool):
        return {"type": "boolean"}
    if isinstance(v, int):
        return {"type": "integer"}
    if isinstance(v, str):
        if v.startswith("@@RAW@@"):
            raw = v[len("@@RAW@@"):].strip()
            if re.fullmatch(r"(?i)true\s*\|\s*false|false\s*\|\s*true|bool(?:ean)?", raw):
                return {"type": "boolean"}
            if re.search(r"(?i)score|int|number|\d", raw):
                if a.continuous:
                    return {"type": "number", "minimum": 0, "maximum": 1}
                top = a.dim_max if "dimension_scores" in path else a.overall_max
                return {"type": "integer", "enum": list(range(0, top + 1))}
            opts = options(raw)
            return {"type": "string", "enum": opts} if opts else {"type": "string"}
        inner = re.fullmatch(r"<(.*)>", v.strip(), re.S)
        opts = options(inner.group(1)) if inner and "<" not in inner.group(1) else None
        return {"type": "string", "enum": opts} if opts else {"type": "string"}
    return {"type": "string"}


def describe(s, indent=0, out=None):
    out = [] if out is None else out
    for k, p in s.get("properties", {}).items():
        t = p["type"]
        extra = ""
        if "enum" in p:
            extra = " " + "/".join(map(str, p["enum"]))
        elif t == "array" and "enum" in p["items"]:
            extra = " of " + "/".join(p["items"]["enum"])
        out.append("  " * indent + f"{k}: {t}{extra}")
        if t == "object":
            describe(p, indent + 1, out)
        elif t == "array" and p["items"].get("type") == "object":
            describe(p["items"], indent + 1, out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rubric")
    ap.add_argument("--dim-max", type=int, default=3, help="top dimension score (default 3, i.e. 0-3)")
    ap.add_argument("--overall-max", type=int, default=5, help="top overall score (default 5, i.e. 0-5)")
    ap.add_argument("--continuous", action="store_true",
                    help="scores are decimals from 0 to 1 (e.g. 0.63) instead of whole numbers")
    ap.add_argument("--out", help="default: <rubric name without -rubric>-schema.json next to the rubric")
    a = ap.parse_args()

    rp = Path(a.rubric)
    example = to_json(find_block(rp.read_text(errors="replace")))
    schema = schema_for(example, [], a)
    out = Path(a.out) if a.out else rp.with_name(re.sub(r"-?rubric$", "", rp.stem) + "-schema.json")
    out.write_text(json.dumps(schema, indent=2) + "\n")
    print("\n".join(describe(schema)))
    rng = "all scores 0-1 decimals" if a.continuous else \
        f"dimension scores 0-{a.dim_max}, overall 0-{a.overall_max}; change with --dim-max / --overall-max"
    print(f"\nwrote {out}  ({rng})")


if __name__ == "__main__":
    main()
