"""Check each DOI and title against deposited Crossref metadata."""

from concurrent.futures import ThreadPoolExecutor
import csv
import difflib
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/bibliography"
OUT.mkdir(parents=True, exist_ok=True)
parts = re.split(r"(?=^@\w+\{)", (ROOT / "paper/references.bib").read_text(), flags=re.M)
entries = []
for part in parts:
    match = re.match(r"@(\w+)\{([^,]+),", part)
    if not match:
        continue
    doi = re.search(r"\bdoi\s*=\s*\{([^}]+)\}", part, re.I)
    title = re.search(r"\btitle\s*=\s*\{\{?(.+?)\}\}?\s*,", part, re.I | re.S)
    entries.append((match.group(2), match.group(1), doi.group(1) if doi else "", title.group(1) if title else ""))


def canonical(value):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def check(entry):
    key, kind, doi, title = entry
    if not doi:
        return dict(key=key, kind=kind, doi="", cited_title=title, deposited_title="", similarity="", status="no_doi")
    try:
        url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
        request = urllib.request.Request(url, headers={"User-Agent": "RepairPrintResearchAudit/0.2 (scholarly metadata verification)"})
        with urllib.request.urlopen(request, timeout=25) as stream:
            work = json.load(stream)["message"]
        deposited = work.get("title", [""])[0]
        similarity = difflib.SequenceMatcher(None, canonical(title), canonical(deposited)).ratio()
        status = "matched" if similarity >= 0.93 else "title_review"
        return dict(key=key, kind=kind, doi=doi, cited_title=title, deposited_title=deposited,
                    similarity=round(similarity, 4), status=status)
    except Exception as error:
        return dict(key=key, kind=kind, doi=doi, cited_title=title, deposited_title="", similarity="",
                    status="lookup_failed:" + type(error).__name__)


with ThreadPoolExecutor(max_workers=5) as pool:
    rows = list(pool.map(check, entries))
with (OUT / "crossref_verification.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps({"entries": len(rows), "statuses": {status: sum(r["status"] == status for r in rows)
                                                  for status in sorted({r["status"] for r in rows})}}, indent=2))
