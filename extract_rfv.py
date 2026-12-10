"""Builds data\\rfv_lookup.csv (reason-for-visit codes -> readable descriptions) from the NHAMCS documentation PDFs,
and prints checks for how NOCHRON / TOTCHRON / ARREMS / IMMEDR are coded. Run once. Needs: pip install pypdf"""
import re, glob, os
from pathlib import Path
import pandas as pd
from pypdf import PdfReader
ROOT = Path(__file__).resolve().parent
CH = ["ASTHMA", "COPD", "CHF", "CAD", "HTN", "DIABTYP1", "DIABTYP2", "CKD", "CANCER", "DEPRN", "OBESITY"]
d = pd.read_csv(ROOT / "data" / "processed" / "nhamcs_ed_processed.csv.gz", usecols=[f"RFV{i}" for i in range(1, 6)] + CH + ["TOTCHRON", "NOCHRON", "ARREMS", "IMMEDR"])
codes = pd.concat([d[f"RFV{i}"] for i in range(1, 6)]).dropna(); codes = codes[codes > 0].round().astype(int)
counts = codes.value_counts(); need = set(counts.index); print(f"{len(need)} distinct reason-for-visit codes in the data")

docs = sorted(glob.glob(os.path.expanduser("~/Downloads/doc*.pdf")), key=lambda f: re.search(r"doc(\d\d)", os.path.basename(f)).group(1), reverse=True)
found = {}
pat = re.compile(r"^(\d{4})\.(\d)\s+(.+?)\s*$")
for f in docs:
    if not need - set(found): break
    print("reading", os.path.basename(f), flush=True); parent = {}
    for pg in PdfReader(f).pages:
        for line in (pg.extract_text() or "").splitlines():
            m = pat.match(line.strip())
            if not m: continue
            a, b, desc = m.groups(); code = int(a + b)
            if b == "0": parent[a] = desc; full = desc
            else: full = f"{parent[a]} - {desc}" if a in parent else desc
            found.setdefault(code, (f"{a}.{b}", full))
rows = [dict(code=c, rfv=found[c][0], description=found[c][1], n=int(counts[c])) for c in counts.index if c in found]
out = pd.DataFrame(rows).sort_values("n", ascending=False); (ROOT / "data").mkdir(exist_ok=True)
out.to_csv(ROOT / "data" / "rfv_lookup.csv", index=False)
print(f"saved data\\rfv_lookup.csv with {len(out)} codes; {len(need) - len(out)} codes not found in the PDFs")
print(out.head(8).to_string(index=False))

print("\n--- coding checks (paste these) ---")
anyflag = d[CH].fillna(0).sum(1) > 0
print("NOCHRON vs any chronic flag ticked:\n", pd.crosstab(d.NOCHRON, anyflag))
print("TOTCHRON minus sum of the 11 flags (describe):\n", (d.TOTCHRON - d[CH].fillna(0).sum(1)).describe().round(2).to_string())
print("ARREMS counts:", d.ARREMS.value_counts().to_dict()); print("IMMEDR counts:", d.IMMEDR.value_counts().to_dict())
