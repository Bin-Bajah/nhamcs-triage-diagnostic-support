"""Stage 1 data loading: fixed-width NHAMCS-ED ASCII files read with the column positions
parsed from each year's public use file documentation (layouts.json). Reads straight from the downloaded ZIP files."""
import json, io, os, zipfile
from pathlib import Path
import pandas as pd
from config import RAW_DIR

LAYOUT = json.load(open(Path(__file__).resolve().parent / "layouts.json"))
YEARS = [2016, 2017, 2018, 2019, 2020, 2021, 2022]

def raw_source(year):
    """Find ED{year}.zip (any capitalisation) in data/raw. Returns (zip_path, member_name) or (file_path, None)."""
    for p in sorted(Path(RAW_DIR).rglob("*")):
        if p.is_file() and p.name.lower() == f"ed{year}.zip":
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if os.path.basename(n).lower() == f"ed{year}":      # the data file has no extension
                        return p, n
        if p.is_file() and p.name.lower() == f"ed{year}":
            return p, None
    raise FileNotFoundError(f"ED{year}.zip not found under {RAW_DIR}")

def raw_path(year):
    p, n = raw_source(year)
    return p if n is None else Path(f"{p.name}::{n}")

def _open(year):
    p, n = raw_source(year)
    if n is None:
        return open(p, "rb")
    with zipfile.ZipFile(p) as z:
        return io.BytesIO(z.read(n))

def read_year(year, variables):
    """Read selected variables of one year as strings (no type conversion)."""
    lay = {r["name"]: r for r in LAYOUT[str(year)]}
    miss = [v for v in variables if v not in lay]
    if miss:
        raise KeyError(f"{year}: variables not in documentation layout: {miss}")
    specs = [(lay[v]["start"] - 1, lay[v]["end"]) for v in variables]
    df = pd.read_fwf(_open(year), colspecs=specs, names=variables, dtype=str,
                     header=None, na_filter=False, delimiter="\n")
    df = df.apply(lambda s: s.str.strip())
    df["FILE_YEAR"] = year
    return df
