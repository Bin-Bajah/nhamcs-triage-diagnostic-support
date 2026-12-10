"""Project paths. Everything is relative to the project folder, so it runs the same on Windows, macOS or Linux."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"            # put ED2016.zip ... ED2022.zip here
PROC_DIR = ROOT / "data" / "processed"
PROC_FILE = PROC_DIR / "nhamcs_ed_processed.csv.gz"
