# config.py

import os
from pathlib import Path

# === General Settings ===

# Date range for all downloads
START_DATE = "2012-01-01"
END_DATE = "2025-05-28"

# === Dynamic Paths (project-relative) ===

# Project root (the directory containing this config file)
PROJECT_ROOT = Path(__file__).resolve().parent

# Path to Factors.xlsx
FACTORS_XLSX_PATH = PROJECT_ROOT.parent / "data" / "Factors.xlsx"

# Output directory for downloaded CSVs
DOWNLOAD_DIR = PROJECT_ROOT.parent / "data" / "downloads"

# FRED API Key
# Set via environment variable, e.g. export FRED_API_KEY=...
FRED_API_KEY = os.environ.get("FRED_API_KEY")

COMBINED_DATA = str(PROJECT_ROOT.parent / "data" / "combined_data_cleaned.csv")