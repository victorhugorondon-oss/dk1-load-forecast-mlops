"""Build the small input file used by the API, the dashboard and the tests.

It keeps only the columns the served models need, from December 2023 (lag history)
to the end of the 2024 test year, so the repository stays light.

Usage:
    python scripts/make_demo_data.py --data path/to/00_MAESTRO_DK1.csv
"""

import argparse
from pathlib import Path

from dk1forecast.config import PROJECT_ROOT
from dk1forecast.data import load_master

KEEP = ["target", "load_rt", "price", "temp_d1", "temp_d2", "temp_d3", "solar_fc", "windon_fc", "windoff_fc"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", default=PROJECT_ROOT / "data" / "dk1_inputs_2024.parquet", type=Path)
    args = parser.parse_args()
    df = load_master(args.data).loc["2023-12-01":"2024-12-31 23:00", KEEP]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out)
    print(f"Saved {len(df)} rows x {df.shape[1]} columns to {args.out}")


if __name__ == "__main__":
    main()
