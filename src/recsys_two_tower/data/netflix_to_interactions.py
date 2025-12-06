from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_NETFLIX_DIR = PROJECT_ROOT / "data" / "raw" / "netflix"
OUT_PATH = PROJECT_ROOT / "data" / "raw" / "interactions_netflix.csv"


def iter_ratings_file(path: Path) -> Iterable[Tuple[int, int, int, str]]:
    """
    Parse a Netflix 'combined_data_X.txt' file.

    Format:
        MovieID:
        UserID,Rating,Date

    Example:
        1:
        1488844,3,2005-09-06
        822109,5,2005-05-13
    """
    movie_id: Optional[int] = None

    with path.open("r", encoding="latin-1") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            # Movie ID line ends with a colon
            if line.endswith(":"):
                movie_id = int(line[:-1])
                continue

            # Rating line: user_id,rating,date
            if movie_id is not None:
                user_id_str, rating_str, date_str = line.split(",")
                yield movie_id, int(user_id_str), int(rating_str), date_str


def build_interactions_csv(
    raw_dir: Path = RAW_NETFLIX_DIR,
    out_path: Path = OUT_PATH,
    max_rows: int | None = 1_000_000,
) -> None:
    """
    Convert Netflix text format into a flat CSV:

        movie_id,user_id,rating,date

    max_rows limits output for fast experimentation.
    """
    files = sorted(raw_dir.glob("combined_data_*.txt"))
    if not files:
        raise FileNotFoundError(f"No combined_data_*.txt files found in {raw_dir}")

    rows = []
    for fp in files:
        print(f"[INFO] Reading {fp}")
        for movie_id, user_id, rating, date in iter_ratings_file(fp):
            rows.append((movie_id, user_id, rating, date))

            if max_rows is not None and len(rows) >= max_rows:
                print(f"[INFO] max_rows={max_rows} reached, stopping early.")
                break

        if max_rows is not None and len(rows) >= max_rows:
            break

    df = pd.DataFrame(rows, columns=["movie_id", "user_id", "rating", "date"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"[INFO] Wrote {len(df):,} rows → {out_path}")


if __name__ == "__main__":
    build_interactions_csv()