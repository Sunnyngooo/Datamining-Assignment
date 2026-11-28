"""Title normalization used to group duplicate papers during SPECTER2 CV."""

import pandas as pd


def normalize_title(values: pd.Series) -> pd.Series:
    return (
        values.fillna("")
        .astype(str)
        .str.casefold()
        .str.replace(r"[^\w\s]", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
