#!/usr/bin/env python3
"""Validate Yelp hedging and certainty Parquet outputs."""

import numpy as np
import pandas as pd

SIZES = {
    "train": 398664,
    "dev": 51897,
    "test": 47184,
}

COLUMNS = [
    "review_id",
    "hedge_count",
    "certainty_count",
    "hedge_rate",
    "certainty_rate",
]

for split, expected in SIZES.items():

    features = pd.read_parquet(
        f"features/features_{split}.parquet",
        columns=["review_id", "n_sents"]
    )

    output = pd.read_parquet(
        f"hedging_certainty/hedging_features_{split}.parquet"
    )

    assert output.columns.tolist() == COLUMNS
    assert len(output) == len(features) == expected

    assert output.review_id.is_unique
    assert features.review_id.is_unique

    merged = output.merge(
        features,
        on="review_id",
        how="inner",
        validate="one_to_one"
    )

    assert len(merged) == expected

    n = merged["n_sents"].to_numpy()

    # The one known zero-sentence review has zero matches.
    if (n == 0).any():
        zero_rows = merged.loc[n == 0]
        assert zero_rows[
            ["hedge_count", "certainty_count"]
        ].eq(0).all().all()

    for kind in ["hedge", "certainty"]:

        counts = merged[f"{kind}_count"].to_numpy()
        rates = merged[f"{kind}_rate"].to_numpy()

        calculated = counts / np.where(n > 0, n, 1)

        assert np.all(counts >= 0)
        assert np.isfinite(rates).all()
        assert np.allclose(rates, calculated)

    print(f"{split.upper()}: PASS ({expected:,} reviews)")

print("\nALL YELP VALIDATIONS PASSED")
