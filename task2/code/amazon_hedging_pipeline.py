#!/usr/bin/env python3
"""Extract Amazon hedging and certainty features.

Uses the same lexical matching implementation and word lists as Yelp.
Retains only reviews present in Kayden's Amazon feature table.
Rates are NOT standardized.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from yelp_hedging_pipeline import (
    load_terms,
    extract_features,
    spotcheck_file,
    summary,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reviews",
        default="amazon/amazon_all_beauty_votes3.parquet"
    )
    parser.add_argument(
        "--features",
        default="amazon/kayden/features_amazon.parquet"
    )
    parser.add_argument(
        "--out-dir",
        default="amazon"
    )

    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reviews = pd.read_parquet(
        args.reviews,
        columns=["review_id", "text"]
    )

    features = pd.read_parquet(
        args.features,
        columns=["review_id", "n_sents"]
    )

    assert len(reviews) == 54372
    assert len(features) == 54315

    assert reviews.review_id.is_unique
    assert features.review_id.is_unique
    assert reviews.review_id.notna().all()
    assert features.review_id.notna().all()
    assert features.n_sents.notna().all()
    assert (features.n_sents > 0).all()

    # Align precisely with Kayden's retained review IDs.
    df = features.merge(
        reviews,
        on="review_id",
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False
    )

    assert df["_merge"].eq("both").all()
    assert df.text.notna().all()

    df = df.drop(columns="_merge")

    hedges = load_terms(
        Path("hedging_certainty/hedging.txt")
    )
    certainty = load_terms(
        Path("hedging_certainty/certainty.txt")
    )

    assert len(hedges) == 36
    assert len(certainty) == 20

    counts, h_terms, c_terms, h_hits, c_hits = extract_features(
        df["text"], hedges, certainty
    )

    df["hedge_count"] = counts["hedge_count"].to_numpy()
    df["certainty_count"] = counts["certainty_count"].to_numpy()

    # Normalize by the original, unstandardized sentence counts.
    df["hedge_rate"] = (
        df["hedge_count"] / df["n_sents"]
    )
    df["certainty_rate"] = (
        df["certainty_count"] / df["n_sents"]
    )

    columns = [
        "review_id",
        "hedge_count",
        "certainty_count",
        "hedge_rate",
        "certainty_rate"
    ]

    final = df[columns].copy()

    assert len(final) == 54315
    assert final.review_id.is_unique

    assert final[
        ["hedge_count", "certainty_count"]
    ].ge(0).all().all()

    assert np.isfinite(
        final[["hedge_rate", "certainty_rate"]].to_numpy()
    ).all()

    assert np.allclose(
        final.hedge_rate,
        df.hedge_count / df.n_sents
    )

    assert np.allclose(
        final.certainty_rate,
        df.certainty_count / df.n_sents
    )

    output_path = out_dir / "hedging_features_amazon.parquet"
    final.to_parquet(output_path, index=False)

    report = summary(df, h_terms, c_terms)

    report["original_rows"] = len(reviews)
    report["excluded_rows"] = len(reviews) - len(df)
    report["lexicon_sizes"] = {
        "hedging": len(hedges),
        "certainty": len(certainty)
    }

    summary_path = out_dir / "hedging_summary_amazon.json"

    summary_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    spotcheck_file(
        df,
        h_hits,
        c_hits,
        out_dir / "spotcheck_matches_amazon.csv",
        n=40,
        seed=42,
        text_col="text"
    )

    saved = pd.read_parquet(output_path)
    assert saved.review_id.equals(final.review_id)

    print(json.dumps(report, indent=2))
    print("\nALL AMAZON VALIDATIONS PASSED")
    print("Saved:", output_path)
    print("Saved:", summary_path)


if __name__ == "__main__":
    main()
