#!/usr/bin/env python3
"""Prepare Amazon Reviews 2023 All_Beauty data."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def read_reviews(source):
    with gzip.open(source, "rt", encoding="utf-8") as file:
        for index, line in enumerate(file):
            if line.strip():
                yield index, json.loads(line)


def build(source, output, minimum_votes):
    product_counts = Counter()
    total = 0

    # Count product reviews before applying the vote filter.
    for _, review in read_reviews(source):
        total += 1
        product = review.get("parent_asin") or review.get("asin")
        if product:
            product_counts[product] += 1

    records = []
    skipped_invalid = 0

    for index, review in read_reviews(source):
        try:
            votes = int(review.get("helpful_vote") or 0)

            if votes < minimum_votes:
                continue

            product = review.get("parent_asin") or review.get("asin")
            if not product:
                continue

            rating = float(review["rating"])
            timestamp = int(review["timestamp"])

            if timestamp > 100_000_000_000:
                timestamp /= 1000

            day = datetime.fromtimestamp(
                timestamp, timezone.utc
            ).date()

            # Preserve the original review-ID algorithm.
            review_id = "ab23-" + hashlib.sha256(
                f"All_Beauty:{index}".encode()
            ).hexdigest()[:24]

            records.append({
                "review_id": review_id,
                "product_id": product,
                "rating": rating,
                "votes": votes,
                "date": day.isoformat(),
                "text": review.get("text") or "",
                "review_year": day.year,
                "product_review_count": product_counts[product],
            })

        except (KeyError, ValueError, TypeError,
                OverflowError, OSError):
            skipped_invalid += 1

    columns = [
        "review_id", "product_id", "rating", "votes",
        "date", "text", "review_year", "product_review_count"
    ]

    df = pd.DataFrame(records, columns=columns)

    assert df.review_id.is_unique
    assert df.votes.ge(minimum_votes).all()

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output, index=False)

    report = {
        "source_reviews": total,
        "retained_reviews": len(df),
        "unique_products": int(df.product_id.nunique()),
        "minimum_votes": minimum_votes,
        "skipped_invalid_after_votes": skipped_invalid,
    }

    (output.parent / "amazon_summary.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--min-votes", type=int, default=3)

    args = p.parse_args()
    build(args.source, args.output, args.min_votes)
