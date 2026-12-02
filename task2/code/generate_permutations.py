from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

GROUPS = {
    "length": ["n_words", "n_sents"],
    "structural": [
        "sent_len_mean", "sent_len_var", "dep_depth_mean"
    ],
    "entities": ["ner_density", "ner_named_density"],
    "lexical": ["mattr", "mattr_is_plain_ttr"],
    "hedging": ["hedge_rate", "certainty_rate"],
    "controls": ["review_year", "business_review_count"],
}

SEEDS = [42, 123, 2026]

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--out-dir", default="permutations")
args = parser.parse_args()

# All required feature columns.
feature_cols = [
    c for group in GROUPS.values() for c in group
]
columns = ["review_id"] + feature_cols

df = pd.read_parquet(args.input, columns=columns)

assert len(df) > 1
assert df.review_id.is_unique
assert df.review_id.notna().all()
assert not df[feature_cols].isna().any().any()

out_dir = Path(args.out_dir) / args.dataset
out_dir.mkdir(parents=True, exist_ok=True)

manifest = []

for group, cols in GROUPS.items():
    for seed in SEEDS:

        rng = np.random.default_rng(seed)

        # One shared permutation for every column in this group.
        order = rng.permutation(len(df))

        # Review IDs remain in their original order.
        shuffled = df[["review_id"]].copy()

        for col in cols:
            shuffled[col] = df[col].to_numpy()[order]

        # Validate IDs and exact shuffle values.
        assert shuffled.review_id.equals(df.review_id)

        for col in cols:
            assert np.array_equal(
                shuffled[col].to_numpy(),
                df[col].to_numpy()[order]
            )

        filename = f"{group}_seed{seed}.parquet"
        output = out_dir / filename

        shuffled.to_parquet(output, index=False)

        # Validate saved file.
        saved = pd.read_parquet(output)
        pd.testing.assert_frame_equal(saved, shuffled)

        manifest.append({
            "dataset": args.dataset,
            "group": group,
            "seed": seed,
            "rows": len(shuffled),
            "columns": cols,
            "filename": filename,
        })

        print(f"PASS: {filename} ({len(shuffled):,} rows)")

with open(out_dir / "manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

assert len(manifest) == 18

print("\nALL 18 PERMUTATIONS PASSED")
print("Output directory:", out_dir)
