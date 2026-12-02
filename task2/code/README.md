# NLP Task 2 — Source Code

This directory contains the Python scripts used for Yelp and
Amazon hedging/certainty extraction, validation, and grouped
permutation importance.

Run commands from the project root:

    cd ~/projects/NLP/task2
    source .venv/bin/activate

## 1. Amazon dataset preparation

Source: Amazon Reviews 2023, All_Beauty.jsonl.gz.

    python code/prepare_amazon.py \
      --source amazon/All_Beauty.jsonl.gz \
      --output amazon/amazon_all_beauty_votes3.parquet \
      --min-votes 3

Expected result: 54,372 reviews.

IMPORTANT: The deterministic review_id algorithm must remain
unchanged to match Kayden's Amazon feature IDs.

## 2. Yelp hedging pilot

    python code/yelp_hedging_pipeline.py \
      --features-dir features \
      --reviews-dir yelp \
      --reviews-pattern "yelp_{split}.parquet" \
      --hedges hedging_certainty/hedging.txt \
      --certainty hedging_certainty/certainty.txt \
      --out-dir hedging_certainty \
      --pilot-only

## 3. Full Yelp hedging extraction

    python code/yelp_hedging_pipeline.py \
      --features-dir features \
      --reviews-dir yelp \
      --reviews-pattern "yelp_{split}.parquet" \
      --hedges hedging_certainty/hedging.txt \
      --certainty hedging_certainty/certainty.txt \
      --out-dir hedging_certainty

Expected rows:
  train: 398,664
  dev:    51,897
  test:   47,184

## 4. Validate Yelp outputs

    python code/validate_yelp_features.py

## 5. Amazon hedging extraction

Requires Kayden's raw features_amazon.parquet,
including review_id and n_sents.

    python code/amazon_hedging_pipeline.py

Expected output:
  amazon/hedging_features_amazon.parquet
  amazon/hedging_summary_amazon.json
  amazon/spotcheck_matches_amazon.csv

Expected rows: 54,315.

Rates are NOT standardized. Kayden standardizes them using
Yelp training statistics.

## 6. Yelp dev permutation importance

Requires final_combined_data/final_combined_dev.parquet.

    python code/generate_permutations.py \
      --input final_combined_data/final_combined_dev.parquet \
      --dataset yelp_dev

Output: 18 Parquet files, plus manifest.json.

Package:

    zip -q -r permutations_yelp_dev.zip permutations/yelp_dev

## 7. Amazon permutation importance

Requires Abdi's final standardized, merged Amazon table.

    python code/generate_permutations.py \
      --input PATH_TO_MERGED_AMAZON.parquet \
      --dataset amazon

The input path must be replaced with the real path.

## Feature groups

Length: n_words, n_sents
Structural: sent_len_mean, sent_len_var, dep_depth_mean
Entities: ner_density, ner_named_density
Lexical: mattr, mattr_is_plain_ttr
Hedging: hedge_rate, certainty_rate
Controls: review_year, business_review_count

Random seeds: 42, 123, 2026.

## Notes

- Preserve review_id alignment.
- Jointly shuffle columns within each feature group.
- Do not retrain for permutation importance.
- Do not re-standardize already standardized model inputs.
- Never overwrite original input datasets unnecessarily.
- Inspect spot-check CSVs manually.
- The single Yelp zero-sentence review requires the documented
  special handling in the working Yelp pipeline.
