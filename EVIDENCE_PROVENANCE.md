# Evidence provenance (recovered revision)

The private recovery upload contained 6,219 recovered files plus a manifest,
1,247 historical summary.json files (1,232 in current result folders and
15 in the archived divergent scaffold folder), and 40 initial matched
summaries. The staged tree excludes private console logs and redundant
nested ZIP, as noted in README.

- 720 historical main/replication runs audited: 14,400 round CSV records,
  72,000 client-round records, 108 mean/SD pairs, partition summaries and
  validation-selected checkpoint/test-accuracy values checked. All agree
  with the relevant reported values; independent stratified bootstrap
  endpoints vary slightly from old aggregates.
- Historical development: 11 candidates' validation means and all 18
  FedProx tuning cells checked; 9 validation scoring subset rows and
  score-stage AUROC from logs rederived; adaptive-minus-fixed paired
  mean contrasts reproduced. Clean FedProx tuning/evaluation overlap.
- Initial matched: all 40 summary dictionaries agree with console-derived
  duplicates and all_runs.csv; 800 round and 4,000 client records,
  matching per-seed partition records and best monitor-accuracy rounds;
  admission, clean rejection, term magnitude and nominal mixing checks.
- Largest-silo: 18 runs and 360 rounds/1,800 client records checked in
  prior revision. No new model training or test-prediction inference.
- No image-level historical partition or exact complete training-version
  archive, checkpoint tensors or test predictions; author confirmation
  of no test-guided design selection remains necessary.
- Unfavorable predictive results and all baseline comparisons retained.
