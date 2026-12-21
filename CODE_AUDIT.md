# QCS-FL release code audit — 21 December 2026

**Verdict:** The core frozen QCS-FL server algorithm is numerically verified
against the available logs and manuscript formulation. This is not a
full independent training reproduction or a guarantee of universal validity.
The historical implementation, matched Colab cells, archived results and
reported values are not overwritten by this addendum.

## Checks executed
- Python files parsed successfully. Historical runner and analysis source
  match recovered source byte for byte.
- Replayed the historical frozen QCS-FL implementation using logged
  candidate gains, losses, sizes, reliability and selection counts:
  120 main/replication runs, 2,400 rounds; zero mismatches; maximum absolute
  historical aggregation-weight discrepancy 4.823919041996305e-14.
- Replayed all 58 full matched runs (40 original matched + 18 largest-silo),
  1,160 rounds. Recomputed utility, scores, QCI, weights, selected clients,
  Zeno ordering, FLTrust normalized trust and shared root-norm relation,
  and relative magnitude. Max coefficient discrepancy 6.189493362285248e-14;
  no mismatches. The FLTrust reference direction itself is not reconstructed
  from the logs because full raw update tensors are unavailable.
- Compared both source implementations (historical frozen configuration
  and matched code) on 1,000 synthetic cases, identical selection and
  weights within tolerance (max difference 1.8318679906315083e-15).
- Checked historical baseline logs of all 720 primary runs including QCS
  (14,400 rounds): sample-size weights for FedAvg/FedProx/SCAFFOLD/FedAvg+FT,
  effective FedNova weights from recorded local steps, sample-size weights
  on Random 4/5, logged FLTrust positive support, and Trimmed Mean logging
  placeholder. Coordinate-level trimmed mean and model-level optimizer
  trajectories cannot be replayed without full raw tensors. No mismatch
  in these logged quantities.
- Validated the CLI reconstructed from the actual archived hyperparameters
  for each of the 720 primary historical configurations; dry-run only.
- Existing statistical and manuscript-table checks accompany the main
  package.

## Review by implementation component
- Official train/validation/test splits are loaded separately. Normalization
  uses pooled TRAIN statistics only (a centralized simulation assumption,
  not a privacy-preserving distributed preprocessing implementation).
- Label corruption is generated on selected training silos only; wrong
  labels sampled uniformly among the alternatives. Validation and test
  labels are left intact. Matched experiments use identical saved partition,
  corrupt-index and scoring/monitor splits within paired seeds; historical
  partition summaries do not preserve image-level identity.
- Local clients start each round from the same global model. Fresh AdamW
  state per client is intentional. The matched studies explicitly reseed
  each client/round; historical code does not force identical augmentation
  and optimizer randomness across methods after their forward paths diverge.
- QCS-FL uses relative normalized validation accuracy gain and inverse-loss
  share, EMA reliability, QCI, fixed top-four admission and normalized
  sample-size-times-score weights. All four admitted weights are positive;
  rejected updates get zero aggregation coefficient. Reinclusion remains
  possible in the next round. No corruption label is consumed by this rule.
- In full matched runs the disjoint monitor selects the checkpoint and
  final evaluation uses the official test set. Logged results alone cannot
  verify the model predictions independently.

## Corrections/cautions BEFORE uploading the public repository
1. HISTORICAL DEFAULTS: Running historical_runner.py with only
   --method qcs_fl uses an older MC configuration (softmax, entropy and
   reward smoothing enabled), NOT the final QCS-FL. Use the new
   reproduce_historical.py helper to reconstruct settings from archived
   summaries. Do not silently replace historical defaults or source.
2. TEST ACCESS: historical_runner.py evaluates the official test split
   each round for reporting, even though the coded checkpoint and training
   decisions use validation. The original matched cell also evaluates the
   official test split during its technical smoke pass; smoke runs are
   excluded from published summaries. The largest-silo cell uses monitor
   evaluation for smoke. Author confirmation that intermediate/smoke
   test outputs did not influence design selection is necessary. Do not
   call the entire historical workflow strictly test-blind. Future smoke
   runs should use monitor/synthetic data only. No original source is
   silently altered, and the existing results are not relabeled.
3. HISTORICAL FLTRUST LOGGING: 'selected' marks all active clients even
   when cosine trust is zero (1,955 such client-round rows in 120 historical
   FLTrust runs). The aggregation coefficient itself is zero for those
   rows. Do not calculate historical FLTrust admission from 'selected';
   use positive effective weight if analysing admission. The manuscript's
   quantitative screening comparisons use the matched logs, which correctly
   distinguish nominal weight, coefficient and admission.
4. TRIMMED MEAN: the historical logged 1/N is only a placeholder, not
   the actual coordinate-wise trimmed allocation. Its logged GAC reference
   is based on that placeholder, not the exact trimmed update; do not use
   this as an actual trimmed-mean influence result. The primary predictive
   results use the coordinate-wise trimmed update in the trainer.
5. BASELINES: local-step AdamW adaptations are not exact original
   SGD implementations of FedNova, SCAFFOLD, FLTrust or Zeno. Historical
   root/scoring budgets are not matched. The matched comparison is
   label-budget matched, not equal server compute. No raw checkpoints
   or gradients remain to verify cosine directions or actual final tensors.
6. ENVIRONMENT: historical records used two different PyTorch CUDA builds;
   exact historical source versions and dataset hashes are unavailable.
   Previous train runs occurred in Colab; this audit environment does not
   have PyTorch/MedMNIST installed. Syntax, source-function and log replay
   were executed, not end-to-end GPU training. A fresh smoke run in a clean
   environment may verify installation and execution; it is not required
   to recalculate existing reported tables and should not tune the method.
7. PUBLICATION: release the archived source as archival code and use the
   new audit/launcher as separate tools; identify experimental and
   diagnostic variants as such. Review individual files for credentials,
   license and private data before making the repository public. Confirm
   coauthor approval and insert the actual URL. No remote repository was
   inspected, created or published in this audit.

## Suggested manuscript clarification
In the protocol/limitations, identify the older per-round test logging and
the first matched experiment's smoke-only test evaluation (excluded from
analysis); the full matched experiments used the disjoint monitor for
checkpoint choice. The historical experiments shared seeds, but unlike the
matched studies did not explicitly reset per-client/round random streams.
Confirm with the authors before claiming that test values played no role
in experimental decisions. Retain the existing disclosures about variant
adaptations, mixed CUDA builds, clean FedProx tuning, unavailable test
predictions/checkpoints, and the failure of the prespecified largest-silo
accuracy criterion.
