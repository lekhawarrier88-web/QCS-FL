# Apply the QCS-FL release addendum

Extract the contents of this ZIP at the root of the previously prepared
QCS_FL_PAA_Recovered_Reproducibility package. This adds new files only:
no original code, experimental results or analysis outputs are changed.

From the repository root, install the analysis dependencies, then run:
```bash
python -m pip install -r requirements-analysis.txt
python code/verify_release.py .
python code/reproduce_historical.py
```
Both checks are CPU-only and do not train models. The first independently
replays the recorded server decisions; the second prints and validates all
720 archived primary configurations without executing them.

For optional actual reproduction of a single historical configuration:
```bash
python code/reproduce_historical.py --index 7
# inspect the command and install the compatible GPU training environment
python code/reproduce_historical.py --index 7 --execute
```
The launcher defaults to a new reruns_historical/ directory, refuses to
overwrite the archive, and never executes without --execute and an index.
Actual re-training needs PyTorch, torchvision, MedMNIST, tqdm and an
appropriate GPU. The earlier code/experiment cells are intended for Colab.
See the recorded environment/version fields and CODE_AUDIT.md for limits;
exact historical versions are not fully recoverable. Do not use technical
smoke test outputs to choose the method. Verify installation and execution
in a fresh environment before claiming independently reproduced training.

For GitHub: include CODE_AUDIT.md, README_Addendum.md and both new code
files with the original repository. Keep raw medical images, credentials,
rerun checkpoints and private console logs out of the repository.
