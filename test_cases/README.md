# Test cases T01–T10

Ten ready-made, deliberately flawed (and one healthy) Keras classifiers with
their datasets, for exercising the full investigation through the upload path.
Each folder contains:

- `model.keras`: an untrained Sequential Dense/Dropout template (weights are not reused; every run trains from scratch)
- `dataset.npz`: numeric `x` (float32) and integer class labels `y`
- `test_info.json`: the intended problem and recommended run settings (`manifest.json` lists all ten)

All ten pass the app's own upload checks (`tools/user_inputs.py`). The data come
from public datasets: scikit-learn's digits, wine and breast-cancer datasets,
and a 5,000-image MNIST subset.

## How to run one

Browser: **New investigation → Upload supported template and data**, then pick the
case's `model.keras` and `dataset.npz` and give the investigation a name.

Command line (uses Gemini; settings from the case's `test_info.json`):

```bash
python scripts/live_doctor_4_agents.py --live \
    --model-file test_cases/T03_underfitting/model.keras \
    --dataset-file test_cases/T03_underfitting/dataset.npz \
    --max-experiments 2 --epochs 20 --name "T03 underfitting"
```

## Cases and recorded results

Recorded on 2026-12-04 with `gemini-3.5-flash-lite`, seed 42, batch size 32 and
**10 epochs** (the cases recommend 15–20, so some baselines had not finished
learning). Scores are validation accuracy; "test" is the held-out test accuracy of
the selected model. Each configuration was trained once, so differences of a few
points can be run-to-run variation.

| Case | Data · model | Intended problem | Baseline → best (test) | What happened |
|---|---|---|---|---|
| T01 low learning rate | digits · 64-32, lr 1e-6 | very slow learning | 0.090 → **0.955** (93.6%) | Raised the learning rate. Gemini was temporarily unavailable during the final Evaluation call, so the run is marked incomplete; the experiment itself was measured. |
| T02 high learning rate | digits · 64-32, lr 0.1 | unstable optimization | 0.927 → no experiment (91.4%) | Gemini was temporarily unavailable during the Modification call, so no candidate ran. The baseline was already accurate at this rate. |
| T03 underfitting | digits · 2-2 units | too little capacity | 0.174 → **0.931** (92.5%) | Widened the hidden layers twice, then tested dropout. |
| T04 excessive dropout | digits · 64-32 + heavy dropout | over-regularization | 0.337 → **0.927** (91.7%) | Reduced dropout twice, then adjusted the learning rate. |
| T05 unscaled digits | digits · pixels 0–256 | unscaled inputs | 0.951 → baseline kept (89.4%) | Data check flagged unscaled features; two learning-rate changes did not beat the already-high baseline. The report recommends standardizing. |
| T06 single-class collapse | digits · collapsing setup | predicts one class | 0.083 → baseline kept (10.0%) | Data check confirmed single-class predictions; a learning-rate and an initializer change did not escape the collapse. |
| T07 breast cancer unscaled | breast cancer · raw features | unscaled inputs | 0.923 → baseline kept (90.4%) | Data check flagged unscaled features (values up to 4,254); activation and width changes did not beat the baseline. |
| T08 wine small network | wine · 2-2 units | limited capacity | 0.379 → baseline kept (33.3%) | Data check confirmed single-class predictions. The agents widened only the first hidden layer; the second 2-unit layer (most likely dead) was never widened, so both widening runs produced identical curves. Saved under the name "T09_Wine_Small_Network". |
| T09 MNIST excessive dropout | MNIST 5k · 128-64 + dropout | over-regularization | 0.809 → **0.900** (90.5%) | Learning rate, early stopping and dropout were tested; the best candidate gained about 9 points. |
| T10 healthy control | MNIST 5k · 128-64, light dropout | none (control) | 0.924 → 0.928 (92.7%) | As expected for a healthy model, there was little to gain: early stopping and dropout changed the score by about 0.4 points. In round 3 the Modification agent returned a proposal that failed validation, so the run stopped safely (marked incomplete). |

**Summary:** in all four cases with a learnable fix inside the supported changes
(T01, T03, T04, T09), the selected model improved by 9 to 87 points. In the
unscaled-data cases (T05, T07), the data check flagged the problem and the
report pointed to the real fix, which lies outside the agents' allowed changes.
The healthy control (T10) was correctly left almost unchanged. The two
single-class collapses (T06, T08) were diagnosed correctly but not fixed within
the budget.
