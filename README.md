# Focus

Identify the starting classifier of an updated model from an ordered sequence of categorical predictions. A registry contains several known starting heads. A separately trained head represents an independent origin. The procedure can stop at a short prefix, continue with more probes, or abstain.

## Quick start

Use Python 3.10 or later in a fresh environment. Run the following commands at the repository root. The CPU example generates all inputs in memory.

~~~sh
python -m pip install -r requirements.txt
python -m examples.demo
python -m unittest discover -s tests -v
~~~

To inspect the data contract and rerun the same task from a file, choose a new output name.

~~~sh
python -m examples.demo --save trial.npz
python -m focus trial.npz --budgets 8 16 32 64 --alpha 0.05
~~~

The command returns JSON. A null cutoff means the calibration sample is too small for the requested error level. Every row then abstains. The optional native test runs when the shared library has been built. To install the core Python package outside the checkout use `python -m pip install .`.

## Inputs

An NPZ contains three disjoint arrays named `fit`, `calibration` and `test`. Each has four axes in this order.

| Axis | Meaning |
| --- | --- |
| Block | One independent draw of the update stream, shared by the heads in that block |
| Origin | Index zero for a fresh independent head, followed by the registered heads in fixed order |
| Depth | Snapshots at increasing numbers of updates |
| Probe | Nonnegative integer predictions at the same ordered inputs across every split |

Select the fitting depths before calling the scorer. Calibration and test must contain the same set of review depths. Keep the registry, probe order and fitting procedure fixed before calibration. Split by whole blocks. The library checks array layouts, while independence and split provenance depend on the caller.

To generate responses from your own fixed features, supply separate fitting, update and probe pools. Each pair consists of a two-dimensional feature array and a vector of zero-based class labels.

~~~python
from focus import evaluate
from focus.replay import replay

bank, initial, truth = replay(
    x_fit, y_fit, x_update, y_update, x_probe, y_probe,
    blocks=96, registered=4, depths=(0, 2, 8, 32),
    probes=64, seed=7, selection="disagreement",
)
updated = bank[:, :, 1:]
cutoff, metrics = evaluate(
    updated[:16], updated[16:55], updated[55:], (8, 16, 32, 64)
)
~~~

The simulator centers features on the fitting mean, scales nonzero rows to norm eight and trains softmax heads. Registered heads restart from the same fitted weights in each block. The independent head is redrawn each time. Probe selection orders inputs by disagreement among initial heads, or uses a random permutation with `selection="random"`. Save the array splits and parameters to repeat a run. Changing the feature extractor, sampling order, numerical backend or random generator can change predictions.

## Scoring and calibration

1. For each prefix, encode the response at each probe as a separate categorical variable. Fit one prototype per origin and depth. A regularized within-group scatter matrix downweights directions with high replay variability. The implementation solves the equivalent system in sample space.
2. Take the maximum over depths within each origin. Compare the best two distinct origins. A tie or a win by origin zero has lead zero. The default lead multiplier is `sqrt(q / 16)` for prefix length `q`.
3. Use the maximum incorrect lead across all origins, depths and budgets in each calibration block. For `n` blocks take rank `ceil((n+1)*(1-alpha))`, using infinity if this exceeds `n`. Report the first registered origin whose lead strictly exceeds that cutoff.
4. Count first reports separately from blocks containing any incorrect opportunity. An earlier correct decision can precede a later incorrect lead. Query cost is the first crossing budget or the last budget for an abstention. The calibration interpretation relies on exchangeable calibration and future blocks under the fixed design.

Use `--pooled` to merge depths within origins, `--ridge` to vary the positive penalty, and `--exponent 0` to remove prefix scaling. The core defaults are a penalty of 150 and exponent 0.5. For unlabeled rows, use `focus.trace(fit, answers, budgets).first(cutoff)` with a separately calibrated threshold. A returned index of zero denotes abstention. For online scoring, `focus.fit(fit[..., :q]).predict(answers[:, :q])` needs only the current prefix.

## Optional comparisons

The core runs with NumPy and SciPy. The fixed-size comparison suite also supports a C++17 shared library. On Linux with GCC run

~~~sh
g++ -std=c++17 -O3 -fopenmp -shared -fPIC focus/score.cpp -o focus/score.so
~~~

On Windows use an x64 developer command prompt.

~~~bat
cl /std:c++17 /O2 /openmp /fp:precise /EHsc /LD focus\score.cpp /Fe:focus\score.dll
~~~

Run the tests again after compiling. For comparisons, supply class count `c` from 2 to 1000, initial registered predictions `reg` of shape (16, 1024), probe labels `y` of length 1024, and a bank of shape (64, 17, 4, 1024) including depth zero. Flatten only the leading target axes to form rows of 1024 labels.

~~~python
from focus.baselines import BUDGETS, METHODS, FULL_METHODS, score, full_ridge

win, gap = score(c, reg, y, bank, rows)
ridge_win, ridge_gap = full_ridge(bank[:, :, 1:], rows)
~~~

Both return arrays indexed by row, budget and method. `METHODS` lists the 14 comparisons. `FULL_METHODS` lists four categorical ridge predictors and requires no native build. For each method, reshape its two arrays back to block, origin, depth and budget. Create a `focus.Trace` on calibration blocks to obtain a cutoff, then call `summarize` on the held-out trace. Calibrate each method independently. Large fits need memory quadratic in the number of replay rows, and large target collections can be scored in batches.

## Checks, data and reuse

Run `python tools/check_release.py --history` in a full Git checkout to inspect committed paths, content and messages. For a clean source export, run `python tools/check_release.py` before building or running examples.

The examples demonstrate the interfaces with synthetic inputs. Supply your own authorized features or response arrays for other tasks. The repository distributes source code only. For software references, use the name Focus, the repository address and the exact commit identifier. No redistribution license has been specified.
