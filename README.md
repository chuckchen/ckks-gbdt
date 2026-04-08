# Xiao et al. 2019 reproduction

This repo reproduces the encrypted GBDT inference path from *Privacy-Preserved Approximate Classification Based on Homomorphic Encryption* using the same homomorphic encryption library family cited in the paper:

- CKKS via the original `HEAAN` codebase
- Chebyshev approximation of the parameterized sigmoid
- Vertical packing, where one ciphertext stores the same feature across multiple samples

From a machine learning systems perspective, the repo is split into:

- a plaintext training and export stage in Python
- a homomorphic inference stage in C++ on top of `HEAAN`

The paper explicitly identifies the HE stack, but does not specify a plaintext GBDT training library. This reproduction therefore keeps the encrypted inference on the original `HEAAN` lineage while using `lightgbm` only to train and export a tree ensemble into a library-agnostic intermediate representation.

The repo now also includes a sibling `xgboost` exporter that writes the same tree IR, so both plaintext trainers can feed the same encrypted inference binary.

## Environment

Python tooling is managed with `uv`:

```bash
UV_CACHE_DIR=.uv-cache uv venv .venv
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python numpy pandas scikit-learn lightgbm xgboost
```

Native dependencies:

- `ntl`
- `gmp`
- `libomp` for the Python `lightgbm` wheel on macOS
- optional: `Microsoft SEAL >= 4.1` if you want the default `seal` encrypted inference backend

## Build

```bash
cmake -S . -B build
cmake --build build -j4
```

Backend selection is controlled by CMake flags:

```bash
cmake -S . -B build \
  -DCMAKE_PREFIX_PATH=/path/to/seal/install \
  -DCKKS_GBDT_ENABLE_SEAL=ON \
  -DCKKS_GBDT_ENABLE_HEAAN=ON
cmake --build build -j4
```

If you want a HEAAN-only build:

```bash
cmake -S . -B build -DCKKS_GBDT_ENABLE_SEAL=OFF -DCKKS_GBDT_ENABLE_HEAAN=ON
cmake --build build -j4
```

## Architecture

The implementation has two layers:

1. Python export layer
   - trains a standard GBDT model
   - evaluates plaintext raw scores on a held-out split
   - exports a flat tree bundle and approximation coefficients
2. C++ HE layer
   - loads the exported tree bundle
   - encrypts features with vertical packing
   - evaluates each tree over CKKS ciphertexts using either HEAAN or Microsoft SEAL primitives
   - decrypts batched raw scores and derives final labels

The core files are:

- [`scripts/train_and_export.py`](./scripts/train_and_export.py)
- [`scripts/train_and_export_xgboost.py`](./scripts/train_and_export_xgboost.py)
- [`scripts/export_common.py`](./scripts/export_common.py)
- [`src/model.cpp`](./src/model.cpp)
- [`src/inference.cpp`](./src/inference.cpp)
- [`src/main.cpp`](./src/main.cpp)

## Export Format

The Python stage writes the following artifacts:

- `model.txt`
  - flat tree structure
  - split feature index
  - threshold
  - left and right child ids
  - leaf value
- `features.csv`
  - normalized held-out features used for encrypted inference
- `labels.txt`
  - held-out labels
- `scores.csv`
  - plaintext raw scores from the full exported model
- `coeffs.txt`
  - power-basis coefficients of the degree-24 Chebyshev approximation to `sigmoid(128x)`

This design matters because the encrypted runtime does not depend on LightGBM internals. It only consumes a simple tree IR and a polynomial approximation bundle.

## Paper-Style Reproduction

The fastest way to audit paper-vs-implementation gaps now is the built-in reproduction mode in each trainer script:

Credit:

```bash
.venv/bin/python scripts/train_and_export.py \
  --paper-repro \
  --dataset credit \
  --output-dir artifacts/credit_repro
```

MNIST with LightGBM:

```bash
.venv/bin/python scripts/train_and_export.py \
  --paper-repro \
  --dataset mnist \
  --output-dir artifacts/mnist_repro \
  --degrees 24 \
  --steepnesses 128
```

Credit with XGBoost:

```bash
.venv/bin/python scripts/train_and_export_xgboost.py \
  --paper-repro \
  --dataset credit \
  --output-dir artifacts/credit_repro_xgb
```

This workflow:

- reuses local OpenML caches when available
- trains with the paper-style tree counts, depths, and learning rate
- evaluates the exact model on the full test split by default
- sweeps polynomial approximation settings in plaintext using the exported tree IR
- writes a `summary.txt`, `sweep.csv`, and `report.json`
- exports a bundle under `output-dir/bundle` for the selected degree and steepness

The current full-test checkpoints in this environment are:

- Credit exact micro-F1: `0.8195`
- MNIST exact micro-F1: `0.9769`

These remain above the paper's reported baselines (`0.613` and `0.912`), which means the repo still should be treated as a transparent reproduction harness rather than a claim of exact experimental parity.

## Export a model bundle

Credit:

```bash
.venv/bin/python scripts/train_and_export.py \
  --dataset credit \
  --output-dir artifacts/credit \
  --limit 64
```

Credit with XGBoost:

```bash
.venv/bin/python scripts/train_and_export_xgboost.py \
  --dataset credit \
  --output-dir artifacts/credit_xgb \
  --limit 64
```

MNIST:

```bash
.venv/bin/python scripts/train_and_export.py \
  --dataset mnist \
  --output-dir artifacts/mnist \
  --limit 16
```

Note:

- The paper does not identify a specific GBDT training library, only the HE library. This reproduction uses `lightgbm` to train and export the plaintext tree ensemble, then evaluates the exported trees with `HEAAN` in C++.
- The `xgboost` exporter emits the same `model.txt` / `features.csv` / `labels.txt` / `scores.csv` / `coeffs.txt` bundle format, so the encrypted runtime stays trainer-agnostic.
- Both trainer scripts now support `--paper-repro` in addition to the default export mode.
- Both trainer scripts accept `--data-home` and will reuse an existing local cache when possible.
- If `--limit` is omitted or set to `0`, the full test split is exported.

## How Tree Inference Becomes HE-Friendly

In a normal decision tree, each internal node performs a branch:

```text
x_j <= threshold ? left : right
```

CKKS cannot evaluate branches directly, so the implementation replaces the hard comparison with a smooth polynomial gate:

1. compute encrypted `threshold - x_j`
2. evaluate a degree-24 Chebyshev approximation of `sigmoid(128 * (threshold - x_j))`
3. treat that value as an approximate left-branch indicator
4. use `1 - indicator` for the right branch

Each leaf contribution is then written as:

```text
leaf_value * product(path indicators)
```

where the path product multiplies either `a_i` or `(1 - a_i)` for every split along that root-to-leaf path.

The main C++ pieces are:

- `eval_power_poly()`
  - evaluates the sigmoid approximation over a ciphertext
- `collect_leaf_terms()`
  - converts a tree into explicit root-to-leaf paths
- `balanced_product()`
  - multiplies the path terms as a product tree
- `evaluate_tree()`
  - sums all leaf contributions into one encrypted tree score

The C++ evaluator now follows the paper's recursive subtree form more closely:

```text
a * (left - right) + right
```

This keeps the implementation closer to the paper's internal-node optimization instead of expanding every tree into explicit leaf paths.

## Vertical Packing

The implementation follows the paper's vertical packing idea.

Given a batch of `B` samples with `F` features:

- plaintext ML view: `X` is `B x F`
- encrypted HE view: store `F` ciphertexts
- ciphertext `j` holds feature `j` across many samples in SIMD slots

This is a good fit for tree inference because each split operates on one feature column and one scalar threshold. A single homomorphic node evaluation therefore applies to the whole batch at once.

Operationally, this means:

- runtime depends much more on tree count, tree depth, and polynomial degree than on the packed batch size
- encrypted inference behaves like columnar batched serving rather than row-wise serving
- communication and storage overhead are much smaller than encrypting one ciphertext per sample

The packing logic for both backends is implemented in [`src/inference.cpp`](./src/inference.cpp) behind conditional compilation.

## Backend Selection

The encrypted runtime accepts `--backend`:

- `heaan`
  - uses the original HEAAN code already vendored in this repo
- `seal`
  - default backend when `CKKS_GBDT_ENABLE_SEAL=ON`
  - built on Microsoft SEAL CKKS
  - requires Microsoft SEAL to be installed before configuring CMake

Example:

```bash
./build/xiao2019_repro \
  artifacts/credit/model.txt \
  artifacts/credit/features.csv \
  artifacts/credit/labels.txt \
  artifacts/credit/scores.csv \
  artifacts/credit/coeffs.txt \
  --backend seal
```

## Model-Side Technical Considerations

Several choices were made to keep the encrypted path practical:

- Feature normalization
  - features are min-max scaled before export so threshold comparisons stay numerically well behaved
- Tree shrinkage folding
  - LightGBM shrinkage is folded into exported leaf values, which avoids an extra encrypted multiply-and-rescale per tree
- Raw-score comparison
  - `scores.csv` stores plaintext raw margins, not just final labels, so score distortion and label flips can be studied separately
- Output handling
  - binary tasks use a single output score and sign test
  - multiclass tasks use one encrypted score accumulator per output and an argmax after decryption

## HE Cost and Accuracy Tradeoffs

For ML engineers, the main tradeoff is not whether a tree can run under encryption, but how much approximation error is acceptable for a given depth budget.

The main knobs are:

- polynomial degree
  - higher degree improves split fidelity but increases HE cost
- sigmoid steepness
  - larger values sharpen the soft split but can make approximation behavior harder to control
- tree depth
  - deeper trees increase path-product cost
- number of trees
  - increases additive work roughly linearly
- packed batch size
  - stays relatively cheap until slot capacity becomes the bottleneck

In this repo, the default approximation follows the paper's reported practical setting:

- Chebyshev degree `24`
- steepness `128`

## Credit Checkpoint

The current end-to-end checkpoint that completed successfully is the Credit dataset with the paper-style settings:

- learning rate `0.1`
- `300` trees
- max depth `3`

For the exported 64-sample held-out slice:

- `exact_micro_f1: 0.734375`
- `encrypted_micro_f1: 0.71875`
- `mean_abs_score_gap: 1.71841`

These numbers are a reproduction checkpoint for this implementation, not a claim of exact paper parity. Differences can come from the unspecified plaintext GBDT library, data splitting details, and the fact that the paper reports full-dataset metrics while this repo currently reports on exported held-out slices.

## Run encrypted inference

Full exported Credit bundle:

```bash
./build/xiao2019_repro \
  artifacts/credit/model.txt \
  artifacts/credit/features.csv \
  artifacts/credit/labels.txt \
  artifacts/credit/scores.csv \
  artifacts/credit/coeffs.txt \
  --limit 64
```

Fast debug run on a subset of trees:

```bash
./build/xiao2019_repro \
  artifacts/credit/model.txt \
  artifacts/credit/features.csv \
  artifacts/credit/labels.txt \
  artifacts/credit/scores.csv \
  artifacts/credit/coeffs.txt \
  --limit 16 \
  --max-trees 30
```

Additional HE controls are now exposed:

- `--logN`
- `--logQ`
- `--logp`
- `--slots`

The binary prints the resolved HE parameters and the number of evaluated trees so experiment reports are explicit about the encryption setup actually used.
