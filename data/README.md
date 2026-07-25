# data/

CSV datasets are generated locally, not versioned in git (see `.gitignore`).

Regenerate with:

```bash
python scripts/generate_dataset.py --mode convex --samples 256   --out data/synthetic_convex_small.csv
python scripts/generate_dataset.py --mode convex --samples 2560  --out data/synthetic_convex_medium.csv
python scripts/generate_dataset.py --mode convex --samples 25600 --out data/synthetic_convex_large.csv
```

Each row is `INPUT_SIZE` (32) feature columns followed by one target column, generated as
`f(x) = sum(x_i^2) + N(0, 0.1)` with features drawn uniformly from `[-1, 1]`.
