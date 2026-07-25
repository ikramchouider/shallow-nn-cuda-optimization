#!/usr/bin/env python3
"""
generate_dataset.py
--------------------
Generates the synthetic CSV datasets used to benchmark all three
implementations (sequential / reference CUDA / GPU-resident CUDA).

Two generation modes are supported:

  convex      f(x) = sum(x_i^2) + N(0, 0.1)   -- used in the reference study
  regression  sklearn.datasets.make_regression -- used for the GPU-resident
              strategy's stress tests (larger feature counts, batch sweeps)

Usage:
  python generate_dataset.py --mode convex --samples 25600 --features 32 \
      --out data/synthetic_convex_large.csv

  python generate_dataset.py --mode regression --samples 10000 --features 256 \
      --out data/synthetic_regression_256.csv
"""
import argparse
import numpy as np


def generate_convex(n_samples: int, n_features: int, noise_std: float, seed: int):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, n_features)).astype(np.float32)
    y = np.sum(X ** 2, axis=1) + rng.normal(0.0, noise_std, size=n_samples).astype(np.float32)
    return X, y


def generate_regression(n_samples: int, n_features: int, noise_std: float, seed: int):
    from sklearn.datasets import make_regression
    X, y = make_regression(n_samples=n_samples, n_features=n_features,
                            noise=noise_std, random_state=seed)
    return X.astype(np.float32), y.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic training data.")
    parser.add_argument("--mode", choices=["convex", "regression"], default="convex")
    parser.add_argument("--samples", type=int, default=25600)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    if args.mode == "convex":
        X, y = generate_convex(args.samples, args.features, args.noise, args.seed)
    else:
        X, y = generate_regression(args.samples, args.features, args.noise, args.seed)

    data = np.hstack([X, y.reshape(-1, 1)])
    np.savetxt(args.out, data, delimiter=",")
    print(f"[ok] wrote {args.out}  shape={data.shape}  mode={args.mode}")


if __name__ == "__main__":
    main()
