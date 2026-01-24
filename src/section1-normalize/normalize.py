import numpy as np
from typing import Tuple, Dict, Any
import sys
from pathlib import Path

# Add parent directory to path for shared utilities
sys.path.insert(0, str(Path(__file__).parent.parent))


def normalize_matrices(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Normalize genotype matrix and construct labeled output.
    """
    # Dimensions
    n, m = X.shape
    if n != 2504 or m != 5000:
        raise ValueError(f"Expected X shape (2504, 5000), got {X.shape}")
    if Y.shape != (2504, 5002):
        raise ValueError(f"Expected Y shape (2504, 5002), got {Y.shape}")

    # Mean genotype per SNP
    mu = np.mean(X, axis=0)  # (5000,)

    # Allele frequency
    p = mu / 2.0  # (5000,)

    # Normalize genotypes
    denominator = np.sqrt(p * (1 - p))  # (5000,)
    monomorphic_mask = (p == 0) | (p == 1)
    denominator[monomorphic_mask] = 1.0
    Z = (X - 2 * p) / denominator
    Z[:, monomorphic_mask] = X[:, monomorphic_mask]

    # Basic checks
    has_nan = np.any(np.isnan(Z))
    has_inf = np.any(np.isinf(Z))
    if has_nan or has_inf:
        raise ValueError("Z contains NaN or Inf values")

    # Construct Y_hat = [Z | b1 | b2]
    Y_hat = Y.copy()
    Y_hat[:, :m] = Z

    metadata = {
        'n': n,
        'm': m,
        'mu': mu,
        'p': p,
        'n_monomorphic': int(np.sum(monomorphic_mask)),
        'monomorphic_indices': np.where(monomorphic_mask)[0],
        'Z_min': float(Z.min()),
        'Z_max': float(Z.max()),
        'Z_mean': float(Z.mean()),
        'Z_std': float(Z.std()),
        'has_nan': has_nan,
        'has_inf': has_inf,
    }
    return Z, Y_hat, metadata


def verify_outputs(Z: np.ndarray, Y_hat: np.ndarray, 
                   X: np.ndarray, Y: np.ndarray) -> bool:
    """Lightweight verification for Section 1 outputs."""
    ok = True
    ok &= (Z.shape == (2504, 5000))
    ok &= (Y_hat.shape == (2504, 5002))
    ok &= (not np.any(np.isnan(Z)) and not np.any(np.isinf(Z)))
    ok &= np.array_equal(Y_hat[:, 5000:], Y[:, 5000:])
    return bool(ok)


def load_data(data_dir: str = "tda_data") -> Tuple[np.ndarray, np.ndarray]:
    """Load X and Y from disk."""
    data_path = Path(data_dir)
    X = np.fromfile(data_path / "X.dat", dtype=np.uint8).reshape(2504, 5000).astype(np.float64)
    b1 = np.load(data_path / "b.npy", allow_pickle=True)
    b2 = np.load(data_path / "b_super.npy", allow_pickle=True)
    Y = np.column_stack([X, b1, b2])
    return X, Y


def save_outputs(Z: np.ndarray, Y_hat: np.ndarray, 
                metadata: Dict[str, Any], output_dir: str = "outputs") -> None:
    """Save Section 1 outputs to disk."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    np.save(output_path / "Z.npy", Z)
    np.save(output_path / "Y_hat.npy", Y_hat)
    np.save(output_path / "section1_metadata.npy", metadata)


def main():
    X, Y = load_data("tda_data")
    Z, Y_hat, metadata = normalize_matrices(X, Y)
    _ = verify_outputs(Z, Y_hat, X, Y)
    save_outputs(Z, Y_hat, metadata, "outputs")
    return Z, Y_hat, metadata


if __name__ == "__main__":
    main()



