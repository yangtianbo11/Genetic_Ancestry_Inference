import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from typing import Tuple, Optional, Dict, Any


def load_data(data_dir: str = "tda_data") -> Tuple[np.ndarray, np.ndarray]:
    """
    Load X and Y matrices from the data directory.
    
    Supports multiple formats:
    - .dat files (binary format)
    - .npy files (NumPy format)
    - .csv files (CSV format)
    
    Args:
        data_dir: Path to data directory
        
    Returns:
        X: (2504, 5000) genotype matrix
        Y: (2504, 5002) labeled genotype matrix
    """
    data_path = Path(data_dir)
    
    # Try to load X matrix
    X = None
    if (data_path / "X.dat").exists():
        print(f"Loading X from X.dat...")
        # X.dat is stored as uint8 (genotypes are {0,1,2})
        X = np.fromfile(data_path / "X.dat", dtype=np.uint8)
        X = X.reshape(2504, 5000).astype(np.float64)
    elif (data_path / "X.npy").exists():
        print(f"Loading X from X.npy...")
        X = np.load(data_path / "X.npy")
    elif (data_path / "X.csv").exists():
        print(f"Loading X from X.csv...")
        X = pd.read_csv(data_path / "X.csv").values
    else:
        raise FileNotFoundError(f"X matrix not found in {data_dir}")
    
    if X.shape != (2504, 5000):
        raise ValueError(f"Expected X shape (2504, 5000), got {X.shape}")
    
    unique_vals = np.unique(X)
    if not np.all(np.isin(unique_vals, [0, 1, 2])):
        print(f"Warning: X contains values outside {{0,1,2}}: {unique_vals}")
    
    print(f"✓ X loaded: {X.shape}, dtype: {X.dtype}")
    
    # Try to load Y matrix
    Y = None
    if (data_path / "Y.dat").exists():
        print(f"Loading Y from Y.dat...")
        try:
            Y_raw = np.fromfile(data_path / "Y.dat", dtype=np.float64)
            if Y_raw.size == 2504 * 5002:
                Y = Y_raw.reshape(2504, 5002)
            else:
                print(f"  Y.dat size: {Y_raw.size}, expected: {2504*5002}")
                raise ValueError("Size mismatch")
        except:
            print(f"  Note: Y.dat may contain mixed types, reconstructing Y from X and labels...")
            b1 = np.load(data_path / "b.npy", allow_pickle=True)  # POP labels
            b2 = np.load(data_path / "b_super.npy", allow_pickle=True)  # SUPERPOP labels
            Y = np.column_stack([X, b1, b2])
    elif (data_path / "Y.npy").exists():
        print(f"Loading Y from Y.npy...")
        Y = np.load(data_path / "Y.npy", allow_pickle=True)
    elif (data_path / "Y.csv").exists():
        print(f"Loading Y from Y.csv...")
        Y = pd.read_csv(data_path / "Y.csv").values
    else:
        print(f"Constructing Y from X and label files...")
        if (data_path / "b.npy").exists() and (data_path / "b_super.npy").exists():
            b1 = np.load(data_path / "b.npy", allow_pickle=True)
            b2 = np.load(data_path / "b_super.npy", allow_pickle=True)
            Y = np.column_stack([X, b1, b2])
        else:
            raise FileNotFoundError(f"Y matrix or label files not found in {data_dir}")
    
    if Y.shape != (2504, 5002):
        raise ValueError(f"Expected Y shape (2504, 5002), got {Y.shape}")
    
    if isinstance(Y, np.ndarray) and Y.dtype == object:
        Y_numeric = Y[:, :5000].astype(np.float64)
    else:
        Y_numeric = Y[:, :5000]
    
    if not np.allclose(X, Y_numeric):
        print("Warning: First 5000 columns of Y don't match X")
    
    print(f"✓ Y loaded: {Y.shape}, dtype: {Y.dtype}")
    
    # Extract and verify labels
    b1 = Y[:, 5000]  # POP labels
    b2 = Y[:, 5001]  # SUPERPOP labels
    
    unique_pops = np.unique(b1)
    unique_superpops = np.unique(b2)
    
    print(f"✓ Found {len(unique_pops)} populations: {unique_pops}")
    print(f"✓ Found {len(unique_superpops)} superpopulations: {unique_superpops}")
    
    expected_superpops = ['AFR', 'AMR', 'EAS', 'EUR', 'SAS']
    for sp in expected_superpops:
        if sp not in unique_superpops:
            print(f"Warning: Expected superpopulation {sp} not found")
    
    return X, Y


def verify_dimensions(matrix: np.ndarray, expected_shape: Tuple[int, ...], 
                     name: str = "Matrix") -> bool:
    """Verify matrix has expected dimensions."""
    if matrix.shape != expected_shape:
        print(f"✗ {name} dimension mismatch: expected {expected_shape}, got {matrix.shape}")
        return False
    print(f"✓ {name} dimensions correct: {matrix.shape}")
    return True


def check_no_nan_inf(matrix: np.ndarray, name: str = "Matrix") -> bool:
    """Check matrix for NaN and Inf values (numeric arrays only)."""
    if not np.issubdtype(matrix.dtype, np.number):
        print(f"⊘ {name} is not numeric, skipping NaN/Inf check")
        return True
    
    has_nan = np.any(np.isnan(matrix))
    has_inf = np.any(np.isinf(matrix))
    
    if has_nan:
        print(f"✗ {name} contains NaN values")
        return False
    if has_inf:
        print(f"✗ {name} contains Inf values")
        return False
    
    print(f"✓ {name} has no NaN or Inf values")
    return True


def save_to_hdf5(filepath: str, data_dict: Dict[str, Any], 
                 group: str = "/") -> None:
    """Save data to HDF5 file."""
    with h5py.File(filepath, 'a') as f:
        if group not in f:
            grp = f.create_group(group)
        else:
            grp = f[group]
        
        for name, data in data_dict.items():
            if name in grp:
                del grp[name]
            
            if isinstance(data, (int, float, str)):
                grp.create_dataset(name, data=data)
            elif isinstance(data, np.ndarray):
                if data.dtype == object:
                    grp.create_dataset(name, data=data, dtype=h5py.special_dtype(vlen=str))
                else:
                    grp.create_dataset(name, data=data, compression="gzip")
            else:
                try:
                    arr = np.array(data)
                    grp.create_dataset(name, data=arr, compression="gzip")
                except:
                    print(f"Warning: Could not save {name} to HDF5")


def load_from_hdf5(filepath: str, group: str = "/", 
                  dataset: Optional[str] = None) -> Any:
    """Load data from HDF5 file."""
    with h5py.File(filepath, 'r') as f:
        if dataset:
            return f[f"{group}/{dataset}"][()]
        else:
            return {key: f[f"{group}/{key}"][()] for key in f[group].keys()}



