import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from scipy.spatial.distance import pdist
import time
from ripser import ripser
from persim import plot_diagrams


def sample_matrix(X, max_samples=300, seed=42):
    """Sample matrix to max_samples individuals."""
    if X.shape[0] <= max_samples:
        return X
    np.random.seed(seed)
    sample_idx = np.random.choice(X.shape[0], max_samples, replace=False)
    return X[sample_idx, :]


def compute_adaptive_threshold(X, sample_size=50, percentile=90, seed=42):
    """Calculate threshold from pairwise distances."""
    n_samples = min(sample_size, X.shape[0])
    np.random.seed(seed)
    sample_idx = np.random.choice(X.shape[0], n_samples, replace=False)
    X_sample = X[sample_idx, :]
    distances = pdist(X_sample, metric='euclidean')
    thresh = np.percentile(distances, percentile)
    return thresh, distances


def process_matrix(X, label, pop_name, maxdim=2, max_samples=300):
    """Process one matrix with TDA."""
    print(f"\n{label}")
    print(f"  Original: {X.shape}")
    X_sampled = sample_matrix(X, max_samples=max_samples)
    if X_sampled.shape[0] < X.shape[0]:
        print(f"  Sampled: {X_sampled.shape}")
    percentile = 95 if X_sampled.shape[0] >= 100 else 98
    thresh, distances = compute_adaptive_threshold(X_sampled, sample_size=50, percentile=percentile)
    print(f"  Percentile: {percentile}th, Threshold: {thresh:.2f}")
    print(f"  Running Ripser...", end=' ', flush=True)
    start_time = time.time()
    result = ripser(X_sampled, maxdim=maxdim, thresh=thresh)
    elapsed = time.time() - start_time
    h0 = len(result['dgms'][0]); h1 = len(result['dgms'][1]); h2 = len(result['dgms'][2])
    print(f"({elapsed:.1f}s) H0={h0}, H1={h1}, H2={h2}")
    result['label'] = label
    result['n_original'] = X.shape[0]
    result['n_sampled'] = X_sampled.shape[0]
    result['thresh'] = thresh
    result['percentile'] = percentile
    return result


def plot_result(result, output_dir, filename):
    """Save barcode and persistence diagram."""
    os.makedirs(output_dir, exist_ok=True)
    dgms = result['dgms']
    label = result['label']
    thresh = result['thresh']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    colors = ['#E74C3C', '#3498DB', '#2ECC71']
    max_death = 0
    for dgm in dgms:
        if len(dgm) > 0:
            finite = dgm[dgm[:, 1] < np.inf, 1]
            if len(finite) > 0:
                max_death = max(max_death, np.max(finite))
    if max_death == 0:
        max_death = 10.0
    y = 0
    for dim, dgm in enumerate(dgms):
        if len(dgm) > 0:
            pers = dgm[:, 1] - dgm[:, 0]
            pers[dgm[:, 1] == np.inf] = np.inf
            sorted_idx = np.argsort(-pers)
            dgm_sorted = dgm[sorted_idx[:min(150, len(dgm))]]
            for birth, death in dgm_sorted:
                death_plot = max_death * 1.1 if death == np.inf else death
                ax1.plot([birth, death_plot], [y, y], color=colors[dim], lw=2, alpha=0.7)
                if death == np.inf:
                    ax1.scatter([death_plot], [y], color=colors[dim], marker='>', s=50, zorder=3)
                y += 1
    ax1.set_xlabel('Filtration', fontsize=11)
    ax1.set_ylabel('Features', fontsize=11)
    ax1.set_title(f'Barcode: {label}\n(thresh={thresh:.1f})', fontsize=12, fontweight='bold')
    ax1.grid(alpha=0.3)
    plot_diagrams(dgms, ax=ax2, legend=True)
    ax2.set_title(f'Persistence Diagram: {label}', fontsize=12, fontweight='bold')
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()


def main():
    print("="*70)
    print("Section 5: COMPLETE TDA Analysis")
    print("="*70)
    print("Computing TDA for ALL 32 matrices:")
    print("  1 Global + 5 Superpopulations + 26 Subpopulations")
    print("="*70)
    all_results = {}
    # Global
    print("\n" + "="*70)
    print("LEVEL 0: GLOBAL MATRIX")
    print("="*70)
    X_global = np.fromfile('tda_data/X.dat', dtype=np.uint8).reshape(2504, 5000).astype(np.float64)
    result = process_matrix(X_global, label="X (Global)", pop_name="Global", maxdim=2, max_samples=300)
    all_results['X_Global'] = result
    output_dir = 'outputs/section5/global'
    plot_result(result, output_dir, 'X_Global_tda.png')
    np.savez_compressed(
        os.path.join(output_dir, 'X_Global_persistence.npz'),
        H0=result['dgms'][0], H1=result['dgms'][1], H2=result['dgms'][2],
        threshold=result['thresh'], percentile=result['percentile'],
        n_original=result['n_original'], n_sampled=result['n_sampled']
    )
    # Superpopulations
    print("\n" + "="*70)
    print("LEVEL 1: SUPERPOPULATIONS (5)")
    print("="*70)
    superpops = [('X1', 'AFR'), ('X2', 'AMR'), ('X3', 'EAS'), ('X4', 'EUR'), ('X5', 'SAS')]
    for xi_name, sp_name in superpops:
        xi_path = f'outputs/section5/raw_genotypes/{xi_name}_{sp_name}.npy'
        Xi = np.load(xi_path)
        result = process_matrix(Xi, label=f"{xi_name} ({sp_name})", pop_name=sp_name, maxdim=2, max_samples=300)
        all_results[f'{xi_name}_{sp_name}'] = result
        output_dir = 'outputs/section5/superpopulations'
        plot_result(result, output_dir, f'{xi_name}_{sp_name}_tda.png')
        np.savez_compressed(
            os.path.join(output_dir, f'{xi_name}_{sp_name}_persistence.npz'),
            H0=result['dgms'][0], H1=result['dgms'][1], H2=result['dgms'][2],
            threshold=result['thresh'], percentile=result['percentile'],
            n_original=result['n_original'], n_sampled=result['n_sampled']
        )
    # Subpopulations
    print("\n" + "="*70)
    print("LEVEL 2: SUBPOPULATIONS (26)")
    print("="*70)
    afr_pops = [('X_A1', 'ASW'), ('X_A2', 'ACB'), ('X_A3', 'ESN'), ('X_A4', 'GWD'),
                ('X_A5', 'LWK'), ('X_A6', 'MSL'), ('X_A7', 'YRI')]
    amr_pops = [('X_A1', 'CLM'), ('X_A2', 'MXL'), ('X_A3', 'PEL'), ('X_A4', 'PUR')]
    eas_pops = [('X_E1', 'CDX'), ('X_E2', 'CHB'), ('X_E3', 'CHS'), ('X_E4', 'JPT'), ('X_E5', 'KHV')]
    eur_pops = [('X_E1', 'CEU'), ('X_E2', 'FIN'), ('X_E3', 'GBR'), ('X_E4', 'IBS'), ('X_E5', 'TSI')]
    sas_pops = [('X_S1', 'BEB'), ('X_S2', 'GIH'), ('X_S3', 'ITU'), ('X_S4', 'PJL'), ('X_S5', 'STU')]

    # AFR
    for xij_name, pop_code in afr_pops:
        xij_path = f'outputs/section5/raw_genotypes/{xij_name}_{pop_code}.npy'
        Xij = np.load(xij_path)
        result = process_matrix(Xij, label=f"{xij_name} ({pop_code})", pop_name=pop_code, maxdim=2, max_samples=300)
        all_results[f'{xij_name}_{pop_code}'] = result
        output_dir = 'outputs/section5/subpopulations/AFR'
        plot_result(result, output_dir, f'{xij_name}_{pop_code}_tda.png')
        np.savez_compressed(
            os.path.join(output_dir, f'{xij_name}_{pop_code}_persistence.npz'),
            H0=result['dgms'][0], H1=result['dgms'][1], H2=result['dgms'][2],
            threshold=result['thresh'], percentile=result['percentile'],
            n_original=result['n_original'], n_sampled=result['n_sampled']
        )

    # AMR
    for xij_name, pop_code in amr_pops:
        xij_path = f'outputs/section5/raw_genotypes/{xij_name}_{pop_code}.npy'
        Xij = np.load(xij_path)
        result = process_matrix(Xij, label=f"{xij_name} ({pop_code})", pop_name=pop_code, maxdim=2, max_samples=300)
        all_results[f'{xij_name}_{pop_code}'] = result
        output_dir = 'outputs/section5/subpopulations/AMR'
        plot_result(result, output_dir, f'{xij_name}_{pop_code}_tda.png')
        np.savez_compressed(
            os.path.join(output_dir, f'{xij_name}_{pop_code}_persistence.npz'),
            H0=result['dgms'][0], H1=result['dgms'][1], H2=result['dgms'][2],
            threshold=result['thresh'], percentile=result['percentile'],
            n_original=result['n_original'], n_sampled=result['n_sampled']
        )

    # EAS
    for xij_name, pop_code in eas_pops:
        xij_path = f'outputs/section5/raw_genotypes/{xij_name}_{pop_code}.npy'
        Xij = np.load(xij_path)
        result = process_matrix(Xij, label=f"{xij_name} ({pop_code})", pop_name=pop_code, maxdim=2, max_samples=300)
        all_results[f'{xij_name}_{pop_code}'] = result
        output_dir = 'outputs/section5/subpopulations/EAS'
        plot_result(result, output_dir, f'{xij_name}_{pop_code}_tda.png')
        np.savez_compressed(
            os.path.join(output_dir, f'{xij_name}_{pop_code}_persistence.npz'),
            H0=result['dgms'][0], H1=result['dgms'][1], H2=result['dgms'][2],
            threshold=result['thresh'], percentile=result['percentile'],
            n_original=result['n_original'], n_sampled=result['n_sampled']
        )

    # EUR
    for xij_name, pop_code in eur_pops:
        xij_path = f'outputs/section5/raw_genotypes/{xij_name}_{pop_code}.npy'
        Xij = np.load(xij_path)
        result = process_matrix(Xij, label=f"{xij_name} ({pop_code})", pop_name=pop_code, maxdim=2, max_samples=300)
        all_results[f'{xij_name}_{pop_code}'] = result
        output_dir = 'outputs/section5/subpopulations/EUR'
        plot_result(result, output_dir, f'{xij_name}_{pop_code}_tda.png')
        np.savez_compressed(
            os.path.join(output_dir, f'{xij_name}_{pop_code}_persistence.npz'),
            H0=result['dgms'][0], H1=result['dgms'][1], H2=result['dgms'][2],
            threshold=result['thresh'], percentile=result['percentile'],
            n_original=result['n_original'], n_sampled=result['n_sampled']
        )

    # SAS
    for xij_name, pop_code in sas_pops:
        xij_path = f'outputs/section5/raw_genotypes/{xij_name}_{pop_code}.npy'
        Xij = np.load(xij_path)
        result = process_matrix(Xij, label=f"{xij_name} ({pop_code})", pop_name=pop_code, maxdim=2, max_samples=300)
        all_results[f'{xij_name}_{pop_code}'] = result
        output_dir = 'outputs/section5/subpopulations/SAS'
        plot_result(result, output_dir, f'{xij_name}_{pop_code}_tda.png')
        np.savez_compressed(
            os.path.join(output_dir, f'{xij_name}_{pop_code}_persistence.npz'),
            H0=result['dgms'][0], H1=result['dgms'][1], H2=result['dgms'][2],
            threshold=result['thresh'], percentile=result['percentile'],
            n_original=result['n_original'], n_sampled=result['n_sampled']
        )
    print("\nDone.")


if __name__ == "__main__":
    main()


