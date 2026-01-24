import numpy as np
import os


def pca_algorithm(Z, ell):
    """
    Perform PCA via SVD.
    
    Steps:
    1) Economy SVD: Z = U Σ V^T
    2) W = first ℓ columns of V
    3) P = ZW
    """
    n, m = Z.shape
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    r = len(s)
    if ell > r:
        ell = r
    V = Vt.T
    W = V[:, :ell]
    P = Z @ W
    total_variance = np.sum(s ** 2)
    variance_explained = (s[:ell] ** 2) / total_variance
    cumulative_variance = np.cumsum(variance_explained)
    return {
        'P': P,
        'Sigma': s,
        'U': U,
        'V': V,
        'W': W,
        'variance_explained': variance_explained,
        'cumulative_variance': cumulative_variance,
        'n': n,
        'm': m,
        'ell': ell,
        'rank': r
    }


def main():
    print("="*70)
    print("Section 3: PCA")
    print("="*70)
    Z = np.load('outputs/Z.npy')
    ell_values = [2, 10, 50]
    os.makedirs('outputs/section3', exist_ok=True)
    for ell in ell_values:
        results = pca_algorithm(Z, ell)
        np.savez(f'outputs/section3/pca_ell{ell}.npz',
                 P=results['P'],
                 Sigma=results['Sigma'],
                 W=results['W'],
                 variance_explained=results['variance_explained'],
                 cumulative_variance=results['cumulative_variance'],
                 n=results['n'],
                 m=results['m'],
                 ell=results['ell'],
                 rank=results['rank'])
    # Save full SVD
    results_full = pca_algorithm(Z, min(Z.shape))
    np.savez('outputs/section3/svd_full.npz',
             U=results_full['U'],
             Sigma=results_full['Sigma'],
             V=results_full['V'],
             n=results_full['n'],
             m=results_full['m'],
             rank=results_full['rank'])
    print("Done.")


if __name__ == '__main__':
    main()



