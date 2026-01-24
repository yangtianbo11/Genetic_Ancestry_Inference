import numpy as np
import os


def split_by_superpopulation(Y_hat):
    """
    Split Y_hat into 5 superpopulation submatrices.
    
    Args:
        Y_hat: Normalized labeled matrix (2504, 5002)
               [normalized_genotypes | POP | SUPERPOP]
    
    Returns:
        dict with keys:
            'Y1_AFR','X1_AFR', ... 'Y5_SAS','X5_SAS'
    """
    superpop_col = Y_hat[:, -1]
    superpops = ['AFR', 'AMR', 'EAS', 'EUR', 'SAS']
    expected_counts = [661, 347, 504, 503, 489]
    results = {}
    for idx, (superpop, expected) in enumerate(zip(superpops, expected_counts), 1):
        mask = superpop_col == superpop
        Y_i = Y_hat[mask, :]
        X_i = Y_i[:, :5000].astype(np.float64)
        if Y_i.shape[0] != expected:
            print(f"Warning: Y{idx} ({superpop}) has {Y_i.shape[0]} rows, expected {expected}")
        results[f'Y{idx}_{superpop}'] = Y_i
        results[f'X{idx}_{superpop}'] = X_i
    return results


def split_by_population(Y_i, superpop_name, pop_codes, expected_counts):
    """
    Split a superpopulation matrix into subpopulation matrices.
    
    Returns dict with 'Y_ij_POP' and 'X_ij_POP'.
    """
    pop_col = Y_i[:, -2]
    results = {}
    for j, (pop, expected) in enumerate(zip(pop_codes, expected_counts), 1):
        mask = pop_col == pop
        Y_ij = Y_i[mask, :]
        X_ij = Y_ij[:, :5000].astype(np.float64)
        if Y_ij.shape[0] != expected:
            print(f"  Warning: Y_{superpop_name[0]}{j} ({pop}) has {Y_ij.shape[0]} rows, expected {expected}")
        idx_str = f"{superpop_name[0]}{j}"
        results[f'Y_{idx_str}_{pop}'] = Y_ij
        results[f'X_{idx_str}_{pop}'] = X_ij
    return results


def main():
    print("="*70)
    print("Section 2: Split Matrices")
    print("="*70)
    print()
    print("Step 1: Loading Y_hat from Section 1...")
    Y_hat = np.load('outputs/Y_hat.npy', allow_pickle=True)
    print(f"Loaded Y_hat: {Y_hat.shape}")
    print()
    print("Step 2: Splitting by Superpopulation...")
    superpop_matrices = split_by_superpopulation(Y_hat)
    print(f"Created {len(superpop_matrices)} superpopulation matrices (10 total)")
    total = sum(superpop_matrices[f'Y{i}_{sp}'].shape[0] 
                for i, sp in enumerate(['AFR', 'AMR', 'EAS', 'EUR', 'SAS'], 1))
    print(f"Total individuals = {total} (expected 2504)")
    print()
    print("Step 3: Splitting by Population...")
    all_subpop_matrices = {}
    afr_subpops = split_by_population(
        superpop_matrices['Y1_AFR'],
        'AFR',
        ['ASW', 'ACB', 'ESN', 'GWD', 'LWK', 'MSL', 'YRI'],
        [61, 96, 99, 113, 99, 85, 108]
    )
    all_subpop_matrices.update(afr_subpops)
    amr_subpops = split_by_population(
        superpop_matrices['Y2_AMR'],
        'AMR',
        ['CLM', 'MXL', 'PEL', 'PUR'],
        [94, 64, 85, 104]
    )
    all_subpop_matrices.update(amr_subpops)
    eas_subpops = split_by_population(
        superpop_matrices['Y3_EAS'],
        'EAS',
        ['CDX', 'CHB', 'CHS', 'JPT', 'KHV'],
        [93, 103, 105, 104, 99]
    )
    all_subpop_matrices.update(eas_subpops)
    eur_subpops = split_by_population(
        superpop_matrices['Y4_EUR'],
        'EUR',
        ['CEU', 'FIN', 'GBR', 'IBS', 'TSI'],
        [99, 99, 91, 107, 107]
    )
    all_subpop_matrices.update(eur_subpops)
    sas_subpops = split_by_population(
        superpop_matrices['Y5_SAS'],
        'SAS',
        ['BEB', 'GIH', 'ITU', 'PJL', 'STU'],
        [86, 103, 102, 96, 102]
    )
    all_subpop_matrices.update(sas_subpops)
    print(f"Created {len(all_subpop_matrices)} subpopulation matrices (52 total)")
    print()
    print("Step 4: Saving outputs...")
    os.makedirs('outputs/section2', exist_ok=True)
    for key, matrix in superpop_matrices.items():
        np.save(f'outputs/section2/{key}.npy', matrix)
    for key, matrix in all_subpop_matrices.items():
        np.save(f'outputs/section2/{key}.npy', matrix)
    print("="*70)
    print("Done.")
    print("="*70)


if __name__ == '__main__':
    main()



