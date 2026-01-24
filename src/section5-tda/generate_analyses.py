import numpy as np
import os


def load_persistence_data(npz_path):
    """Load persistence data from .npz file."""
    data = np.load(npz_path)
    return {
        'H0': data['H0'],
        'H1': data['H1'],
        'H2': data['H2'],
        'threshold': float(data['threshold']),
        'percentile': int(data['percentile']),
        'n_original': int(data['n_original']),
        'n_sampled': int(data['n_sampled'])
    }


def calculate_persistence(dgm):
    """Calculate persistence values for a diagram."""
    if len(dgm) == 0:
        return []
    pers = dgm[:, 1] - dgm[:, 0]
    pers[dgm[:, 1] == np.inf] = np.inf
    return pers


def main():
    output_dir = 'outputs/section5/analyses'
    os.makedirs(output_dir, exist_ok=True)
    print("="*70)
    print("Generating Section 5 Written Analyses")
    print("="*70)
    print("\nLoading TDA results...")
    # Global
    global_data = load_persistence_data('outputs/section5/global/X_Global_persistence.npz')
    # Superpopulations
    superpops = ['AFR', 'AMR', 'EAS', 'EUR', 'SAS']
    superpop_data = {}
    for i, sp in enumerate(superpops, 1):
        path = f'outputs/section5/superpopulations/X{i}_{sp}_persistence.npz'
        superpop_data[sp] = load_persistence_data(path)
    # Subpopulations
    subpop_data = {}
    afr_pops = ['ASW', 'ACB', 'ESN', 'GWD', 'LWK', 'MSL', 'YRI']
    amr_pops = ['CLM', 'MXL', 'PEL', 'PUR']
    eas_pops = ['CDX', 'CHB', 'CHS', 'JPT', 'KHV']
    eur_pops = ['CEU', 'FIN', 'GBR', 'IBS', 'TSI']
    sas_pops = ['BEB', 'GIH', 'ITU', 'PJL', 'STU']
    for j, pop in enumerate(afr_pops, 1):
        path = f'outputs/section5/subpopulations/AFR/X_A{j}_{pop}_persistence.npz'
        subpop_data[pop] = load_persistence_data(path)
    for j, pop in enumerate(amr_pops, 1):
        path = f'outputs/section5/subpopulations/AMR/X_A{j}_{pop}_persistence.npz'
        subpop_data[pop] = load_persistence_data(path)
    for j, pop in enumerate(eas_pops, 1):
        path = f'outputs/section5/subpopulations/EAS/X_E{j}_{pop}_persistence.npz'
        subpop_data[pop] = load_persistence_data(path)
    for j, pop in enumerate(eur_pops, 1):
        path = f'outputs/section5/subpopulations/EUR/X_E{j}_{pop}_persistence.npz'
        subpop_data[pop] = load_persistence_data(path)
    for j, pop in enumerate(sas_pops, 1):
        path = f'outputs/section5/subpopulations/SAS/X_S{j}_{pop}_persistence.npz'
        subpop_data[pop] = load_persistence_data(path)
    print("All data loaded\n")
    # Minimal example write-out (placeholder; customize per project)
    with open(os.path.join(output_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write("Section 5: Summary\n")
        f.write("==================\n\n")
        f.write("Superpopulation thresholds:\n")
        for sp in superpops:
            f.write(f"  {sp}: {superpop_data[sp]['threshold']:.2f}\n")
    print("Done.")


if __name__ == "__main__":
    main()


