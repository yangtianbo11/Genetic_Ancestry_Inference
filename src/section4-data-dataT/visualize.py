import numpy as np
import matplotlib.pyplot as plt
import os
import sys


def create_data_dataT(P, Y):
    """
    Create Data and DataT matrices.
    
    Args:
        P: (2504, n_components) PC scores from PCA
        Y: (2504, 5002) labeled genotype matrix [genotypes | POP | SUPERPOP]
    
    Returns:
        Data: (2504, n_components) PC scores (float)
        DataT: (2504, n_components+2) [PCs | POP | SUPERPOP] (mixed type)
    """
    n = P.shape[0]
    n_components = P.shape[1]
    Data = P.copy()
    DataT = np.empty((n, n_components + 2), dtype=object)
    DataT[:, 0:n_components] = Data
    DataT[:, n_components] = Y[:, 5000]
    DataT[:, n_components + 1] = Y[:, 5001]
    return Data, DataT


def plot_scatter(DataT, output_path='pc1_pc2_scatter.png', pc_x=0, pc_y=1):
    """Generate scatter plot of PC_x vs PC_y colored by superpopulation."""
    pc_x_data = DataT[:, pc_x].astype(float)
    pc_y_data = DataT[:, pc_y].astype(float)
    superpop = DataT[:, -1]
    color_map = {'AFR': 'red', 'AMR': 'blue', 'EAS': 'green', 'EUR': 'orange', 'SAS': 'purple'}
    plt.figure(figsize=(12, 9))
    superpops = ['AFR', 'AMR', 'EAS', 'EUR', 'SAS']
    for sp in superpops:
        mask = (superpop == sp)
        count = np.sum(mask)
        plt.scatter(pc_x_data[mask], pc_y_data[mask], 
                   c=color_map[sp], 
                   label=f'{sp} (n={count})',
                   alpha=0.7, 
                   s=30,
                   edgecolors='black',
                   linewidth=0.3)
    plt.xlabel(f'PC{pc_x+1}')
    plt.ylabel(f'PC{pc_y+1}')
    plt.title(f'PC{pc_x+1} vs PC{pc_y+1}')
    plt.legend(title='Superpopulation', fontsize=11, loc='best', framealpha=0.95, edgecolor='black')
    plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    print("="*70)
    print("Section 4: Data and DataT")
    print("="*70)
    pca_path_10 = os.path.join('outputs', 'section3', 'pca_ell10.npz')
    pca_path_2 = os.path.join('outputs', 'section3', 'pca_ell2.npz')
    if os.path.exists(pca_path_10):
        pca_path = pca_path_10
    elif os.path.exists(pca_path_2):
        pca_path = pca_path_2
    else:
        print("Error: No PCA file found. Please run Section 3 first.")
        sys.exit(1)
    pca_data = np.load(pca_path)
    P = pca_data['P']
    y_hat_path = os.path.join('outputs', 'Y_hat.npy')
    if not os.path.exists(y_hat_path):
        print(f"Error: {y_hat_path} not found. Please run Section 1 first.")
        sys.exit(1)
    Y_hat = np.load(y_hat_path, allow_pickle=True)
    Data, DataT = create_data_dataT(P, Y_hat)
    output_dir = os.path.join('outputs', 'section4')
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, 'Data.npy'), Data)
    np.save(os.path.join(output_dir, 'DataT.npy'), DataT)
    plots_dir = os.path.join('outputs', 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    num_pcs = min(P.shape[1], 4)
    for i in range(num_pcs):
        for j in range(i+1, num_pcs):
            plot_path = os.path.join(plots_dir, f'pc{i+1}_pc{j+1}_scatter.png')
            plot_scatter(DataT, plot_path, i, j)
    print("Done.")


if __name__ == "__main__":
    main()


