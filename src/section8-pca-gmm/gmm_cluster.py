import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "outputs"
OUTPUT_DIR = BASE_DIR / "outputs" / "section8"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUPERPOPS = ['AFR', 'AMR', 'EAS', 'EUR', 'SAS']


def load_data():
    Z = np.load(DATA_DIR / "Z.npy")
    Data = np.load(DATA_DIR / "section4" / "Data.npy")
    DataT = np.load(DATA_DIR / "section4" / "DataT.npy", allow_pickle=True)
    return Z, Data, DataT


def apply_pca(Z, n_components):
    pca = PCA(n_components=n_components, random_state=42)
    P = pca.fit_transform(Z)
    return P, pca


def run_gmm_clustering(P, K=5):
    gmm = GaussianMixture(n_components=K, covariance_type='full', max_iter=200, n_init=10, random_state=42)
    gmm.fit(P)
    labels = gmm.predict(P)
    probabilities = gmm.predict_proba(P)
    return gmm, labels, probabilities


def assign_clusters_to_superpops(labels, true_labels):
    K = len(np.unique(labels))
    cluster_to_superpop = {}
    cluster_composition = []
    for cluster_id in range(K):
        mask = (labels == cluster_id)
        counts = {superpop: np.sum(true_labels[mask] == superpop) for superpop in SUPERPOPS}
        assigned_label = max(counts, key=counts.get)
        cluster_to_superpop[cluster_id] = assigned_label
        row = {'Cluster': cluster_id}
        row.update(counts)
        row['Assigned_Label'] = assigned_label
        cluster_composition.append(row)
    cluster_table = pd.DataFrame(cluster_composition)
    return cluster_to_superpop, cluster_table


def compute_aes(predicted_labels, true_labels):
    correct = np.sum(predicted_labels == true_labels)
    total = len(true_labels)
    aes = (correct / total) * 100
    return aes


def create_dataE_gmm(Data, predicted_labels):
    label_map = {label: idx for idx, label in enumerate(SUPERPOPS)}
    numerical_labels = np.array([label_map[label] for label in predicted_labels])
    DataE_gmm = np.column_stack([Data, numerical_labels])
    return DataE_gmm


def plot_scatter(P, predicted_labels, output_dir, pc_x=0, pc_y=1):
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = {'AFR': 'red', 'AMR': 'blue', 'EAS': 'green', 'EUR': 'orange', 'SAS': 'purple'}
    for sp in SUPERPOPS:
        mask = (predicted_labels == sp)
        count = np.sum(mask)
        ax.scatter(P[mask, pc_x], P[mask, pc_y], c=colors[sp], label=f'{sp} (n={count})', alpha=0.6, s=30, edgecolors='black', linewidth=0.3)
    ax.set_xlabel(f'PC{pc_x+1}')
    ax.set_ylabel(f'PC{pc_y+1}')
    ax.set_title(f'PC{pc_x+1} vs PC{pc_y+1}')
    ax.legend(loc='best', fontsize=10, title='Superpopulation')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    output_path = output_dir / f"pca_gmm_scatter_pc{pc_x+1}_pc{pc_y+1}.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_metrics(ell, aes, silhouette, runtime, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("Section 8: PCA + GMM\n")
        f.write("=" * 50 + "\n")
        f.write(f"Optimal ℓ: {ell}\n")
        f.write(f"K (clusters): 5\n\n")
        f.write("Performance Metrics:\n")
        f.write("-" * 50 + "\n")
        f.write(f"Silhouette Score: {silhouette:.4f}\n")
        f.write(f"AES: {aes:.2f}%\n")
        f.write(f"Running Time: {runtime:.2f} seconds\n")


def test_multiple_ell(Z):
    test_range = [2, 5, 10, 15, 20, 30, 50, 100]
    results = []
    for ell in test_range:
        P, _ = apply_pca(Z, ell)
        _, labels, _ = run_gmm_clustering(P, K=5)
        silhouette = silhouette_score(P, labels)
        results.append((ell, silhouette))
        print(f"  ell={ell:3d}: Silhouette={silhouette:7.4f}")
    best_ell, _ = max(results, key=lambda x: x[1])
    silhouette_scores = [sil for _, sil in results]
    return best_ell, test_range, silhouette_scores


def main():
    print("=" * 70)
    print("Section 8: PCA + GMM")
    print("=" * 70)
    Z, Data, DataT = load_data()
    true_labels = DataT[:, -1]
    best_ell, test_range, silhouette_scores = test_multiple_ell(Z)
    print(f"\nRunning final clustering with ell={best_ell}...")
    start_time = time.time()
    P, _ = apply_pca(Z, best_ell)
    _, labels, probabilities = run_gmm_clustering(P, K=5)
    runtime = time.time() - start_time
    cluster_to_superpop, cluster_table = assign_clusters_to_superpops(labels, true_labels)
    predicted_labels = np.array([cluster_to_superpop[label] for label in labels])
    aes = compute_aes(predicted_labels, true_labels)
    silhouette = silhouette_score(P, labels)
    DataE_gmm = create_dataE_gmm(Data, predicted_labels)
    print(f"\nResults: AES={aes:.2f}%, Silhouette={silhouette:.4f}, Time={runtime:.2f}s")
    np.save(OUTPUT_DIR / "DataE_gmm.npy", DataE_gmm)
    np.save(OUTPUT_DIR / "cluster_labels_gmm.npy", predicted_labels)
    cluster_table.to_csv(OUTPUT_DIR / "pca_g_cluster_table.csv", index=False)
    save_metrics(best_ell, aes, silhouette, runtime, OUTPUT_DIR / "metrics_gmm.txt")
    num_pcs = min(best_ell, 4)
    for i in range(num_pcs):
        for j in range(i+1, num_pcs):
            plot_scatter(P, predicted_labels, OUTPUT_DIR, i, j)
    with open(OUTPUT_DIR / "parameter_tuning_gmm.txt", 'w', encoding='utf-8') as f:
        f.write("Parameter tuning summary. Fill with project-specific details.\n")
    np.save(OUTPUT_DIR / "cluster_probabilities.npy", probabilities)
    np.save(OUTPUT_DIR / "principal_components_full.npy", P)
    print("Complete.")


if __name__ == "__main__":
    main()


