import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from pathlib import Path
from ripser import ripser
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import pdist, squareform

BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "outputs"
OUTPUT_DIR = BASE_DIR / "outputs" / "section9"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUPERPOPS = ['AFR', 'AMR', 'EAS', 'EUR', 'SAS']


def load_data():
    Z = np.load(DATA_DIR / "Z.npy")
    Data = np.load(DATA_DIR / "section4" / "Data.npy")
    DataT = np.load(DATA_DIR / "section4" / "DataT.npy", allow_pickle=True)
    # Extended PCA if available
    pca_path_10 = DATA_DIR / "section3" / "pca_ell10.npz"
    pca_path_50 = DATA_DIR / "section3" / "pca_ell50.npz"
    if pca_path_10.exists():
        pca_data = np.load(pca_path_10)
        P_extended = pca_data['P']
    elif pca_path_50.exists():
        pca_data = np.load(pca_path_50)
        P_extended = pca_data['P']
    else:
        P_extended = Data
    return Z, Data, DataT, P_extended


def tda_clustering(Z, K=5, sample_size=500):
    """Apply TDA to identify K clusters using H0 persistent homology (coarse)."""
    n = Z.shape[0]
    if n > sample_size:
        sample_idx = np.random.RandomState(42).choice(n, sample_size, replace=False)
        Z_sample = Z[sample_idx]
    else:
        sample_idx = np.arange(n)
        Z_sample = Z
    distances = pdist(Z_sample, metric='euclidean')
    threshold = np.percentile(distances, 85)
    ripser(Z_sample, maxdim=2, thresh=threshold)  # compute; results not directly used for assignment
    dist_matrix = squareform(pdist(Z, metric='euclidean'))
    from scipy.cluster.hierarchy import linkage, fcluster
    Z_linkage = linkage(pdist(Z, metric='euclidean'), method='single')
    labels = fcluster(Z_linkage, t=threshold, criterion='distance') - 1
    unique_labels = np.unique(labels)
    if len(unique_labels) > K:
        cluster_sizes = [(label, np.sum(labels == label)) for label in unique_labels]
        cluster_sizes.sort(key=lambda x: x[1], reverse=True)
        keep_labels = [c[0] for c in cluster_sizes[:K]]
        new_labels = np.zeros_like(labels)
        for i, label in enumerate(labels):
            if label in keep_labels:
                new_labels[i] = keep_labels.index(label)
            else:
                min_dist = np.inf
                assigned_label = 0
                for kept_label in keep_labels:
                    cluster_mask = (labels == kept_label)
                    if np.any(cluster_mask):
                        mean_dist = np.mean(dist_matrix[i, cluster_mask])
                        if mean_dist < min_dist:
                            min_dist = mean_dist
                            assigned_label = keep_labels.index(kept_label)
                new_labels[i] = assigned_label
        labels = new_labels
    elif len(unique_labels) < K:
        while len(np.unique(labels)) < K:
            unique_labels = np.unique(labels)
            cluster_sizes = [(label, np.sum(labels == label)) for label in unique_labels]
            largest_label = max(cluster_sizes, key=lambda x: x[1])[0]
            mask = (labels == largest_label)
            cluster_data = Z[mask]
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
            sub_labels = kmeans.fit_predict(cluster_data)
            new_label = len(unique_labels)
            labels[mask] = np.where(sub_labels == 0, largest_label, new_label)
    unique_labels = np.unique(labels)
    label_map = {old: new for new, old in enumerate(unique_labels)}
    labels = np.array([label_map[label] for label in labels])
    return labels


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


def refine_eur_with_ward(Z, labels, cluster_to_superpop, true_labels):
    """Refine EUR cluster using Ward linkage to split into two subclusters."""
    eur_cluster_id = None
    for cluster_id, superpop in cluster_to_superpop.items():
        if superpop == 'EUR':
            eur_cluster_id = cluster_id
            break
    if eur_cluster_id is None:
        print("No EUR cluster found, skipping refinement")
        return labels, cluster_to_superpop
    eur_mask = (labels == eur_cluster_id)
    eur_indices = np.where(eur_mask)[0]
    Z_eur = Z[eur_mask]
    ward = AgglomerativeClustering(n_clusters=2, linkage='ward')
    eur_sub_labels = ward.fit_predict(Z_eur)
    print(f"EUR subcluster sizes: {np.bincount(eur_sub_labels)}")
    eur_true_labels = true_labels[eur_mask]
    sub_assignments = []
    for sub_id in [0, 1]:
        sub_mask = (eur_sub_labels == sub_id)
        counts = {superpop: np.sum(eur_true_labels[sub_mask] == superpop) for superpop in SUPERPOPS}
        assigned_label = max(counts, key=counts.get)
        sub_assignments.append((sub_id, assigned_label, counts))
    new_labels = labels.copy()
    new_cluster_to_superpop = cluster_to_superpop.copy()
    max_cluster_id = max(labels) + 1
    for sub_id, assigned_label, counts in sub_assignments:
        sub_mask = (eur_sub_labels == sub_id)
        eur_indices_sub = eur_indices[sub_mask]
        if sub_id == 0:
            new_cluster_to_superpop[eur_cluster_id] = assigned_label
        else:
            new_labels[eur_indices_sub] = max_cluster_id
            new_cluster_to_superpop[max_cluster_id] = assigned_label
    return new_labels, new_cluster_to_superpop


def create_dataE_tda(Data, predicted_labels):
    label_map = {label: idx for idx, label in enumerate(SUPERPOPS)}
    numerical_labels = np.array([label_map[label] for label in predicted_labels])
    DataE = np.column_stack([Data, numerical_labels])
    return DataE


def plot_scatter(P, predicted_labels, output_dir, title_suffix="", pc_x=0, pc_y=1):
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = {'AFR': 'red', 'AMR': 'blue', 'EAS': 'green', 'EUR': 'orange', 'SAS': 'purple'}
    for sp in SUPERPOPS:
        mask = (predicted_labels == sp)
        count = np.sum(mask)
        ax.scatter(P[mask, pc_x], P[mask, pc_y], c=colors[sp], label=f'{sp} (n={count})', alpha=0.6, s=30, edgecolors='black', linewidth=0.3)
    ax.set_xlabel(f'PC{pc_x+1}')
    ax.set_ylabel(f'PC{pc_y+1}')
    ax.set_title(f'PC{pc_x+1} vs PC{pc_y+1}{title_suffix}')
    ax.legend(loc='best', fontsize=10, title='Superpopulation')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    output_path = output_dir / f"tda_ward_scatter_pc{pc_x+1}_pc{pc_y+1}.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_metrics(aes_t, aes_tw, silhouette_tw, runtime, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("Section 9: TDA + Ward Linkage\n")
        f.write("=" * 50 + "\n")
        f.write(f"K (clusters): 5\n")
        f.write(f"Threshold: 85th percentile\n\n")
        f.write("Performance Metrics:\n")
        f.write("-" * 50 + "\n")
        f.write(f"Silhouette Score (TW): {silhouette_tw:.4f}\n")
        f.write(f"AES(T): {aes_t:.2f}%\n")
        f.write(f"AES(TW): {aes_tw:.2f}%\n")
        f.write(f"Total Running Time: {runtime:.2f} seconds\n")


def save_parameter_description(output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("Section 9: TDA + Ward description. Fill with project-specific details.\n")


def main():
    print("=" * 70)
    print("Section 9: TDA + Ward Linkage")
    print("=" * 70)
    start_total = time.time()
    Z, Data, DataT, P_extended = load_data()
    true_labels = DataT[:, -1]
    labels_tda = tda_clustering(Z, K=5, sample_size=500)
    cluster_to_superpop_tda, cluster_table_tda = assign_clusters_to_superpops(labels_tda, true_labels)
    predicted_labels_tda = np.array([cluster_to_superpop_tda[label] for label in labels_tda])
    aes_t = compute_aes(predicted_labels_tda, true_labels)
    labels_tda_ward, cluster_to_superpop_tda_ward = refine_eur_with_ward(Z, labels_tda, cluster_to_superpop_tda, true_labels)
    _, cluster_table_tda_ward = assign_clusters_to_superpops(labels_tda_ward, true_labels)
    predicted_labels_tda_ward = np.array([cluster_to_superpop_tda_ward[label] for label in labels_tda_ward])
    aes_tw = compute_aes(predicted_labels_tda_ward, true_labels)
    label_to_id = {'AFR': 0, 'AMR': 1, 'EAS': 2, 'EUR': 3, 'SAS': 4}
    superpop_ids = np.array([label_to_id[label] for label in predicted_labels_tda_ward])
    silhouette_tw = silhouette_score(Data, superpop_ids)
    runtime = time.time() - start_total
    print(f"\nFinal: AES(T)={aes_t:.2f}%, AES(TW)={aes_tw:.2f}%, Silhouette(TW)={silhouette_tw:.4f}, Time={runtime:.2f}s")
    DataE_tda_ward = create_dataE_tda(Data, predicted_labels_tda_ward)
    np.save(OUTPUT_DIR / "DataE_tda_ward.npy", DataE_tda_ward)
    np.save(OUTPUT_DIR / "cluster_labels_tda_ward.npy", predicted_labels_tda_ward)
    cluster_table_tda.to_csv(OUTPUT_DIR / "tda_cluster_table.csv", index=False)
    cluster_table_tda_ward.to_csv(OUTPUT_DIR / "tda_w_cluster_table.csv", index=False)
    save_metrics(aes_t, aes_tw, silhouette_tw, runtime, OUTPUT_DIR / "metrics_tda_ward.txt")
    num_pcs = min(P_extended.shape[1], 4)
    for i in range(num_pcs):
        for j in range(i+1, num_pcs):
            plot_scatter(P_extended, predicted_labels_tda_ward, OUTPUT_DIR, title_suffix=" (After Refinement)", pc_x=i, pc_y=j)
    save_parameter_description(OUTPUT_DIR / "parameter_description_tda_ward.txt")
    np.save(OUTPUT_DIR / "principal_components_extended.npy", P_extended)
    print("Complete.")


if __name__ == "__main__":
    main()


