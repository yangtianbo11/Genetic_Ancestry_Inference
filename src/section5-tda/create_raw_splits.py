import numpy as np
import os

print("="*70)
print("Creating RAW Genotype Splits for TDA")
print("="*70)

# Load raw data
print("\nLoading raw data...")
X = np.fromfile('tda_data/X.dat', dtype=np.uint8).reshape(2504, 5000).astype(np.float64)
b_super = np.load('tda_data/b_super.npy', allow_pickle=True)
b_pop = np.load('tda_data/b.npy', allow_pickle=True)

print(f"X shape: {X.shape}")
print(f"Value range: [{X.min():.0f}, {X.max():.0f}]")
print(f"Unique values: {np.unique(X)}")

# Output directory
output_dir = 'outputs/section5/raw_genotypes'
os.makedirs(output_dir, exist_ok=True)

# Split by superpopulation
print("\n" + "="*70)
print("Splitting by SUPERPOPULATION")
print("="*70)

superpops = {
    'X1': 'AFR',
    'X2': 'AMR', 
    'X3': 'EAS',
    'X4': 'EUR',
    'X5': 'SAS'
}

for xi_name, sp_code in superpops.items():
    mask = (b_super == sp_code)
    Xi = X[mask, :]
    output_path = os.path.join(output_dir, f'{xi_name}_{sp_code}.npy')
    np.save(output_path, Xi)
    print(f"{xi_name} ({sp_code:<3}): {Xi.shape} → {output_path}")

# Split by subpopulation
print("\n" + "="*70)
print("Splitting by SUBPOPULATION")
print("="*70)

afr_pops = {
    'X_A1': 'ASW', 'X_A2': 'ACB', 'X_A3': 'ESN', 'X_A4': 'GWD',
    'X_A5': 'LWK', 'X_A6': 'MSL', 'X_A7': 'YRI'
}
amr_pops = {
    'X_A1': 'CLM', 'X_A2': 'MXL', 'X_A3': 'PEL', 'X_A4': 'PUR'
}
eas_pops = {
    'X_E1': 'CDX', 'X_E2': 'CHB', 'X_E3': 'CHS', 'X_E4': 'JPT', 'X_E5': 'KHV'
}
eur_pops = {
    'X_E1': 'CEU', 'X_E2': 'FIN', 'X_E3': 'GBR', 'X_E4': 'IBS', 'X_E5': 'TSI'
}
sas_pops = {
    'X_S1': 'BEB', 'X_S2': 'GIH', 'X_S3': 'ITU', 'X_S4': 'PJL', 'X_S5': 'STU'
}

all_subpops = [
    ('AFR', afr_pops),
    ('AMR', amr_pops),
    ('EAS', eas_pops),
    ('EUR', eur_pops),
    ('SAS', sas_pops)
]

for super_name, subpop_dict in all_subpops:
    print(f"\n{super_name}:")
    for xij_name, pop_code in subpop_dict.items():
        mask = (b_pop == pop_code)
        Xij = X[mask, :]
        output_path = os.path.join(output_dir, f'{xij_name}_{pop_code}.npy')
        np.save(output_path, Xij)
        print(f"  {xij_name} ({pop_code:<3}): {Xij.shape}")

print("\n" + "="*70)
print(f"Raw genotype splits created in: {output_dir}/")
print("="*70)


