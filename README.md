# Genetic_Ancestry_Inference
Enhancing Genetic Ancestry Inference via Topological Data Analysis and Unsupervised Clustering

TDA Data Folder Structure
This folder should contain the following data files for the TDA input dataset derived from the following dateset: 
1000 Genomes Project

## Population Distribution (Expected)

Based on 1000 Genomes Project Phase 3:

- **AFR**: ~661 individuals
- **AMR**: ~347 individuals
- **EAS**: ~504 individuals
- **EUR**: ~503 individuals
- **SAS**: ~489 individuals
- **Total**: 2504 individuals

### Core Matrices

- **X.dat**: Filtered Genotype Matrix (2504 × 5000)

  - NumPy array format
  - Genotype encodings: 0, 1, 2
  - Individuals × SNPs
- **Y.npy**: Labeled Genotype Matrix (2504 × 5002)

  - NumPy array format
  - Contains X matrix + POP labels + SUPER labels
  - Individuals × (SNPs + 2 label columns)

  ## Data Specifications

### X Matrix (Filtered Genotype Matrix)

- **Dimensions**: 2504 rows × 5000 columns
- **Rows**: Individuals from 1000 Genomes Project
- **Columns**: Ancestry-informative SNPs (~5,000)
- **Values**:
  - 0 = homozygous reference
  - 1 = heterozygous
  - 2 = homozygous alternate

### Y Matrix (Labeled Genotype Matrix)

- **Dimensions**: 2504 rows × 5002 columns
- **Structure**: [X | POP_labels | SUPER_labels]
- **POP Labels**: 26 population codes (ASW, ACB, ESN, GWD, LWK, MSL, YRI, CLM, MXL, PEL, PUR, CDX, CHB, CHS, JPT, KHV, CEU, FIN, GBR, IBS, TSI, BEB, GIH, ITU, PJL, STU)
- **SUPER Labels**: 5 superpopulation codes (AFR, AMR, EAS, EUR, SAS)

## Data Loading Instructions

1. Place X and Y matrices in this folder
2. Ensure proper file format, we use X.dat, Y.dat here
3. Verify dimensions match specifications as above

## autorun.bat to run the whole sections with data results in outputs folder
./src/autorun.bat