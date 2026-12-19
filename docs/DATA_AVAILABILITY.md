# Data Availability and Large-Asset Archiving Guide

## 1. Public Raw Datasets

All biological datasets analyzed in this study are publicly available from their original repositories:

1. **Human Frontal Cortex snmCAT-seq (`GSE140493`, hg19)** — Luo *et al.*, *Cell Genomics* 2022 (`10.1016/j.xgen.2022.100107`):
   - NCBI GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140493
2. **Mouse Gastrulation scNMT-seq (`GSE121650` & `GSE121708`, mm10)** — Argelaguet *et al.*, *Nature* 2019 (`10.1038/s41586-019-1825-8`):
   - RNA counts: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE121650
   - CpG methylation: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE121708
3. **Human BA46 snmCT-seq (`OF1A` / `GSM5778239` / `GSE193274`, GRCh38)** — Chien *et al.*, *Neuron* 2024 (`10.1016/j.neuron.2024.05.013`):
   - NCBI GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193274
4. **Postnatal Human Prefrontal Cortex snRNA-seq & snATAC-seq (`GSE168408`, GRCh38)** — Herring *et al.*, *Cell* 2022 (`10.1016/j.cell.2022.09.039`):
   - NCBI GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE168408
5. **Developing Human Brain snm3C-seq Developmental DMRs (`GSE213950`, GRCh38)** — Heffel *et al.*, *Nature* 2024 (`10.1038/s41586-024-08030-7`):
   - NCBI GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE213950
6. **Ultra-Shallow Human PBMC Paired Demo (`WTJW969`, GRCh38)** — SeekGene Public Demonstration Dataset:
   - Portal: https://www.seekgene.com/datasetsdetail/scMethyl-RNA-seq-Human-PBMC-Demo-Dataset.html

### Reference Genomic Annotations
- **PsychENCODE Human Brain Enhancers (`DER-03a`)**: Wang *et al.*, *Science* 2018 (`10.1126/science.aat8464`)
- **JASPAR 2024 CORE Vertebrates (879 non-redundant motifs)**: Rauluseviciute *et al.*, *Nucleic Acids Research* 2024 (`10.1093/nar/gkad1059`)
- **GENCODE / Ensembl / ENCODE cCREs**: GENCODE v28lift37 (`GSE140493`), Ensembl GRCm38.102 & ENCODE V3 mm10-cCREs (`MouseEmbryo`), GENCODE v37 (`OF1A`), GENCODE v44 & ENCODE SCREEN v4 (`PBMC`)

---

## 2. Large Preprocessed Artifacts (Zenodo Hosting Checklist)

To keep this GitHub repository lightweight and fast to clone (< 30 MB), bulky binary artifacts (> 20 MB) are excluded via `.gitignore` and should be archived on **Zenodo** (free up to 50 GB per record with a permanent DOI):

- Preprocessed paired regional count `H5AD` files (`GSE140493`, `MouseEmbryo`, `OF1A`, `PBMC`)
- Locked PyTorch model checkpoints (`.pt`):
  - `GSE140493`: Common/Full integration seeds + 5-fold unseen-cell prediction checkpoints + LODO checkpoints
  - `MouseEmbryo`: Common integration seeds + 5-fold `batch_size=16` unseen-cell checkpoints
- Large intermediate prediction arrays (`.npy` / `.npz`) used for entry-level reruns (e.g., `Herring` full pseudobulk matrices and 200,000-entry calibration draws)

Once uploaded to Zenodo, replace `<ZENODO_DOI>` in the manuscript and top-level `README.md` with the minted permanent DOI.
