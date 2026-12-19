# Biological Case Studies and Quickstart Experiments

Applied biological discovery workflows and quickstart verification scripts:

- [`run_smoke_test.py`](run_smoke_test.py) — Self-contained CPU smoke test (~5 seconds) verifying paired multimodal forward pass, coverage-adaptive gating, zero-shot RNA-only inference, Beta–Binomial + Monte Carlo uncertainty ($\mathrm{SD}_{\mathrm{total}}$), and core evaluation/experiment tables.
- [`postnatal_development/`](postnatal_development/) — Pure-RNA zero-shot epigenetic decoding of postnatal human prefrontal cortex development across 42,252 nuclei (`Herring`, 24 donors, 2 d–40 y), validated against real methylomes (`GSE213950`), matched snATAC-seq libraries, JASPAR 2024 vertebrate motifs, and predicted-vs-measured gene-body GO pathways (**Fig. 6, Fig. S6**).
  - `postnatal_development/scripts/` — Analysis and plotting scripts
  - `postnatal_development/tables/` — Lightweight numerical result tables
