# CATS: Concept-Aware Trust Scoring for Interpretable and Byzantine-Robust Federated Network Anomaly Detection

## Description
Reference implementation for the paper *"Concept-Aware Trust Scoring for
Interpretable and Byzantine-Robust Federated Network Anomaly Detection"* (CATS).

CATS is a privacy-preserving federated intrusion-detection framework built around
an interpretable-by-design concept bottleneck. Each network flow is matched, by
cross-attention, against a threat-intelligence-seeded memory of named threat
concepts, and the detection head receives only the attended concept context, so
every prediction is routed through the concept match and the explanation is
faithful by construction. The same interpretable structure is reused as a
Byzantine-robustness defence (CATS): the server scores each client by whether its
committed model routes known threats to the correct concept on a clean reference
(probe) set, rather than by weight-space distance. The trust signal is therefore
unfakeable, robust to non-IID heterogeneity, and interpretable.

## Dataset Information
- **Dataset:** UNSW-NB15 (network intrusion detection benchmark).
- **Source (public):** https://research.unsw.edu.au/projects/unsw-nb15-dataset
- **Official split used:**
  - `UNSW_NB15_training-set.csv` — 175,341 records (training)
  - `UNSW_NB15_testing-set.csv` — 82,332 records (testing)
- **Classes (10):** Normal, Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic,
  Reconnaissance, Shellcode, Worms.
- **Features:** 42 (categorical features label-encoded; numeric features
  log-transformed where heavy-tailed and standardized). The training set is
  partitioned across clients with a non-IID Dirichlet split to emulate a realistic
  federation.
- No new data were generated. UNSW-NB15 is third-party and must be obtained from
  the link above under its own terms of use.

## Code Information
- **Main script:** `cats_final.py` — a single self-contained script that builds
  the model, runs federated training, and reproduces all experiments and figures.
- **Key components:**
  - Concept-bottleneck detector with cross-attention over a threat-intelligence
    (TI)-seeded concept memory, trained with a concept-alignment loss.
  - **Concept-Aware Trust Scoring (CATS)** aggregation: per-client probe
    concept-alignment, super-linear sharpening, and server momentum.
  - Robustness sweep over label-flip and sign-flip attacks for three aggregation
    rules (plain FedAvg, weight-space robust, CATS).
  - Faithfulness evaluation (comprehensiveness) comparing the concept bottleneck
    against post-hoc gradient-based attribution.
  - Zero-day evaluation via a novelty score, and an ablation over the memory and
    aggregation components. (The dynamic memory-consolidation module is referred
    to in code as `FMC`; the ablation reports it does not outperform a static
    TI-seeded memory.)
- **Outputs produced:**
  - `fig_cats_trust.pdf` — concept alignment and resulting trust weights.
  - `fig_cats_confusion.pdf` — concept routing of an honest vs. a flagged client.
  - `cats_convergence.png`, `cats_confusion.png`, `cats_robustness.png`.
  - Console logs: macro-F1, AUC, faithfulness, novelty AUROC, robustness sweep.

## Usage Instructions
1. Download the two official UNSW-NB15 CSVs from the dataset link above.
2. Create a folder `unsw/` next to the script and place the files inside:
   ```
   unsw/UNSW_NB15_training-set.csv   (175,341 rows)
   unsw/UNSW_NB15_testing-set.csv    ( 82,332 rows)
   ```
   (These paths are set in the `CONFIG` block at the top of the script.)
3. Install the dependencies (see Requirements).
4. Run:
   ```bash
   python cats_final.py
   ```
   or open it in Google Colab and run all cells. Experiment flags (rounds,
   clients, attack type/fraction, CATS sharpening, figure generation) are
   controlled from the `CONFIG` dictionary.

## Requirements
- Python 3.10+
- PyTorch
- NumPy
- pandas
- scikit-learn
- matplotlib

Install with:
```bash
pip install torch numpy pandas scikit-learn matplotlib
```
A CUDA-capable GPU is recommended but not required. (The script also attempts to
auto-install torch, scikit-learn, numpy, and matplotlib if missing.)

## Methodology (summary)
1. Load the official UNSW-NB15 split; encode and standardize features.
2. Partition the training set across clients via a non-IID Dirichlet split.
3. Seed the concept memory from a small TI "known-threats" set.
4. Train the federated concept-bottleneck detector; each round, the server
   computes per-client concept alignment on a clean probe set and aggregates
   updates with Concept-Aware Trust Scoring.
5. Evaluate detection (macro-F1, AUC), explanation faithfulness
   (comprehensiveness vs. post-hoc), zero-day novelty detection, Byzantine
   robustness under label-/sign-flip attacks, and an ablation.

## Citations
If you use this code or the UNSW-NB15 dataset, please cite:

- N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network
  intrusion detection systems (UNSW-NB15 network data set)," *Military
  Communications and Information Systems Conference (MilCIS)*, 2015.
- N. Moustafa and J. Slay, "The evaluation of Network Anomaly Detection Systems:
  Statistical analysis of the UNSW-NB15 data set and the comparison with the
  KDD99 data set," *Information Security Journal: A Global Perspective*, 2016.
- (This paper) "Concept-Aware Trust Scoring for Interpretable and
  Byzantine-Robust Federated Network Anomaly Detection," *PeerJ Computer
  Science*, under review.

## License & Contribution Guidelines
Released under the **MIT License** (see `LICENSE`). Contributions and issues are
welcome; please open an issue or pull request describing the change.
