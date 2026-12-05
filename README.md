# MMFusion-CTR

**Adaptive multimodal fusion and multi-scale sequential interest modeling for click-through rate prediction**

A two-stage research project for the WWW MMCTR challenge, using MicroLens_1M_x2. All experiments were performed on Kaggle. The framework learns item representations separately from the CTR model and freezes them during CTR training.

![Graphical abstract](figures/graphical_abstract.png)

## Contributions

- **AMGF:** independently normalized 768-dimensional BERT text and 1024-dimensional CLIP-RN50 image features, projected to 256 dimensions and combined by a learned vector gate. A behavior-supervised BPR objective produces normalized 128-dimensional item embeddings.
- **AMSI-Net:** target-aware attention over recent (five) and full (up to 50) historical items, adaptive interest gating, explicit target-interest interactions and a residual prediction head. No user-ID embedding is used.
- **Controlled comparison:** four combinations of official PCA or AMGF embeddings and official DIN or AMSI-Net, using the provided splits.

## Data and protocol

| Split | Interactions |
|---|---:|
| Train | 6,155,540 |
| Validation | 340,220 |
| Unlabeled test | 343,025 |

The catalog has 91,717 real items and one padding row. Validation and test users are unseen in training. The project uses x2 exclusively, with provided features and no external training data. The dataset and checkpoints are not distributed here.

## Results

| Experiment | Embeddings | CTR | Validation AUC ↑ | Log loss ↓ | CTR minutes | CTR parameters |
|---|---|---|---:|---:|---:|---:|
| E0 | PCA | DIN | 0.768659 | 0.422525 | 34.24 | 4,567,298 |
| E1 | AMGF | DIN | 0.768867 | 0.422759 | 33.97 | 4,567,298 |
| E2 | PCA | AMSI-Net | 0.769060 | 0.422516 | 14.99 | 3,452,915 |
| E3 | AMGF | AMSI-Net | **0.769148** | **0.422327** | 15.23 | 3,452,915 |

E3 improves validation AUC by 0.000489 absolute over E0, with 24.40% fewer CTR parameters and 55.52% lower observed CTR training time. Including AMGF pretraining, recorded E3 training takes 26.28 minutes versus 34.24 for E0 (excluding official PCA construction). These are single-seed, three-epoch CTR experiments, not a fully tuned baseline or a significance test. Runtime includes implementation differences. E3 generated predictions for all 343,025 test rows. Official Codabench test AUC is not recorded in the supplied results.

![Validation AUC](figures/auc_comparison.png)

## Repository and reproduction

- `notebooks/`: experiment code and recorded outputs, in execution order.
- `src/`: AMGF and AMSI-Net model definitions extracted from the experiments.
- `results/`: aggregate metrics and configuration metadata.
- `figures/`: recorded plots and graphical abstract.
- [Methodology](docs/methodology.md) · [Kaggle reproduction](docs/reproducibility.md) · [Results](docs/RESULTS.md)

Run the notebooks on Kaggle with the authorized x2 dataset and official baseline. See the reproduction guide for dependencies between notebooks. The requirements file is a dependency list, not a fully locked environment.

## Limitations and attribution

Small AUC gains are descriptive; no multi-seed or ablation study was performed. The negative factorial interaction does not establish super-additive synergy. AMGF gate values are model coefficients, not causal modality importance. The official baseline and data remain subject to their upstream terms; obtain them from the organizers. No license is asserted for third-party material.

- [Challenge website](https://erel-mir.github.io/challenge/mmctr-track2/)
- [Official baseline](https://github.com/reczoo/WWW2025_MMCTR_Challenge)
- [MicroLens x2 dataset](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2)
- [Codabench competition](https://www.codabench.org/competitions/5372/)
