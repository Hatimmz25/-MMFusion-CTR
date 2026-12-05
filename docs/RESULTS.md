# MMFusion-CTR — Final results

Two-stage AMGF + AMSI-Net on MicroLens_1M_x2. AMGF learns 128D item embeddings separately; AMSI-Net uses frozen embeddings and target-aware short/long-term interests.

E3 validation AUC: 0.769148199; log loss: 0.422327172.
Absolute AUC gain over E0: 0.000489199.
CTR parameter reduction: 24.40%.
Observed CTR training time reduction: 55.52%.
Factorial interaction: -0.000119321 (descriptive, not evidence of super-additive synergy).

All four experiments used full training and validation splits and three CTR epochs. E3 predicts all 343,025 test rows. Single-seed results; significance not established. Runtime differences include implementation differences. Optional ablation study not performed. Test AUC: not recorded.

Submit FINAL_Codabench_E3.zip at https://www.codabench.org/competitions/5372/#/participate-tab and communicate your username to the coordinator.
