# Methodology

## Stage 1: AMGF

L2-normalize each supplied modality. For text t and image v, compute z_t = MLP_t(t), z_v = MLP_v(v), each with Linear, LayerNorm, GELU and dropout. The vector gate g = sigmoid(W[z_t;z_v]+b) combines the projections as g*z_t + (1-g)*z_v. A linear projection and LayerNorm produce a 128D vector, followed by L2 normalization. Missing modalities force the corresponding gate; padding remains zero.

Training groups interactions by user and timestamp, checks shared histories and temporal ordering, and uses one clicked item and four observed non-clicked items. A masked mean of encoded history items is normalized to form anchor a. With positive p and negatives n_j, the loss is mean softplus(-(a·p - a·n_j)/0.1). The internal split is by training user only: 1,169,718 training events and 61,390 validation events. AdamW, learning rate 0.0003, weight decay 0.0001, batch 512, ten epochs. The selected model is frozen before export. The exported catalog preserves item IDs, tags, schema and padding.

## Stage 2: AMSI-Net

Each item combines a 32D learned ID embedding, mean pooled 16D tag embedding and a 64D semantic projection of its frozen 128D vector. A shared item encoder maps these to 64D. Two target-aware attention branches score each history item h against target q using [h,q,h*q,abs(h-q)], with masked softmax. One branch attends to the latest five nonpadding items and the other to the full history (up to 50). Empty histories produce zero pooled interests.

The gate sigmoid(W[q;s;l]+b) mixes short and long interests into u. The head consumes [q,u,s,l,q*u,abs(q-u)] and two 8D context embeddings for likes and views levels. A 256D input layer, residual block and 128D prediction layer yield a single logit. Training uses BCEWithLogitsLoss, Adam (0.001), weight decay 1e-6, batch 512, three epochs, dropout 0.1, seed 20242025. Select the checkpoint by validation AUC. Sigmoid gives CTR probabilities.

## Evaluation

E0/E1 hold the DIN implementation and configuration fixed; E2/E3 hold AMSI-Net fixed. All four use full provided train and validation splits. The final model is selected on validation AUC, and test predictions preserve original row order. No test labels are used. The results are descriptive, not statistical proof of superiority.
