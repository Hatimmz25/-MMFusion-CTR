"""AMGF architecture extracted from Notebook 04."""
import torch
from torch import nn
import torch.nn.functional as F

class AdaptiveMultimodalFusion(nn.Module):

    def __init__(
        self,
        text_dim=768,
        image_dim=1024,
        hidden_dim=256,
        output_dim=128,
        dropout=0.1
    ):
        super().__init__()

        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.image_encoder = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )

        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(
        self,
        text,
        image,
        return_gate=False
    ):

        text_valid = text.abs().sum(
            dim=-1, keepdim=True
        ) > 0

        image_valid = image.abs().sum(
            dim=-1, keepdim=True
        ) > 0

        z_text = self.text_encoder(text)
        z_image = self.image_encoder(image)

        gate = self.gate(
            torch.cat([z_text, z_image], dim=-1)
        )

        # Handle unavailable modalities
        gate = torch.where(
            ~image_valid & text_valid,
            torch.ones_like(gate),
            gate
        )

        gate = torch.where(
            ~text_valid & image_valid,
            torch.zeros_like(gate),
            gate
        )

        fused = (
            gate * z_text
            + (1 - gate) * z_image
        )

        embedding = self.output_projection(fused)

        embedding = F.normalize(
            embedding,
            p=2,
            dim=-1,
            eps=1e-8
        )

        # Preserve the zero padding representation
        embedding = embedding * (
            text_valid | image_valid
        ).float()

        if return_gate:
            return embedding, gate

        return embedding
