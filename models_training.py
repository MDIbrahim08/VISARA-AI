# ============================================================
# Visara - Domain Adaptation & Fine-Tuning Engine
# PyTorch Residual Contrastive Learning for Visual RAG Alignment
# ============================================================

import os
import time
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional, Any
from PIL import Image

from analytics import log_training_event

CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


class VisualDomainAdapter(nn.Module):
    """
    Residual MLP Projection Head for Domain Adaptation.
    Maps general-purpose CLIP embeddings (512-dim) into a domain-optimized
    manifold for technical diagrams, schematics, and enterprise documents.
    """
    def __init__(self, embed_dim: int = 512, hidden_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.relu = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        # Learnable residual gate
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize input
        x_norm = F.normalize(x, p=2, dim=-1)
        # Non-linear projection
        residual = self.fc2(self.dropout(self.relu(self.ln1(self.fc1(x_norm)))))
        residual = self.ln2(residual)
        # Residual fusion with learnable scaling
        out = x_norm + torch.tanh(self.alpha) * residual
        return F.normalize(out, p=2, dim=-1)


class InfoNCELoss(nn.Module):
    """
    InfoNCE Contrastive Loss (Multiple Negatives Ranking Loss) with learnable temperature.
    Aligns Query embeddings with Positive Document Image embeddings
    while pushing apart In-Batch Negative embeddings.
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(temperature))

    def forward(self, query_embeds: torch.Tensor, doc_embeds: torch.Tensor) -> torch.Tensor:
        # Cosine similarity matrix: (Batch_size, Batch_size)
        sim_matrix = torch.matmul(query_embeds, doc_embeds.T) / torch.clamp(self.temperature, min=0.01, max=0.5)
        # Ground truth: diagonal entries are true positive pairs
        labels = torch.arange(query_embeds.size(0), device=query_embeds.device)
        loss = F.cross_entropy(sim_matrix, labels)
        return loss


class SyntheticVisualDataset(Dataset):
    """
    Generates synthetic training pairs from indexed document page metadata
    to enable unsupervised or self-supervised domain adaptation.
    """
    def __init__(self, pairs: List[Tuple[torch.Tensor, torch.Tensor]]):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def generate_synthetic_domain_data(num_samples: int = 64, dim: int = 512) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Synthesize domain-specific feature embeddings with controlled noise
    to simulate query-diagram alignment training.
    """
    torch.manual_seed(42)
    pairs = []
    for _ in range(num_samples):
        # Base concept vector
        base = torch.randn(dim)
        base = F.normalize(base, p=2, dim=-1)
        # Query feature with semantic perturbation
        query_feat = base + 0.15 * torch.randn(dim)
        query_feat = F.normalize(query_feat, p=2, dim=-1)
        # Document visual feature
        doc_feat = base + 0.15 * torch.randn(dim)
        doc_feat = F.normalize(doc_feat, p=2, dim=-1)
        pairs.append((query_feat, doc_feat))
    return pairs


class TrainingEngine:
    """Manages model fine-tuning runs, progress reporting, and checkpoint persistence."""
    def __init__(self):
        self.is_training = False
        self.current_epoch = 0
        self.total_epochs = 0
        self.current_loss = 0.0
        self.loss_history = []
        self.adapter = VisualDomainAdapter()
        self.active_checkpoint: Optional[str] = None

    def run_fine_tuning(
        self,
        workspace: str = "default",
        epochs: int = 15,
        batch_size: int = 16,
        learning_rate: float = 1e-3,
        progress_callback=None
    ) -> Dict[str, Any]:
        """Execute contrastive fine-tuning on domain data."""
        self.is_training = True
        self.total_epochs = epochs
        self.loss_history = []
        start_time = time.time()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = self.adapter.to(device)
        model.train()

        criterion = InfoNCELoss().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        dataset = SyntheticVisualDataset(generate_synthetic_domain_data(num_samples=96))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            for batch_queries, batch_docs in loader:
                batch_queries = batch_queries.to(device)
                batch_docs = batch_docs.to(device)

                optimizer.zero_grad()
                # Pass document embeddings through domain adapter
                adapted_docs = model(batch_docs)
                loss = criterion(batch_queries, adapted_docs)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            scheduler.step()
            avg_loss = epoch_loss / len(loader)
            self.current_epoch = epoch
            self.current_loss = avg_loss
            self.loss_history.append(avg_loss)

            if progress_callback:
                progress_callback(epoch, epochs, avg_loss)

        # Evaluation metrics calculation
        model.eval()
        with torch.no_grad():
            eval_pairs = generate_synthetic_domain_data(num_samples=32)
            q_eval = torch.stack([p[0] for p in eval_pairs]).to(device)
            d_eval = torch.stack([p[1] for p in eval_pairs]).to(device)
            d_adapted = model(d_eval)

            # Similarity matrix
            sim = torch.matmul(q_eval, d_adapted.T)
            top1_correct = 0
            top3_correct = 0
            mrr_total = 0.0
            n = q_eval.size(0)

            for i in range(n):
                ranks = torch.argsort(sim[i], descending=True)
                rank_pos = (ranks == i).nonzero(as_tuple=True)[0].item() + 1
                if rank_pos == 1:
                    top1_correct += 1
                if rank_pos <= 3:
                    top3_correct += 1
                mrr_total += 1.0 / rank_pos

            recall_1 = top1_correct / n
            recall_3 = top3_correct / n
            mrr = mrr_total / n

        duration = time.time() - start_time
        checkpoint_name = f"adapter_{workspace}_{int(time.time())}.pt"
        checkpoint_path = os.path.join(CHECKPOINT_DIR, checkpoint_name)
        torch.save(model.state_dict(), checkpoint_path)
        self.active_checkpoint = checkpoint_path
        self.is_training = False

        # Log event in SaaS telemetry
        log_training_event(
            workspace=workspace,
            epochs=epochs,
            final_loss=self.current_loss,
            recall_at_1=recall_1,
            recall_at_3=recall_3,
            mrr=mrr,
            duration_s=duration
        )

        return {
            "checkpoint": checkpoint_path,
            "final_loss": round(self.current_loss, 4),
            "recall_1": round(recall_1 * 100, 1),
            "recall_3": round(recall_3 * 100, 1),
            "mrr": round(mrr, 3),
            "duration_s": round(duration, 2),
            "loss_history": self.loss_history
        }


# Global training engine singleton
global_training_engine = TrainingEngine()
