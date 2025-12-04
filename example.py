# an example pipeline for RKGE-D on TransE
import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# 1. Basic TransE model
# =========================

class TransE(nn.Module):
    """
    Simple TransE backbone.
    Score function: f_r(h, t) = - || h + r - t ||_p
    Energy: E = -f_r = || h + r - t ||_p
    """

    def __init__(self,
                 num_entities: int,
                 num_relations: int,
                 emb_dim: int = 200,
                 p_norm: int = 1):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.emb_dim = emb_dim
        self.p_norm = p_norm

        self.ent_emb = nn.Embedding(num_entities, emb_dim)
        self.rel_emb = nn.Embedding(num_relations, emb_dim)

        self.reset_parameters()

    def reset_parameters(self):
        # Xavier init, commonly used in KGE
        nn.init.xavier_uniform_(self.ent_emb.weight.data)
        nn.init.xavier_uniform_(self.rel_emb.weight.data)

    def score(self,
              h_idx: torch.LongTensor,
              r_idx: torch.LongTensor,
              t_idx: torch.LongTensor) -> torch.Tensor:
        """
        Return TransE score f_r(h, t) (the larger, the better).

        h_idx, r_idx, t_idx: (batch_size,)
        """
        h = self.ent_emb(h_idx)
        r = self.rel_emb(r_idx)
        t = self.ent_emb(t_idx)

        # score = - ||h + r - t||_p
        diff = h + r - t
        return -torch.norm(diff, p=self.p_norm, dim=-1)

    def energy(self,
               h: torch.Tensor,
               r_idx: torch.LongTensor,
               t_idx: torch.LongTensor) -> torch.Tensor:
        """
        Energy E(h, r, t) = - score(h,r,t)
        This version takes h as embedding tensor, used by RKGE-D.
        """
        r = self.rel_emb(r_idx)
        t = self.ent_emb(t_idx)
        return torch.norm(h + r - t, p=self.p_norm, dim=-1)  # (batch,)


# =========================
# 2. RKGE-D denoising module
# =========================

@dataclass
class RKGEDEConfig:
    alpha: float = 0.5        # noise scale (α)
    lambda_d: float = 0.2     # weight of denoising loss λ


class RKGE_D_Wrapper(nn.Module):
    """
    Wrap a backbone KGE model with RKGE-D denoising regularizer.

    Assumes the backbone exposes:
        - ent_emb: nn.Embedding of entities
        - rel_emb: nn.Embedding of relations
        - score(h_idx, r_idx, t_idx)
        - energy(h_emb, r_idx, t_idx)
    """

    def __init__(self,
                 backbone: TransE,
                 cfg: RKGEDEConfig):
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg

    # ---------- Utility: estimate σ ----------
    @torch.no_grad()
    def estimate_sigma(self) -> float:
        """
        Estimate sigma as the 99.73% percentile (≈ 3σ)
        of absolute values over all entity embeddings.
        """
        ent_weight = self.backbone.ent_emb.weight.data.view(-1)
        abs_vals = ent_weight.abs()
        sigma = torch.quantile(abs_vals, 0.9973)
        sigma = sigma.clamp(min=1e-6)
        return float(sigma)

    # ---------- Original (data) loss ----------
    def original_loss(self,
                      pos_triples: Tuple[torch.LongTensor,
                                         torch.LongTensor,
                                         torch.LongTensor],
                      neg_triples: Tuple[torch.LongTensor,
                                         torch.LongTensor,
                                         torch.LongTensor],
                      margin: float = 1.0) -> torch.Tensor:
        """
        Standard margin-based ranking loss for link prediction.
        pos_triples / neg_triples: (h, r, t) index tensors of shape (batch,)
        """
        ph, pr, pt = pos_triples
        nh, nr, nt = neg_triples

        pos_score = self.backbone.score(ph, pr, pt)
        neg_score = self.backbone.score(nh, nr, nt)

        # we want pos_score > neg_score
        target = torch.ones_like(pos_score, device=pos_score.device)
        loss = F.margin_ranking_loss(
            pos_score, neg_score, target, margin=margin
        )
        return loss

    # ---------- Denoising loss (core part) ----------
    def denoising_loss(self,
                       h_idx: torch.LongTensor,
                       r_idx: torch.LongTensor,
                       t_idx: torch.LongTensor) -> torch.Tensor:
        """
        Implement L_d = || n - n_hat ||^2
        where:
            n      = \tilde{h} - h   is injected noise
            n_hat  = -∇_{tilde{h}} E(tilde{h}, r, t)

        For simplicity we only perturb the head entity,
        and use reverse triples in data preprocessing if needed.
        """
        h = self.backbone.ent_emb(h_idx)          # (batch, d)

        sigma = self.estimate_sigma()
        epsilon = torch.randn_like(h) * sigma     # N(0, sigma^2 I)
        noise = self.cfg.alpha * epsilon          # α ε
        h_tilde = h + noise

        h_tilde = h_tilde.detach().requires_grad_(True)

        energy = self.backbone.energy(h_tilde, r_idx, t_idx)  # (batch,)

        grad_h, = torch.autograd.grad(
            outputs=energy.sum(),
            inputs=h_tilde,
            create_graph=True
        )

        n_hat = -grad_h
        n_true = noise

        loss = F.mse_loss(n_hat, n_true)
        return loss

    def forward(self,
                pos_triples,
                neg_triples) -> torch.Tensor:
        """
        Compute total loss L = L_o + λ L_d.

        pos_triples: (h,r,t) for positive triples
        neg_triples: (h,r,t) for negative triples
        """
        ph, pr, pt = pos_triples

        loss_o = self.original_loss(pos_triples, neg_triples)
        loss_d = self.denoising_loss(ph, pr, pt)

        total_loss = loss_o + self.cfg.lambda_d * loss_d
        return total_loss, {"L_o": loss_o.item(), "L_d": loss_d.item()}


# =========================
# 3. Example training loop
# =========================

def example_training_loop():
    """
    This is a minimal example showing how to train a RKGE-D model.
    You need to substitute your own dataloader that yields
    batches of positive and negative triples.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_entities = 5000
    num_relations = 200
    emb_dim = 200

    backbone = TransE(num_entities, num_relations, emb_dim).to(device)
    cfg = RKGEDEConfig(alpha=0.5, lambda_d=0.2)
    model = RKGE_D_Wrapper(backbone, cfg).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # ---- Dummy dataloader (replace with your own) ----
    def fake_batch(batch_size: int = 512):
        h = torch.randint(0, num_entities, (batch_size,), device=device)
        r = torch.randint(0, num_relations, (batch_size,), device=device)
        t = torch.randint(0, num_entities, (batch_size,), device=device)

        t_neg = torch.randint(0, num_entities, (batch_size,), device=device)
        return (h, r, t), (h, r, t_neg)

    model.train()
    for step in range(1000):
        pos_triples, neg_triples = fake_batch()

        optimizer.zero_grad()
        total_loss, logs = model(pos_triples, neg_triples)
        total_loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(f"[Step {step}] "
                  f"Total={total_loss.item():.4f} "
                  f"L_o={logs['L_o']:.4f} "
                  f"L_d={logs['L_d']:.4f}")


if __name__ == "__main__":
    example_training_loop()
