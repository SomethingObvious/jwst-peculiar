"""Attention-pooled paired-injection discriminative head on frozen Engine 1 tokens."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import TYPE_CHECKING, cast

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812 F is the PyTorch functional alias.
from typing_extensions import override

from jwst_peculiar.config import written
from jwst_peculiar.tierb.backbone import read_safetensors_metadata

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class PairedHeadConfig:
    """Configure the lightweight ~2M-param frozen-token discriminative head."""

    embed_dim: int = 1024
    hidden_dim: int = 384
    num_heads: int = 8
    dropout: float = 0.1
    num_outputs: int = 1

    def __post_init__(self) -> None:
        """Validate positive dimensions and head divisibility."""
        dims = (self.embed_dim, self.hidden_dim, self.num_heads, self.num_outputs)
        if any(v <= 0 for v in dims) or self.hidden_dim % self.num_heads != 0:
            msg = (
                f"Invalid PairedHeadConfig dims: embed_dim={self.embed_dim}, "
                f"hidden_dim={self.hidden_dim}, num_heads={self.num_heads}, "
                f"num_outputs={self.num_outputs}."
            )
            raise ValueError(msg)


class PairedInjectionHead(nn.Module):
    """Score frozen Engine 1 spatial and band tokens with attention pooling."""

    def __init__(self, cfg: PairedHeadConfig | None = None) -> None:
        super().__init__()
        self.cfg = PairedHeadConfig() if cfg is None else cfg
        h_dim = self.cfg.hidden_dim
        self.num_heads = self.cfg.num_heads
        self.head_dim = h_dim // self.num_heads
        self.norm = nn.RMSNorm(self.cfg.embed_dim, eps=1e-6)
        self.in_proj = nn.Linear(self.cfg.embed_dim, h_dim)
        self.query = nn.Parameter(
            torch.randn(1, self.num_heads, 2, self.head_dim) * 0.02
        )
        self.kv = nn.Linear(h_dim, 2 * h_dim, bias=False)
        self.drop = nn.Dropout(self.cfg.dropout)
        self.mlp = nn.Sequential(
            nn.Linear(2 * h_dim, h_dim),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(h_dim, self.cfg.num_outputs),
        )

    @override
    def forward(
        self, tokens: torch.Tensor, pad_valid: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return `(B,)` or `(B, num_outputs)` logits from frozen Engine 1 tokens."""
        bsz, seq, _ = tokens.shape
        x = self.norm(tokens.float())
        if pad_valid is not None:
            x = x * pad_valid.unsqueeze(-1).to(dtype=x.dtype)
        k, v = (
            self
            .kv(self.drop(F.gelu(self.in_proj(x))))
            .view(bsz, seq, 2, self.num_heads, self.head_dim)
            .unbind(dim=2)
        )
        attn_mask = None
        if pad_valid is not None:
            safe = pad_valid.clone()
            safe[:, 0] |= ~pad_valid.any(dim=1)
            attn_mask = safe[:, None, None, :]
        pooled = F.scaled_dot_product_attention(
            self.query.expand(bsz, -1, -1, -1),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_mask,
        )
        out = cast(
            "torch.Tensor",
            self.mlp(pooled.transpose(1, 2).reshape(bsz, 2 * self.cfg.hidden_dim)),
        )
        return out.squeeze(-1) if self.cfg.num_outputs == 1 else out


def paired_ranking_loss(
    s_inj: torch.Tensor,
    s_null: torch.Tensor,
    s_host: torch.Tensor,
    *,
    s_art: torch.Tensor | None = None,
    family_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute paired margin loss cancelling host and renderer shortcuts."""
    inj_f = s_inj.float()
    null_f = s_null.float()
    if inj_f.ndim == 2 and family_idx is not None:  # noqa: PLR2004 Multi-family (B, K).
        fam = family_idx.to(device=inj_f.device, dtype=torch.long)
        pos_inj = inj_f.gather(1, fam[:, None]).squeeze(1)
        pos_null = null_f.gather(1, fam[:, None]).squeeze(1)
        pair_margin = F.softplus(pos_null - pos_inj).mean()
        y_inj = F.one_hot(fam, num_classes=inj_f.shape[1]).to(dtype=torch.float32)
    else:
        pair_margin = F.softplus(null_f - inj_f).mean()
        y_inj = torch.ones_like(inj_f, dtype=torch.float32)
    bce_inj = F.binary_cross_entropy_with_logits(inj_f, y_inj)
    bce_null = F.binary_cross_entropy_with_logits(
        null_f, torch.zeros_like(null_f, dtype=torch.float32)
    )
    bce_host = F.binary_cross_entropy_with_logits(
        s_host.float(), torch.zeros_like(s_host, dtype=torch.float32)
    )
    loss = pair_margin + bce_inj + bce_null + bce_host
    if s_art is not None and s_art.numel() > 0:
        loss = loss + F.binary_cross_entropy_with_logits(
            s_art.float(), torch.zeros_like(s_art, dtype=torch.float32)
        )
    return loss


def save_paired_head(  # noqa: PLR0913 Explicit paired-head provenance metadata.
    head: PairedInjectionHead,
    dst: Path,
    *,
    backbone_sha256: str,
    preset: str,
    lofo_recall_1pct: float = 0.0,
    promoted_cols: tuple[bool, ...] | None = None,
) -> Path:
    """Save a PairedInjectionHead with backbone provenance metadata."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "embed_dim": str(head.cfg.embed_dim),
        "hidden_dim": str(head.cfg.hidden_dim),
        "num_heads": str(head.cfg.num_heads),
        "num_outputs": str(head.cfg.num_outputs),
        "backbone_sha256": backbone_sha256,
        "preset": preset,
        "lofo_recall_1pct": f"{lofo_recall_1pct:.4f}",
    }
    if promoted_cols is not None:
        if len(promoted_cols) != head.cfg.num_outputs:
            msg = (
                f"promoted_cols length {len(promoted_cols)} != "
                f"num_outputs {head.cfg.num_outputs}."
            )
            raise ValueError(msg)
        meta["promoted_cols"] = json.dumps([bool(v) for v in promoted_cols])
    tensors = {
        k: v.detach().cpu().float().contiguous() for k, v in head.state_dict().items()
    }
    with written(dst) as tmp:
        save_file(tensors, str(tmp), metadata=meta)
    return dst


def read_paired_head_promoted_cols(path: Path) -> tuple[bool, ...] | None:
    """Read optional per-column promotion flags recorded in paired-head metadata."""
    meta = read_safetensors_metadata(path)
    raw = meta.get("promoted_cols", "")
    if not raw:
        return None
    n_out = int(meta.get("num_outputs", "1"))
    vals = json.loads(raw)
    if (
        not isinstance(vals, list)
        or len(vals) != n_out
        or not all(isinstance(v, bool) for v in vals)
    ):
        msg = (
            f"{path} has malformed promoted_cols metadata {raw!r} "
            f"for num_outputs={n_out}."
        )
        raise ValueError(msg)
    return tuple(vals)


def load_paired_head(
    path: Path, *, expected_backbone_sha256: str = ""
) -> PairedInjectionHead:
    """Load a PairedInjectionHead and verify backbone SHA provenance when given."""
    meta = read_safetensors_metadata(path)
    got_sha = meta.get("backbone_sha256", "")
    if expected_backbone_sha256 and got_sha != expected_backbone_sha256:
        msg = (
            f"{path} was trained on backbone {got_sha!r}, "
            f"not {expected_backbone_sha256!r}."
        )
        raise ValueError(msg)
    cfg = PairedHeadConfig(
        embed_dim=int(meta["embed_dim"]),
        hidden_dim=int(meta["hidden_dim"]),
        num_heads=int(meta["num_heads"]),
        num_outputs=int(meta.get("num_outputs", "1")),
    )
    head = PairedInjectionHead(cfg)
    head.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return head.eval()
