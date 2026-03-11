from __future__ import annotations
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FFN(nn.Module):
    """Feed-forward network used in Transformer block."""
    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: (B, N, C) -> (B, N, C)."""
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


class TransformerBlock(nn.Module):
    """Transformer block: LN -> MHA -> residual -> LN -> FFN -> residual."""
    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        attn_drop: float = 0.0,
        drop: float = 0.0
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=attn_drop, batch_first=True)
        self.drop = nn.Dropout(drop)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FFN(dim, mlp_ratio=mlp_ratio, drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: (B, N, C) -> (B, N, C)."""
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class SpatialPatchEmbed3D(nn.Module):
    """Spatial patch embedding for HSI.

    Input:
        x: (B, C, H, W)

    Output:
        tokens: (B, L, D)
        where L = (H / patch_size) * (W / patch_size)
    """
    def __init__(self, channel_number: int, img_size: int, patch_size: int, embed_dim: int):
        super().__init__()
        self.channel_number = int(channel_number)
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)

        if self.img_size % self.patch_size != 0:
            raise ValueError(f"img_size={self.img_size} must be divisible by patch_size={self.patch_size}")

        self.grid_h = self.img_size // self.patch_size
        self.grid_w = self.img_size // self.patch_size
        self.num_tokens = self.grid_h * self.grid_w

        self.proj = nn.Conv3d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=(self.channel_number, self.patch_size, self.patch_size),
            stride=(self.channel_number, self.patch_size, self.patch_size),
            bias=True
        )

        nn.init.kaiming_normal_(self.proj.weight, mode="fan_out")
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: (B, C, H, W) -> (B, L, D)."""
        b, c, h, w = x.shape
        if c != self.channel_number:
            raise ValueError(f"Expected channel_number={self.channel_number}, got {c}")
        if h != self.img_size or w != self.img_size:
            raise ValueError(f"Expected H=W=img_size={self.img_size}, got {h}x{w}")

        x = x.unsqueeze(1)                                  # (B, 1, C, H, W)
        x = self.proj(x)                                    # (B, D, 1, H/ps, W/ps)
        x = x.squeeze(2)                                    # (B, D, H/ps, W/ps)
        x = x.flatten(2).transpose(1, 2).contiguous()       # (B, L, D)
        return x


class SpectralPatchEmbed3D(nn.Module):
    """Spectral patch embedding for HSI.

    Input:
        x: (B, C, H, W)

    Output:
        tokens: (B, L, D)
        where L = C
    """
    def __init__(self, channel_number: int, img_size: int, embed_dim: int):
        super().__init__()
        self.channel_number = int(channel_number)
        self.img_size = int(img_size)
        self.num_tokens = self.channel_number

        self.proj = nn.Conv3d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=(1, self.img_size, self.img_size),
            stride=(1, self.img_size, self.img_size),
            bias=True
        )

        nn.init.kaiming_normal_(self.proj.weight, mode="fan_out")
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: (B, C, H, W) -> (B, L, D)."""
        b, c, h, w = x.shape
        if c != self.channel_number:
            raise ValueError(f"Expected channel_number={self.channel_number}, got {c}")
        if h != self.img_size or w != self.img_size:
            raise ValueError(f"Expected H=W=img_size={self.img_size}, got {h}x{w}")

        x = x.unsqueeze(1)                                  # (B, 1, C, H, W)
        x = self.proj(x)                                    # (B, D, C, 1, 1)
        x = x.squeeze(-1).squeeze(-1)                       # (B, D, C)
        x = x.transpose(1, 2).contiguous()                  # (B, C, D)
        return x


class FactoFormerEncoder(nn.Module):
    """Single-branch FactoFormer encoder.

    mode:
        - "spatial"
        - "spectral"

    Returns:
        cls_feature, token_features
    """
    def __init__(
        self,
        *,
        mode: str,
        channel_number: int,
        img_size: int,
        patch_size: int,
        encoder_dim: int,
        encoder_depth: int,
        encoder_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.1,
        attn_drop: float = 0.1,
        use_cls_token: bool = True,
    ):
        super().__init__()
        if mode not in {"spatial", "spectral"}:
            raise ValueError(f"mode must be 'spatial' or 'spectral', got {mode}")

        self.mode = mode
        self.channel_number = int(channel_number)
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.encoder_dim = int(encoder_dim)
        self.use_cls = bool(use_cls_token)

        if mode == "spatial":
            self.patch_embed = SpatialPatchEmbed3D(
                channel_number=self.channel_number,
                img_size=self.img_size,
                patch_size=self.patch_size,
                embed_dim=self.encoder_dim
            )
            self.num_tokens = self.patch_embed.num_tokens
        else:
            self.patch_embed = SpectralPatchEmbed3D(
                channel_number=self.channel_number,
                img_size=self.img_size,
                embed_dim=self.encoder_dim
            )
            self.num_tokens = self.patch_embed.num_tokens

        if self.use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.encoder_dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            pos_len = self.num_tokens + 1
        else:
            self.cls_token = None
            pos_len = self.num_tokens

        self.pos_embed = nn.Parameter(torch.zeros(1, pos_len, self.encoder_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.pos_drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                self.encoder_dim,
                encoder_heads,
                mlp_ratio=mlp_ratio,
                attn_drop=attn_drop,
                drop=drop
            )
            for _ in range(encoder_depth)
        ])
        self.norm = nn.LayerNorm(self.encoder_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input and return cls/token features."""
        if x.dim() == 5 and x.size(1) == 1:
            x = x.squeeze(1)

        tok = self.patch_embed(x)                           # (B, L, D)

        if self.use_cls:
            cls = self.cls_token.expand(tok.size(0), -1, -1)   # (B, 1, D)
            tok = torch.cat([cls, tok], dim=1)                 # (B, 1+L, D)

        tok = tok + self.pos_embed[:, :tok.size(1), :]
        tok = self.pos_drop(tok)

        for blk in self.blocks:
            tok = blk(tok)

        tok = self.norm(tok)

        if self.use_cls:
            return tok[:, 0, :], tok[:, 1:, :]
        else:
            return tok.mean(dim=1), tok


class FactoFormerMIM(nn.Module):
    """FactoFormer masked image modeling pretrain model."""
    def __init__(
        self,
        *,
        mode: str,
        channel_number: int,
        img_size: int,
        patch_size: int,
        encoder_dim: int,
        encoder_depth: int,
        encoder_heads: int,
        mlp_ratio: float = 4.0,
        mask_ratio: float = 0.7,
        drop: float = 0.1,
        attn_drop: float = 0.1,
    ):
        super().__init__()
        if mode not in {"spatial", "spectral"}:
            raise ValueError(f"mode must be 'spatial' or 'spectral', got {mode}")

        self.mode = mode
        self.channel_number = int(channel_number)
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.mask_ratio = float(mask_ratio)

        self.encoder = FactoFormerEncoder(
            mode=mode,
            channel_number=self.channel_number,
            img_size=self.img_size,
            patch_size=self.patch_size,
            encoder_dim=encoder_dim,
            encoder_depth=encoder_depth,
            encoder_heads=encoder_heads,
            mlp_ratio=mlp_ratio,
            drop=drop,
            attn_drop=attn_drop,
            use_cls_token=True,
        )

        self.mask_token = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        if mode == "spatial":
            self.target_dim = self.channel_number * self.patch_size * self.patch_size
        else:
            self.target_dim = self.img_size * self.img_size

        self.decoder = nn.Conv1d(
            encoder_dim,
            self.target_dim,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True
        )

    @staticmethod
    def generate_random_mask(B: int, L: int, mask_ratio: float, device: torch.device) -> torch.Tensor:
        """Generate random boolean mask with shape (B, L)."""
        num_mask = int(round(L * mask_ratio))
        num_mask = max(1, min(L, num_mask))

        mask = torch.zeros((B, L), device=device, dtype=torch.bool)
        for i in range(B):
            idx = torch.randperm(L, device=device)[:num_mask]
            mask[i, idx] = True
        return mask

    def _targets_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Build reconstruction targets in token space."""
        B, C, H, W = x.shape

        if self.mode == "spatial":
            ps = self.patch_size
            patches = F.unfold(x, kernel_size=ps, stride=ps)            # (B, C*ps*ps, L)
            return patches.transpose(1, 2).contiguous()                 # (B, L, C*ps*ps)
        else:
            return x.view(B, C, H * W).contiguous()                     # (B, C, H*W)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_recon: bool = False
    ):
        """Pretrain forward: returns (loss, reconstruction)."""
        if x.dim() == 5 and x.size(1) == 1:
            x = x.squeeze(1)

        B, C, H, W = x.shape
        patch_tokens = self.encoder.patch_embed(x)                      # (B, L, D)
        L = patch_tokens.size(1)

        if mask is None:
            mask = self.generate_random_mask(B=B, L=L, mask_ratio=self.mask_ratio, device=x.device)

        if mask.shape != (B, L):
            raise ValueError(f"mask shape {mask.shape} != {(B, L)}")

        mask_tok = self.mask_token.expand(B, L, -1)                     # (B, L, D)
        patch_tokens = torch.where(mask.unsqueeze(-1), mask_tok, patch_tokens)

        cls_tok = self.encoder.cls_token.expand(B, 1, -1)               # (B, 1, D)
        tok = torch.cat([cls_tok, patch_tokens], dim=1)                 # (B, 1+L, D)

        tok = tok + self.encoder.pos_embed[:, :tok.size(1), :]
        tok = self.encoder.pos_drop(tok)

        for blk in self.encoder.blocks:
            tok = blk(tok)

        tok = self.encoder.norm(tok)
        tok_wo_cls = tok[:, 1:, :]                                      # (B, L, D)

        pred = self.decoder(tok_wo_cls.transpose(1, 2).contiguous())    # (B, target_dim, L)
        pred = pred.transpose(1, 2).contiguous()                        # (B, L, target_dim)

        target = self._targets_tokens(x)                                # (B, L, target_dim) or (B, C, H*W)

        if (
            target.dim() == 3
            and target.shape[0] == pred.shape[0]
            and target.shape[1] == pred.shape[2]
            and target.shape[2] == pred.shape[1]
        ):
            target = target.transpose(1, 2).contiguous()

        if pred.shape != target.shape:
            raise RuntimeError(f"pred shape {pred.shape} != target shape {target.shape}")

        mse = (pred - target) ** 2
        mse_token = mse.mean(dim=-1)                                    # (B, L)
        denom = mask.sum().clamp(min=1).float()
        loss = (mse_token * mask.float()).sum() / denom

        recon = None
        if return_recon:
            full_tok = torch.where(mask.unsqueeze(-1), pred, target)

            if self.mode == "spatial":
                ps = self.patch_size
                recon = F.fold(
                    full_tok.transpose(1, 2).contiguous(),
                    output_size=(H, W),
                    kernel_size=ps,
                    stride=ps
                )
            else:
                recon = full_tok.view(B, C, H, W).contiguous()

        return loss, recon


class FactoFormerDownstream(nn.Module):
    """FactoFormer downstream model for classification."""
    def __init__(
        self,
        *,
        channel_number: int,
        img_size: int,
        patch_size: int,
        num_classes: int,
        spatial_encoder_dim: int = 128,
        spectral_encoder_dim: int = 64,
        spatial_encoder_depth: int = 6,
        spectral_encoder_depth: int = 6,
        spatial_encoder_heads: int = 8,
        spectral_encoder_heads: int = 4,
        spatial_mlp_ratio: float = 4.0,
        spectral_mlp_ratio: float = 4.0,
        spatial_pretrained_path: str = None,
        spectral_pretrained_path: str = None,
        drop: float = 0.1,
        attn_drop: float = 0.1,
        mode: str = "ft",
    ):
        super().__init__()
        mode = str(mode).lower()
        if mode not in {"linear_probe", "finetune"}:
            raise ValueError(f"mode must be 'linear_probe' or 'finetune', got {mode}")
        self.mode = mode

        self.spatial_encoder = FactoFormerEncoder(
            mode="spatial",
            channel_number=channel_number,
            img_size=img_size,
            patch_size=patch_size,
            encoder_dim=spatial_encoder_dim,
            encoder_depth=spatial_encoder_depth,
            encoder_heads=spatial_encoder_heads,
            mlp_ratio=spatial_mlp_ratio,
            drop=drop,
            attn_drop=attn_drop,
            use_cls_token=True,
        )

        self.spectral_encoder = FactoFormerEncoder(
            mode="spectral",
            channel_number=channel_number,
            img_size=img_size,
            patch_size=patch_size,
            encoder_dim=spectral_encoder_dim,
            encoder_depth=spectral_encoder_depth,
            encoder_heads=spectral_encoder_heads,
            mlp_ratio=spectral_mlp_ratio,
            drop=drop,
            attn_drop=attn_drop,
            use_cls_token=True,
        )

        fusion_dim = spatial_encoder_dim + spectral_encoder_dim
        self.lin = nn.Linear(fusion_dim, fusion_dim)
        self.head = nn.Linear(fusion_dim, num_classes)

        if spatial_pretrained_path is not None:
            print(f"[FactoFormerDownstream] Loading spatial encoder from {spatial_pretrained_path}")
            self.load_pretrain_encoder(self.spatial_encoder, spatial_pretrained_path)

        if spectral_pretrained_path is not None:
            print(f"[FactoFormerDownstream] Loading spectral encoder from {spectral_pretrained_path}")
            self.load_pretrain_encoder(self.spectral_encoder, spectral_pretrained_path)

        self.set_mode(self.mode)

    def set_mode(self, mode: str):
        """Set training mode: linear probe or finetune."""
        mode = str(mode).lower()

        if mode == "linear_probe":
            for p in self.spatial_encoder.parameters():
                p.requires_grad = False
            for p in self.spectral_encoder.parameters():
                p.requires_grad = False
            for p in self.lin.parameters():
                p.requires_grad = True
            for p in self.head.parameters():
                p.requires_grad = True
        else:
            for p in self.spatial_encoder.parameters():
                p.requires_grad = True
            for p in self.spectral_encoder.parameters():
                p.requires_grad = True
            for p in self.lin.parameters():
                p.requires_grad = True
            for p in self.head.parameters():
                p.requires_grad = True

    def load_pretrain_encoder(self, encoder: nn.Module, pretrained_path: str):
        """Load pretrained encoder weights with non-strict matching."""
        print(f"[FactoFormerDownstream] Loading encoder from {pretrained_path}")
        ckpt = torch.load(pretrained_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)

        new_state = {}
        for k, v in state_dict.items():
            if k.startswith("decoder.") or k.startswith("mask_token"):
                continue
            if k.startswith("module."):
                k = k[len("module."):]
            if k.startswith("encoder."):
                k = k[len("encoder."):]

            new_state[k] = v

        result = encoder.load_state_dict(new_state, strict=False)

        missing = result.missing_keys
        total_keys = len(encoder.state_dict())
        loaded_keys = total_keys - len(missing)

        print(f"Loaded pretrained encoder keys: {loaded_keys}/{total_keys}")
        if missing:
            print(f"Missing keys ({len(missing)}):")
            for k in missing:
                print("  -", k)

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        """Forward: returns logits or (logits, features)."""
        if x.dim() == 5 and x.size(1) == 1:
            x = x.squeeze(1)

        cls_spa, _ = self.spatial_encoder(x)
        cls_spe, _ = self.spectral_encoder(x)

        feat = torch.cat([cls_spa, cls_spe], dim=-1)
        feat = self.lin(feat)
        logits = self.head(feat)

        if return_feat:
            return logits, feat
        return logits