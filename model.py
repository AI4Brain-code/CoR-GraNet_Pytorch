#!/usr/bin/env python3
"""CoR-GraNet model implementation using paper-facing module names."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SignedGraphConv(nn.Module):
    """Dual-channel signed graph convolution over positive and negative couplings (Eq. 6)."""

    def __init__(self, in_dim: int, out_dim: int, use_signed: bool = True) -> None:
        super().__init__()
        self.use_signed = use_signed
        self.lin_pos = nn.Linear(in_dim, out_dim)
        self.lin_neg = nn.Linear(in_dim, out_dim) if use_signed else None
        self.neg_gate = nn.Parameter(torch.tensor(0.5)) if use_signed else None

    def forward(
        self,
        x: torch.Tensor,
        adj_pos: torch.Tensor,
        adj_neg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.lin_pos(torch.bmm(adj_pos, x))
        if self.use_signed and adj_neg is not None and self.lin_neg is not None:
            out = out + torch.sigmoid(self.neg_gate) * self.lin_neg(torch.bmm(adj_neg, x))
        return out


class GraphTopologyAttentionEngine(nn.Module):
    """Signed Graph Topology Attention Encoder (Signed-GATE) with anatomical mean-deviation ROI readout (Eqs. 5-13)."""

    def __init__(
        self,
        in_dim: int,
        n_nodes: int,
        hidden_dim: int = 32,
        embed_dim: int = 32,
        dropout: float = 0.35,
        use_signed: bool = True,
        use_roi_readout: bool = True,
        use_global_mean_res: bool = True,
        lp_p: float = 2.0,
    ) -> None:
        super().__init__()
        self.use_signed = use_signed
        self.use_roi_readout = use_roi_readout
        self.use_global_mean_res = use_global_mean_res
        self.lp_p = lp_p
        self.dropout = dropout
        self.n_nodes = n_nodes

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.conv1 = SignedGraphConv(hidden_dim, hidden_dim, use_signed=use_signed)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.node_proj = nn.Linear(hidden_dim, embed_dim)

        self.topo_attn = nn.Sequential(
            nn.Linear(embed_dim, max(embed_dim // 2, 8)),
            nn.GELU(),
            nn.Linear(max(embed_dim // 2, 8), 1),
        )
        self.topo_proj = nn.Linear(embed_dim, embed_dim)

        if use_roi_readout:
            slot_dim = max(1, min(in_dim, 128 // max(n_nodes, 1)))
            self.roi_slot = nn.Linear(embed_dim, slot_dim)
            self.roi_readout = nn.Linear(n_nodes * slot_dim, embed_dim)
            self.dev_roi_slot = nn.Linear(in_dim, slot_dim)
            self.dev_roi_proj = nn.Linear(n_nodes * slot_dim, embed_dim)
            self.roi_mix = nn.Parameter(torch.tensor(0.0))

        if use_global_mean_res:
            self.global_mean_proj = nn.Linear(in_dim, embed_dim)
            self.global_gate = nn.Parameter(torch.tensor(0.0))

        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        adj_pos: torch.Tensor,
        adj_neg: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_mean = x.mean(dim=1)
        x_dev = x - x_mean.unsqueeze(1)

        h = self.in_proj(F.dropout(x, p=self.dropout * 0.5, training=self.training))
        h = self.norm1(h + F.dropout(F.gelu(self.conv1(h, adj_pos, adj_neg)), p=self.dropout, training=self.training))
        z_nodes = self.node_proj(h)

        attn = torch.softmax(self.topo_attn(z_nodes), dim=1)
        lp_pool = (z_nodes.abs().clamp_min(1e-6).pow(self.lp_p) * attn).sum(dim=1).pow(1.0 / self.lp_p)
        attn_pool = (attn * z_nodes).sum(dim=1)
        z_graph = self.topo_proj(0.5 * (lp_pool + attn_pool))

        if self.use_roi_readout:
            gnn_slots = self.roi_slot(F.dropout(z_nodes, p=self.dropout, training=self.training)).reshape(x.shape[0], -1)
            dev_slots = self.dev_roi_slot(F.dropout(x_dev, p=self.dropout, training=self.training)).reshape(x.shape[0], -1)
            z_roi = self.roi_readout(gnn_slots) + self.dev_roi_proj(dev_slots)
            alpha = torch.sigmoid(self.roi_mix)
            z_graph = (1.0 - alpha) * z_graph + alpha * z_roi

        if self.use_global_mean_res:
            z_mean = self.global_mean_proj(F.dropout(x_mean, p=self.dropout, training=self.training))
            z_graph = z_graph + torch.sigmoid(self.global_gate) * z_mean

        return self.out_norm(z_graph), z_nodes


class ConnectomeTangentEncoder(nn.Module):
    """Ridge-regularized Log-Euclidean SPD connectome tangent encoder (Eq. 14)."""

    def __init__(self, tangent_dim: int, embed_dim: int = 32, dropout: float = 0.4) -> None:
        super().__init__()
        self.dropout = dropout
        self.proj = nn.Linear(tangent_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tangent_vec: torch.Tensor) -> torch.Tensor:
        x = F.dropout(tangent_vec, p=self.dropout, training=self.training)
        return self.norm(self.proj(x))


class FunctionalScaleFusion(nn.Module):
    """Gated aggregation of regional ROI topology and global SPD connectome embeddings (Eqs. 15-18)."""

    def __init__(self, embed_dim: int = 32, dropout: float = 0.35) -> None:
        super().__init__()
        self.norm_node = nn.LayerNorm(embed_dim)
        self.norm_conn = nn.LayerNorm(embed_dim)
        self.global_logit = nn.Parameter(torch.tensor(0.0))
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * 2, max(embed_dim // 2, 8)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(embed_dim // 2, 8), embed_dim),
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        z_node: torch.Tensor,
        z_conn: torch.Tensor,
        uniform_gate: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zn = self.norm_node(z_node)
        zc = self.norm_conn(z_conn)
        if uniform_gate:
            g = torch.full_like(zn, 0.5)
        else:
            g = torch.sigmoid(self.global_logit + 0.5 * self.gate_net(torch.cat([zn, zc], dim=1)))
        z_f = self.out_norm(zn + ((1.0 - g) / g.clamp_min(0.25)) * zc)
        return z_f, g.mean(dim=1, keepdim=True)


class LIGEncoder(nn.Module):
    """Soft assignment to K latent information granules (LIGs; Eqs. 19-20)."""

    def __init__(self, embed_dim: int, n_granules: int = 3, temperature: float = 1.0) -> None:
        super().__init__()
        self.n_granules = n_granules
        self.refine = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.prototypes = nn.Parameter(torch.randn(n_granules, embed_dim) * 0.2)
        nn.init.orthogonal_(self.prototypes)
        self.log_temp = nn.Parameter(torch.log(torch.tensor(temperature)))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_refined = self.refine(z)
        sq = (
            z_refined.square().sum(dim=1, keepdim=True)
            + self.prototypes.square().sum(dim=1).unsqueeze(0)
            - 2.0 * z_refined @ self.prototypes.transpose(0, 1)
        )
        distances = torch.sqrt(sq.clamp_min(1e-8))
        temp = self.log_temp.exp().clamp(0.2, 5.0)
        membership = F.softmax(-distances / temp, dim=1)
        granule_id = membership.argmax(dim=1)
        return membership, granule_id, distances, z_refined


class GranuleAwareFusion(nn.Module):
    """Subject-adaptive structural-functional fusion using LIG memberships (Eqs. 21-22)."""

    def __init__(self, embed_dim: int = 32, n_granules: int = 3, dropout: float = 0.35) -> None:
        super().__init__()
        self.n_granules = n_granules
        self.fusion_weights = nn.Parameter(torch.zeros(n_granules, 2))
        nn.init.uniform_(self.fusion_weights, -0.3, 0.3)
        self.interact_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.interact_scale = nn.Parameter(torch.tensor(0.2))
        self.out_norm = nn.LayerNorm(embed_dim)


class CrossModalRepresentationReuse(nn.Module):
    """Cross-modal representation reuse across LIG routing, fusion, and decoupled diagnostic head (Eq. 23)."""

    def __init__(self) -> None:
        super().__init__()

    def lig_input(self, z_structural: torch.Tensor, z_functional: torch.Tensor) -> torch.Tensor:
        return torch.cat([z_structural, z_functional], dim=1)

    def prediction_input(
        self,
        z_fused: torch.Tensor,
        z_structural: torch.Tensor,
        z_functional: torch.Tensor,
        membership: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([z_fused, z_structural, z_functional, membership], dim=1)


class IQWeightedMetadataAdapter(nn.Module):
    """Missingness-aware FIQ/VIQ/PIQ adapter used in ABIDE cognitive-score sensitivity checks (Section 5.4)."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(9, 12),
            nn.GELU(),
            nn.Linear(12, 3),
        )

    def forward(self, metadata: torch.Tensor) -> torch.Tensor:
        age, sex, hand = metadata[:, 0:1], metadata[:, 1:2], metadata[:, 2:3]
        iq_values = torch.nan_to_num(metadata[:, 3:6], nan=0.0)
        iq_missing = metadata[:, 6:9]
        logits = self.gate(metadata).masked_fill(iq_missing > 0.5, -1e4)
        all_missing = (iq_missing > 0.5).all(dim=1, keepdim=True)
        logits = torch.where(all_missing, torch.zeros_like(logits), logits)
        weights = torch.softmax(logits, dim=1)
        weighted_iq = (weights * iq_values).sum(dim=1, keepdim=True)
        weighted_iq = torch.where(all_missing, torch.zeros_like(weighted_iq), weighted_iq)
        return torch.cat([age, sex, hand, weighted_iq, age * weighted_iq, weighted_iq.pow(2).clamp(-9.0, 9.0)], dim=1)


@dataclass
class CoRGraNetConfig:
    structural_node_dim: int
    functional_node_dim: int
    n_nodes: int
    tangent_dim: int
    metadata_dim: int = 0
    raw_metadata_dim: int = 0
    hidden_dim: int = 32
    embed_dim: int = 32
    n_granules: int = 3
    dropout: float = 0.35
    connectome_dropout: float = 0.40
    lp_p: float = 2.0
    use_signed_adj: bool = True
    use_roi_readout: bool = True
    use_tangent_branch: bool = True
    use_granule_fusion: bool = True
    use_linear_reuse_head: bool = True
    use_global_mean_res: bool = True
    ablation_mode: str = "full"


class CoRGraNet(nn.Module):
    """Chain-of-Representation Granular Network (CoR-GraNet)."""

    def __init__(self, config: CoRGraNetConfig | dict, loco: str = "none") -> None:
        super().__init__()
        if isinstance(config, dict):
            config = CoRGraNetConfig(**config)
        self.cfg = config
        self.config = config
        self.loco = loco
        d = config.embed_dim
        eff_meta = 6 if config.raw_metadata_dim == 9 else config.metadata_dim
        self.eff_meta_dim = eff_meta
        self.cor_scale = min(math.sqrt(max(float(config.n_nodes), 1.0) / 128.0), 1.0)

        self.structural_encoder = GraphTopologyAttentionEngine(
            in_dim=config.structural_node_dim,
            n_nodes=config.n_nodes,
            hidden_dim=config.hidden_dim,
            embed_dim=d,
            dropout=config.dropout,
            use_signed=config.use_signed_adj,
            use_roi_readout=config.use_roi_readout,
            use_global_mean_res=config.use_global_mean_res,
            lp_p=config.lp_p,
        )
        self.functional_node_encoder = GraphTopologyAttentionEngine(
            in_dim=config.functional_node_dim,
            n_nodes=config.n_nodes,
            hidden_dim=config.hidden_dim,
            embed_dim=d,
            dropout=config.dropout,
            use_signed=config.use_signed_adj,
            use_roi_readout=config.use_roi_readout,
            use_global_mean_res=config.use_global_mean_res,
            lp_p=config.lp_p,
        )
        self.connectome_encoder = (
            ConnectomeTangentEncoder(
                config.tangent_dim,
                embed_dim=d,
                dropout=max(config.dropout, config.connectome_dropout),
            )
            if config.tangent_dim > 0
            else None
        )
        self.func_scale_fusion = (
            FunctionalScaleFusion(embed_dim=d, dropout=config.dropout)
            if self.connectome_encoder is not None
            else None
        )

        self.lig_encoder = LIGEncoder(d * 2, n_granules=config.n_granules)
        self.granule_fusion = GranuleAwareFusion(embed_dim=d, n_granules=config.n_granules, dropout=config.dropout)
        self.direct_fusion_proj = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d))
        self.cross_modal_representation_reuse = CrossModalRepresentationReuse()

        jdim = 3 * d + config.n_granules
        if config.use_linear_reuse_head:
            self.classifier = nn.Sequential(
                nn.Dropout(config.dropout),
                nn.Linear(jdim, 2),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(jdim, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(d, max(d // 2, 8)),
                nn.GELU(),
                nn.Linear(max(d // 2, 8), 2),
            )

        self.aux_s_head = nn.Linear(d, 2)
        self.aux_f_node_head = nn.Linear(d, 2)
        self.aux_f_conn_head = nn.Linear(d, 2)

        with torch.no_grad():
            if self.func_scale_fusion is not None:
                self.func_scale_fusion.global_logit.fill_((2.0 / 3.0) * math.log(128.0 / max(float(config.n_nodes), 1.0)))
            self.granule_fusion.fusion_weights[:, 0].fill_(-0.65)
            self.granule_fusion.fusion_weights[:, 1].fill_(+0.65)
            self.granule_fusion.interact_scale.fill_(0.05)

        self.metadata_adapter = IQWeightedMetadataAdapter() if config.raw_metadata_dim == 9 else None
        if loco == "wo_decoupled_head" and eff_meta > 0:
            joint_dim = jdim + eff_meta
            self.coupled_classifier = nn.Sequential(
                nn.LayerNorm(joint_dim),
                nn.Dropout(config.dropout),
                nn.Linear(joint_dim, 2),
            )
            self.bilin_joint = nn.Linear(eff_meta, jdim, bias=False)
            nn.init.zeros_(self.bilin_joint.weight)
            self.meta_head = None
            self.modal_logit_gate = None
        elif eff_meta > 0:
            self.coupled_classifier = None
            self.bilin_joint = nn.Linear(eff_meta, jdim, bias=False)
            nn.init.zeros_(self.bilin_joint.weight)
            self.meta_head = nn.Linear(eff_meta, 2)
            self.modal_logit_gate = nn.Parameter(torch.zeros(2))
        else:
            self.coupled_classifier = None
            self.bilin_joint = None
            self.meta_head = None
            self.modal_logit_gate = None

        self.rho_meta: float = 0.0
        self.last_outputs: dict[str, torch.Tensor] = {}

    def adapt_metadata(self, metadata: torch.Tensor | None) -> torch.Tensor | None:
        if self.eff_meta_dim <= 0 or metadata is None:
            return None
        if self.metadata_adapter is not None:
            return self.metadata_adapter(metadata)
        return metadata

    def forward(
        self,
        structural_nodes: torch.Tensor,
        functional_nodes: torch.Tensor,
        adj_pos: torch.Tensor,
        adj_neg: torch.Tensor | None,
        tangent_vec: torch.Tensor,
        metadata: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = structural_nodes.shape[0]
        d = self.cfg.embed_dim
        dev = structural_nodes.device
        mode = self.cfg.ablation_mode
        loco = self.loco

        if mode in ("functional_only", "metadata_only"):
            z_s = torch.zeros(b, d, device=dev)
        else:
            z_s, _ = self.structural_encoder(structural_nodes, adj_pos, adj_neg)

        if mode in ("structural_only", "metadata_only"):
            z_f_node = torch.zeros(b, d, device=dev)
            z_f_conn = torch.zeros(b, d, device=dev)
            z_f = torch.zeros(b, d, device=dev)
            func_gate = torch.full((b, 1), 0.5, device=dev)
        else:
            z_f_node, _ = self.functional_node_encoder(functional_nodes, adj_pos, adj_neg)
            use_spd = self.cfg.use_tangent_branch and (loco != "wo_spd") and (self.connectome_encoder is not None)
            if use_spd and self.func_scale_fusion is not None:
                z_f_conn = self.connectome_encoder(tangent_vec)
                z_f, func_gate = self.func_scale_fusion(
                    z_f_node, z_f_conn, uniform_gate=(loco == "wo_func_scale_gate")
                )
            else:
                z_f_conn = torch.zeros_like(z_f_node)
                z_f = (
                    self.func_scale_fusion.out_norm(self.func_scale_fusion.norm_node(z_f_node))
                    if self.func_scale_fusion is not None
                    else z_f_node
                )
                func_gate = torch.ones(b, 1, device=dev)

        z_m = self.adapt_metadata(metadata)
        u_lig = self.cross_modal_representation_reuse.lig_input(z_s, z_f)
        if loco == "wo_lig":
            k = self.cfg.n_granules
            membership = torch.full((b, k), 1.0 / k, device=dev)
            granule_id = torch.zeros(b, dtype=torch.long, device=dev)
            distances = torch.zeros(b, k, device=dev)
            z_refined = u_lig
        else:
            membership, granule_id, distances, z_refined = self.lig_encoder(u_lig)

        if loco == "wo_cor_reuse":
            weights = F.softmax(membership @ self.granule_fusion.fusion_weights, dim=1)
            ws, wf = weights[:, 0:1], weights[:, 1:2]
            fusion_weights = weights
            z_fused = self.granule_fusion.out_norm(self.granule_fusion.interact_proj(z_s * z_f))
        elif loco in ("wo_lig", "wo_granule_fusion") or not self.cfg.use_granule_fusion or mode == "direct_fusion":
            z_fused = self.direct_fusion_proj(torch.cat([z_s, z_f], dim=1))
            ws = wf = torch.full((b, 1), 0.5, device=dev)
            fusion_weights = torch.full((b, 2), 0.5, device=dev)
        else:
            weights = F.softmax(membership @ self.granule_fusion.fusion_weights, dim=1)
            ws, wf = weights[:, 0:1], weights[:, 1:2]
            fusion_weights = weights
            if mode == "functional_only":
                z_fused = self.granule_fusion.out_norm(wf * z_f)
            elif mode == "structural_only":
                z_fused = self.granule_fusion.out_norm(ws * z_s)
            elif loco == "wo_mult_interaction":
                z_fused = self.granule_fusion.out_norm(z_f + (ws / wf.clamp_min(0.25)) * z_s)
            else:
                z_fused = self.granule_fusion.out_norm(
                    z_f
                    + (ws / wf.clamp_min(0.25)) * z_s
                    + self.granule_fusion.interact_scale * self.granule_fusion.interact_proj(z_s * z_f)
                )

        cs = self.cor_scale
        q_chain = torch.zeros_like(membership) if loco in ("wo_lig", "wo_cor_reuse") else cs * membership
        if mode == "direct_fusion" or loco == "wo_cor_reuse":
            z_joint = self.cross_modal_representation_reuse.prediction_input(
                z_fused, torch.zeros_like(z_s), torch.zeros_like(z_f), q_chain
            )
        elif mode == "structural_only":
            z_joint = self.cross_modal_representation_reuse.prediction_input(
                z_fused, cs * 2.0 * ws * z_s, torch.zeros_like(z_f), q_chain
            )
        elif mode == "functional_only":
            z_joint = self.cross_modal_representation_reuse.prediction_input(
                z_fused, torch.zeros_like(z_s), cs * 2.0 * wf * z_f, q_chain
            )
        else:
            z_joint = self.cross_modal_representation_reuse.prediction_input(
                z_fused, cs * 2.0 * ws * z_s, cs * 2.0 * wf * z_f, q_chain
            )

        if z_m is not None and self.bilin_joint is not None and mode != "metadata_only":
            z_joint = z_joint * (1.0 + 0.35 * torch.tanh(self.bilin_joint(z_m)))

        if loco == "wo_decoupled_head" and self.coupled_classifier is not None and z_m is not None:
            logits_img = self.coupled_classifier(torch.cat([z_joint, z_m], dim=1))
            logits_meta = torch.zeros(b, 2, device=dev)
            logits = logits_img
        else:
            logits_img = torch.zeros(b, 2, device=dev) if mode == "metadata_only" else self.classifier(z_joint)
            logits_meta = (
                self.meta_head(z_m)
                if (self.meta_head is not None and z_m is not None and (mode == "metadata_only" or self.rho_meta > 0.0))
                else torch.zeros(b, 2, device=dev)
            )
            if mode == "metadata_only":
                logits = logits_meta
            elif self.rho_meta > 0.0 and self.meta_head is not None and z_m is not None and self.modal_logit_gate is not None:
                gw = 2.0 * torch.softmax(self.modal_logit_gate, dim=0)
                logits = logits_img + (self.rho_meta * gw[1]) * logits_meta
            else:
                logits = logits_img

        self.last_outputs = {
            "z_s": z_s,
            "z_f": z_f,
            "z_f_node": z_f_node,
            "z_f_conn": z_f_conn,
            "func_gate": func_gate,
            "z_fused": z_fused,
            "membership": membership,
            "q_lig": membership,
            "granule_id": granule_id,
            "distances": distances,
            "z_refined": z_refined,
            "fusion_weights": fusion_weights,
            "logits_img": logits_img,
            "logits_meta": logits_meta,
            "aux_s_logits": self.aux_s_head(z_s),
            "aux_f_node_logits": self.aux_f_node_head(z_f_node),
            "aux_f_conn_logits": self.aux_f_conn_head(z_f_conn),
        }
        return logits


def build_model(config: dict | CoRGraNetConfig, loco: str = "none") -> CoRGraNet:
    return CoRGraNet(config, loco=loco)


def build_cor_granet(
    tr_s: np.ndarray,
    tr_f: np.ndarray,
    tr_tan: np.ndarray,
    tr_m: np.ndarray | None,
    dataset: str,
    fold_seed: int,
    ablation_mode: str = "full",
    n_granules: int | None = None,
    loco: str = "none",
    use_roi_readout: bool = True,
    use_tangent_branch: bool = True,
    use_signed_adj: bool = True,
    use_linear_reuse_head: bool = True,
    use_global_mean_res: bool = True,
    arch_cfg: dict | None = None,
) -> CoRGraNet:
    """Deterministic per-fold model builder driven by configs.json (Table 1)."""
    torch.manual_seed(fold_seed)
    np.random.seed(fold_seed)
    ac = arch_cfg or {}
    k_eff = int(ac.get("n_granules", 3)) if n_granules is None else int(n_granules)
    is_abide = dataset != "openneuro"
    cfg = CoRGraNetConfig(
        structural_node_dim=int(tr_s.shape[-1]),
        functional_node_dim=int(tr_f.shape[-1]),
        n_nodes=int(tr_s.shape[1]),
        tangent_dim=int(tr_tan.shape[-1]),
        metadata_dim=0 if tr_m is None else (6 if is_abide else int(tr_m.shape[1])),
        raw_metadata_dim=0 if (tr_m is None or not is_abide) else 9,
        hidden_dim=int(ac.get("hidden_dim", 32)),
        embed_dim=int(ac.get("embed_dim", 32)),
        n_granules=k_eff,
        dropout=float(ac.get("dropout", 0.35)),
        connectome_dropout=float(ac.get("connectome_dropout", 0.40)),
        lp_p=float(ac.get("lp_pooling_order", 2.0)),
        use_signed_adj=use_signed_adj,
        use_roi_readout=use_roi_readout,
        use_tangent_branch=use_tangent_branch,
        use_granule_fusion=True,
        use_linear_reuse_head=use_linear_reuse_head,
        use_global_mean_res=use_global_mean_res,
        ablation_mode=ablation_mode,
    )
    return CoRGraNet(cfg, loco=loco)
