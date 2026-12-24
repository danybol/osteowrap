"""Track D (OST-065): Coarse-to-Fine Genus-0 Shell + Smooth Local SDF Residual Network."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.data.traits import BODY_REGIONS, MATERIAL_CLASSES, PRESERVATION_STATES
from src.model.cvae_sdf import MultiScaleLocalBoneEncoder
from src.model.geometry import (
    compute_rms_params,
    generate_genus0_outer_hull,
    normalize_by_rms,
    smooth_min_cdist,
)
from src.model.transformer import CrossAttentionBlock


class CoarseToFineShellNet(nn.Module):
    """Stage 1: Deform a genus-0 outer shell to lock closed global volume.
    Stage 2: Predict a bounded smooth local SDF residual around the shell.
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 1024,
        num_tokens: int = 512,
        num_freqs: int = 3,
        num_clades: int = 7,
        num_regions: int = len(BODY_REGIONS),
        num_preservations: int = len(PRESERVATION_STATES),
        num_materials: int = len(MATERIAL_CLASSES),
        max_disp: float = 0.70,
        max_residual: float = 0.14,
        hull_subdiv: int = 4,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs
        self.max_disp = max_disp
        self.max_residual = max_residual
        self.hull_subdiv = hull_subdiv

        self.bone_encoder = MultiScaleLocalBoneEncoder(d_model=d_model, num_anchors=num_tokens)
        self.clade_embed = nn.Embedding(num_clades, d_model)
        self.region_embed = nn.Embedding(num_regions, d_model)
        self.scale_prior_proj = nn.Linear(1, d_model)
        self.preservation_embed = nn.Embedding(num_preservations, d_model)
        self.physical_scale_proj = nn.Linear(1, d_model)
        self.unknown_physical_scale = nn.Parameter(torch.zeros(1, d_model))
        self.trait_embeds = nn.ModuleList(
            [
                nn.Embedding(6, d_model),
                nn.Embedding(4, d_model),
                nn.Embedding(5, d_model),
                nn.Embedding(5, d_model),
                nn.Embedding(6, d_model),
            ]
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)

        pos_dim = 3 + 3 * 2 * num_freqs
        # Stage 1: Coarse genus-0 outer shell deformer
        self.shell_embed = nn.Sequential(nn.Linear(pos_dim + 1, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.shell_blocks = nn.ModuleList(
            [CrossAttentionBlock(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward) for _ in range(2)]
        )
        self.shell_disp_head = nn.Sequential(nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, 3))

        # Stage 2: Smooth local SDF residual decoder
        self.query_embed = nn.Sequential(nn.Linear(pos_dim + 5, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.decoder_blocks = nn.ModuleList(
            [CrossAttentionBlock(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward) for _ in range(num_decoder_layers)]
        )
        self.res_head = nn.Sequential(nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.exposed_head = nn.Sequential(nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.density_head = nn.Sequential(nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.material_head = nn.Sequential(nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, num_materials))

    def _encode_pos(self, xyz: torch.Tensor) -> torch.Tensor:
        feats = [xyz]
        for i in range(self.num_freqs):
            freq = (2.0**i) * torch.pi * xyz
            feats.extend([torch.sin(freq), torch.cos(freq)])
        return torch.cat(feats, dim=-1)

    @staticmethod
    def _compute_vertex_normals(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
        """Compute smooth outward vertex normals from (B, V, 3) and (F, 3) faces."""
        v0 = verts[:, faces[:, 0]]
        v1 = verts[:, faces[:, 1]]
        v2 = verts[:, faces[:, 2]]
        f_nrm = torch.cross(v1 - v0, v2 - v0, dim=-1)
        v_nrm = torch.zeros_like(verts)
        for k in range(3):
            idx = faces[:, k].view(1, -1, 1).expand(verts.shape[0], -1, 3)
            v_nrm.scatter_add_(1, idx, f_nrm)
        return v_nrm / v_nrm.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    def encode_context(
        self,
        bone_xyz_norm: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        body_region_ids: torch.Tensor | None = None,
        scan_scale_prior: torch.Tensor | None = None,
        preservation_state_ids: torch.Tensor | None = None,
        log_physical_scale: torch.Tensor | None = None,
        has_physical_scale: torch.Tensor | None = None,
        hull_verts_world: torch.Tensor | None = None,
        hull_faces: torch.Tensor | None = None,
        sample_z: bool = False,
    ) -> dict[str, torch.Tensor]:
        b = bone_xyz_norm.shape[0]
        device = bone_xyz_norm.device
        b_xyz = bone_xyz_norm[..., :3]
        b_nrm = bone_xyz_norm[..., 3:]

        centroid, rms = compute_rms_params(b_xyz)
        b_xyz_rms = normalize_by_rms(b_xyz, centroid, rms)
        anchor_xyz, anchor_frames, b_tok = self.bone_encoder(torch.cat([b_xyz_rms, b_nrm], dim=-1))

        if clade_ids is None:
            clade_ids = torch.zeros(b, dtype=torch.long, device=device)
        if trait_ids is None:
            trait_ids = torch.zeros((b, len(self.trait_embeds)), dtype=torch.long, device=device)
        if body_region_ids is None:
            body_region_ids = torch.zeros(b, dtype=torch.long, device=device)
        if scan_scale_prior is None:
            scan_scale_prior = torch.ones((b, 1), dtype=bone_xyz_norm.dtype, device=device)
        elif scan_scale_prior.ndim == 1:
            scan_scale_prior = scan_scale_prior.unsqueeze(-1)
        if preservation_state_ids is None:
            preservation_state_ids = torch.zeros(b, dtype=torch.long, device=device)
        if log_physical_scale is None:
            log_physical_scale = torch.zeros((b, 1), dtype=bone_xyz_norm.dtype, device=device)
        elif log_physical_scale.ndim == 1:
            log_physical_scale = log_physical_scale.unsqueeze(-1)
        if has_physical_scale is None:
            has_physical_scale = torch.zeros(b, dtype=torch.bool, device=device)

        c_tok = self.clade_embed(clade_ids).unsqueeze(1)
        r_tok = self.region_embed(body_region_ids).unsqueeze(1)
        sc_tok = self.scale_prior_proj(scan_scale_prior).unsqueeze(1)
        pres_tok = self.preservation_embed(preservation_state_ids).unsqueeze(1)
        phys_known = self.physical_scale_proj(log_physical_scale).unsqueeze(1)
        phys_unk = self.unknown_physical_scale.unsqueeze(0).expand(b, 1, -1)
        phys_tok = torch.where(has_physical_scale.view(b, 1, 1), phys_known, phys_unk)
        t_toks = torch.cat([emb(trait_ids[:, i]).unsqueeze(1) for i, emb in enumerate(self.trait_embeds)], dim=1)

        tokens = self.encoder(torch.cat([c_tok, r_tok, sc_tok, pres_tok, phys_tok, t_toks, b_tok], dim=1))

        # Build genus-0 outer hull in RMS space if not supplied
        if hull_verts_world is None or hull_faces is None:
            hull_list = []
            faces_t = None
            for i in range(b):
                h_mesh = generate_genus0_outer_hull(
                    b_xyz_rms[i].detach().cpu().numpy(), subdivisions=self.hull_subdiv, margin=0.25
                )
                hull_list.append(torch.from_numpy(h_mesh.vertices.astype(np.float32)).to(device))
                if faces_t is None:
                    faces_t = torch.from_numpy(h_mesh.faces.astype(np.int64)).to(device)
            hull_rms = torch.stack(hull_list, dim=0)
        else:
            hull_rms = normalize_by_rms(hull_verts_world, centroid, rms)
            faces_t = hull_faces.to(device)

        # Stage 1: Deform coarse genus-0 outer shell
        h_bone_d = smooth_min_cdist(hull_rms, b_xyz_rms, tau=0.025)
        h_tok = self.shell_embed(torch.cat([self._encode_pos(hull_rms), h_bone_d], dim=-1))
        for blk in self.shell_blocks:
            h_tok = blk(h_tok, tokens)
        disp = self.max_disp * torch.tanh(self.shell_disp_head(h_tok))
        shell_verts_rms = hull_rms + disp
        shell_nrm_rms = self._compute_vertex_normals(shell_verts_rms, faces_t)

        return {
            "centroid": centroid,
            "rms": rms,
            "b_xyz_rms": b_xyz_rms,
            "anchor_xyz": anchor_xyz,
            "anchor_frames": anchor_frames,
            "tokens": tokens,
            "shell_verts_rms": shell_verts_rms,
            "shell_nrm_rms": shell_nrm_rms,
            "shell_faces": faces_t,
        }

    def decode_queries(
        self,
        ctx: dict[str, torch.Tensor],
        query_xyz: torch.Tensor,
        use_exposure_floor: bool = True,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        q_rms = normalize_by_rms(query_xyz, ctx["centroid"], ctx["rms"])
        min_bone_dist = smooth_min_cdist(q_rms, ctx["b_xyz_rms"], tau=0.025)

        # Signed distance to coarse deformed genus-0 shell
        s_verts = ctx["shell_verts_rms"]
        s_nrms = ctx["shell_nrm_rms"]
        shell_dists = torch.cdist(q_rms, s_verts, p=2)
        nn_shell = shell_dists.argmin(dim=-1)
        b_idx = torch.arange(q_rms.shape[0], device=q_rms.device)[:, None]
        nn_sv = s_verts[b_idx, nn_shell]
        nn_sn = s_nrms[b_idx, nn_shell]
        signed_proj = ((q_rms - nn_sv) * nn_sn).sum(dim=-1)
        shell_dist_smooth = smooth_min_cdist(q_rms, s_verts, tau=0.02).squeeze(-1)
        shell_sdf = torch.tanh(signed_proj * 12.0) * shell_dist_smooth

        a_dists = torch.cdist(q_rms, ctx["anchor_xyz"], p=2)
        nn_idx = a_dists.argmin(dim=-1)
        nn_anchor = ctx["anchor_xyz"][b_idx, nn_idx]
        nn_frame = ctx["anchor_frames"][b_idx, nn_idx]
        local_q = torch.einsum("bqj,bqji->bqi", q_rms - nn_anchor, nn_frame)

        q_tok = self.query_embed(
            torch.cat([self._encode_pos(q_rms), min_bone_dist, shell_sdf.unsqueeze(-1), local_q], dim=-1)
        )
        if query_xyz.requires_grad:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel(SDPBackend.MATH):
                for blk in self.decoder_blocks:
                    q_tok = blk(q_tok, ctx["tokens"])
        else:
            for blk in self.decoder_blocks:
                q_tok = blk(q_tok, ctx["tokens"])

        residual = self.max_residual * torch.tanh(self.res_head(q_tok).squeeze(-1))
        exposed_logits = self.exposed_head(q_tok).squeeze(-1)
        p_exposed = torch.sigmoid(exposed_logits)

        sdf_rms = shell_sdf + residual
        if use_exposure_floor:
            # Allow exposed protrusions (teeth/tusks) to pull skin back toward bone surface
            sdf_rms = (1.0 - 0.5 * p_exposed) * sdf_rms + (0.5 * p_exposed) * min_bone_dist.squeeze(-1)

        pred_sdf = sdf_rms * ctx["rms"].squeeze(-1)
        if return_aux:
            aux = {
                "shell_sdf": shell_sdf,
                "residual": residual,
                "pred_density": torch.sigmoid(self.density_head(q_tok).squeeze(-1)),
                "pred_material_logits": self.material_head(q_tok),
                "pred_exposed_logits": exposed_logits,
            }
            return pred_sdf, aux
        return pred_sdf

    def forward(
        self,
        bone_xyz_norm: torch.Tensor,
        query_xyz: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        body_region_ids: torch.Tensor | None = None,
        scan_scale_prior: torch.Tensor | None = None,
        preservation_state_ids: torch.Tensor | None = None,
        log_physical_scale: torch.Tensor | None = None,
        has_physical_scale: torch.Tensor | None = None,
        return_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ctx = self.encode_context(
            bone_xyz_norm,
            clade_ids=clade_ids,
            trait_ids=trait_ids,
            body_region_ids=body_region_ids,
            scan_scale_prior=scan_scale_prior,
            preservation_state_ids=preservation_state_ids,
            log_physical_scale=log_physical_scale,
            has_physical_scale=has_physical_scale,
        )
        if return_stats:
            pred_sdf, aux = self.decode_queries(ctx, query_xyz, return_aux=True)
            ctx.update(aux)
            return pred_sdf, ctx
        return self.decode_queries(ctx, query_xyz)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
