"""Hybrid (Track C): Adaptive Bridged-Hull + CVAE + Eikonal Neural SDF."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.data.traits import BODY_REGIONS, MATERIAL_CLASSES, PRESERVATION_STATES
from src.model.cvae_sdf import MultiScaleLocalBoneEncoder
from src.model.geometry import (
    compute_bridged_sdf_rms,
    compute_rms_params,
    normalize_by_rms,
    precompute_bridged_volume_rms,
    smooth_min_cdist,
    smooth_min_sdf,
)
from src.model.spherical_visibility import SPHERICAL_VIS_DIM, compute_spherical_visibility_sh
from src.model.transformer import CrossAttentionBlock


class HybridHullEikonalSDF(nn.Module):
    """Blends sharp bone-distance SDF (limbs/skull) with bridged-hull SDF (torso/cavities) via learned per-point alpha."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 1024,
        num_tokens: int = 512,
        num_freqs: int = 4,
        num_clades: int = 7,
        num_regions: int = len(BODY_REGIONS),
        num_preservations: int = len(PRESERVATION_STATES),
        num_materials: int = len(MATERIAL_CLASSES),
        z_dim: int = 16,
        min_thickness: float = 0.015,
        max_thickness: float = 0.65,
        bridged_grid_res: int = 80,
        gate_thickness_by_alpha: bool = False,
        torso_only_bridged: bool = False,
        anchor_sampling: str = "uniform",
        use_local_knn_bypass: bool = False,
        local_knn_k: int = 24,
        query_mode: str = "pe_bypass",
        zero_alpha: bool = False,
        smin_fallback: bool = False,
        smin_k: float = 0.08,
        use_exposed_exclusion: bool = True,
        use_spherical_visibility: bool = False,
        sv_num_rays: int = 48,
        sv_r_hit: float = 0.055,
        sv_t_max: float = 1.25,
        use_semantic_exposure: bool = False,
    ) -> None:
        super().__init__()
        if query_mode not in ("pe_bypass", "unified_knn", "two_stage_knn"):
            raise ValueError(f"Unsupported query_mode: {query_mode!r}")
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs
        self.z_dim = z_dim
        self.min_thickness = min_thickness
        self.max_thickness = max_thickness
        self.bridged_grid_res = bridged_grid_res
        self.gate_thickness_by_alpha = gate_thickness_by_alpha
        self.torso_only_bridged = torso_only_bridged
        self.anchor_sampling = anchor_sampling
        self.use_local_knn_bypass = use_local_knn_bypass
        self.local_knn_k = local_knn_k
        self.query_mode = query_mode
        self.zero_alpha = zero_alpha
        self.smin_fallback = smin_fallback
        self.smin_k = smin_k
        self.use_exposed_exclusion = use_exposed_exclusion
        self.use_spherical_visibility = use_spherical_visibility
        self.sv_num_rays = sv_num_rays
        self.sv_r_hit = sv_r_hit
        self.sv_t_max = sv_t_max
        self.use_semantic_exposure = use_semantic_exposure
        self.pe_progress: float = 1.0

        self.bone_encoder = MultiScaleLocalBoneEncoder(
            d_model=d_model, num_anchors=num_tokens, anchor_sampling=anchor_sampling
        )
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

        self.prior_net = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, z_dim * 2),
        )
        self.skin_pt_mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, d_model),
        )
        self.post_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, z_dim * 2),
        )
        self.z_proj = nn.Sequential(
            nn.Linear(z_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers, enable_nested_tensor=False)

        eff_query_freqs = num_freqs if query_mode == "pe_bypass" else min(num_freqs, 2)
        self._query_pe_freqs = eff_query_freqs
        pos_dim = 3 + 3 * 2 * eff_query_freqs
        cavity_dim = SPHERICAL_VIS_DIM if use_spherical_visibility else 1
        # Query features: pos_enc(q_rms) + min_bone_dist + cavity_feats (bridged_sdf or spherical_vis) + local_q(3)
        self.query_embed = nn.Sequential(
            nn.Linear(pos_dim + 1 + cavity_dim + 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.decoder_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward)
                for _ in range(num_decoder_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.alpha_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        if gate_thickness_by_alpha:
            self.bridged_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )
        # OST-039: Privileged CT-intensity Density, Material, and Exposure heads (geometry-only input)
        self.density_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.material_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, num_materials),
        )
        self.exposed_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        # OST-092: Per-bone-point exposure conditioning projected onto anchor tokens
        self.bone_exp_proj = nn.Linear(1, d_model)
        nn.init.zeros_(self.bone_exp_proj.weight)
        nn.init.zeros_(self.bone_exp_proj.bias)

        # OST-104 / OST-111 / OST-113 / OST-124: Local high-res kNN geometry encoder
        if use_local_knn_bypass or query_mode in ("unified_knn", "two_stage_knn"):
            knn_in_dim = 9 if use_semantic_exposure else 8
            self.local_knn_mlp = nn.Sequential(
                nn.Linear(knn_in_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, d_model),
            )
            if query_mode == "pe_bypass":
                self.local_knn_proj = nn.Linear(d_model, d_model)
                nn.init.zeros_(self.local_knn_proj.weight)
                nn.init.zeros_(self.local_knn_proj.bias)
            elif query_mode == "unified_knn":
                self.local_knn_proj = nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.LayerNorm(d_model),
                )
            elif query_mode == "two_stage_knn":
                self.local_cross_attn = CrossAttentionBlock(
                    d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward
                )

    def set_pe_progress(self, progress: float) -> None:
        self.pe_progress = float(max(0.0, min(1.0, progress)))

    def _encode_pos(self, xyz: torch.Tensor, max_freqs: int | None = None) -> torch.Tensor:
        freqs = self.num_freqs if max_freqs is None else max_freqs
        feats = [xyz]
        n_high = max(freqs - 4, 1)
        for i in range(freqs):
            freq = (2.0**i) * torch.pi * xyz
            if i >= 4 and self.pe_progress < 1.0:
                alpha_i = max(0.0, min(1.0, (self.pe_progress - 0.25) / 0.40 * n_high - (i - 4)))
                w_i = 0.5 * (1.0 - math.cos(math.pi * alpha_i))
            else:
                w_i = 1.0
            feats.append(w_i * torch.sin(freq))
            feats.append(w_i * torch.cos(freq))
        return torch.cat(feats, dim=-1)

    def _reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        logvar = logvar.clamp(-8.0, 4.0)
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def encode_context(
        self,
        bone_xyz_norm: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        skin_pts: torch.Tensor | None = None,
        sample_z: bool = True,
        body_region_ids: torch.Tensor | None = None,
        scan_scale_prior: torch.Tensor | None = None,
        preservation_state_ids: torch.Tensor | None = None,
        log_physical_scale: torch.Tensor | None = None,
        has_physical_scale: torch.Tensor | None = None,
        bone_p_exposed: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b = bone_xyz_norm.shape[0]
        device = bone_xyz_norm.device

        centroid, rms = compute_rms_params(bone_xyz_norm[..., :3])
        b_xyz_rms = normalize_by_rms(bone_xyz_norm[..., :3], centroid, rms)
        bone_rms = torch.cat([b_xyz_rms, bone_xyz_norm[..., 3:]], dim=-1)

        anchor_xyz, anchor_frames, b_tok = self.bone_encoder(bone_rms)
        if bone_p_exposed is not None:
            k_nbr = min(16, b_xyz_rms.shape[1])
            d_ab = torch.cdist(anchor_xyz, b_xyz_rms, p=2)
            nn_i = torch.topk(d_ab, k=k_nbr, dim=-1, largest=False).indices
            b_idx = torch.arange(b, device=device)[:, None, None]
            anchor_p_exp = bone_p_exposed.to(b_tok.dtype)[b_idx, nn_i].mean(dim=-1, keepdim=True)
            b_tok = b_tok + self.bone_exp_proj(anchor_p_exp)

        if clade_ids is None:
            clade_ids = torch.zeros(b, dtype=torch.long, device=device)
        c_tok = self.clade_embed(clade_ids)

        if body_region_ids is None:
            body_region_ids = torch.zeros(b, dtype=torch.long, device=device)
        r_tok = self.region_embed(body_region_ids).unsqueeze(1)

        if scan_scale_prior is None:
            scan_scale_prior = torch.ones((b, 1), dtype=bone_xyz_norm.dtype, device=device)
        sc_tok = self.scale_prior_proj(torch.log(scan_scale_prior.clamp(min=1e-3)).view(b, 1)).unsqueeze(1)

        if preservation_state_ids is None:
            preservation_state_ids = torch.zeros(b, dtype=torch.long, device=device)
        pres_tok = self.preservation_embed(preservation_state_ids).unsqueeze(1)

        if log_physical_scale is None or has_physical_scale is None:
            phys_tok = self.unknown_physical_scale.unsqueeze(0).expand(b, 1, -1)
        else:
            phys_proj = self.physical_scale_proj(log_physical_scale.view(b, 1)).unsqueeze(1)
            unk = self.unknown_physical_scale.unsqueeze(0).expand(b, 1, -1)
            phys_tok = torch.where(has_physical_scale.bool().view(b, 1, 1), phys_proj, unk)

        if trait_ids is None:
            trait_ids = torch.zeros((b, 5), dtype=torch.long, device=device)
        t_toks = torch.stack([emb(trait_ids[:, i]) for i, emb in enumerate(self.trait_embeds)], dim=1)

        bone_summary = b_tok.mean(dim=1)
        prior_stats = self.prior_net(torch.cat([bone_summary, c_tok, t_toks.mean(dim=1)], dim=-1))
        prior_mu, prior_logvar = prior_stats.chunk(2, dim=-1)

        if skin_pts is not None:
            s_rms = normalize_by_rms(skin_pts, centroid, rms)
            s_summary = self.skin_pt_mlp(s_rms).max(dim=1).values
            post_stats = self.post_net(torch.cat([bone_summary, s_summary], dim=-1))
            post_mu, post_logvar = post_stats.chunk(2, dim=-1)
            z = self._reparameterize(post_mu, post_logvar, deterministic=not sample_z)
        else:
            post_mu, post_logvar = prior_mu, prior_logvar
            z = self._reparameterize(prior_mu, prior_logvar, deterministic=not sample_z)

        z_tok = self.z_proj(z).unsqueeze(1)
        tokens = self.encoder(torch.cat([z_tok, c_tok.unsqueeze(1), r_tok, sc_tok, pres_tok, phys_tok, t_toks, b_tok], dim=1))
        if self.use_spherical_visibility and self.zero_alpha and not self.smin_fallback:
            bridged_vol = None
        else:
            b_bridged_in = b_xyz_rms
            if bone_p_exposed is not None and getattr(self, "use_exposed_exclusion", True):
                b_bridged_in = b_xyz_rms.clone()
                for bi in range(b):
                    non_exp = bone_p_exposed[bi] < 0.55
                    if int(non_exp.sum().item()) >= 64 and not bool(non_exp.all().item()):
                        b_bridged_in[bi, ~non_exp] = b_xyz_rms[bi, non_exp][0]
            bridged_vol = precompute_bridged_volume_rms(
                b_bridged_in,
                grid_res=self.bridged_grid_res,
                close_radius=0.33,
                flood_fill=True,
                torso_only=self.torso_only_bridged,
                region_ids=body_region_ids,
            )
        return {
            "centroid": centroid,
            "rms": rms,
            "b_xyz_rms": b_xyz_rms,
            "b_nrm_rms": bone_xyz_norm[..., 3:],
            "bone_p_exposed": bone_p_exposed,
            "anchor_xyz": anchor_xyz,
            "anchor_frames": anchor_frames,
            "tokens": tokens,
            "bridged_vol": bridged_vol,
            "prior_mu": prior_mu,
            "prior_logvar": prior_logvar,
            "post_mu": post_mu,
            "post_logvar": post_logvar,
        }

    def decode_queries(
        self,
        ctx: dict[str, torch.Tensor],
        query_xyz: torch.Tensor,
        protrusion_mask: torch.Tensor | None = None,
        use_exposure_floor: bool = True,
        return_aux: bool = False,
        stop_grad_exposure: bool = True,
        external_p_exposed: torch.Tensor | None = None,
        hard_exclude_tau: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        q_rms = normalize_by_rms(query_xyz, ctx["centroid"], ctx["rms"])
        b_exp = ctx.get("bone_p_exposed")
        use_hard_excl = (hard_exclude_tau is not None) or self.use_semantic_exposure
        excl_thresh = float(hard_exclude_tau) if hard_exclude_tau is not None else 0.50
        min_exp_dist: torch.Tensor | None = None
        min_endo_dist: torch.Tensor | None = None
        eff_mask: torch.Tensor | None = None
        if use_hard_excl and b_exp is not None:
            from src.model.geometry import _safe_cdist

            dists_all = _safe_cdist(q_rms, ctx["b_xyz_rms"])
            exp_mask = (b_exp >= excl_thresh).unsqueeze(1)  # (B, 1, N)
            # Ensure at least some endoskeletal points remain unmasked per batch item
            all_exp = exp_mask.all(dim=-1, keepdim=True)
            eff_mask = torch.where(all_exp, torch.zeros_like(exp_mask), exp_mask)
            dists_endo = dists_all + eff_mask.to(dists_all.dtype) * 100.0
            tau = 0.025
            min_bone_dist = -tau * torch.logsumexp(-dists_endo / tau, dim=-1, keepdim=True)
            if hard_exclude_tau is not None and bool(eff_mask.any().item()):
                dists_exp = dists_all + (~eff_mask).to(dists_all.dtype) * 100.0
                min_exp_dist = dists_exp.min(dim=-1).values
                min_endo_dist = dists_endo.min(dim=-1).values
        else:
            min_bone_dist = smooth_min_cdist(q_rms, ctx["b_xyz_rms"], tau=0.025)
        sv_out: dict[str, torch.Tensor] | None = None
        bridged_sdf: torch.Tensor | None = None
        if self.use_spherical_visibility:
            sv_out = compute_spherical_visibility_sh(
                ctx["b_xyz_rms"],
                q_rms,
                num_rays=self.sv_num_rays,
                r_hit=self.sv_r_hit,
                t_max=self.sv_t_max,
            )
            cavity_feats = sv_out["features"]
            if (not self.zero_alpha) or self.smin_fallback:
                bridged_sdf = compute_bridged_sdf_rms(
                    ctx["b_xyz_rms"],
                    q_rms,
                    grid_res=self.bridged_grid_res,
                    close_radius=0.33,
                    flood_fill=True,
                    precomputed=ctx.get("bridged_vol"),
                )
        else:
            bridged_sdf = compute_bridged_sdf_rms(
                ctx["b_xyz_rms"],
                q_rms,
                grid_res=self.bridged_grid_res,
                close_radius=0.33,
                flood_fill=True,
                precomputed=ctx.get("bridged_vol"),
            )
            cavity_feats = bridged_sdf

        a_dists = torch.cdist(q_rms, ctx["anchor_xyz"], p=2)
        nn_idx = a_dists.argmin(dim=-1)
        b_idx = torch.arange(q_rms.shape[0], device=q_rms.device)[:, None]
        nn_anchor = ctx["anchor_xyz"][b_idx, nn_idx]
        nn_frame = ctx["anchor_frames"][b_idx, nn_idx]
        local_q = torch.einsum("bqj,bqji->bqi", q_rms - nn_anchor, nn_frame)

        q_pe = self._encode_pos(q_rms, max_freqs=self._query_pe_freqs)
        q_tok = self.query_embed(torch.cat([q_pe, min_bone_dist, cavity_feats, local_q], dim=-1))

        def _extract_knn_raw_chunk(qc: torch.Tensor) -> torch.Tensor:
            b_xyz = ctx["b_xyz_rms"]
            b_nrm = ctx["b_nrm_rms"]
            k_eff = min(self.local_knn_k, b_xyz.shape[1])
            d_qb = torch.cdist(qc.detach(), b_xyz, p=2)
            nn_i = torch.topk(d_qb, k=k_eff, dim=-1, largest=False).indices
            nbr_xyz = b_xyz[b_idx.unsqueeze(-1), nn_i]
            nbr_nrm = b_nrm[b_idx.unsqueeze(-1), nn_i]
            dx = qc.unsqueeze(2) - nbr_xyz
            d_safe = torch.sqrt((dx**2).sum(dim=-1, keepdim=True) + 1e-6)
            n_dot = (dx * nbr_nrm).sum(dim=-1, keepdim=True)
            if self.use_semantic_exposure:
                if b_exp is not None:
                    nbr_exp = b_exp.to(dx.dtype)[b_idx.unsqueeze(-1), nn_i].unsqueeze(-1)
                else:
                    nbr_exp = torch.zeros_like(d_safe)
                return torch.cat([dx, nbr_nrm, d_safe, n_dot, nbr_exp], dim=-1)
            return torch.cat([dx, nbr_nrm, d_safe, n_dot], dim=-1)

        if self.query_mode == "unified_knn":
            q_len = q_rms.shape[1]
            knn_feats = []
            for qs in range(0, q_len, 1024):
                qe = min(qs + 1024, q_len)
                raw_f = _extract_knn_raw_chunk(q_rms[:, qs:qe])
                knn_feats.append(self.local_knn_mlp(raw_f).max(dim=2).values)
            q_tok = q_tok + self.local_knn_proj(torch.cat(knn_feats, dim=1))
        elif self.query_mode == "two_stage_knn":
            b_sz, q_len, d_mod = q_tok.shape
            refined_chunks = []

            def _run_local_attn() -> None:
                for qs in range(0, q_len, 1024):
                    qe = min(qs + 1024, q_len)
                    qc_len = qe - qs
                    raw_f = _extract_knn_raw_chunk(q_rms[:, qs:qe])
                    nbr_tok = self.local_knn_mlp(raw_f).reshape(b_sz * qc_len, raw_f.shape[2], d_mod)
                    qc_tok = q_tok[:, qs:qe].reshape(b_sz * qc_len, 1, d_mod)
                    refined_chunks.append(self.local_cross_attn(qc_tok, nbr_tok).reshape(b_sz, qc_len, d_mod))

            if query_xyz.requires_grad:
                from torch.nn.attention import SDPBackend, sdpa_kernel

                with sdpa_kernel(SDPBackend.MATH):
                    _run_local_attn()
            else:
                _run_local_attn()
            q_tok = torch.cat(refined_chunks, dim=1)

        if query_xyz.requires_grad:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel(SDPBackend.MATH):
                for blk in self.decoder_blocks:
                    q_tok = blk(q_tok, ctx["tokens"])
        else:
            for blk in self.decoder_blocks:
                q_tok = blk(q_tok, ctx["tokens"])

        if self.query_mode == "pe_bypass" and self.use_local_knn_bypass:
            q_len = q_rms.shape[1]
            knn_feats = []
            for qs in range(0, q_len, 1024):
                qe = min(qs + 1024, q_len)
                raw_f = _extract_knn_raw_chunk(q_rms[:, qs:qe])
                knn_feats.append(self.local_knn_mlp(raw_f).max(dim=2).values)
            q_tok_local = q_tok + self.local_knn_proj(torch.cat(knn_feats, dim=1))
        else:
            q_tok_local = q_tok

        alpha = torch.sigmoid(self.alpha_head(q_tok).squeeze(-1))
        exposed_logits = self.exposed_head(q_tok).squeeze(-1)
        p_exposed = external_p_exposed if external_p_exposed is not None else torch.sigmoid(exposed_logits)
        p_exp_mod = p_exposed.detach() if (stop_grad_exposure and self.training) else p_exposed

        min_t: float | torch.Tensor = (1.0 - p_exp_mod) * self.min_thickness if use_exposure_floor else self.min_thickness
        span = self.max_thickness - min_t
        thickness = min_t + span * torch.sigmoid(self.head(q_tok_local).squeeze(-1))
        exp_gate = torch.zeros_like(p_exp_mod)
        if use_exposure_floor:
            alpha = alpha * (1.0 - p_exp_mod)
            if external_p_exposed is not None:
                if getattr(self, "use_exposed_exclusion", True):
                    exp_gate = torch.sigmoid(10.0 * (p_exp_mod - 0.50))
                    thickness = thickness * (1.0 - 0.92 * exp_gate)
                else:
                    thickness = thickness * (1.0 - 0.85 * p_exp_mod)
            elif b_exp is not None and (getattr(self, "use_exposed_exclusion", True) or hard_exclude_tau is not None):
                nn_b = torch.cdist(q_rms.detach(), ctx["b_xyz_rms"], p=2).argmin(dim=-1)
                q_b_exp = b_exp.to(p_exp_mod.dtype)[b_idx, nn_b]
                prox_w = torch.exp(-((min_bone_dist.squeeze(-1).detach() / 0.05) ** 2))
                exp_gate = torch.sigmoid(10.0 * (q_b_exp * prox_w - excl_thresh))
                thickness = thickness * (1.0 - 0.92 * exp_gate)

        if self.zero_alpha:
            alpha = torch.zeros_like(thickness)
        elif self.torso_only_bridged:
            from src.model.geometry import compute_torso_obb_weight

            bvol = ctx.get("bridged_vol")
            t_obbs = bvol.get("torso_obbs") if bvol is not None else None
            if t_obbs is not None:
                w_list = [compute_torso_obb_weight(q_rms[bi], t_obbs[bi]).to(alpha.dtype) for bi in range(q_rms.shape[0])]
                alpha = alpha * torch.stack(w_list, dim=0)

        if protrusion_mask is not None:
            # protrusion_mask: (B, N_bone) bool -> project to nearest bone point per query
            if protrusion_mask.shape[1] == ctx["b_xyz_rms"].shape[1]:
                nn_bone = torch.cdist(q_rms, ctx["b_xyz_rms"], p=2).argmin(dim=-1)
                near_prot = protrusion_mask.bool()[b_idx, nn_bone]
            else:
                near_prot = protrusion_mask.bool()
            alpha = torch.where(near_prot, torch.zeros_like(alpha), alpha)
            thickness = torch.where(near_prot, torch.zeros_like(thickness), thickness)

        if self.zero_alpha:
            bone_branch = min_bone_dist.squeeze(-1) - thickness
            if self.smin_fallback:
                from src.model.geometry import compute_torso_obb_weight

                bvol = ctx.get("bridged_vol")
                t_obbs = bvol.get("torso_obbs") if bvol is not None else None
                if t_obbs is not None:
                    w_list = [compute_torso_obb_weight(q_rms[bi], t_obbs[bi]).to(bone_branch.dtype) for bi in range(q_rms.shape[0])]
                    obb_w = torch.stack(w_list, dim=0)
                else:
                    obb_w = torch.ones_like(bone_branch)
                obb_w = obb_w * (1.0 - exp_gate)
                smin_sdf = smooth_min_sdf(bridged_sdf.squeeze(-1), bone_branch, k=float(self.smin_k))
                sdf_rms = (1.0 - obb_w) * bone_branch + obb_w * smin_sdf
            else:
                sdf_rms = bone_branch
        elif self.gate_thickness_by_alpha:
            bone_branch = min_bone_dist.squeeze(-1) - thickness
            bridged_delta = 0.15 * torch.tanh(self.bridged_head(q_tok_local).squeeze(-1))
            if use_exposure_floor:
                bridged_delta = bridged_delta * (1.0 - 0.85 * p_exp_mod)
            bridged_branch = bridged_sdf.squeeze(-1) - bridged_delta
            sdf_rms = (1.0 - alpha) * bone_branch + alpha * bridged_branch
        else:
            base_sdf = (1.0 - alpha) * min_bone_dist.squeeze(-1) + alpha * bridged_sdf.squeeze(-1)
            sdf_rms = base_sdf - thickness
        if min_exp_dist is not None and min_endo_dist is not None:
            near_exp_surface = (min_exp_dist < min_endo_dist) & (min_exp_dist <= 0.06)
            sdf_rms = torch.where(near_exp_surface, torch.clamp(sdf_rms, min=0.002), sdf_rms)
        pred_sdf = sdf_rms * ctx["rms"].squeeze(-1)

        if return_aux:
            aux: dict[str, torch.Tensor] = {
                "alpha": alpha,
                "thickness": thickness,
                "min_bone_dist": min_bone_dist.squeeze(-1),
                "pred_density": torch.sigmoid(self.density_head(q_tok).squeeze(-1)),
                "pred_material_logits": self.material_head(q_tok),
                "pred_exposed_logits": exposed_logits,
            }
            if bridged_sdf is not None:
                aux["bridged_sdf"] = bridged_sdf.squeeze(-1)
            if sv_out is not None:
                aux["sv_ao_hit"] = sv_out["ao_hit"].squeeze(-1)
                aux["sv_both_hit"] = sv_out["both_hit_frac"].squeeze(-1)
            return pred_sdf, aux
        return pred_sdf

    def forward(
        self,
        bone_xyz_norm: torch.Tensor,
        query_xyz: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        skin_pts: torch.Tensor | None = None,
        sample_z: bool = False,
        return_stats: bool = False,
        protrusion_mask: torch.Tensor | None = None,
        body_region_ids: torch.Tensor | None = None,
        scan_scale_prior: torch.Tensor | None = None,
        preservation_state_ids: torch.Tensor | None = None,
        log_physical_scale: torch.Tensor | None = None,
        has_physical_scale: torch.Tensor | None = None,
        bone_p_exposed: torch.Tensor | None = None,
        external_p_exposed: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ctx = self.encode_context(
            bone_xyz_norm,
            clade_ids=clade_ids,
            trait_ids=trait_ids,
            skin_pts=skin_pts,
            sample_z=sample_z,
            body_region_ids=body_region_ids,
            scan_scale_prior=scan_scale_prior,
            preservation_state_ids=preservation_state_ids,
            log_physical_scale=log_physical_scale,
            has_physical_scale=has_physical_scale,
            bone_p_exposed=bone_p_exposed,
        )
        if return_stats:
            pred_sdf, aux = self.decode_queries(
                ctx, query_xyz, protrusion_mask=protrusion_mask, return_aux=True, external_p_exposed=external_p_exposed
            )
            ctx.update(aux)
            return pred_sdf, ctx
        return self.decode_queries(
            ctx, query_xyz, protrusion_mask=protrusion_mask, external_p_exposed=external_p_exposed
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
