"""Core code of the final full model: geometry-conditioned spatial heatmap gaze estimation.

Only the paper's core components are kept:
  1. DS-Conv face/eye branches with visual-geometry token interaction.
  2. Spatial geometry-conditioned heatmap head:
       - visual logits
       - global geometry-conditioned matching L_geo: [c_i; z_g; c_i * z_g]
       - local interaction: m_i^l = [c_i; v_i; c_i * v_i]
       - 64x64 softmax heatmap -> spatial soft-argmax
  3. Loss: L = lambda_p L_point + lambda_h L_heatmap.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# Screen geometry and heatmap utilities
# ---------------------------------------------------------------------------
def screen_grid(size):
    h, w = size
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    return torch.stack((xx, yy), dim=-1).reshape(-1, 2)


def normalized_to_screen_mm(xy, geometry):
    # 4000.0 maps the normalized pixel-count field to a pixel-level extent
    # before the (pixels - 1) / pixels boundary correction.
    pixels = geometry["screen"].float()[:, :2] * 4000.0
    size = geometry["screen_size_mm"].float()
    shape = (xy.shape[0],) + (1,) * (xy.ndim - 2) + (2,)
    extent = size * (pixels - 1.0) / pixels
    return xy.float() * extent.reshape(shape) - 0.5 * size.reshape(shape)


def screen_mm_to_camera(xy_mm, geometry):
    shape = (xy_mm.shape[0],) + (1,) * (xy_mm.ndim - 2) + (3,)
    return (geometry["screen_origin_mm"].float().reshape(shape)
            + xy_mm[..., :1] * geometry["screen_x_axis"].float().reshape(shape)
            + xy_mm[..., 1:] * geometry["screen_y_axis"].float().reshape(shape))


def rodrigues(rvec):
    x, y, z = rvec.float().unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
    theta = rvec.float().norm(dim=-1)
    a = torch.sinc(theta / torch.pi)[:, None, None]
    b = (0.5 * torch.sinc(theta / (2 * torch.pi)).square())[:, None, None]
    return torch.eye(3, device=rvec.device)[None] + a * skew + b * (skew @ skew)


def candidate_geometry(geometry, grid):
    """Per-candidate geometric descriptor g_i and ray direction at every screen cell."""
    b = geometry["screen"].shape[0]
    uv = grid.float()[None].expand(b, -1, -1)
    points = screen_mm_to_camera(normalized_to_screen_mm(uv, geometry), geometry)
    vectors = points - geometry["ray_origin_mm"].float()[:, None]
    distance = vectors.norm(dim=-1, keepdim=True)
    directions = F.normalize(vectors, dim=-1)
    head_dir = directions @ rodrigues(geometry["head_rvec"])
    valid = geometry["head_pose_camera_valid"].bool().reshape(b, 1, 1)
    head_dir = torch.where(valid, head_dir, 0.0)
    g_i = torch.cat((2 * uv - 1, directions, head_dir, distance / 1000.0,
                     valid.float().expand(-1, grid.shape[0], -1)), dim=-1)
    return g_i, directions


def target_direction(target_mm, geometry):
    return F.normalize(screen_mm_to_camera(target_mm.float(), geometry)
                       - geometry["ray_origin_mm"].float(), dim=-1)


def soft_argmax_2d(prob):
    b, _, h, w = prob.shape
    xs = torch.linspace(0, 1, w, device=prob.device, dtype=prob.dtype)
    ys = torch.linspace(0, 1, h, device=prob.device, dtype=prob.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([(prob[:, 0] * xx).sum(dim=(1, 2)),
                        (prob[:, 0] * yy).sum(dim=(1, 2))], dim=-1)


def screen_pose_features(geometry):
    x = geometry["screen_x_axis"].float()
    y = geometry["screen_y_axis"].float()
    normal = F.normalize(torch.cross(x, y, dim=-1), dim=-1)
    return torch.cat([geometry["screen_origin_mm"].float() / 1000.0, x, y, normal,
                      geometry["screen_pose_valid"].float()], dim=-1)


def head_camera_features(geometry):
    return torch.cat([geometry["head_rvec"].float(),
                      geometry["head_tvec_mm"].float() / 1000.0,
                      geometry["head_pose_camera_valid"].float()], dim=-1)


# ---------------------------------------------------------------------------
# DS-Conv branches
# ---------------------------------------------------------------------------
class ConvBNAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, kernel_size // 2, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU6(inplace=True),
        )


class DepthwiseSeparable(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(in_ch, in_ch, 3, stride, groups=in_ch),
            ConvBNAct(in_ch, out_ch, 1, 1),
        )

    def forward(self, x):
        return self.block(x)


class FaceDSConvBranch(nn.Module):
    """Face DS-Conv branch.

    Interaction stages use channels (64, 96, 128); the final tail features[5]
    produces the 160-channel map passed to the heatmap head.
    """

    def __init__(self, base_channels=32):
        super().__init__()
        c = [base_channels * i for i in range(1, 6)]
        self.out_channels = c[-1]
        self.interaction_channels = tuple(c[1:4])
        self.features = nn.Sequential(
            ConvBNAct(3, c[0], 3, 2),
            DepthwiseSeparable(c[0], c[0]),
            DepthwiseSeparable(c[0], c[1], 2),
            DepthwiseSeparable(c[1], c[2], 2),
            DepthwiseSeparable(c[2], c[3], 2),
            DepthwiseSeparable(c[3], c[4], 2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward_stem(self, x):
        return self.features[1](self.features[0](x))

    def forward_interaction_stage(self, x, stage):
        return self.features[stage + 2](x)

    def forward_tail(self, x):
        feature_map = self.features[5](x)
        return feature_map, self.pool(feature_map).flatten(1)


class EyeDSConvBranch(nn.Module):
    def __init__(self, base_channels=32):
        super().__init__()
        c1, c2, c3, c4 = max(16, base_channels // 2), base_channels, base_channels * 2, base_channels * 3
        self.out_channels = c4
        self.interaction_channels = (c2, c3, c4)
        self.features = nn.Sequential(
            ConvBNAct(3, c1, 3, 1),
            DepthwiseSeparable(c1, c2, 2),
            DepthwiseSeparable(c2, c3, 2),
            DepthwiseSeparable(c3, c4, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward_stem(self, x):
        return self.features[0](x)

    def forward_interaction_stage(self, x, stage):
        return self.features[stage + 1](x)

    def forward_tail(self, x):
        return x, self.pool(x).flatten(1)


# ---------------------------------------------------------------------------
# Visual-geometry token interaction (EyeFaceMobileFormer)
# ---------------------------------------------------------------------------
class FeatureToToken(nn.Module):
    def __init__(self, feature_dim, token_dim, num_heads, dropout):
        super().__init__()
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.token_norm = nn.LayerNorm(token_dim)
        self.attn = nn.MultiheadAttention(token_dim, num_heads, dropout=dropout,
                                          kdim=feature_dim, vdim=feature_dim, batch_first=True)

    def forward(self, tokens, feature, source):
        local = self.feature_norm(feature.flatten(2).transpose(1, 2))
        query = self.token_norm(tokens + source.view(1, 1, -1))
        return self.attn(query, local, local, need_weights=False)[0]


class TokenToFeature(nn.Module):
    def __init__(self, feature_dim, token_dim, num_heads, dropout):
        super().__init__()
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.token_norm = nn.LayerNorm(token_dim)
        self.attn = nn.MultiheadAttention(feature_dim, num_heads, dropout=dropout,
                                          kdim=token_dim, vdim=token_dim, batch_first=True)
        self.layer_scale = nn.Parameter(torch.full((feature_dim,), 0.1))

    def forward(self, feature, tokens, source):
        b, c, h, w = feature.shape
        local = feature.flatten(2).transpose(1, 2)
        memory = self.token_norm(tokens + source.view(1, 1, -1))
        update = self.attn(self.feature_norm(local), memory, memory, need_weights=False)[0]
        return (local + update * self.layer_scale.view(1, 1, -1)).transpose(1, 2).reshape(b, c, h, w)


class InteractionBlock(nn.Module):
    def __init__(self, face_dim, eye_dim, token_dim, num_heads=4, ffn_ratio=4.0, dropout=0.1):
        super().__init__()
        self.face_to_token = FeatureToToken(face_dim, token_dim, num_heads, dropout)
        self.eye_to_token = FeatureToToken(eye_dim, token_dim, num_heads, dropout)
        self.branch_fusion = nn.Linear(token_dim * 3, token_dim)
        self.token_scale = nn.Parameter(torch.full((token_dim,), 0.1))
        self.token_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(token_dim, num_heads, dim_feedforward=int(token_dim * ffn_ratio),
                                           dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.former = nn.TransformerEncoder(layer, num_layers=1, norm=nn.LayerNorm(token_dim))
        self.token_to_face = TokenToFeature(face_dim, token_dim, num_heads, dropout)
        self.token_to_eye = TokenToFeature(eye_dim, token_dim, num_heads, dropout)
        self.source = nn.Parameter(torch.randn(3, token_dim) * 0.02)

    def forward(self, face, left, right, tokens):
        update = torch.cat([
            self.face_to_token(tokens, face, self.source[0]),
            self.eye_to_token(tokens, left, self.source[1]),
            self.eye_to_token(tokens, right, self.source[2]),
        ], dim=-1)
        tokens = tokens + self.token_dropout(self.branch_fusion(update)) * self.token_scale.view(1, 1, -1)
        tokens = self.former(tokens)
        return (self.token_to_face(face, tokens, self.source[0]),
                self.token_to_eye(left, tokens, self.source[1]),
                self.token_to_eye(right, tokens, self.source[2]), tokens)


class TokenInitializer(nn.Module):
    def __init__(self, face_dim, eye_dim, token_dim, dropout=0.1):
        super().__init__()
        self.face_proj = nn.Linear(face_dim, token_dim)
        self.eye_proj = nn.Linear(eye_dim, token_dim)
        self.layout_proj = self._mlp(16, token_dim, dropout)
        self.pose_proj = self._mlp(4, token_dim, dropout)
        self.screen_pose_proj = self._mlp(13, token_dim, dropout)
        self.head_camera_proj = self._mlp(7, token_dim, dropout)
        self.screen_proj = self._mlp(5, token_dim, dropout)
        self.screen_placeholder = nn.Parameter(torch.randn(token_dim) * 0.02)
        self.side_embedding = nn.Parameter(torch.randn(2, token_dim) * 0.02)
        self.query_tokens = nn.Parameter(torch.randn(3, token_dim) * 0.02)
        self.type_embedding = nn.Parameter(torch.randn(9, token_dim) * 0.02)
        self.norm = nn.LayerNorm(token_dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _mlp(in_dim, token_dim, dropout):
        return nn.Sequential(nn.Linear(in_dim, token_dim), nn.LayerNorm(token_dim),
                             nn.GELU(), nn.Dropout(dropout), nn.Linear(token_dim, token_dim))

    def forward(self, face, left, right, geometry):
        b = face.shape[0]
        pose = self.pose_proj(torch.cat([geometry["head_pose"], geometry["head_pose_valid"]], dim=-1))
        pose = pose + self.head_camera_proj(head_camera_features(geometry))
        evidence = torch.stack([
            self.face_proj(face.mean((-2, -1))),
            self.eye_proj(left.mean((-2, -1))) + self.side_embedding[0],
            self.eye_proj(right.mean((-2, -1))) + self.side_embedding[1],
            self.layout_proj(geometry["bbox"]),
            pose,
            self.screen_placeholder.unsqueeze(0).expand(b, -1),
        ], dim=1)
        tokens = torch.cat([evidence, self.query_tokens.unsqueeze(0).expand(b, -1, -1)], dim=1)
        return self.dropout(self.norm(tokens + self.type_embedding.unsqueeze(0)))

    def inject_screen(self, tokens, geometry):
        screen = self.screen_proj(geometry["screen"]) + self.screen_pose_proj(screen_pose_features(geometry))
        mask = torch.zeros(1, 9, 1, dtype=tokens.dtype, device=tokens.device)
        mask[:, 5] = 1.0
        return tokens + screen.unsqueeze(1) * mask


# ---------------------------------------------------------------------------
# Geometry-conditioned spatial heatmap head
# ---------------------------------------------------------------------------
class SpatialGeometryHeatmapHead(nn.Module):
    """64x64 heatmap = visual logits + L_geo global matching + local interaction."""

    def __init__(self, face_dim, eye_dim, in_dim, size=(64, 64), hidden_dim=128,
                 pool_size=(8, 8), geometry_logit_weight=0.5, dropout=0.1):
        super().__init__()
        self.size = tuple(size)
        self.pool_size = tuple(pool_size)
        self.geometry_logit_weight = float(geometry_logit_weight)
        self.register_buffer("grid", screen_grid(self.size), persistent=False)

        self.map_encoder = nn.Sequential(
            nn.Conv2d(face_dim + 2 * eye_dim, hidden_dim, 1, bias=False), nn.GroupNorm(8, hidden_dim), nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False), nn.GroupNorm(8, hidden_dim), nn.GELU(),
            nn.Dropout2d(dropout),
        )
        self.visual_logits = nn.Conv2d(hidden_dim, 1, 1)

        self.candidate_encoder = nn.Sequential(nn.Linear(10, hidden_dim), nn.GELU(),
                                               nn.Linear(hidden_dim, hidden_dim))
        self.global_encoder = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.GELU())
        scorer = lambda: nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(),
                                       nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
                                       nn.Linear(hidden_dim // 2, 1))
        self.geometry_scorer = scorer()
        self.interaction_scorer = scorer()

    def _visual_features(self, face, left, right):
        maps = [F.adaptive_avg_pool2d(m, self.pool_size) for m in (face, left, right)]
        fused = self.map_encoder(torch.cat(maps, dim=1))
        return F.interpolate(fused, size=self.size, mode="bilinear", align_corners=False)

    def forward(self, feature, geometry, feature_maps):
        # g_i: per-candidate geometric descriptor; c_i: encoded candidate token.
        g_i, directions = candidate_geometry(geometry, self.grid)
        c_i = self.candidate_encoder(g_i)
        # z_g: global visual embedding (distinct from the geometric descriptor g_i).
        z_g = self.global_encoder(feature)

        visual_features = self._visual_features(*feature_maps)
        visual_logits = self.visual_logits(visual_features).flatten(1)

        # L_geo: global geometry-conditioned matching [c_i; z_g; c_i * z_g].
        # This is a matching score, not a standalone geometric prior.
        z_g_expanded = z_g[:, None].expand(-1, c_i.shape[1], -1)
        l_geo = self.geometry_scorer(torch.cat((c_i, z_g_expanded, c_i * z_g_expanded), dim=-1)).squeeze(-1)

        # Local interaction m_i^l = [c_i; v_i; c_i * v_i], v_i = per-cell visual token.
        v_i = visual_features.flatten(2).transpose(1, 2)
        local = self.interaction_scorer(torch.cat((c_i, v_i, c_i * v_i), dim=-1)).squeeze(-1)

        logits = visual_logits + self.geometry_logit_weight * l_geo + local
        prob = logits.softmax(-1).reshape(feature.shape[0], 1, *self.size)
        return {
            "heatmap_logits": logits.reshape(feature.shape[0], 1, *self.size),
            "heatmap_prob": prob,
            "candidate_directions": directions,
            "p_heatmap": soft_argmax_2d(prob),
        }


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class SEPADSGaze(nn.Module):
    def __init__(self, base_channels=32, token_dim=128, hidden_dim=256, heatmap_size=(64, 64),
                 head_dim=128, pool_size=(8, 8), geometry_logit_weight=0.5, dropout=0.1):
        super().__init__()
        self.face_branch = FaceDSConvBranch(base_channels)
        self.eye_branch = EyeDSConvBranch(base_channels)
        self.initializer = TokenInitializer(self.face_branch.interaction_channels[0],
                                            self.eye_branch.interaction_channels[0], token_dim, dropout)
        self.blocks = nn.ModuleList([
            InteractionBlock(f, e, token_dim, 4, 4.0, dropout)
            for f, e in zip(self.face_branch.interaction_channels, self.eye_branch.interaction_channels)
        ])
        self.face_out = nn.Linear(self.face_branch.out_channels, token_dim)
        self.eye_out = nn.Linear(self.eye_branch.out_channels, token_dim)
        self.out_side = nn.Parameter(torch.randn(2, token_dim) * 0.02)
        self.local_fusion = nn.Sequential(nn.LayerNorm(token_dim * 3), nn.Linear(token_dim * 3, token_dim),
                                          nn.GELU(), nn.Dropout(dropout))
        self.direct_norm = nn.LayerNorm(token_dim)
        self.fusion = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, hidden_dim), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.head = SpatialGeometryHeatmapHead(self.face_branch.out_channels, self.eye_branch.out_channels,
                                               hidden_dim, heatmap_size, head_dim, pool_size,
                                               geometry_logit_weight, dropout)

    def forward(self, batch):
        face = self.face_branch.forward_stem(batch["image"]["face"])
        left = self.eye_branch.forward_stem(batch["image"]["left"])
        right = self.eye_branch.forward_stem(batch["image"]["right"])
        geometry = batch["geometry"]
        tokens = None
        for stage in range(3):
            face = self.face_branch.forward_interaction_stage(face, stage)
            left = self.eye_branch.forward_interaction_stage(left, stage)
            right = self.eye_branch.forward_interaction_stage(right, stage)
            if tokens is None:
                tokens = self.initializer(face, left, right, geometry)
            if stage == 2:
                tokens = self.initializer.inject_screen(tokens, geometry)
            face, left, right, tokens = self.blocks[stage](face, left, right, tokens)
        face_map, face_vec = self.face_branch.forward_tail(face)
        left_map, left_vec = self.eye_branch.forward_tail(left)
        right_map, right_vec = self.eye_branch.forward_tail(right)
        local = self.local_fusion(torch.cat([
            self.face_out(face_vec),
            self.eye_out(left_vec) + self.out_side[0],
            self.eye_out(right_vec) + self.out_side[1],
        ], dim=-1))
        fused = self.fusion(self.direct_norm(tokens[:, 6] + local))
        outputs = self.head(fused, geometry, (face_map, left_map, right_map))
        outputs["p_final"] = outputs["p_heatmap"]
        return outputs


# ---------------------------------------------------------------------------
# Loss: L = lambda_p L_point + lambda_h L_heatmap
# ---------------------------------------------------------------------------
class GeometryHeatmapLoss(nn.Module):
    def __init__(self, lambda_p=1.0, lambda_h=1.0, sigma_deg=1.0):
        super().__init__()
        self.lambda_p = float(lambda_p)
        self.lambda_h = float(lambda_h)
        self.sigma_deg = float(sigma_deg)

    @torch.no_grad()
    def angular_target(self, directions, target_mm, geometry):
        truth = target_direction(target_mm, geometry)[:, None]
        d = directions.float()
        cosine = (d * truth).sum(-1).clamp(-1, 1)
        sine = torch.cross(d, truth.expand_as(d), dim=-1).norm(dim=-1)
        angle = torch.atan2(sine, cosine)
        return (-0.5 * (angle / math.radians(self.sigma_deg)).square()).softmax(-1)

    def forward(self, outputs, batch):
        target_mm = batch["target"]["screen_xy_mm"].float()
        pred_mm = normalized_to_screen_mm(outputs["p_final"], batch["geometry"])
        error_cm = (pred_mm - target_mm) / 10.0
        l_point = (torch.sqrt(error_cm.square().sum(-1) + 1e-6) - 1e-3).mean()
        target = self.angular_target(outputs["candidate_directions"], target_mm, batch["geometry"])
        log_prob = outputs["heatmap_logits"].float().flatten(1).log_softmax(-1)
        l_heatmap = F.kl_div(log_prob, target, reduction="batchmean")
        total = self.lambda_p * l_point + self.lambda_h * l_heatmap
        return total, {"loss": total.item(), "loss_point": l_point.item(), "loss_heatmap": l_heatmap.item()}
