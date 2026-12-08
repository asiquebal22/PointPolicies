"""Rebuilt compact conditional forecaster; not official/pretrained PointWAM.

Initial point, RGB-patch and frozen-language features share spatial attention.
Temporal queries attend to that memory and to other requested future times.
Object/gripper heads forecast motion. Context/surface geometry conditions shared
attention but its output XYZ is fixed exactly at the saved initial coordinates.
"""
import math
import torch
from torch import nn


def fourier(x, bands=6):
    frequencies = 2.0 ** torch.arange(bands, device=x.device, dtype=x.dtype)
    phase = x.unsqueeze(-1) * frequencies * math.pi
    return torch.cat((x, phase.sin().flatten(-2), phase.cos().flatten(-2)), dim=-1)


class JointForecaster(nn.Module):
    def __init__(self, settings, text_dim, role_scales):
        super().__init__()
        if len(role_scales) != 4:
            raise ValueError('The static-context experiment retains all four semantic roles')
        w, h = settings["width"], settings["heads"]
        if w % h: raise ValueError("Model width must be divisible by heads")
        self.settings = dict(settings); self.text_dim = text_dim
        self.register_buffer("role_scales", torch.as_tensor(role_scales, dtype=torch.float32))
        # xyz Fourier (39), entity-relative xyz (3), RGB (3), RGB validity (1).
        self.point = nn.Sequential(nn.Linear(46, w), nn.GELU(), nn.Linear(w, w))
        self.role = nn.Embedding(len(role_scales), w)
        self.patch = nn.Conv2d(3, w, settings["patch_size"], stride=settings["patch_size"])
        self.image_position = nn.Linear(26, w)
        self.text = nn.Linear(text_dim, w)
        self.kind = nn.Embedding(3, w)
        encoder = nn.TransformerEncoderLayer(w, h, 4*w, settings["dropout"],
                                             batch_first=True, norm_first=True, activation="gelu")
        self.spatial = nn.TransformerEncoder(encoder, settings["spatial_layers"], norm=nn.LayerNorm(w))
        self.time = nn.Sequential(nn.Linear(13, w), nn.GELU(), nn.Linear(w, w))
        decoder = nn.TransformerDecoderLayer(w, h, 4*w, settings["dropout"],
                                             batch_first=True, norm_first=True, activation="gelu")
        self.temporal = nn.TransformerDecoder(decoder, settings["temporal_layers"], norm=nn.LayerNorm(w))
        self.fusion = nn.Sequential(nn.Linear(2*w, w), nn.GELU(), nn.LayerNorm(w))
        self.heads = nn.ModuleList(nn.Linear(w, 4) for _ in role_scales)
        for head in self.heads:
            nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
        # Retain old parameter keys for explicit weight initialization, but never
        # optimize or execute context/surface heads in this experiment.
        for head in self.heads[2:]:
            head.requires_grad_(False)

    def forward(self, inputs):
        xyz, mask = inputs["initial_xyz"], inputs["point_mask"]
        roles, entities = inputs["roles"], inputs["entity_ids"]
        # No learned global point/episode IDs: arbitrary IDs cannot memorize examples.
        grip = mask & (roles == 1)
        center = (xyz * grip[..., None]).sum(1) / grip.sum(1, keepdim=True).clamp_min(1)
        local = xyz - center[:, None]
        same = ((entities[:, :, None] == entities[:, None, :]) & mask[:, None, :] & mask[:, :, None])
        entity_center = torch.bmm(same.to(xyz.dtype), xyz) / same.sum(-1, keepdim=True).clamp_min(1)
        features = torch.cat((fourier(local), xyz-entity_center, inputs["initial_rgb"],
                              inputs["initial_rgb_valid"].float()[..., None]), -1)
        points = self.point(features) + self.role(roles) + self.kind.weight[0]
        image = self.patch(inputs["image"])
        _, _, ih, iw = image.shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, ih, device=xyz.device),
                                torch.linspace(-1, 1, iw, device=xyz.device), indexing="ij")
        position = self.image_position(fourier(torch.stack((xx, yy), -1).reshape(-1, 2)))
        image = image.flatten(2).transpose(1, 2) + position + self.kind.weight[1]
        language = self.text(inputs["text_features"])[:, None] + self.kind.weight[2]
        tokens = torch.cat((points, image, language), 1)
        padding = torch.cat((~mask, torch.zeros(xyz.shape[0], image.shape[1]+1,
                                               dtype=torch.bool, device=xyz.device)), 1)
        memory = self.spatial(tokens, src_key_padding_mask=padding)
        queries = self.time(fourier(inputs["times_s"][..., None]))
        time_context = self.temporal(queries, memory, tgt_key_padding_mask=~inputs["time_mask"],
                                     memory_key_padding_mask=padding)
        p = memory[:, :xyz.shape[1]][:, None].expand(-1, queries.shape[1], -1, -1)
        t = time_context[:, :, None].expand(-1, -1, xyz.shape[1], -1)
        fused = self.fusion(torch.cat((p, t), -1))
        outputs = torch.stack([head(fused) if role < 2 else fused.new_zeros((*fused.shape[:-1], 4))
                               for role, head in enumerate(self.heads)], -2)
        select = roles[:, None, :, None, None].expand(-1, queries.shape[1], -1, 1, 4)
        output = outputs.gather(-2, select).squeeze(-2)
        # Exact zero displacement at t=0, without clipping long-horizon motion.
        gain = -torch.expm1(-inputs["times_s"].clamp_min(0))[:, :, None, None]
        dynamic = (roles < 2)[:, None, :, None]
        displacement = torch.where(dynamic,
            output[..., :3] * self.role_scales[roles][:, None, :, None] * gain,
            torch.zeros_like(output[..., :3]))
        # No future visibility assumption follows from static geometry. A zero
        # static logit denotes an unsupervised 0.5 probability, not visibility.
        logits = torch.where(dynamic.squeeze(-1), output[..., 3], torch.zeros_like(output[..., 3]))
        return {"xyz_m": xyz[:, None] + displacement, "visibility_logits": logits}
