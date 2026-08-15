# Copyright (c) 2026 MorphGS Authors.
# Licensed under the MIT License.

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import time
import torch
from PIL import Image
import torch.nn.functional as F
import sys
import cv2
import numpy as np


current_dir = os.path.dirname(os.path.abspath(__file__))
geo_aware_path = os.path.join(os.path.dirname(current_dir), "extlibs", "GeoAware")

if geo_aware_path not in sys.path:
    sys.path.append(geo_aware_path)
    
from extlibs.GeoAware.utils.utils_correspondence import resize as geoaware_resize
from extlibs.GeoAware.model_utils.extractor_sd import load_model as geoaware_load_model, process_features_and_mask as geoaware_process_features_and_mask
from extlibs.GeoAware.model_utils.extractor_dino import ViTExtractor as GeoAwareViTExtractor
from extlibs.GeoAware.model_utils.projection_network import AggregationNetwork
from extlibs.GeoAware.preprocess_map import set_seed

from utils.general_utils import PILtoTorch
from utils.render_utils import project_points_3d_to_2d


def _move_feature_dict(features, device):
    return {k: v.to(device=device, non_blocking=True) for k, v in features.items()}


def get_processed_features(sd_model, sd_aug, aggre_net, extractor_vit, num_patches, img=None, img_path=None, resolution=None):
    
    if img_path is not None:
        feature_base = img_path.replace('JPEGImages', 'features').replace('.jpg', '')
        sd_path = f"{feature_base}_sd.pt"
        dino_path = f"{feature_base}_dino.pt"

    # extract stable diffusion features
    if img_path is not None and os.path.exists(sd_path):
        features_sd = torch.load(sd_path)
        for k in features_sd:
            features_sd[k] = features_sd[k].to('cuda')
    else:
        if img is None: img = Image.open(img_path).convert('RGB')
        img_sd_input = geoaware_resize(img, target_res=num_patches*16, resize=True, to_pil=True)
        features_sd = geoaware_process_features_and_mask(sd_model, sd_aug, img_sd_input, mask=False, raw=True)
        del features_sd['s2']
        features_sd = _move_feature_dict(features_sd, 'cpu')
        del img_sd_input
        torch.cuda.empty_cache()

    # extract dinov2 features
    if img_path is not None and os.path.exists(dino_path):
        features_dino = torch.load(dino_path)
    else:
        if img is None: img = Image.open(img_path).convert('RGB')
        img_dino_input = geoaware_resize(img, target_res=num_patches*14, resize=True, to_pil=True)
        img_batch = extractor_vit.preprocess_pil(img_dino_input)
        features_dino = extractor_vit.extract_descriptors(img_batch.cuda(), layer=11, facet='token').permute(0, 1, 3, 2).reshape(1, -1, num_patches, num_patches)
        del img_batch, img_dino_input
        torch.cuda.empty_cache()

    aggre_device = next(aggre_net.bottleneck_layers[0].parameters()).device
    features_sd = _move_feature_dict(features_sd, aggre_device)
    features_dino = features_dino.to(device=aggre_device, non_blocking=True)

    desc_gathered = torch.cat([
            features_sd['s3'],
            F.interpolate(features_sd['s4'], size=(num_patches, num_patches), mode='bilinear', align_corners=False),
            F.interpolate(features_sd['s5'], size=(num_patches, num_patches), mode='bilinear', align_corners=False),
            features_dino
        ], dim=1)
    desc_gathered = desc_gathered.to(device=aggre_device, non_blocking=True)
    
    desc = aggre_net(desc_gathered) # 1, 768, 60, 60
    # normalize the descriptors
    norms_desc = torch.linalg.norm(desc, dim=1, keepdim=True)
    desc = desc / (norms_desc + 1e-8)
    return desc


# Globally cached aggregation-network weights
cached_weights = None
def load_cached_weights(weights_path):
    global cached_weights
    if cached_weights is None:
        cached_weights = torch.load(weights_path, map_location='cuda')  # load directly onto GPU
    return cached_weights

def set_feature_extraction(num_patches=60, weights_path=None):
    set_seed(42)
    aggre_net = AggregationNetwork(feature_dims=[640,1280,1280,768], projection_dim=768, device='cuda')

    if weights_path is None:
        current_file_directory = os.path.dirname(os.path.abspath(__file__))
        ws_directory = os.path.dirname(current_file_directory)
        weights_path = f'{ws_directory}/extlibs/GeoAware/results_spair/best_856.PTH'

    weights = load_cached_weights(weights_path)
    aggre_net.load_pretrained_weights(weights)
    aggre_net = aggre_net.to('cuda')
    aggre_net.eval()
    
    torch.backends.cuda.cufft_plan_cache[0].max_size = 0

    sd_model, sd_aug = geoaware_load_model(diffusion_ver='v1-5', image_size=num_patches*16, num_timesteps=50, block_indices=[2,5,8,11])
    extractor_vit = GeoAwareViTExtractor('dinov2_vitb14', stride=14, device='cuda')

    return sd_model, sd_aug, extractor_vit, aggre_net, num_patches

def extract_feature(img_dir, feat_dir, sd_model, sd_aug, aggre_net, extractor_vit, num_patches, raw_feat_dir=None):
    with torch.no_grad():
        for fname in sorted(os.listdir(img_dir)):
            if fname.endswith('.png'):
                print(f"Extracting features for image: {fname}")

                render_img_path = os.path.join(img_dir, fname)
                render_img = Image.open(render_img_path).convert('RGB')
                render_feat = get_processed_features(sd_model, sd_aug, aggre_net, extractor_vit, num_patches, img=render_img)

                feat_path = os.path.join(feat_dir, fname.replace('.png', '_feat.pt'))
                torch.save(render_feat, feat_path)
                torch.cuda.empty_cache()

    print("✅ Feature extraction and correspondence extraction completed.")


def _normalize_vis_map(arr):
    arr = np.asarray(arr, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.uint8)
    vals = arr[finite]
    lo = float(vals.min())
    hi = float(vals.max())
    if hi - lo < 1e-8:
        out = np.zeros_like(arr, dtype=np.float32)
        out[finite] = 1.0
    else:
        out = np.zeros_like(arr, dtype=np.float32)
        out[finite] = (arr[finite] - lo) / (hi - lo)
    return (out * 255.0).clip(0, 255).astype(np.uint8)


def _save_mapping_debug_frame(debug_dir, frame_idx, src_mask, src_feat_map, pseudo_gt, conf):
    os.makedirs(debug_dir, exist_ok=True)
    src_mask_np = src_mask.detach().cpu().numpy().astype(np.uint8) * 255
    feat_energy = torch.linalg.norm(src_feat_map.detach(), dim=0).cpu().numpy()
    feat_energy_u8 = _normalize_vis_map(feat_energy)
    pseudo_gt_np = pseudo_gt.detach().cpu().numpy()
    pseudo_gt_occ = (pseudo_gt_np >= 0).astype(np.uint8) * 255
    conf_np = conf.detach().cpu().numpy()
    conf_u8 = _normalize_vis_map(conf_np)

    cv2.imwrite(os.path.join(debug_dir, f"{frame_idx:04d}_mask.png"), src_mask_np)
    cv2.imwrite(os.path.join(debug_dir, f"{frame_idx:04d}_feat_energy.png"), feat_energy_u8)
    cv2.imwrite(os.path.join(debug_dir, f"{frame_idx:04d}_pseudo_occ.png"), pseudo_gt_occ)
    cv2.imwrite(os.path.join(debug_dir, f"{frame_idx:04d}_conf.png"), conf_u8)

    overlay = np.zeros((src_mask_np.shape[0], src_mask_np.shape[1], 3), dtype=np.uint8)
    overlay[..., 1] = src_mask_np
    overlay[..., 2] = pseudo_gt_occ
    cv2.imwrite(os.path.join(debug_dir, f"{frame_idx:04d}_mask_vs_pseudo.png"), overlay)


def get_tgt_mapping(proj_points_batch, visibility_mask_batch, H, W, fg_mask):
    vtx2px = proj_points_batch.permute(1, 0, 2)
    for view_idx in range(proj_points_batch.shape[0]):
        if visibility_mask_batch is None:
            break
        mask = visibility_mask_batch[view_idx]
        coords = vtx2px[:, view_idx, :]
        coords[mask == 0] = -1
        vtx2px[:, view_idx, :] = coords
    vtx2px = vtx2px.long()

    _, NR, _ = vtx2px.shape
    device = vtx2px.device
    px2vtx = -torch.ones((NR, H, W), dtype=torch.long, device=device)
    fill_iters = 5
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for rendered in range(NR):
        xs = vtx2px[:, rendered, 0]
        ys = vtx2px[:, rendered, 1]
        xs = xs.clamp(0, W - 1)
        ys = ys.clamp(0, H - 1)
        valid = ((xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)) & (fg_mask[rendered, ys, xs] > 0)
        vs = torch.nonzero(valid, as_tuple=False).squeeze(1)
        px2vtx[rendered, ys[vs], xs[vs]] = vs

        mask_unmapped = fg_mask[rendered] & (px2vtx[rendered] == -1)
        for _ in range(fill_iters):
            updated = False
            for dx, dy in neighbors:
                shifted = torch.roll(px2vtx[rendered], shifts=(dy, dx), dims=(0, 1))
                m = mask_unmapped & (shifted != -1)
                if m.any():
                    px2vtx[rendered][m] = shifted[m]
                    updated = True
            if not updated:
                break
            mask_unmapped = fg_mask[rendered] & (px2vtx[rendered] == -1)

    return vtx2px, px2vtx


def get_src2tgt_mapping(
    src_feats_batch,
    src_fg_masks,
    tgt_feats_batch,
    tgt_masks,
    px_to_vtx,
    out_dir,
    temp=0.07,
    src_chunk_size=2048,
    work_device=None,
    debug_dir=None,
    debug_frame_indices=None,
    resolution=None,
):
    if isinstance(src_feats_batch, (list, tuple)):
        NF = len(src_feats_batch)
        if NF == 0:
            raise RuntimeError("src_feats_batch path list is empty.")
    else:
        NF, _, _, _ = src_feats_batch.shape
    if isinstance(tgt_feats_batch, (list, tuple)):
        NV = len(tgt_feats_batch)
        if NV == 0:
            raise RuntimeError("tgt_feats_batch path list is empty.")
    else:
        NV, _, _, _ = tgt_feats_batch.shape

    if isinstance(src_fg_masks, (list, tuple)):
        if len(src_fg_masks) != NF:
            raise RuntimeError("src_fg_masks path list length does not match source feature count.")
        if resolution is not None:
            H, W = int(resolution[0]), int(resolution[1])
        else:
            first_mask = np.array(Image.open(src_fg_masks[0]).convert("L"))
            H, W = first_mask.shape[:2]
    else:
        NF, H, W = src_fg_masks.shape

    device = work_device if work_device is not None else px_to_vtx.device
    debug_frame_indices = set(debug_frame_indices or [])
    os.makedirs(out_dir, exist_ok=True)

    tgt_feats_loaded = None
    if isinstance(tgt_feats_batch, (list, tuple)):
        print(f"[Mapping] Loading {NV} target feature maps once...", flush=True)
        load_start = time.time()
        tgt_feats_loaded = [torch.load(path, map_location="cpu") for path in tgt_feats_batch]
        print(f"[Mapping] Loaded target feature maps in {time.time() - load_start:.1f}s", flush=True)

    existing = sum(1 for n in range(NF) if os.path.exists(os.path.join(out_dir, f"{n:04d}.pt")))
    if existing:
        print(f"[Mapping] Reusing {existing}/{NF} existing source-to-target maps in {out_dir}", flush=True)

    progress_every = max(1, int(os.environ.get("MORPHGS_MAPPING_PROGRESS_EVERY", "25")))
    progress_start = time.time()

    for n in range(NF):
        mapping_path = os.path.join(out_dir, f"{n:04d}.pt")
        if os.path.exists(mapping_path):
            if (n + 1) % progress_every == 0 or n + 1 == NF:
                elapsed = time.time() - progress_start
                print(f"[Mapping] {n + 1}/{NF} frames checked ({elapsed:.1f}s)", flush=True)
            continue

        if isinstance(src_fg_masks, (list, tuple)):
            src_mask_n = PILtoTorch(Image.open(src_fg_masks[n]).convert("L"), (H, W)).squeeze(0)
            src_mask_n = (src_mask_n > 0).to(device=device)
        else:
            src_mask_n = src_fg_masks[n].to(device=device)
        ys, xs = (src_mask_n > 0).nonzero(as_tuple=True)

        P_src = ys.numel()
        if P_src == 0:
            pseudo_gt = torch.full((H, W), -1, dtype=torch.long, device=device)
            conf_dtype = torch.float32 if isinstance(tgt_feats_batch, (list, tuple)) else tgt_feats_batch.dtype
            conf = torch.zeros((H, W), device=device, dtype=conf_dtype)
            torch.save({'pseudo_gt': pseudo_gt, 'conf': conf}, mapping_path)
            continue

        src_feat_n = torch.load(src_feats_batch[n], map_location="cpu") if isinstance(src_feats_batch, (list, tuple)) else src_feats_batch[n:n + 1]
        best_dtype = src_feat_n.dtype if torch.is_tensor(src_feat_n) else torch.float32
        best_conf = torch.full((P_src,), -float('inf'), device=device, dtype=best_dtype)
        best_vtx = torch.full((P_src,), -1, dtype=torch.long, device=device)
        vf_n = F.normalize(src_feat_n.to(device=device, non_blocking=True), dim=1)
        vf_n = F.interpolate(vf_n, size=(H, W), mode='bilinear', align_corners=True).squeeze(0)
        v_feats = vf_n[:, ys, xs].permute(1, 0)

        for i in range(NV):
            tgt_mask_i = tgt_masks[i].to(device=device)
            r_ys, r_xs = (tgt_mask_i > 0).nonzero(as_tuple=True)
            Ri = r_ys.numel()
            if Ri == 0:
                continue

            tgt_feat_i = tgt_feats_loaded[i] if isinstance(tgt_feats_batch, (list, tuple)) else tgt_feats_batch[i:i + 1]
            rf_i = F.normalize(tgt_feat_i.to(device=device, non_blocking=True), dim=1)
            rf_i = F.interpolate(rf_i, size=(H, W), mode='bilinear', align_corners=True).squeeze(0)

            r_feats = rf_i[:, r_ys, r_xs].permute(1, 0)
            vtx_idx = px_to_vtx[i, r_ys, r_xs].reshape(Ri)
            valid_render = vtx_idx >= 0
            if not valid_render.any():
                continue
            r_feats = r_feats[valid_render]
            vtx_idx = vtx_idx[valid_render]

            vals_chunks = []
            idxs_chunks = []
            for start in range(0, P_src, src_chunk_size):
                end = min(start + src_chunk_size, P_src)
                sims_chunk = v_feats[start:end] @ r_feats.T
                sims_chunk /= temp
                vals_chunk, idxs_chunk = sims_chunk.max(dim=1)
                vals_chunks.append(vals_chunk)
                idxs_chunks.append(idxs_chunk)

            vals = torch.cat(vals_chunks, dim=0)
            idxs = torch.cat(idxs_chunks, dim=0)
            better = vals > best_conf
            best_conf[better] = vals[better]
            best_vtx[better] = vtx_idx[idxs[better]]

        pseudo_gt = torch.full((H, W), -1, dtype=torch.long, device=device)
        conf = torch.full((H, W), -float('inf'), device=device, dtype=best_conf.dtype)
        pseudo_gt[ys, xs] = best_vtx
        conf[ys, xs] = torch.sigmoid(best_conf)

        torch.save({'pseudo_gt': pseudo_gt, 'conf': conf}, mapping_path)
        if debug_dir is not None and (len(debug_frame_indices) == 0 or n in debug_frame_indices):
            _save_mapping_debug_frame(debug_dir, n, src_mask_n, vf_n, pseudo_gt, conf)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (n + 1) % progress_every == 0 or n + 1 == NF:
            elapsed = time.time() - progress_start
            print(f"[Mapping] {n + 1}/{NF} frames processed ({elapsed:.1f}s)", flush=True)


@torch.no_grad()
def aggregate_features_3d(
    points_3d,
    tgt_feat_batch,
    src_feat_batch,
    camera_params,
    visibility_mask_batch,
    tgt_fg_masks,
    src_fg_masks,
    mapping_dir,
    color_dir=None,
    visualize_path=None,
    resolution=(256, 256),
    mapping_debug_dir=None,
    mapping_debug_frame_indices=None,
):
    points_2d_batch = project_points_3d_to_2d(points_3d, resolution, camera_params)
    _, px_to_vtx = get_tgt_mapping(points_2d_batch, visibility_mask_batch, resolution[0], resolution[1], tgt_fg_masks)
    work_device = points_3d.device
    get_src2tgt_mapping(
        src_feat_batch,
        src_fg_masks,
        tgt_feat_batch,
        tgt_fg_masks,
        px_to_vtx,
        mapping_dir,
        work_device=work_device,
        debug_dir=mapping_debug_dir,
        debug_frame_indices=mapping_debug_frame_indices,
        resolution=resolution,
    )

    image_height, image_width = resolution
    points_2d_batch[:, :, 0] = 2.0 * (points_2d_batch[:, :, 0] / image_width) - 1.0
    points_2d_batch[:, :, 1] = 2.0 * (points_2d_batch[:, :, 1] / image_height) - 1.0

    feats_sum = None
    feats_count = None
    num_tgt_views = len(tgt_feat_batch) if isinstance(tgt_feat_batch, (list, tuple)) else tgt_feat_batch.shape[0]
    for b in range(num_tgt_views):
        tgt_feat_b = torch.load(tgt_feat_batch[b], map_location="cpu") if isinstance(tgt_feat_batch, (list, tuple)) else tgt_feat_batch[b:b + 1]
        matching_feat_b = F.interpolate(
            tgt_feat_b.to(device=work_device, non_blocking=True),
            size=(image_height, image_width),
            mode='bilinear',
            align_corners=False,
        )
        points_2d_grid_b = points_2d_batch[b:b + 1].unsqueeze(2).to(dtype=matching_feat_b.dtype)
        feats_3d_b = F.grid_sample(
            matching_feat_b,
            points_2d_grid_b,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(-1).transpose(0, 1)

        if visibility_mask_batch is not None:
            vis_b = visibility_mask_batch[b].unsqueeze(-1).to(device=feats_3d_b.device, dtype=feats_3d_b.dtype)
        else:
            vis_b = torch.ones(feats_3d_b.shape[0], 1, device=feats_3d_b.device, dtype=feats_3d_b.dtype)

        if feats_sum is None:
            feats_sum = feats_3d_b * vis_b
            feats_count = vis_b
        else:
            feats_sum = feats_sum + feats_3d_b * vis_b
            feats_count = feats_count + vis_b

    return feats_sum / (feats_count + 1e-8)



if __name__ == '__main__':
    img_path = 'data/DeformingThings4D/animals/bear3EP_Agression/screenshots/00001.jpg'
    img = Image.open(img_path).convert('RGB')

    num_patches = 60
    sd_model, sd_aug, extractor_vit, aggre_net, num_patches = set_feature_extraction()
    feat = get_processed_features(sd_model, sd_aug, aggre_net, extractor_vit, num_patches, img=img, img_path=img_path)
            
    print(feat.shape)
