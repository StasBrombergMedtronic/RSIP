"""
Run BV / Pleura / Lesion visualizations for every common case ID found in
GT_DIR and PRED_DIR (Tunning data layout).

Reuses the visualization functions from C:\\git\\git\\Scripts_Bar\\RSIP_BM.

Per case, the combined GT volume `correctred_annotation.{nii.gz|vtk}` is
decoded into per-task temp files:
    * BV mask     : (gt % 128) == 1
    * Pleura mask : gt > 127
    * Lesion vol  : (gt % 128) where >=3 else 0   (labels 3..127)

The prediction `seg.npy` is in RSIP format (`pred_is_rsip=True`), so each
viz module decodes content via `seg % 128` and pleura via `seg > 127`.
"""

import json
import os
import sys
import tempfile
from datetime import datetime
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from tqdm import tqdm

# --- import the existing visualization modules from RSIP_BM --------------
RSIP_BM_ROOT = r"C:\git\git\Scripts_Bar\RSIP_BM"
for sub in ("blood_vessel_segmentation_local", "pleura_detection_local",
            "lesion_detection_local"):
    sys.path.insert(0, os.path.join(RSIP_BM_ROOT, sub, "benchmark"))

import importlib.util


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bv_viz = _load_module(
    "bv_viz",
    os.path.join(RSIP_BM_ROOT, "blood_vessel_segmentation_local", "benchmark",
                 "visualize_comparison.py"))
pleura_viz = _load_module(
    "pleura_viz",
    os.path.join(RSIP_BM_ROOT, "pleura_detection_local", "benchmark",
                 "visualize_comparison.py"))
lesion_viz = _load_module(
    "lesion_viz",
    os.path.join(RSIP_BM_ROOT, "lesion_detection_local", "benchmark",
                 "visualize_comparison.py"))

# Reuse VTK loader from the benchmark runner so we get correct dtype handling.
from rsip.benchmarks.benchmarks.run_all_benchmarks import _load_vtk_volume_any_dtype
from evo.pleura_detection.mediastinum_zone import MediastinumZoneBuilder
from evo.pleura_detection.benchmark.pleura_det_eval_params import PleuraDetEvalParams

# Pleura / mediastinum zone config — same JSON used by the benchmark runner.
_PLEURA_CFG_PATH = (
    Path(__file__).resolve().parents[1]
    / "pleura_detection" / "benchmark" / "pleura_det_eval_cfg.json"
)
with open(_PLEURA_CFG_PATH, "r", encoding="utf-8") as _f:
    PLEURA_PARAMS = PleuraDetEvalParams(**json.load(_f))


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------

def _find_combined_gt(gt_case_dir: str, basename: str = "correctred_annotation") -> str:
    for ext in (".nii.gz", ".nii", ".vtk"):
        p = os.path.join(gt_case_dir, basename + ext)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"No GT '{basename}.(nii.gz|nii|vtk)' under {gt_case_dir}")


def _load_combined_gt(path: str) -> np.ndarray:
    if path.lower().endswith(".vtk"):
        return _load_vtk_volume_any_dtype(path)
    return np.asanyarray(nib.load(path).dataobj)


def _common_case_ids(gt_dir: str, pred_dir: str):
    gt = {f.name for f in os.scandir(gt_dir) if f.is_dir()}
    pr = {f.name for f in os.scandir(pred_dir) if f.is_dir()}
    return sorted(gt & pr, key=lambda x: int(x) if x.isdigit() else x)


def _decode_and_dump(gt_seg: np.ndarray, tmp_dir: str, bv_filter_by_gt_pleura: bool = False):
    """Write per-task GT NPY files and return their paths."""
    os.makedirs(tmp_dir, exist_ok=True)
    content = (gt_seg % 128).astype(np.uint8)

    pleura_bool = (gt_seg > 127)
    bv = (content == 1)
    if bv_filter_by_gt_pleura:
        bv = bv & pleura_bool
    bv = bv.astype(np.uint8)
    pleura = pleura_bool.astype(np.uint8)
    lesion = np.where(content >= 3, content, 0).astype(np.uint8)

    bv_path = os.path.join(tmp_dir, "gt_bv.npy")
    pleura_path = os.path.join(tmp_dir, "gt_pleura.npy")
    lesion_path = os.path.join(tmp_dir, "gt_lesions.npy")
    np.save(bv_path, bv)
    np.save(pleura_path, pleura)
    np.save(lesion_path, lesion)
    return bv_path, pleura_path, lesion_path


def _dump_pred_bv_filtered_by_gt_pleura(pred_seg_npy: str, gt_seg: np.ndarray, tmp_dir: str) -> str:
    """Decode pred (RSIP), keep BV (content==1) intersected with GT pleura, save as plain NPY."""
    os.makedirs(tmp_dir, exist_ok=True)
    pred_seg = np.load(pred_seg_npy, allow_pickle=True)
    if pred_seg.ndim == 0:
        pred_seg = pred_seg.item()
    if isinstance(pred_seg, dict) and 'seg' in pred_seg:
        pred_seg = np.asarray(pred_seg['seg'])
    elif isinstance(pred_seg, np.ndarray) and pred_seg.dtype == object and len(pred_seg) > 0 and isinstance(pred_seg[0], dict):
        pred_seg = np.concatenate([np.asarray(d['seg']) for d in pred_seg], axis=0)
    pred_content = (pred_seg % 128).astype(np.uint8)
    pred_bv = ((pred_content == 1) & (gt_seg > 127)).astype(np.uint8)
    out = os.path.join(tmp_dir, "pred_bv_filtered.npy")
    np.save(out, pred_bv)
    return out


# -------------------------------------------------------------------------
# Mediastinum zone visualizations for Pleura
# -------------------------------------------------------------------------

def _compute_mediastinum_zone(gt_mask: np.ndarray) -> np.ndarray:
    """Build the mediastinum zone from the GT pleura mask using the shared config."""
    builder = MediastinumZoneBuilder(
        max_gap_vox=PLEURA_PARAMS.max_gap_vox,
        horizontal_buffer_vox=PLEURA_PARAMS.horizontal_buffer_vox,
        clean=PLEURA_PARAMS.mediastinum_zone_clean,
        adaptive_mad_multiplier=PLEURA_PARAMS.adaptive_mad_multiplier,
    )
    return builder.process(gt_mask)


def _create_overlay_with_zone(mask_gt, mask_pred, zone, name_gt, name_pred, output_path):
    """Overlay projections with zone shown in green.  Red=GT, Blue=Pred, Green=Zone."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, axis in enumerate([0, 1, 2]):
        proj_gt = np.max(mask_gt, axis=axis).astype(float)
        proj_pred = np.max(mask_pred, axis=axis).astype(float)
        proj_zone = np.max(zone, axis=axis).astype(float)
        overlay = np.zeros((*proj_gt.shape, 3))
        overlay[..., 0] = proj_gt
        overlay[..., 2] = proj_pred
        overlay[..., 1] = np.clip(overlay[..., 1] + proj_zone * 0.5, 0, 1)
        axes[i].imshow(overlay)
        axes[i].set_title(f'axis {axis}  (Red={name_gt}, Blue={name_pred}, Green=Zone)')
    plt.suptitle('Overlay with Mediastinum Zone', fontsize=13)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f'Saved: {output_path}')


def _create_slices_with_zone(mask_gt, mask_pred, zone, name_gt, name_pred, output_path):
    """Slice comparison with zone shown as green contour."""
    z_gt = np.where(np.any(mask_gt, axis=(1, 2)))[0]
    z_pred = np.where(np.any(mask_pred, axis=(1, 2)))[0]
    if len(z_gt) == 0 or len(z_pred) == 0:
        return
    z_min = max(z_gt.min(), z_pred.min())
    z_max = min(z_gt.max(), z_pred.max())
    if z_min >= z_max:
        slices = sorted(set(list(z_gt[::max(1, len(z_gt) // 3)])[:3] +
                            list(z_pred[::max(1, len(z_pred) // 3)])[:3]))[:6]
    else:
        slices = np.linspace(z_min, z_max, 6).astype(int)

    fig, axes = plt.subplots(4, len(slices), figsize=(4 * len(slices), 16))
    for i, z in enumerate(slices):
        if z >= mask_gt.shape[0]:
            continue
        # Row 0 – GT
        axes[0, i].imshow(mask_gt[z], cmap='Reds', vmin=0, vmax=1)
        axes[0, i].set_title(f'{name_gt} Z={z}')
        axes[0, i].axis('off')
        # Row 1 – Pred
        axes[1, i].imshow(mask_pred[z], cmap='Blues', vmin=0, vmax=1)
        axes[1, i].set_title(f'{name_pred} Z={z}')
        axes[1, i].axis('off')
        # Row 2 – Overlay + zone
        overlay = np.zeros((*mask_gt[z].shape, 3))
        overlay[..., 0] = mask_gt[z].astype(float)
        overlay[..., 2] = mask_pred[z].astype(float)
        overlay[..., 1] = np.clip(overlay[..., 1] + zone[z].astype(float) * 0.5, 0, 1)
        axes[2, i].imshow(overlay)
        axes[2, i].set_title(f'Overlay+Zone Z={z}')
        axes[2, i].axis('off')
        # Row 3 – Diff outside zone
        gt_no_zone = mask_gt[z].astype(float) * (~zone[z]).astype(float)
        pred_no_zone = mask_pred[z].astype(float) * (~zone[z]).astype(float)
        diff = gt_no_zone - pred_no_zone
        axes[3, i].imshow(diff, cmap='RdBu_r', vmin=-1, vmax=1)
        axes[3, i].set_title(f'Diff (no zone) Z={z}')
        axes[3, i].axis('off')
    plt.suptitle(f'Slices with Mediastinum Zone  (Red={name_gt}, Blue={name_pred}, Green=Zone)', fontsize=13)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f'Saved: {output_path}')


def _create_3d_diff_with_zone(mask_gt, mask_pred, zone, name_gt, name_pred, output_path,
                              max_points=100000, point_size=2):
    """3D interactive plot: FP/FN + zone surface (semi-transparent green)."""
    fp_mask = ~mask_gt & mask_pred
    fn_mask = mask_gt & ~mask_pred

    fig = go.Figure()

    # Zone surface (green, transparent)
    zone_coords = np.array(np.where(zone)).T
    if len(zone_coords) > max_points:
        step = len(zone_coords) // max_points
        zone_coords = zone_coords[::step]
    if len(zone_coords) > 0:
        fig.add_trace(go.Scatter3d(
            x=zone_coords[:, 2], y=zone_coords[:, 1], z=zone_coords[:, 0],
            mode='markers',
            marker=dict(size=1, color='green', opacity=0.15),
            name=f'Mediastinum Zone ({len(zone_coords):,} pts)',
            hovertemplate='Zone<br>X: %{x}<br>Y: %{y}<br>Z: %{z}<extra></extra>'
        ))

    # FN (red)
    fn_coords = np.array(np.where(fn_mask)).T
    if len(fn_coords) > max_points:
        fn_coords = fn_coords[::len(fn_coords) // max_points]
    if len(fn_coords) > 0:
        fig.add_trace(go.Scatter3d(
            x=fn_coords[:, 2], y=fn_coords[:, 1], z=fn_coords[:, 0],
            mode='markers',
            marker=dict(size=point_size, color='red', opacity=0.6),
            name=f'FN ({len(fn_coords):,} pts)',
            hovertemplate='FN<br>X: %{x}<br>Y: %{y}<br>Z: %{z}<extra></extra>'
        ))

    # FP (blue)
    fp_coords = np.array(np.where(fp_mask)).T
    if len(fp_coords) > max_points:
        fp_coords = fp_coords[::len(fp_coords) // max_points]
    if len(fp_coords) > 0:
        fig.add_trace(go.Scatter3d(
            x=fp_coords[:, 2], y=fp_coords[:, 1], z=fp_coords[:, 0],
            mode='markers',
            marker=dict(size=point_size, color='blue', opacity=0.6),
            name=f'FP ({len(fp_coords):,} pts)',
            hovertemplate='FP<br>X: %{x}<br>Y: %{y}<br>Z: %{z}<extra></extra>'
        ))

    fig.update_layout(
        title=dict(text=f'3D Diff with Mediastinum Zone<br><sup>Red=FN, Blue=FP, Green=Zone</sup>', x=0.5),
        scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z', aspectmode='data'),
        legend=dict(x=0.02, y=0.98),
        margin=dict(l=0, r=0, t=60, b=0),
    )
    fig.write_html(output_path)
    print(f'Saved: {output_path}')


def _create_3d_diff_by_distance_no_zone(mask_gt, mask_pred, zone, name_gt, name_pred, output_path,
                                         max_points=100000, point_size=2):
    """3D distance-coloured diff after removing the mediastinum zone from both masks."""
    gt_filt = mask_gt & ~zone
    pred_filt = mask_pred & ~zone
    fp_mask = ~gt_filt & pred_filt
    fn_mask = gt_filt & ~pred_filt

    if not np.any(fp_mask) and not np.any(fn_mask):
        print("No differences outside zone")
        return

    fig = go.Figure()
    trace_indices = []
    percentiles = {}

    if np.any(fn_mask):
        pred_dt = distance_transform_edt(~pred_filt) if np.any(pred_filt) else None
        fn_coords = np.array(np.where(fn_mask)).T
        fn_dist = pred_dt[fn_mask] if pred_dt is not None else np.ones(len(fn_coords))
        if len(fn_coords) > max_points:
            step = len(fn_coords) // max_points
            fn_coords = fn_coords[::step]
            fn_dist = fn_dist[::step]
        fn_p95, fn_p99, fn_max = float(np.percentile(fn_dist, 95)), float(np.percentile(fn_dist, 99)), float(np.max(fn_dist))
        idx = len(fig.data)
        trace_indices.append(idx)
        percentiles[idx] = {'p95': fn_p95, 'p99': fn_p99, 'max': fn_max}
        fig.add_trace(go.Scatter3d(
            x=fn_coords[:, 2], y=fn_coords[:, 1], z=fn_coords[:, 0], mode='markers',
            marker=dict(size=point_size, color=fn_dist, colorscale='Reds', opacity=0.7,
                        cmin=float(fn_dist.min()), cmax=fn_p95,
                        colorbar=dict(title='FN Dist', x=0.9, len=0.4, y=0.8)),
            name=f'FN no-zone ({len(fn_coords):,} pts, max={fn_max:.1f}, p99={fn_p99:.1f}, p95={fn_p95:.1f})',
            hovertemplate='FN<br>X: %{x}<br>Y: %{y}<br>Z: %{z}<br>Dist: %{marker.color:.1f}<extra></extra>'
        ))

    if np.any(fp_mask):
        gt_dt = distance_transform_edt(~gt_filt) if np.any(gt_filt) else None
        fp_coords = np.array(np.where(fp_mask)).T
        fp_dist = gt_dt[fp_mask] if gt_dt is not None else np.ones(len(fp_coords))
        if len(fp_coords) > max_points:
            step = len(fp_coords) // max_points
            fp_coords = fp_coords[::step]
            fp_dist = fp_dist[::step]
        fp_p95, fp_p99, fp_max = float(np.percentile(fp_dist, 95)), float(np.percentile(fp_dist, 99)), float(np.max(fp_dist))
        idx = len(fig.data)
        trace_indices.append(idx)
        percentiles[idx] = {'p95': fp_p95, 'p99': fp_p99, 'max': fp_max}
        fig.add_trace(go.Scatter3d(
            x=fp_coords[:, 2], y=fp_coords[:, 1], z=fp_coords[:, 0], mode='markers',
            marker=dict(size=point_size, color=fp_dist, colorscale='Blues', opacity=0.7,
                        cmin=float(fp_dist.min()), cmax=fp_p95,
                        colorbar=dict(title='FP Dist', x=1.0, len=0.4, y=0.3)),
            name=f'FP no-zone ({len(fp_coords):,} pts, max={fp_max:.1f}, p99={fp_p99:.1f}, p95={fp_p95:.1f})',
            hovertemplate='FP<br>X: %{x}<br>Y: %{y}<br>Z: %{z}<br>Dist: %{marker.color:.1f}<extra></extra>'
        ))

    buttons = []
    for lbl, key in [('P95', 'p95'), ('P99', 'p99'), ('Max', 'max')]:
        cmax_vals = [percentiles[i][key] for i in trace_indices]
        all_cmax = [None] * len(fig.data)
        for ti, ci in zip(trace_indices, cmax_vals):
            all_cmax[ti] = ci
        buttons.append(dict(args=[{'marker.cmax': all_cmax}], label=lbl, method='restyle'))

    fig.update_layout(
        title=dict(text=f'3D Errors by Distance (No Zone)<br><sup>Red=FN, Blue=FP — Mediastinum excluded</sup>', x=0.5),
        scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z', aspectmode='data'),
        legend=dict(x=0.02, y=0.98),
        margin=dict(l=0, r=0, t=80, b=0),
        updatemenus=[dict(type='buttons', direction='left', buttons=buttons,
                          pad={'r': 10, 't': 10}, showactive=True, x=0.0,
                          xanchor='left', y=1.15, yanchor='top',
                          bgcolor='lightgray', font=dict(size=12), active=0)],
        annotations=[dict(text='Color Scale:', showarrow=False, x=0.0, y=1.20,
                           xref='paper', yref='paper', align='left', font=dict(size=13))]
    )
    fig.write_html(output_path)
    print(f'Saved: {output_path}')


def _create_distance_histograms(mask_gt, mask_pred, zone, name_gt, name_pred, output_path):
    """Side-by-side histograms: FP/FN distances — Full vs Exclude-zone vs Fill-zone vs Zero-in-zone."""
    fp_all = ~mask_gt & mask_pred
    fn_all = mask_gt & ~mask_pred
    # Exclude zone
    gt_excl = mask_gt & ~zone
    pred_excl = mask_pred & ~zone
    fp_excl = ~gt_excl & pred_excl
    fn_excl = gt_excl & ~pred_excl
    # Fill zone
    gt_fill = mask_gt | zone
    pred_fill = mask_pred | zone
    fp_fill = ~gt_fill & pred_fill
    fn_fill = gt_fill & ~pred_fill

    fig, axes = plt.subplots(2, 4, figsize=(26, 10))

    for col, (fp_m, fn_m, gt_m, pred_m, label) in enumerate([
        (fp_all, fn_all, mask_gt, mask_pred, 'Full'),
        (fp_excl, fn_excl, gt_excl, pred_excl, 'Exclude Zone'),
        (fp_fill, fn_fill, gt_fill, pred_fill, 'Fill Zone'),
        (fp_all, fn_all, mask_gt, mask_pred, 'Zero in Zone'),
    ]):
        # FN distances
        if np.any(fn_m) and np.any(pred_m):
            dt = distance_transform_edt(~pred_m)
            fn_d = dt[fn_m]
            if col == 3:  # Zero strategy: zero distances inside zone
                fn_d = fn_d.copy()
                fn_d[zone[fn_m]] = 0.0
            axes[0, col].hist(fn_d, bins=80, color='red', alpha=0.7)
            axes[0, col].set_title(f'FN dist ({label})\nmax={fn_d.max():.1f}, mean={fn_d.mean():.1f}, n={len(fn_d):,}')
        else:
            axes[0, col].set_title(f'FN distances ({label}) — N/A')
        axes[0, col].set_xlabel('Distance (voxels)')

        # FP distances
        if np.any(fp_m) and np.any(gt_m):
            dt = distance_transform_edt(~gt_m)
            fp_d = dt[fp_m]
            if col == 3:  # Zero strategy: zero distances inside zone
                fp_d = fp_d.copy()
                fp_d[zone[fp_m]] = 0.0
            axes[1, col].hist(fp_d, bins=80, color='blue', alpha=0.7)
            axes[1, col].set_title(f'FP dist ({label})\nmax={fp_d.max():.1f}, mean={fp_d.mean():.1f}, n={len(fp_d):,}')
        else:
            axes[1, col].set_title(f'FP distances ({label}) — N/A')
        axes[1, col].set_xlabel('Distance (voxels)')

    plt.suptitle(f'Error Distance Histograms: {name_gt} vs {name_pred}\n'
                 f'Full | Exclude Zone (mask & ~zone) | Fill Zone (mask | zone) | Zero in Zone (dist=0)', fontsize=13)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f'Saved: {output_path}')


def _write_mediastinum_summary(mask_gt, mask_pred, zone, case_id, output_path):
    """Write a text summary comparing Full vs Exclude-zone vs Fill-zone."""
    gt_vox = int(np.sum(mask_gt))
    pred_vox = int(np.sum(mask_pred))
    zone_vox = int(np.sum(zone))
    gt_in_zone = int(np.sum(mask_gt & zone))
    pred_in_zone = int(np.sum(mask_pred & zone))

    # Full
    fp_all = int(np.sum(~mask_gt & mask_pred))
    fn_all = int(np.sum(mask_gt & ~mask_pred))

    # Exclude zone (mask & ~zone)
    gt_excl = mask_gt & ~zone
    pred_excl = mask_pred & ~zone
    fp_excl = int(np.sum(~gt_excl & pred_excl))
    fn_excl = int(np.sum(gt_excl & ~pred_excl))

    # Fill zone (mask | zone)
    gt_fill = mask_gt | zone
    pred_fill = mask_pred | zone
    fp_fill = int(np.sum(~gt_fill & pred_fill))
    fn_fill = int(np.sum(gt_fill & ~pred_fill))

    def _dist_stats(fp_mask, fn_mask, gt_m, pred_m):
        stats = {}
        for name, err_m, ref_m in [('FP', fp_mask, gt_m), ('FN', fn_mask, pred_m)]:
            if np.any(err_m) and np.any(ref_m):
                dt = distance_transform_edt(~ref_m)
                d = dt[err_m]
                stats[name] = {'max': float(d.max()), 'mean': float(d.mean()),
                               'p95': float(np.percentile(d, 95)), 'p99': float(np.percentile(d, 99))}
            else:
                stats[name] = {'max': 'N/A', 'mean': 'N/A', 'p95': 'N/A', 'p99': 'N/A'}
        return stats

    stats_full = _dist_stats(~mask_gt & mask_pred, mask_gt & ~mask_pred, mask_gt, mask_pred)
    stats_excl = _dist_stats(~gt_excl & pred_excl, gt_excl & ~pred_excl, gt_excl, pred_excl)
    stats_fill = _dist_stats(~gt_fill & pred_fill, gt_fill & ~pred_fill, gt_fill, pred_fill)

    # Zero strategy: same FP/FN masks as full, but zero distances inside zone
    def _dist_stats_zeroed(fp_mask, fn_mask, gt_m, pred_m, zone_m):
        stats = {}
        for name, err_m, ref_m in [('FP', fp_mask, gt_m), ('FN', fn_mask, pred_m)]:
            if np.any(err_m) and np.any(ref_m):
                dt = distance_transform_edt(~ref_m)
                d = dt[err_m].copy()
                d[zone_m[err_m]] = 0.0
                stats[name] = {'max': float(d.max()), 'mean': float(d.mean()),
                               'p95': float(np.percentile(d, 95)), 'p99': float(np.percentile(d, 99))}
            else:
                stats[name] = {'max': 'N/A', 'mean': 'N/A', 'p95': 'N/A', 'p99': 'N/A'}
        return stats

    stats_zeroed = _dist_stats_zeroed(~mask_gt & mask_pred, mask_gt & ~mask_pred, mask_gt, mask_pred, zone)

    def _fmt(s):
        return f"max={s['max']:.1f}, mean={s['mean']:.1f}, p95={s['p95']:.1f}, p99={s['p99']:.1f}" if isinstance(s['max'], float) else 'N/A'

    lines = [
        f"Mediastinum Zone Summary — Case {case_id}",
        f"{'='*70}",
        f"Zone voxels        : {zone_vox:,}",
        f"GT voxels          : {gt_vox:,}   (in zone: {gt_in_zone:,})",
        f"Pred voxels        : {pred_vox:,}   (in zone: {pred_in_zone:,})",
        f"",
        f"{'Strategy':<20} {'FP':>10} {'FN':>10}   {'FP distances':>45}   {'FN distances':>45}",
        f"{'-'*150}",
        f"{'Full':<20} {fp_all:>10,} {fn_all:>10,}   {_fmt(stats_full['FP']):>45}   {_fmt(stats_full['FN']):>45}",
        f"{'Exclude (& ~zone)':<20} {fp_excl:>10,} {fn_excl:>10,}   {_fmt(stats_excl['FP']):>45}   {_fmt(stats_excl['FN']):>45}",
        f"{'Fill (| zone)':<20} {fp_fill:>10,} {fn_fill:>10,}   {_fmt(stats_fill['FP']):>45}   {_fmt(stats_fill['FN']):>45}",
        f"{'Zero (dist=0 in zone)':<20} {fp_all:>10,} {fn_all:>10,}   {_fmt(stats_zeroed['FP']):>45}   {_fmt(stats_zeroed['FN']):>45}",
        f"",
        f"Zone params: max_gap_vox={PLEURA_PARAMS.max_gap_vox}, "
        f"horizontal_buffer_vox={PLEURA_PARAMS.horizontal_buffer_vox}, "
        f"clean={PLEURA_PARAMS.mediastinum_zone_clean}, adaptive_mad_multiplier={PLEURA_PARAMS.adaptive_mad_multiplier}",
    ]
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'Saved: {output_path}')


def _create_3d_diff_by_distance_zone_filled(mask_gt, mask_pred, zone, name_gt, name_pred, output_path,
                                             max_points=100000, point_size=2):
    """3D distance-coloured diff after FILLING the zone in both masks (zone becomes TP)."""
    gt_fill = mask_gt | zone
    pred_fill = mask_pred | zone
    fp_mask = ~gt_fill & pred_fill
    fn_mask = gt_fill & ~pred_fill

    if not np.any(fp_mask) and not np.any(fn_mask):
        print("No differences outside zone (filled)")
        return

    fig = go.Figure()
    trace_indices = []
    percentiles = {}

    if np.any(fn_mask):
        pred_dt = distance_transform_edt(~pred_fill) if np.any(pred_fill) else None
        fn_coords = np.array(np.where(fn_mask)).T
        fn_dist = pred_dt[fn_mask] if pred_dt is not None else np.ones(len(fn_coords))
        if len(fn_coords) > max_points:
            step = len(fn_coords) // max_points
            fn_coords = fn_coords[::step]
            fn_dist = fn_dist[::step]
        fn_p95, fn_p99, fn_max = float(np.percentile(fn_dist, 95)), float(np.percentile(fn_dist, 99)), float(np.max(fn_dist))
        idx = len(fig.data)
        trace_indices.append(idx)
        percentiles[idx] = {'p95': fn_p95, 'p99': fn_p99, 'max': fn_max}
        fig.add_trace(go.Scatter3d(
            x=fn_coords[:, 2], y=fn_coords[:, 1], z=fn_coords[:, 0], mode='markers',
            marker=dict(size=point_size, color=fn_dist, colorscale='Reds', opacity=0.7,
                        cmin=float(fn_dist.min()), cmax=fn_p95,
                        colorbar=dict(title='FN Dist', x=0.9, len=0.4, y=0.8)),
            name=f'FN zone-filled ({len(fn_coords):,} pts, max={fn_max:.1f}, p99={fn_p99:.1f}, p95={fn_p95:.1f})',
            hovertemplate='FN<br>X: %{x}<br>Y: %{y}<br>Z: %{z}<br>Dist: %{marker.color:.1f}<extra></extra>'
        ))

    if np.any(fp_mask):
        gt_dt = distance_transform_edt(~gt_fill) if np.any(gt_fill) else None
        fp_coords = np.array(np.where(fp_mask)).T
        fp_dist = gt_dt[fp_mask] if gt_dt is not None else np.ones(len(fp_coords))
        if len(fp_coords) > max_points:
            step = len(fp_coords) // max_points
            fp_coords = fp_coords[::step]
            fp_dist = fp_dist[::step]
        fp_p95, fp_p99, fp_max = float(np.percentile(fp_dist, 95)), float(np.percentile(fp_dist, 99)), float(np.max(fp_dist))
        idx = len(fig.data)
        trace_indices.append(idx)
        percentiles[idx] = {'p95': fp_p95, 'p99': fp_p99, 'max': fp_max}
        fig.add_trace(go.Scatter3d(
            x=fp_coords[:, 2], y=fp_coords[:, 1], z=fp_coords[:, 0], mode='markers',
            marker=dict(size=point_size, color=fp_dist, colorscale='Blues', opacity=0.7,
                        cmin=float(fp_dist.min()), cmax=fp_p95,
                        colorbar=dict(title='FP Dist', x=1.0, len=0.4, y=0.3)),
            name=f'FP zone-filled ({len(fp_coords):,} pts, max={fp_max:.1f}, p99={fp_p99:.1f}, p95={fp_p95:.1f})',
            hovertemplate='FP<br>X: %{x}<br>Y: %{y}<br>Z: %{z}<br>Dist: %{marker.color:.1f}<extra></extra>'
        ))

    buttons = []
    for lbl, key in [('P95', 'p95'), ('P99', 'p99'), ('Max', 'max')]:
        cmax_vals = [percentiles[i][key] for i in trace_indices]
        all_cmax = [None] * len(fig.data)
        for ti, ci in zip(trace_indices, cmax_vals):
            all_cmax[ti] = ci
        buttons.append(dict(args=[{'marker.cmax': all_cmax}], label=lbl, method='restyle'))

    fig.update_layout(
        title=dict(text=f'3D Errors by Distance (Zone Filled)<br><sup>Red=FN, Blue=FP — Mediastinum filled as TP</sup>', x=0.5),
        scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z', aspectmode='data'),
        legend=dict(x=0.02, y=0.98),
        margin=dict(l=0, r=0, t=80, b=0),
        updatemenus=[dict(type='buttons', direction='left', buttons=buttons,
                          pad={'r': 10, 't': 10}, showactive=True, x=0.0,
                          xanchor='left', y=1.15, yanchor='top',
                          bgcolor='lightgray', font=dict(size=12), active=0)],
        annotations=[dict(text='Color Scale:', showarrow=False, x=0.0, y=1.20,
                           xref='paper', yref='paper', align='left', font=dict(size=13))]
    )
    fig.write_html(output_path)
    print(f'Saved: {output_path}')


def _create_3d_diff_by_distance_zone_zeroed(mask_gt, mask_pred, zone, name_gt, name_pred, output_path,
                                             max_points=100000, point_size=2):
    """3D distance-coloured diff: original FP/FN but distances zeroed inside the zone."""
    fp_mask = ~mask_gt & mask_pred
    fn_mask = mask_gt & ~mask_pred

    if not np.any(fp_mask) and not np.any(fn_mask):
        print("No differences (zone-zeroed)")
        return

    # Compute distances on the ORIGINAL (unmodified) masks
    gt_dt = distance_transform_edt(~mask_gt) if np.any(fp_mask) and np.any(mask_gt) else None
    pred_dt = distance_transform_edt(~mask_pred) if np.any(fn_mask) and np.any(mask_pred) else None

    fig = go.Figure()
    trace_indices = []
    percentiles = {}

    if np.any(fn_mask):
        fn_coords = np.array(np.where(fn_mask)).T
        fn_dist = pred_dt[fn_mask] if pred_dt is not None else np.ones(len(fn_coords))
        # Zero distances for FN voxels inside the zone
        fn_in_zone = zone[fn_mask]
        fn_dist_zeroed = fn_dist.copy()
        fn_dist_zeroed[fn_in_zone] = 0.0
        n_fn_zeroed = int(np.sum(fn_in_zone))
        if len(fn_coords) > max_points:
            step = len(fn_coords) // max_points
            fn_coords = fn_coords[::step]
            fn_dist_zeroed = fn_dist_zeroed[::step]
        fn_p95 = float(np.percentile(fn_dist_zeroed, 95))
        fn_p99 = float(np.percentile(fn_dist_zeroed, 99))
        fn_max = float(np.max(fn_dist_zeroed))
        idx = len(fig.data)
        trace_indices.append(idx)
        percentiles[idx] = {'p95': fn_p95, 'p99': fn_p99, 'max': fn_max}
        fig.add_trace(go.Scatter3d(
            x=fn_coords[:, 2], y=fn_coords[:, 1], z=fn_coords[:, 0], mode='markers',
            marker=dict(size=point_size, color=fn_dist_zeroed, colorscale='Reds', opacity=0.7,
                        cmin=0, cmax=fn_p95,
                        colorbar=dict(title='FN Dist', x=0.9, len=0.4, y=0.8)),
            name=f'FN zone-zeroed ({len(fn_coords):,} pts, {n_fn_zeroed:,} zeroed, max={fn_max:.1f})',
            hovertemplate='FN<br>X: %{x}<br>Y: %{y}<br>Z: %{z}<br>Dist: %{marker.color:.1f}<extra></extra>'
        ))

    if np.any(fp_mask):
        fp_coords = np.array(np.where(fp_mask)).T
        fp_dist = gt_dt[fp_mask] if gt_dt is not None else np.ones(len(fp_coords))
        # Zero distances for FP voxels inside the zone
        fp_in_zone = zone[fp_mask]
        fp_dist_zeroed = fp_dist.copy()
        fp_dist_zeroed[fp_in_zone] = 0.0
        n_fp_zeroed = int(np.sum(fp_in_zone))
        if len(fp_coords) > max_points:
            step = len(fp_coords) // max_points
            fp_coords = fp_coords[::step]
            fp_dist_zeroed = fp_dist_zeroed[::step]
        fp_p95 = float(np.percentile(fp_dist_zeroed, 95))
        fp_p99 = float(np.percentile(fp_dist_zeroed, 99))
        fp_max = float(np.max(fp_dist_zeroed))
        idx = len(fig.data)
        trace_indices.append(idx)
        percentiles[idx] = {'p95': fp_p95, 'p99': fp_p99, 'max': fp_max}
        fig.add_trace(go.Scatter3d(
            x=fp_coords[:, 2], y=fp_coords[:, 1], z=fp_coords[:, 0], mode='markers',
            marker=dict(size=point_size, color=fp_dist_zeroed, colorscale='Blues', opacity=0.7,
                        cmin=0, cmax=fp_p95,
                        colorbar=dict(title='FP Dist', x=1.0, len=0.4, y=0.3)),
            name=f'FP zone-zeroed ({len(fp_coords):,} pts, {n_fp_zeroed:,} zeroed, max={fp_max:.1f})',
            hovertemplate='FP<br>X: %{x}<br>Y: %{y}<br>Z: %{z}<br>Dist: %{marker.color:.1f}<extra></extra>'
        ))

    buttons = []
    for lbl, key in [('P95', 'p95'), ('P99', 'p99'), ('Max', 'max')]:
        cmax_vals = [percentiles[i][key] for i in trace_indices]
        all_cmax = [None] * len(fig.data)
        for ti, ci in zip(trace_indices, cmax_vals):
            all_cmax[ti] = ci
        buttons.append(dict(args=[{'marker.cmax': all_cmax}], label=lbl, method='restyle'))

    fig.update_layout(
        title=dict(text=f'3D Errors by Distance (Zone Zeroed)<br><sup>Red=FN, Blue=FP — Zone errors have dist=0</sup>', x=0.5),
        scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z', aspectmode='data'),
        legend=dict(x=0.02, y=0.98),
        margin=dict(l=0, r=0, t=80, b=0),
        updatemenus=[dict(type='buttons', direction='left', buttons=buttons,
                          pad={'r': 10, 't': 10}, showactive=True, x=0.0,
                          xanchor='left', y=1.15, yanchor='top',
                          bgcolor='lightgray', font=dict(size=12), active=0)],
        annotations=[dict(text='Color Scale:', showarrow=False, x=0.0, y=1.20,
                           xref='paper', yref='paper', align='left', font=dict(size=13))]
    )
    fig.write_html(output_path)
    print(f'Saved: {output_path}')


def _create_interactive_slice_viewer(mask_gt, mask_pred, zone, name_gt, name_pred,
                                     case_id, output_path, downsample=1):
    """Self-contained HTML with 3 Plotly heatmaps (axial/coronal/sagittal)
    and a slider per axis. Each view shows GT (red), Pred (blue), Zone (green),
    and errors (FP/FN) — all navigable without Jupyter."""
    import base64
    from io import BytesIO

    Zn, Yn, Xn = mask_gt.shape
    ds = max(1, int(downsample))

    # Pre-render every slice as an RGBA image for each axis.
    # To keep the HTML file manageable, encode slices as base64 PNGs embedded
    # in a lightweight JS viewer.

    def _render_slice(axis, idx):
        """Return two (H, W, 4) uint8 RGBA arrays: composite + errors."""
        if axis == 0:
            g, p, z = mask_gt[idx], mask_pred[idx], zone[idx]
        elif axis == 1:
            g, p, z = mask_gt[:, idx, :], mask_pred[:, idx, :], zone[:, idx, :]
        else:
            g, p, z = mask_gt[:, :, idx], mask_pred[:, :, idx], zone[:, :, idx]
        g = g.astype(float); p = p.astype(float); zf = z.astype(float)
        # composite: Red=GT, Blue=Pred, Green=Zone
        comp = np.zeros((*g.shape, 3))
        comp[..., 0] = g
        comp[..., 2] = p
        comp[..., 1] = np.clip(comp[..., 1] + zf * 0.5, 0, 1)
        # errors: TP=green, FP=blue, FN=red, zone=pink tint
        tp = g.astype(bool) & p.astype(bool)
        fp = (~g.astype(bool)) & p.astype(bool)
        fn = g.astype(bool) & (~p.astype(bool))
        err = np.zeros((*g.shape, 3))
        err[tp] = [0.2, 0.7, 0.2]
        err[fp] = [1.0, 0.0, 0.0]
        err[fn] = [0.1, 0.4, 1.0]
        zone_mask = z.astype(bool)
        err[zone_mask] = 0.55 * err[zone_mask] + 0.45 * np.array([1.0, 0.25, 0.65])
        return comp, err

    def _img_to_b64(rgb_float):
        """Convert (H,W,3) float [0,1] to base64-encoded PNG string."""
        rgba = np.zeros((*rgb_float.shape[:2], 4), dtype=np.uint8)
        rgba[..., :3] = (np.clip(rgb_float, 0, 1) * 255).astype(np.uint8)
        rgba[..., 3] = 255
        from PIL import Image
        buf = BytesIO()
        Image.fromarray(rgba).save(buf, format='PNG', optimize=True)
        return base64.b64encode(buf.getvalue()).decode('ascii')

    axis_info = [
        {'name': 'Axial (Z)', 'size': Zn, 'dim': 0},
        {'name': 'Coronal (Y)', 'size': Yn, 'dim': 1},
        {'name': 'Sagittal (X)', 'size': Xn, 'dim': 2},
    ]

    # Pre-render all slices (downsampled by ds)
    print(f'  [interactive-viewer] Pre-rendering slices (ds={ds})...')
    all_comp = {}  # axis -> list of b64 PNGs
    all_err = {}
    for ai in axis_info:
        axis = ai['dim']
        n = ai['size']
        indices = list(range(0, n, ds))
        comp_list, err_list = [], []
        for idx in indices:
            comp, err = _render_slice(axis, idx)
            comp_list.append(_img_to_b64(comp))
            err_list.append(_img_to_b64(err))
        all_comp[axis] = comp_list
        all_err[axis] = err_list
        ai['indices'] = indices

    # Build the HTML with embedded JS slider
    import json as _json
    data_json = _json.dumps({
        'axes': [
            {
                'name': ai['name'],
                'dim': ai['dim'],
                'indices': ai['indices'],
                'comp': all_comp[ai['dim']],
                'err': all_err[ai['dim']],
            }
            for ai in axis_info
        ]
    })

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<title>Pleura Slice Viewer — Case {case_id}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 20px; background: #1a1a2e; color: #eee; }}
  .axis-panel {{ margin-bottom: 30px; border: 1px solid #444; padding: 15px; border-radius: 8px; background: #16213e; }}
  .axis-title {{ font-size: 18px; font-weight: bold; margin-bottom: 8px; color: #e94560; }}
  .images {{ display: flex; gap: 20px; justify-content: center; }}
  .images img {{ max-width: 45%; height: auto; image-rendering: pixelated; border: 1px solid #555; }}
  .img-label {{ text-align: center; font-size: 13px; color: #aaa; margin-top: 4px; }}
  input[type=range] {{ width: 80%; margin: 8px 0; }}
  .slider-label {{ font-size: 14px; }}
  .legend {{ margin-top: 10px; font-size: 12px; color: #ccc; }}
  .legend span {{ padding: 2px 8px; margin-right: 8px; border-radius: 3px; }}
</style>
</head>
<body>
<h1>Pleura Interactive Slice Viewer — Case {case_id}</h1>
<div class="legend">
  <b>Left panel:</b>
  <span style="background:rgba(255,0,0,0.5)">GT</span>
  <span style="background:rgba(0,0,255,0.5)">Pred</span>
  <span style="background:rgba(0,128,0,0.5)">Zone</span>
  &nbsp;|&nbsp; <b>Right panel:</b>
  <span style="background:rgba(51,178,51,0.8)">TP</span>
  <span style="background:rgba(255,0,0,0.8)">FP</span>
  <span style="background:rgba(25,102,255,0.8)">FN</span>
  <span style="background:rgba(255,64,166,0.5)">Zone tint</span>
</div>

<div id="panels"></div>

<script>
var DATA = {data_json};

DATA.axes.forEach(function(ax, ai) {{
  var panel = document.createElement('div');
  panel.className = 'axis-panel';

  var title = document.createElement('div');
  title.className = 'axis-title';
  title.textContent = ax.name;
  panel.appendChild(title);

  var sliderLabel = document.createElement('div');
  sliderLabel.className = 'slider-label';
  sliderLabel.id = 'label_' + ai;
  sliderLabel.textContent = ax.name + ' slice: ' + ax.indices[0];
  panel.appendChild(sliderLabel);

  var slider = document.createElement('input');
  slider.type = 'range';
  slider.min = 0;
  slider.max = ax.indices.length - 1;
  slider.value = Math.floor(ax.indices.length / 2);
  slider.id = 'slider_' + ai;
  panel.appendChild(slider);

  var imgDiv = document.createElement('div');
  imgDiv.className = 'images';

  var compWrap = document.createElement('div');
  var compImg = document.createElement('img');
  compImg.id = 'comp_' + ai;
  compWrap.appendChild(compImg);
  var compLbl = document.createElement('div');
  compLbl.className = 'img-label';
  compLbl.textContent = 'Composite (GT + Pred + Zone)';
  compWrap.appendChild(compLbl);
  imgDiv.appendChild(compWrap);

  var errWrap = document.createElement('div');
  var errImg = document.createElement('img');
  errImg.id = 'err_' + ai;
  errWrap.appendChild(errImg);
  var errLbl = document.createElement('div');
  errLbl.className = 'img-label';
  errLbl.textContent = 'Errors (TP / FP / FN + Zone)';
  errWrap.appendChild(errLbl);
  imgDiv.appendChild(errWrap);

  panel.appendChild(imgDiv);
  document.getElementById('panels').appendChild(panel);

  function update(si) {{
    document.getElementById('comp_' + ai).src = 'data:image/png;base64,' + ax.comp[si];
    document.getElementById('err_' + ai).src = 'data:image/png;base64,' + ax.err[si];
    document.getElementById('label_' + ai).textContent = ax.name + ' slice: ' + ax.indices[si];
  }}
  slider.addEventListener('input', function() {{ update(parseInt(this.value)); }});
  update(parseInt(slider.value));
}});
</script>
</body>
</html>"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'Saved: {output_path}')


def _run_pleura_zone_visualizations(gt_mask: np.ndarray, pred_mask: np.ndarray,
                                     case_id: str, output_dir: str):
    """Generate all mediastinum-zone-aware pleura visualizations for one case."""
    try:
        zone = _compute_mediastinum_zone(gt_mask)
    except Exception as e:
        print(f"  [{case_id}] WARNING: could not compute mediastinum zone: {e}")
        return

    name_gt, name_pred = "GT_Pleura", "Pred_Pleura"
    _create_overlay_with_zone(gt_mask, pred_mask, zone, name_gt, name_pred,
                              os.path.join(output_dir, 'overlay_with_zone.png'))
    _create_slices_with_zone(gt_mask, pred_mask, zone, name_gt, name_pred,
                             os.path.join(output_dir, 'slices_with_zone.png'))
    _create_3d_diff_with_zone(gt_mask, pred_mask, zone, name_gt, name_pred,
                              os.path.join(output_dir, 'diff_3d_with_zone.html'))
    _create_3d_diff_by_distance_no_zone(gt_mask, pred_mask, zone, name_gt, name_pred,
                                         os.path.join(output_dir, 'diff_3d_by_distance_no_zone.html'))
    _create_3d_diff_by_distance_zone_filled(gt_mask, pred_mask, zone, name_gt, name_pred,
                                             os.path.join(output_dir, 'diff_3d_by_distance_zone_filled.html'))
    _create_3d_diff_by_distance_zone_zeroed(gt_mask, pred_mask, zone, name_gt, name_pred,
                                             os.path.join(output_dir, 'diff_3d_by_distance_zone_zeroed.html'))
    _create_distance_histograms(gt_mask, pred_mask, zone, name_gt, name_pred,
                                os.path.join(output_dir, 'distance_histograms.png'))
    _write_mediastinum_summary(gt_mask, pred_mask, zone, case_id,
                               os.path.join(output_dir, 'mediastinum_summary.txt'))
    _create_interactive_slice_viewer(gt_mask, pred_mask, zone, name_gt, name_pred, case_id,
                                     os.path.join(output_dir, 'interactive_slice_viewer.html'))


# -------------------------------------------------------------------------
# Per-case driver
# -------------------------------------------------------------------------

def run_case(case_id: str, gt_dir: str, pred_dir: str, output_root: str,
             enable_bv: bool, enable_pleura: bool, enable_lesion: bool,
             bv_filter_by_gt_pleura: bool = False,
             pleura_filter_by_mediastinum: bool = False):
    gt_case_dir = os.path.join(gt_dir, case_id)
    pred_case_dir = os.path.join(pred_dir, case_id)
    pred_seg_npy = os.path.join(pred_case_dir, "seg.npy")
    if not os.path.isfile(pred_seg_npy):
        print(f"  [{case_id}] SKIP: missing pred {pred_seg_npy}")
        return

    combined_gt_path = _find_combined_gt(gt_case_dir)
    print(f"\n>>> Case {case_id}  GT={combined_gt_path}")
    gt_seg = _load_combined_gt(combined_gt_path)

    case_out = os.path.join(output_root, case_id)
    tmp_dir = os.path.join(case_out, "_decoded_gt")
    bv_path, pleura_path, lesion_path = _decode_and_dump(
        gt_seg, tmp_dir, bv_filter_by_gt_pleura=bv_filter_by_gt_pleura)

    if enable_bv:
        bv_subdir = "blood_vessel_filtered_by_pleura" if bv_filter_by_gt_pleura else "blood_vessel"
        if bv_filter_by_gt_pleura:
            pred_bv_path = _dump_pred_bv_filtered_by_gt_pleura(pred_seg_npy, gt_seg, tmp_dir)
            bv_viz.run_visualization(
                file_a_path=bv_path, file_b_path=pred_bv_path,
                output_dir=os.path.join(case_out, bv_subdir),
                name_a="GT_BV", name_b="Pred_BV",
                label=1, pred_is_rsip=False,
            )
        else:
            bv_viz.run_visualization(
                file_a_path=bv_path, file_b_path=pred_seg_npy,
                output_dir=os.path.join(case_out, bv_subdir),
                name_a="GT_BV", name_b="Pred_BV",
                label=1, pred_is_rsip=True,
            )

    if enable_pleura:
        pleura_out = os.path.join(case_out, "pleura")
        pleura_viz.run_visualization(
            file_a_path=pleura_path, file_b_path=pred_seg_npy,
            output_dir=pleura_out,
            name_a="GT_Pleura", name_b="Pred_Pleura",
            label=1, pred_is_rsip=True,
        )
        if pleura_filter_by_mediastinum:
            gt_pleura_mask = (gt_seg > 127).astype(bool)
            pred_seg_raw = np.load(pred_seg_npy, allow_pickle=True)
            if pred_seg_raw.ndim == 0:
                pred_seg_raw = pred_seg_raw.item()
            if isinstance(pred_seg_raw, dict) and 'seg' in pred_seg_raw:
                pred_seg_raw = np.asarray(pred_seg_raw['seg'])
            elif isinstance(pred_seg_raw, np.ndarray) and pred_seg_raw.dtype == object and len(pred_seg_raw) > 0 and isinstance(pred_seg_raw[0], dict):
                pred_seg_raw = np.concatenate([np.asarray(d['seg']) for d in pred_seg_raw], axis=0)
            pred_pleura_mask = (pred_seg_raw > 127).astype(bool)
            _run_pleura_zone_visualizations(gt_pleura_mask, pred_pleura_mask, case_id, pleura_out)

    if enable_lesion:
        lesion_viz.run_visualization(
            gt_path=lesion_path, pred_path=pred_seg_npy,
            output_dir=os.path.join(case_out, "lesion"),
            gt_label_offset=3, pred_label_offset=3,
            pred_is_rsip=True,
        )


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main():
    GT_DIR = r"C:\git\git\Scripts_Bar\RSIP_BM\data\GT_Shuffle"
    PRED_DIR = r"C:\git\git\Scripts_Bar\RSIP_BM\data\PRED2"
    OUTPUT_BASE = r"C:\git\git\Scripts_Bar\RSIP_BM\data\PRED2_visualizations"
    # Append timestamp so each run gets its own folder and never overwrites.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = os.path.join(OUTPUT_BASE, timestamp)
    CASES_IDS = None  # None = all common cases

    ENABLE_BV = True
    ENABLE_PLEURA = True
    ENABLE_LESION = True

    # If True, intersect both GT_BV and Pred_BV with the GT pleura mask (gt_seg > 127)
    # before running the BV visualizations. Mirrors BV_FILTER_BY_GT_PLEURA in run_all_benchmarks.py.
    BV_FILTER_BY_GT_PLEURA = True

    # If True, compute the mediastinum zone from the GT pleura and generate
    # additional visualizations (overlay, slices, 3D, histograms) that show the
    # zone and the FP/FN metrics with the zone excluded.
    PLEURA_FILTER_BY_MEDIASTINUM = True

    cases = CASES_IDS or _common_case_ids(GT_DIR, PRED_DIR)
    print(f"GT dir:   {GT_DIR}")
    print(f"Pred dir: {PRED_DIR}")
    print(f"Output:   {OUTPUT_DIR}")
    print(f"Cases ({len(cases)}): {cases}")

    skipped = []
    for case_id in tqdm(cases, desc="Cases"):
        try:
            run_case(case_id, GT_DIR, PRED_DIR, OUTPUT_DIR,
                     ENABLE_BV, ENABLE_PLEURA, ENABLE_LESION,
                     bv_filter_by_gt_pleura=BV_FILTER_BY_GT_PLEURA,
                     pleura_filter_by_mediastinum=PLEURA_FILTER_BY_MEDIASTINUM)
        except Exception as e:
            print(f"\n  !! Case {case_id} FAILED: {e}")
            skipped.append((case_id, str(e)))

    if skipped:
        print(f"\nSkipped {len(skipped)} cases:")
        for cid, err in skipped:
            print(f"  {cid}: {err}")
    print(f"\nDone. Output -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
