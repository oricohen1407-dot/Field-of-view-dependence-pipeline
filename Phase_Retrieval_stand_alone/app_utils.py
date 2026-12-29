import os
import re
import glob
import csv
import json
import math
import time
import pickle
import torch
import numpy as np
import tifffile
from skimage import io
from scipy import ndimage
from datetime import datetime
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from image_model import ImModel_pr
from DS3Dplus.ds3d_utils import (
    ImModel, ImModelBase, ImModelTraining, Sampling,
    MyDataset, LON as Net, KDE_loss3D, Volume2XYZ, calc_jaccard_rmse, select_device,
)
from DS3Dplus.training_utils import TorchTrainer

def _load_zstack_with_count(path: str):
    """Z (slice count) is authoritative from the file itself — these TIFFs carry no
    z-spacing/calibration metadata. Cross-checks ImageJ's 'slices' tag if present (warn only)."""
    zst = io.imread(path).astype(np.float32)
    if zst.ndim != 3:
        raise ValueError(f"{path}: expected a 3D (Z,H,W) z-stack TIFF, got shape {zst.shape}")
    Z = int(zst.shape[0])
    try:
        with tifffile.TiffFile(path) as tf:
            slices_tag = (tf.imagej_metadata or {}).get('slices')
        if slices_tag is not None and int(slices_tag) != Z:
            print(f"[PR] WARNING: {path}: ImageJ 'slices' tag={slices_tag} but frame count={Z}; using {Z}.")
    except Exception as exc:
        print(f"[PR] NOTE: could not read ImageJ metadata from {path} ({exc}); using frame count {Z}.")
    return zst, Z

def _norm01_sum(im):
    im = im.astype(np.float32, copy=False)
    im = im - im.min()
    s = float(im.sum())
    if s > 0:
        im /= s
    return im

def _norm_zm_unit(x, eps=1e-6):
    x = x - x.mean()
    return x / (x.std() + eps)

@torch.no_grad()
def cc_score(a, b, eps=1e-6):
    a = _norm_zm_unit(a.float(), eps).flatten()
    b = _norm_zm_unit(b.float(), eps).flatten()
    return (a @ b) / (a.norm() * b.norm() + eps)

@torch.no_grad()
def phasecorr_shift_int(a, b, max_shift_px=None, eps=1e-6):
    """
    Returns (dy, dx) integer shift that best aligns b to a (translation only),
    using phase correlation. a,b: [H,W] torch tensors.
    """
    H, W = a.shape
    a0 = _norm_zm_unit(a.float(), eps)
    b0 = _norm_zm_unit(b.float(), eps)

    A = torch.fft.fftn(a0)
    B = torch.fft.fftn(b0)
    R = A * torch.conj(B)
    R = R / (torch.abs(R) + eps)
    cc = torch.fft.ifftn(R).real  # [H,W]

    # peak index
    k = torch.argmax(cc)
    py = (k // W).item()
    px = (k %  W).item()

    # wrap to signed
    if py > H // 2: py -= H
    if px > W // 2: px -= W

    # optional: clamp shifts (prevents crazy jumps)
    if max_shift_px is not None:
        py = int(max(-max_shift_px, min(max_shift_px, py)))
        px = int(max(-max_shift_px, min(max_shift_px, px)))

    return py, px

def calculate_cc(output, target):
    # output: rank 3, target: rank 3
    output_mean = np.mean(output, axis=(1, 2), keepdims=True)
    target_mean = np.mean(target, axis=(1, 2), keepdims=True)
    ccs = (np.sum((output - output_mean) * (target - target_mean), axis=(1, 2)) /
           (np.sqrt(np.sum((output - output_mean) ** 2, axis=(1, 2)) * np.sum((target - target_mean) ** 2,
                                                                              axis=(1, 2))) + 1e-9))
    return ccs

def phase_retrieval(param_dict, pr_dict, fig_flag=True):
    device = param_dict['device']

    # ----------------------------
    # Collect stacks: on-axis + off-axis
    # ----------------------------
    stacks = []

    # RK: on-axis stack (x=y=0)
    zstack_on, Z = _load_zstack_with_count(pr_dict['zstack_file_path'])
    stacks.append(("onaxis", zstack_on, 0.0, 0.0))

    # off-axis stacks (if provided)
    if 'offaxis_zstack_files' in param_dict and len(param_dict['offaxis_zstack_files']) > 0:
        r0, c0 = param_dict['centralBeadCoordinates_pixel']
        ps_cam = float(param_dict['ps_camera'])
        M = float(param_dict['M'])

        for f, (rr, cc) in zip(param_dict['offaxis_zstack_files'], param_dict['offaxis_coords_pixel']):
            zst = io.imread(f).astype(np.float32)
            dx_pix = float(cc) - float(c0)
            dy_pix = float(rr) - float(r0)

            # ✅ correct physical conversion (sample-plane um)
            x_um = dx_pix * (ps_cam / M)
            y_um = dy_pix * (ps_cam / M)

            stacks.append((os.path.splitext(os.path.basename(f))[0], zst, x_um, y_um))

    # ----------------------------
    # Normalize and pack into one training batch
    # ----------------------------
    y_list = []
    xyz_list = []
    zi_list = []
    bead_id_list = []
    stack_index = 0

    is_onaxis_list = []  # <-- add

    for name, zst, x_um, y_um in stacks:
        stack_index += 1
        bead_id = stack_index - 1  # added on 15/03/2026
        if zst.shape[0] != Z:
            raise ValueError(
                f"{name}: Z mismatch. stack has {zst.shape[0]} but on-axis calibration stack has {Z}"
            )

        # ---------- ORIGINAL PR BACKGROUND CLEANUP ----------
        corner_size = max(7, int(0.1 * zst.shape[1]))

        patches = np.concatenate(
            (
                np.concatenate(
                    (zst[:, :corner_size, :corner_size],
                     zst[:, :corner_size, -corner_size:]),
                    axis=2
                ),
                np.concatenate(
                    (zst[:, -corner_size:, :corner_size],
                     zst[:, -corner_size:, -corner_size:]),
                    axis=2
                ),
            ),
            axis=1
        )

        means = np.mean(patches, axis=(1, 2), keepdims=True)
        stds = np.std(patches, axis=(1, 2), keepdims=True)

        zst = zst - means
        mask = (zst > stds*1)

        struct = ndimage.generate_binary_structure(2, 1)
        mask = np.array([
            ndimage.binary_dilation(
                ndimage.binary_erosion(mask[i], struct),
                struct
            )
            for i in range(mask.shape[0])
        ], dtype=np.float32)

        zst = zst * mask
        # ---------- END CLEANUP ----------
        # Autocorrelation
        '''# after:
        # zst = zst * mask

        if pr_dict.get("recenter_offaxis", True) and (name != "onaxis"):
            zst, shifts = recenter_stack_per_slice(zst, ref_mode="midz", upsample=10)
        #    if name == "onaxis":
        #        print(f"[recenter] {name}: dy={dy:.2f}px dx={dx:.2f}px")'''
        # end autocorrelation


        # normalize AFTER cleanup (as in original PR)
        #zst = zst / (np.sum(zst, axis=(1, 2), keepdims=True) + 1e-12)
        zst = np.clip(zst, 0.0, None).astype(np.float32)
        z_photons = np.sum(zst, axis=(1, 2)).astype(np.float32)
        for zi in range(Z):
            #y_list.append(zst[zi])
            #y_list.append(zst[zi]/z_photons[Z//2])  # normalize according to center

            #if stack_index == 1:
            #norm_factor = z_photons[Z//2]
            norm_factor = z_photons[zi]
            y_list.append(zst[zi] / norm_factor)  # normalize according to center
            #xyz_list.append([x_um, y_um, 0.0, float(z_photons[zi])])  # <-- photons restored
            xyz_list.append([x_um, y_um, 0.0, 1.0])
            zi_list.append(zi)
            bead_id_list.append(bead_id)
            is_onaxis_list.append(name == "onaxis")  # <-- add

        # normalize AFTER masking
        #zst = zst / (np.sum(zst, axis=(1, 2), keepdims=True) + 1e-12)

    y_true = torch.from_numpy(np.stack(y_list, 0)).to(device)  # [B,H,W]
    xyzps = torch.from_numpy(np.asarray(xyz_list, np.float32)).to(device)  # [B,4]

    # per-sample slice index; NFPs itself is recomputed from im_model.nfps(zi_tensor) each epoch
    zi_tensor = torch.tensor(np.asarray(zi_list, np.int64), device=device)
    bead_ids = torch.tensor(np.asarray(bead_id_list, np.int64), device=device)  # added on 15/03/2026
    is_onaxis = torch.tensor(is_onaxis_list, device=device)  # [B] bool

    # ----------------------------
    # Build PR model (now includes d via ASM)
    # ----------------------------

    # zstack is numpy (Z,Hroi,Wroi)
    Hroi, Wroi = y_true.shape[-2], y_true.shape[-1]  # <-- ALWAYS matches the training target
    param_dict['H'] = int(Hroi)
    param_dict['W'] = int(Wroi)

    params_pr = dict(param_dict)
    params_pr['H'] = int(Hroi)
    params_pr['W'] = int(Wroi)

    # initial d: explicit Config override > warm start from a prior run > bounds midpoint
    d_init_um = param_dict['d_init_um']
    if d_init_um is None:
        d_init_um = param_dict.get('mask_offset_in_um')  # warm start, e.g. resuming a prior fit
    if d_init_um is None:
        d_init_um = 0.5 * (param_dict['d_min_um'] + param_dict['d_max_um'])
    d_init_um = float(d_init_um)

    if not (param_dict['d_min_um'] <= d_init_um <= param_dict['d_max_um']):
        raise ValueError(
            f"d_init_um={d_init_um} must be inside "
            f"[{param_dict['d_min_um']}, {param_dict['d_max_um']}]."
        )

    params_pr['mask_offset_in_um'] = d_init_um
    # end ori's edit from 26/01/2026 for improved pr with displacement

    # initial NFP offset: explicit Config override > warm start from a prior run > bounds midpoint
    nfp_range_um = param_dict['nfp_range_um']
    nfp_offset_min_um = param_dict['nfp_offset_min_um']
    nfp_offset_max_um = param_dict['nfp_offset_max_um']

    nfp_offset_init = param_dict['nfp_offset_init_um']
    if nfp_offset_init is None:
        nfp_offset_init = param_dict.get('nfp_offset_um')  # warm start, e.g. resuming a prior fit
    if nfp_offset_init is None:
        nfp_offset_init = 0.5 * (nfp_offset_min_um + nfp_offset_max_um)
    nfp_offset_init = float(nfp_offset_init)

    if not (nfp_offset_min_um <= nfp_offset_init <= nfp_offset_max_um):
        raise ValueError(
            f"nfp_offset_init_um={nfp_offset_init} must be inside "
            f"[{nfp_offset_min_um}, {nfp_offset_max_um}]."
        )

    params_pr['nfp_range_um'] = nfp_range_um
    params_pr['nfp_offset_min_um'] = nfp_offset_min_um
    params_pr['nfp_offset_max_um'] = nfp_offset_max_um
    params_pr['nfp_offset_init_um'] = nfp_offset_init
    params_pr['Z'] = Z

    im_model = ImModel_pr(params_pr).to(device)

    im_model.train()

    opt = torch.optim.Adam(
        [
            {'params': [im_model.phase_mask], 'lr': pr_dict['lr_phase_mult'] * pr_dict['learning_rate']},
            {'params': [im_model.g_sigma],    'lr': pr_dict['lr_sigma_mult'] * pr_dict['learning_rate']},
            {'params': [im_model.d_raw],      'lr': pr_dict['lr_d_mult']     * pr_dict['learning_rate']},
            {'params': [im_model.nfp_offset_raw], 'lr': pr_dict['lr_nfp_mult'] * pr_dict['learning_rate']},
        ],
        betas=tuple(pr_dict['adam_betas'])
    )

    # ----------------------------
    # Live GUI panel: dense per-epoch history + periodic PSF-grid snapshot
    # ----------------------------
    live_box = param_dict.get('live_box')
    live_debug_every_epochs = int(pr_dict['live_debug_every_epochs'])
    bead_names = [name for name, _, _, _ in stacks]

    loss_history = []
    d_history = []
    nfp_offset_history = []
    g_sigma_history = []
    bead_cursor = 0
    live_panel_time_s = 0.0  # cumulative wall-clock time spent inside _refresh_live_panel

    def _refresh_live_panel(step, loss_val, d_now, nfp_offset_now, g_sigma_now,
                             pred_disp, target_disp, local_bead_ids, local_zi,
                             phase="main", total_epochs=None):
        """Unconditionally (re)builds the live_box payload from the current state.
        Callers gate on live_box/refresh-cadence; this never appends to history."""
        nonlocal bead_cursor, live_panel_time_s
        _panel_t0 = time.perf_counter()
        available_beads = torch.unique(local_bead_ids).tolist()
        bead = available_beads[bead_cursor % len(available_beads)]
        bead_cursor += 1

        idx = torch.where(local_bead_ids == bead)[0]
        order = torch.argsort(local_zi[idx])
        idx = idx[order]

        pred_bead = pred_disp[idx].detach().cpu().numpy()      # [Zb,H,W]
        target_bead = target_disp[idx].detach().cpu().numpy()  # [Zb,H,W]

        Zb = pred_bead.shape[0]
        n_slices = min(7, Zb)
        slice_idx = np.round(np.linspace(0, Zb - 1, n_slices)).astype(int)

        pred_slices = np.stack([pred_bead[i] / (pred_bead[i].max() + 1e-12) for i in slice_idx], axis=0)
        target_slices = np.stack([target_bead[i] / (target_bead[i].max() + 1e-12) for i in slice_idx], axis=0)

        with torch.no_grad():
            nfp_vals = im_model.nfps(torch.tensor(slice_idx, device=device)).detach().cpu().numpy()

        mid = idx[len(idx) // 2]
        live_box['phase'] = im_model.last_ef_bfp_phase[mid].cpu().numpy()
        live_box['mask_phase'] = im_model.last_mask_plane_phase[mid].cpu().numpy()
        shift_px = im_model.last_mask_shift_px[mid].cpu().tolist()
        live_box['mask_shift_px'] = (int(shift_px[0]), int(shift_px[1]))
        live_box['pred_slices'] = pred_slices
        live_box['target_slices'] = target_slices
        live_box['slice_zi'] = slice_idx.tolist()
        live_box['slice_nfp_um'] = nfp_vals.tolist()
        live_box['bead_name'] = bead_names[bead]
        live_box['loss_history'] = list(loss_history)
        live_box['d_history'] = list(d_history)
        live_box['nfp_offset_history'] = list(nfp_offset_history)
        live_box['g_sigma_history'] = list(g_sigma_history)
        live_box['meta'] = {
            'step': step, 'loss': loss_val, 'd': d_now,
            'nfp_offset': nfp_offset_now, 'g_sigma': g_sigma_now,
            'bead_name': bead_names[bead],
            'phase': phase,
            'total_epochs': int(pr_dict['epochs']) if total_epochs is None else total_epochs,
        }
        live_box['version'] = live_box.get('version', 0) + 1
        live_panel_time_s += time.perf_counter() - _panel_t0

    def _update_live_panel(step, loss_val, d_now, nfp_offset_now, g_sigma_now,
                            pred_disp, target_disp, local_bead_ids, local_zi):
        loss_history.append(loss_val)
        d_history.append(d_now)
        nfp_offset_history.append(nfp_offset_now)
        g_sigma_history.append(g_sigma_now)
        if live_box is not None:
            # drives the GUI's "next snapshot" bar; set every epoch, unlike the snapshot itself
            live_box['main_progress'] = (step, live_debug_every_epochs, int(pr_dict['epochs']))

        if live_box is None or (step % live_debug_every_epochs) != 0:
            return
        _refresh_live_panel(step, loss_val, d_now, nfp_offset_now, g_sigma_now,
                             pred_disp, target_disp, local_bead_ids, local_zi)

    ccs = []
    fine_defocus_range_um = float(pr_dict.get("fine_defocus_range_um", 0.6))
    fine_defocus_step_um = float(pr_dict.get("fine_defocus_step_um", 0.1))
    max_shift_px = int(pr_dict.get("max_shift_px", 10))

    delta_candidates = np.arange(
        -fine_defocus_range_um,
        fine_defocus_range_um + 0.5 * fine_defocus_step_um,
        fine_defocus_step_um,
        dtype=np.float32
    )
    # end
    stop_event = param_dict.get('stop_event')

    _timing_t0 = time.perf_counter()  # covers warmup + main loop only, for the calc-vs-display breakdown below

    # --- Phase A: mask-only warmup from the on-axis bead alone, d/NFP/g_sigma held fixed ---
    # d's gradient depends on the mask having real structure (see phase_retrieval physics
    # notes); this gives the mask (fast LR) a head start before off-axis beads and NFP join in.
    # g_sigma is held fixed too so the optimizer can't lower loss via blur instead of real mask structure.
    mask_warmup_epochs = int(pr_dict['mask_warmup_epochs'])
    if mask_warmup_epochs > 0:
        onaxis_idx = torch.where(is_onaxis)[0]
        xyzps_onaxis = xyzps[onaxis_idx]
        y_onaxis = y_true[onaxis_idx]
        zi_onaxis = zi_tensor[onaxis_idx]

        held_fixed = [im_model.d_raw, im_model.nfp_offset_raw, im_model.g_sigma]

        for warmup_epoch in range(mask_warmup_epochs):
            if stop_event is not None and stop_event.is_set():
                print(f"[PR][warmup] stop requested — halting at epoch {warmup_epoch}")
                break
            im_model.current_epoch = warmup_epoch
            opt.zero_grad()
            pred = im_model(xyzps_onaxis, im_model.nfps(zi_onaxis), targets=y_onaxis)
            loss = F.mse_loss(pred, y_onaxis)
            loss.backward()

            snapshots = [p.detach().clone() for p in held_fixed]
            opt.step()
            with torch.no_grad():
                for p, snap in zip(held_fixed, snapshots):
                    p.copy_(snap)
                im_model.g_sigma.clamp_(min=1e-3, max=20.0)

            is_last_warmup_epoch = warmup_epoch == mask_warmup_epochs - 1
            if (warmup_epoch % 10) == 0 or is_last_warmup_epoch:
                print(f"[PR][warmup] epoch {warmup_epoch:4d} loss={float(loss.item()):.6g}")

            if live_box is not None and ((warmup_epoch % live_debug_every_epochs) == 0 or is_last_warmup_epoch):
                _refresh_live_panel(
                    warmup_epoch, float(loss.item()),
                    float(im_model.d_um().detach().cpu().item()),
                    float(im_model.nfp_offset_um().detach().cpu().item()),
                    float(im_model.g_sigma.item()),
                    pred, y_onaxis,
                    bead_ids[onaxis_idx], zi_onaxis,
                    phase="warmup", total_epochs=mask_warmup_epochs,
                )

        print(f"[PR] mask warmup done ({mask_warmup_epochs} epochs, on-axis only) "
              f"— d/NFP/g_sigma now free to move, Adam momentum already warmed up")

    # Track the best (lowest-loss) main-loop state so the run's final output reflects the
    # best point found, not wherever training happened to end up — loss can tick back up after
    # its minimum (e.g. g_sigma drifting late, noisy per-bead alignment search), so the last
    # epoch isn't necessarily the best one. Only main-loop epochs are compared (all beads, same
    # loss formulation) — warmup loss (on-axis only) isn't comparable, per existing design.
    best_loss = float('inf')
    best_state = None

    pred_display = target_display = d_now = nfp_offset_now = None
    for epoch in range(pr_dict['epochs']):
        if stop_event is not None and stop_event.is_set():
            print(f"[PR] stop requested — halting at epoch {epoch}")
            break
        # continues on from the warmup phase's own 0..mask_warmup_epochs-1 numbering, so
        # on-disk debug filenames never collide between the two phases
        im_model.current_epoch = mask_warmup_epochs + epoch
        opt.zero_grad()
        NFPs = im_model.nfps(zi_tensor)  # depends on the live nfp_offset_raw
        apply_off_axis_space_invariance = (max_shift_px > 0)

        if not apply_off_axis_space_invariance:
            pred = im_model(xyzps, NFPs, targets=y_true)  #original
            loss = F.mse_loss(pred, y_true)  #original
            # added on 15/03/2026 for small defocus robustness in pr
        else:
            # --------------------------------------------------
            # bead-wise robust alignment:
            # 1) one fixed shift per bead across z
            # 2) one fixed fine-defocus offset per bead across z
            # --------------------------------------------------
            with torch.no_grad():
                y_aligned = y_true.clone()
                nfp_offsets = torch.zeros_like(NFPs)

                unique_beads = torch.unique(bead_ids)

                for bid in unique_beads.tolist():
                    idx = torch.where(bead_ids == bid)[0]

                    # keep on-axis fixed
                    if bool(is_onaxis[idx[0]].item()):
                        continue

                    target_bead = y_true[idx]  # [Z,H,W]

                    best_loss = None
                    best_dd = 0.0
                    best_target_shifted = target_bead.clone()

                    for dd in delta_candidates:
                        nfp_cand = NFPs[idx] + float(dd)
                        pred_cand = im_model(xyzps[idx], nfp_cand, targets=target_bead)  # [Z,H,W] removed on 15/03/2026



                        target_shifted = target_bead.clone()

                        # allow a different shift for every z slice
                        # TODO (RK): goal here is to find the best cc per bead and not per z slice, this can potentially break the bead in half
                        for zi in range(pred_cand.shape[0]):
                            a = pred_cand[zi]
                            b = target_bead[zi]

                            dy, dx = phasecorr_shift_int(a, b, max_shift_px=max_shift_px)

                            # TODO (RK): check if roll is needed. probably not
                            b1 = torch.roll(b, shifts=(dy, dx), dims=(0, 1))
                            b2 = torch.roll(b, shifts=(-dy, -dx), dims=(0, 1))
                            if cc_score(a, b2) > cc_score(a, b1):
                                b1 = b2

                            target_shifted[zi] = b1

                        eps = 1e-12
                        pred_cand_n = pred_cand / (pred_cand.sum(dim=(1, 2), keepdim=True) + eps)
                        cand_loss = F.mse_loss(pred_cand_n, target_shifted).item()

                        if (best_loss is None) or (cand_loss < best_loss):
                            best_loss = cand_loss
                            best_dd = float(dd)
                            best_target_shifted = target_shifted.clone()

                    nfp_offsets[idx] = best_dd
                    y_aligned[idx] = best_target_shifted
            ''' replaced to make shift invariant per slice rather than per bead
            with torch.no_grad():
                y_aligned = y_true.clone()
                nfp_offsets = torch.zeros_like(NFPs)

                unique_beads = torch.unique(bead_ids)

                for bid in unique_beads.tolist():
                    idx = torch.where(bead_ids == bid)[0]

                    # on-axis bead: keep nominal NFP, no shift search
                    if bool(is_onaxis[idx[0]].item()):
                        continue

                    best_loss = None
                    best_dd = 0.0
                    best_shift = (0, 0)

                    target_bead = y_true[idx]  # [Z,H,W]

                    for dd in delta_candidates:
                        nfp_cand = NFPs[idx] + float(dd)
                        pred_cand = im_model(xyzps[idx], nfp_cand)  # [Z,H,W]

                        # one shift for the whole bead stack:
                        # use sum over z to estimate a single robust shift
                        a_ref = pred_cand.sum(dim=0)  # [H,W]
                        b_ref = target_bead.sum(dim=0)  # [H,W]

                        dy, dx = phasecorr_shift_int(a_ref, b_ref, max_shift_px=max_shift_px)

                        # sign ambiguity: test both directions on the summed image
                        b_ref_1 = torch.roll(b_ref, shifts=(dy, dx), dims=(0, 1))
                        b_ref_2 = torch.roll(b_ref, shifts=(-dy, -dx), dims=(0, 1))
                        if cc_score(a_ref, b_ref_2) > cc_score(a_ref, b_ref_1):
                            dy, dx = -dy, -dx

                        target_shifted = torch.roll(target_bead, shifts=(dy, dx), dims=(1, 2))

                        eps = 1e-12
                        pred_cand_n = pred_cand / (pred_cand.sum(dim=(1, 2), keepdim=True) + eps)
                        cand_loss = F.mse_loss(pred_cand_n, target_shifted).item()

                        if (best_loss is None) or (cand_loss < best_loss):
                            best_loss = cand_loss
                            best_dd = float(dd)
                            best_shift = (int(dy), int(dx))

                    # save best bead-wise alignment
                    nfp_offsets[idx] = best_dd
                    y_aligned[idx] = torch.roll(
                        target_bead,
                        shifts=best_shift,
                        dims=(1, 2)
                    )
                    ''' # replaced

            # forward again WITH grad, using the chosen per-bead fine defocus
            pred = im_model(xyzps, NFPs + nfp_offsets, targets=y_aligned)

            eps = 1e-12
            pred_n = pred / (pred.sum(dim=(1, 2), keepdim=True) + eps)
            loss = F.mse_loss(pred_n, y_aligned)
           
        # keep some MSE to prevent "degenerate" solutions
        #loss = 0.2 * loss_mse + 0.8 * loss_ac
        #loss = 0.0 * loss_mse + 1.0 * loss_ac

        # whichever pred/target the loss actually used this epoch, for the live panel
        pred_display = pred if not apply_off_axis_space_invariance else pred_n
        target_display = y_true if not apply_off_axis_space_invariance else y_aligned

        loss.backward()

        # snapshot the state that produced this epoch's loss (pre-step — opt.step() below
        # would otherwise move phase_mask/g_sigma/d_raw/nfp_offset_raw past it)
        loss_val = float(loss.item())
        if loss_val < best_loss:
            best_loss = loss_val
            best_state = {
                'phase_mask': im_model.phase_mask.detach().clone(),
                'g_sigma': im_model.g_sigma.detach().clone(),
                'd_raw': im_model.d_raw.detach().clone(),
                'nfp_offset_raw': im_model.nfp_offset_raw.detach().clone(),
            }

        if epoch == 0:
            print("d_um:", im_model.d_um().detach().item())
            print("grad(d_raw):", None if im_model.d_raw.grad is None else im_model.d_raw.grad.detach().item())
            print("nfp_offset_um:", im_model.nfp_offset_um().detach().item())
            print("grad(nfp_offset_raw):", None if im_model.nfp_offset_raw.grad is None else im_model.nfp_offset_raw.grad.detach().item())

        opt.step()
        Visualize_mask = True
        # visualization
        if Visualize_mask:
            if epoch % 10 == 0:
                with torch.no_grad():
                    mask = im_model.phase_mask.detach().cpu().numpy()

                    # wrap phase to [-pi, pi] for visualization
                    mask_wrapped = np.angle(np.exp(1j * mask))

                    plt.figure(figsize=(4, 4))
                    plt.imshow(mask, cmap="twilight")
                    plt.colorbar()
                    plt.title(f"Phase mask, epoch {epoch}")
                    plt.tight_layout()

                    path2save = 'phase_retrieval_with_displacement_iteration'
                    if not (os.path.isdir(path2save)):
                        os.mkdir(path2save)
                    plt.savefig(os.path.join(path2save, 'iteration_' + str(epoch) +  '.jpg'), bbox_inches='tight', dpi=300)
                    plt.close()
                    # End visualization

        # keep sigma sane (optional but helps)
        with torch.no_grad():
            im_model.g_sigma.clamp_(min=1e-3, max=20.0)

        # monitor
        with torch.no_grad():
            pred2 = im_model(xyzps, NFPs, targets=y_true)
            cc = calculate_cc(pred2.detach().cpu().numpy(), y_true.detach().cpu().numpy())
            ccs.append(cc)

            d_now = float(im_model.d_um().detach().cpu().item())
            nfp_offset_now = float(im_model.nfp_offset_um().detach().cpu().item())
            if (epoch % 10) == 0:
                print(
                    f"[PR] epoch {epoch:4d} loss={float(loss.item()):.6g}  d={d_now:.2f} um  "
                    f"g_sigma={float(im_model.g_sigma.item()):.4f}  "
                    f"nfp_offset={nfp_offset_now:.3f} um")

        _update_live_panel(
            epoch, float(loss.item()), d_now, nfp_offset_now,
            float(im_model.g_sigma.item()), pred_display, target_display,
            bead_ids, zi_tensor,
        )

    if live_box is not None and pred_display is not None and (epoch % live_debug_every_epochs) != 0:
        _refresh_live_panel(
            epoch, float(loss.item()), d_now, nfp_offset_now,
            float(im_model.g_sigma.item()), pred_display, target_display,
            bead_ids, zi_tensor,
        )

    _total_time_s = time.perf_counter() - _timing_t0
    _calc_time_s = max(0.0, _total_time_s - im_model.debug_save_time_s - live_panel_time_s)
    if _total_time_s > 0:
        print(
            f"[PR] timing breakdown (warmup+main loop): total={_total_time_s:.1f}s  "
            f"calculation={_calc_time_s:.1f}s ({100*_calc_time_s/_total_time_s:.1f}%)  "
            f"debug_png_dump={im_model.debug_save_time_s:.1f}s ({100*im_model.debug_save_time_s/_total_time_s:.1f}%)  "
            f"live_panel={live_panel_time_s:.1f}s ({100*live_panel_time_s/_total_time_s:.1f}%)"
        )

    # Restore the best-loss main-loop state (if any main-loop epoch ran) so everything saved
    # below — d, g_sigma, phase_mask, the fitted NFP offset, and the exported sim stacks — comes
    # from the lowest-loss point found, not just wherever the last epoch happened to land.
    if best_state is not None:
        with torch.no_grad():
            im_model.phase_mask.copy_(best_state['phase_mask'])
            im_model.g_sigma.copy_(best_state['g_sigma'])
            im_model.d_raw.copy_(best_state['d_raw'])
            im_model.nfp_offset_raw.copy_(best_state['nfp_offset_raw'])
        print(f"[PR] restoring best-loss state (loss={best_loss:.6g}) for final outputs")

    # save final values back
    param_dict['mask_offset_in_um'] = float(im_model.d_um().detach().cpu().item())
    print(f"[PR] done. best d = {param_dict['mask_offset_in_um']:.2f} um")
    phase_mask = im_model.phase_mask.detach().cpu().numpy()
    g_sigma = float(im_model.g_sigma.detach().cpu().numpy())

    with torch.no_grad():
        NFPs = im_model.nfps(zi_tensor).detach()

    param_dict['nfp_offset_um'] = float(im_model.nfp_offset_um().detach().cpu().item())
    param_dict['nfp_range_um'] = float(im_model.nfp_range_um)
    param_dict['nfp_fitted_Z'] = int(Z)
    print(f"[PR] done. fitted NFP offset={param_dict['nfp_offset_um']:.3f} um "
          f"(range={param_dict['nfp_range_um']} um, Z={Z})")

    #print(f"[PR] done. best d = {d:.1f} um")

    # ----------------------------
    # SAVE OUTPUTS (after PR is done)
    # ----------------------------
    save_dir = pr_dict.get("save_dir", os.path.join(os.getcwd(), "phase_retrieval_outputs"))
    os.makedirs(save_dir, exist_ok=True)

    # save mask + scalar params
    np.save(os.path.join(save_dir, "phase_mask.npy"), phase_mask)
    with open(os.path.join(save_dir, "g_sigma_and_d.txt"), "w") as f:
        f.write(f"g_sigma = {g_sigma}\n")
        f.write(f"mask_offset_in_um (d) = {float(param_dict['mask_offset_in_um'])}\n")
        f.write(f"nfp_offset_um = {param_dict['nfp_offset_um']}\n")
        f.write(f"nfp_range_um = {param_dict['nfp_range_um']}\n")
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump({
            "phase_mask_path": "phase_mask.npy",
            "g_sigma": float(g_sigma),
            "d_um": float(param_dict['mask_offset_in_um']),
            "nfp_offset_um": float(param_dict['nfp_offset_um']),
            "nfp_range_um": float(param_dict['nfp_range_um']),
        }, f, indent=2)

    # helper: float stack -> uint16 for viewing
    def _to_u16(st):
        st = st.astype(np.float32)
        out = np.zeros_like(st, dtype=np.uint16)
        for i in range(st.shape[0]):
            mx = float(st[i].max())
            if mx > 0:
                out[i] = (np.clip(st[i] / mx, 0, 1) * 65535.0).astype(np.uint16)
        return out

    im_model.eval()
    # drop earlier runs' per-bead stacks so only this run's beads are left to display
    for old in glob.glob(os.path.join(save_dir, "*.tif")):
        if os.path.basename(old).startswith(("exp_stack_", "sim_stack_", "montage_")):
            os.remove(old)
    cnt = -1
    with torch.no_grad():
        for name, zst, x_um, y_um in stacks:
            cnt+=1
            # z is always 0 — axial variation flows entirely through NFPs
            xyz_bead = np.stack([[x_um, y_um, 0.0, 1.0] for _ in range(Z)], axis=0).astype(np.float32)
            xyz_bead_t = torch.from_numpy(xyz_bead).to(device)

            pred = im_model(xyz_bead_t, im_model.nfps()).detach().cpu().numpy()  # [Z,H,W]; NFPs is num_beads*Z long, wrong shape here
            exp = zst / (np.sum(zst, axis=(1, 2), keepdims=True) + 1e-12)   # [Z,H,W] (same norm as training)

            exp_u16 = _to_u16(exp)
            sim_u16 = _to_u16(pred)

            io.imsave(os.path.join(save_dir, f"exp_stack_{cnt}_{name}.tif"), exp_u16, check_contrast=False)
            io.imsave(os.path.join(save_dir, f"sim_stack_{cnt}_{name}.tif"), sim_u16, check_contrast=False)

            # montage per z: left=exp, right=sim
            Z0, H0, W0 = exp_u16.shape
            montage = np.zeros((Z0, H0, 2 * W0), dtype=np.uint16)
            montage[:, :, :W0] = exp_u16
            montage[:, :, W0:] = sim_u16
            io.imsave(os.path.join(save_dir, f"montage_{cnt}_{name}.tif"), montage, check_contrast=False)

    # --- Final per-bead debug dump (central z only) ---
    # Put debug outputs inside the same phase_retrieval_outputs folder
    im_model.debug_bfp = True
    im_model.debug_every_num_epoch = 1
    im_model.current_epoch = 0
    im_model._last_debug_epoch = None
    im_model.debug_dir = os.path.join(save_dir, "per_bead_phase")

    # number of beads you used in PR (onaxis + offaxis)
    num_beads = len(stacks)
    im_model.debug_max_emitters = num_beads

    # Optional: give names to beads (so folders aren't emitter_000, emitter_001...)
    im_model.debug_names = [name for (name, _, _, _) in stacks]

    # Take ONLY the central z/NFP slice from each bead:
    zi = Z // 2
    idxs = [b * Z + zi for b in range(num_beads)]  # assumes your packing is bead-major then z

    xyz_mid = xyzps[idxs]

    #xyz_mid[:,0]  =  xyz_mid[:,0] * 100
    #xyz_mid[:,1]  =  xyz_mid[:,1] * 100

    NFPs_mid = NFPs[idxs]

    with torch.no_grad():
        _ = im_model(xyz_mid, NFPs_mid, targets=y_true[idxs])  # triggers _maybe_save_debug once

    return phase_mask, g_sigma, ccs


def show_z_psf(param_dict):
    model = ImModel(param_dict)
    model.model_demo(np.linspace(param_dict['zrange'][0], param_dict['zrange'][1], 5))  # check PSFs

def _center_crop(im, out_hw):
    out_h, out_w = out_hw
    h, w = im.shape
    y0 = max(0, (h - out_h) // 2)
    x0 = max(0, (w - out_w) // 2)
    return im[y0:y0 + out_h, x0:x0 + out_w]

def _cc(a, b):
    a = a.astype(np.float32, copy=False).ravel()
    b = b.astype(np.float32, copy=False).ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    return float(np.dot(a, b) / den)


def _to_uint16_stack(stack, mode="per_slice_max"):
    st = stack.astype(np.float32, copy=False)

    if mode == "global_max":
        mx = float(st.max())
        if mx <= 0:
            return np.zeros_like(st, dtype=np.uint16)
        return (np.clip(st / mx, 0, 1) * 65535.0).astype(np.uint16)

    # per_slice_max
    out = np.zeros_like(st, dtype=np.uint16)
    mx = st.reshape(st.shape[0], -1).max(axis=1)
    for i in range(st.shape[0]):
        if mx[i] > 0:
            out[i] = (np.clip(st[i] / float(mx[i]), 0, 1) * 65535.0).astype(np.uint16)
    return out


def fit_mask_offset_from_offaxis_stacks(
    param_dict,
    #d_search_um=(00000.0, 70000.0),#d_search_um=(00000.0, 80000.0),
    d_search_um=(00000.0, 70000.0),#d_search_um=(00000.0, 80000.0),
    d_coarse_step_um=5000.0,
    d_fine_step_um=250.0,
    photons_for_sim=1e4,
    save_dir=None,
    save_uint16_mode="per_slice_max",
    make_montage=True,
):
    if not param_dict.get("offaxis_zstack_files"):
        print("[fit d] No off-axis stacks provided. Skipping.")
        return None

    # --- output directory (ONE place only) ---
    if save_dir is None:
        time_now = datetime.today().strftime("%Y%m%d_%H%M%S")
        #save_dir = os.path.join(os.getcwd(), f"mask_offset_fit_{time_now}")
        save_dir = os.path.join(os.getcwd(), f"mask_fit_outputs")
    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    # NFP sweep from the offset phase_retrieval() already fitted, not a raw/unfit guess
    nfp_offset_um = param_dict["nfp_offset_um"]
    nfp_range_um = param_dict["nfp_range_um"]
    Z_expected = int(param_dict["nfp_fitted_Z"])
    nfp_start_um = nfp_offset_um - nfp_range_um / 2
    nfp_end_um = nfp_offset_um + nfp_range_um / 2
    nfps = np.linspace(nfp_start_um, nfp_end_um, Z_expected, dtype=np.float32)

    # --- model ---
    from DS3Dplus.ds3d_utils import ImModelTraining
    model = ImModelTraining(param_dict)
    model.eval()

    r0, c0 = map(float, param_dict["centralBeadCoordinates_pixel"])
    ps_cam = float(param_dict["ps_camera"])
    M = (param_dict["M"])

    # --- load stacks once ---
    stacks = []
    for f, (rr, cc) in zip(param_dict["offaxis_zstack_files"], param_dict["offaxis_coords_pixel"]):
        zstack = io.imread(f).astype(np.float32)  # (Z,H,W)

        if zstack.shape[0] != Z_expected:
            raise ValueError(f"[fit d] Z mismatch: {f} has Z={zstack.shape[0]} but nfps has {Z_expected}.")

        dx_pix = float(cc)# - c0
        dy_pix = float(rr)# - r0
        x_um = dx_pix * (ps_cam/M)
        y_um = dy_pix * (ps_cam/M)

        stacks.append({
            "file": f,
            "name": os.path.splitext(os.path.basename(f))[0],
            "exp": zstack,
            "H": zstack.shape[1],
            "W": zstack.shape[2],
            "x_um": float(x_um),
            "y_um": float(y_um),
        })


    def simulate_stack_for_d(d_um, st):
        model.mask_offset_in_um = float(d_um)

        Z, Hroi, Wroi = st["exp"].shape[0], st["H"], st["W"]
        sim_stack = np.zeros((Z, Hroi, Wroi), dtype=np.float32)
        cc_per_z = np.zeros((Z,), dtype=np.float32)

        x_um, y_um = st["x_um"], st["y_um"]

        oldNFP = float(model.NFP)

        for zi, nfp_um in enumerate(nfps):
            exp_im = _norm01_sum(st["exp"][zi])
            model.NFP = float(nfp_um)  # scan -> NFP
            xyzp = np.array([x_um, y_um, 0.0, float(photons_for_sim)], dtype=np.float32)

            sim = model.psf_patch_clean(xyzp)
            # IMPORTANT FIX: float32 (prevents Float vs Double mismatch in torch)
            #xyzp = np.array([x_um, y_um, float(z_um), float(photons_for_sim)], dtype=np.float32)

            sim = _center_crop(sim, (Hroi, Wroi))
            sim = _norm01_sum(sim)


            Blur = True
            if Blur:
                g_sigma = param_dict["g_sigma"]
                g_sigma = torch.tensor(g_sigma)
                g_size = 9 #hard coded! to fix
                g_r = int(g_size / 2)
                #g_xs = torch.linspace(-g_r, g_r, g_size, device=device).type(torch.float64)
                g_xs = torch.linspace(-g_r, g_r, g_size).type(torch.float64)
                g_xx, g_yy = torch.meshgrid(g_xs, g_xs, indexing='xy')

                # blur
                # blur (batched)
                blur_kernel = 1 / (2 * math.pi * g_sigma[0] ** 2) * (
                    torch.exp(-0.5 * (g_xx ** 2 + g_yy ** 2) / g_sigma[0] ** 2)   )
                sim_tensor = torch.tensor(sim)
                sim_tensor = F.conv2d(sim_tensor.unsqueeze(0).unsqueeze(0), blur_kernel.type_as(sim_tensor).unsqueeze(0).unsqueeze(0), padding='same' ).squeeze(1)
                '''sim = F.conv2d(
                    sim.unsqueeze(1),
                    blur_kernel.unsqueeze(0).unsqueeze(0).type_as(sim),
                    padding='same'
                ).squeeze(1)'''
                # photon normalization
                #sim = sim / torch.sum(psfs, dim=(1, 2), keepdims=True) * xyzps[:, 3:4].unsqueeze(         1)  # photon normalization
                # sim = sim[:, self.idx05 - self.h05:self.idx05 + self.h05 + 1, self.idx05 - self.w05:self.idx05 + self.w05 + 1]
                #sim = sim[:, self.r0:self.r0 + self.H, self.c0:self.c0 + self.W]
            sim_tensor = sim_tensor.squeeze(0)
            sim_stack[zi] = sim_tensor
            cc_per_z[zi] = _cc(exp_im, sim_tensor.numpy())



        model.NFP = oldNFP  # turning it back to experimental nfp
        return sim_stack, cc_per_z

    def score_for_d(d_um):
        ccs = []
        for st in stacks:
            _, cc_per_z = simulate_stack_for_d(d_um, st)
            ccs.append(cc_per_z)
        ccs = np.concatenate(ccs) if ccs else np.array([-1e9], dtype=np.float32)
        return float(ccs.mean())

    # ---- coarse search ----
    d_search_um = param_dict["mask_offset_in_um"], param_dict["mask_offset_in_um"]+1e-6
    d0, d1 = map(float, d_search_um)

    d_vals = np.arange(d0, d1 + 1e-6, float(d_coarse_step_um), dtype=np.float32)
    scores = [score_for_d(d) for d in d_vals]
    best_d = float(d_vals[int(np.argmax(scores))])

    # ---- fine search ----
    lo = max(d0, best_d - 2 * float(d_coarse_step_um))
    hi = min(d1, best_d + 2 * float(d_coarse_step_um))
    d_vals2 = np.arange(lo, hi + 1e-6, float(d_fine_step_um), dtype=np.float32)
    scores2 = [score_for_d(d) for d in d_vals2]
    best_d2 = float(d_vals2[int(np.argmax(scores2))])
    best_s2 = float(max(scores2))

    # save to param_dict
    param_dict["mask_offset_in_um"] = best_d2
    param_dict["mask_offset_fit_info"] = {
        "best_d_um": best_d2,
        "best_cc": best_s2,
        "coarse": {"d": d_vals.tolist(), "cc": [float(x) for x in scores]},
        "fine": {"d": d_vals2.tolist(), "cc": [float(x) for x in scores2]},
        "save_dir": save_dir,
        "nfps_used": nfps.tolist(),
    }

    print(f"[fit d] best mask_offset_in_um = {best_d2:.1f} um, mean CC={best_s2:.4f}")
    print(f"[fit d] saving outputs to: {save_dir}")

    # ---- save curves ----
    with open(os.path.join(save_dir, "cc_curve_coarse.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["d_um", "mean_cc"])
        w.writerows([[float(d), float(s)] for d, s in zip(d_vals, scores)])

    with open(os.path.join(save_dir, "cc_curve_fine.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["d_um", "mean_cc"])
        w.writerows([[float(d), float(s)] for d, s in zip(d_vals2, scores2)])

    plt.figure(figsize=(6, 4))
    plt.plot(d_vals, scores, marker="o", linewidth=1)
    plt.plot(d_vals2, scores2, marker="o", linewidth=1)
    plt.axvline(best_d2, linestyle="--")
    plt.xlabel("mask_offset_in_um (d) [um]")
    plt.ylabel("mean CC")
    plt.title(f"Best d = {best_d2:.1f} um, mean CC={best_s2:.4f}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "cc_curve.png"), dpi=200)
    plt.close()

    # ---- save exp/sim/montage for best d (ALL in same dir) ----
    for st in stacks:
        sim_stack, cc_per_z = simulate_stack_for_d(best_d2, st)  # <-- removed bogus save_results

        with open(os.path.join(save_dir, f"cc_per_z_{st['name']}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["z_um", "cc"])
            w.writerows([[float(z), float(cc)] for z, cc in zip(nfps, cc_per_z)])

        exp_u16 = _to_uint16_stack(st["exp"], mode=save_uint16_mode)
        sim_u16 = _to_uint16_stack(sim_stack, mode=save_uint16_mode)

        io.imsave(os.path.join(save_dir, f"exp_stack_{st['name']}.tif"), exp_u16, check_contrast=False)
        io.imsave(os.path.join(save_dir, f"sim_stack_bestd_{st['name']}.tif"), sim_u16, check_contrast=False)

        if make_montage:
            Z, H, W = exp_u16.shape
            montage = np.zeros((Z, H, 2 * W), dtype=np.uint16)
            montage[:, :, :W] = exp_u16
            montage[:, :, W:] = sim_u16
            io.imsave(os.path.join(save_dir, f"comparison_montage_{st['name']}.tif"), montage, check_contrast=False)

    return best_d2


# ============================================================
# Generate Training Data
# ============================================================

def load_phase_retrieval_results(results_dir: str):
    """Loads the fitted PSF parameters written by phase_retrieval() (results.json +
    phase_mask.npy). Returns None (not an exception) if a Phase Retrieval run hasn't produced
    them yet in this directory."""
    results_path = os.path.join(results_dir, "results.json")
    if not os.path.isfile(results_path):
        return None
    with open(results_path) as f:
        results = json.load(f)
    mask_path = os.path.join(results_dir, results["phase_mask_path"])
    if not os.path.isfile(mask_path):
        return None
    return {
        "phase_mask": np.load(mask_path),
        "g_sigma": float(results["g_sigma"]),
        "d_um": float(results["d_um"]),
        "nfp_offset_um": float(results["nfp_offset_um"]),
        "nfp_range_um": float(results["nfp_range_um"]),
    }


def load_inference_checkpoint(checkpoint_path: str, device: str):
    """Loads a Train Model checkpoint (net_*.pt/last_net_*.pt) for inference. Returns None
    (not an exception) if checkpoint_path doesn't exist yet. weights_only=False: this
    checkpoint is the app's own locally-created file (contains a raw LON module instance under
    'net', not just tensors), and PyTorch 2.6+ defaults torch.load to weights_only=True, which
    would otherwise refuse to unpickle it."""
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        return None
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    net = checkpoint.get('net')
    state_dict = checkpoint.get('model_state_dict', checkpoint.get('state_dict'))
    if net is None or state_dict is None:
        raise ValueError(
            f"{checkpoint_path} doesn't look like a checkpoint this app wrote -- missing "
            f"'net' and/or both 'model_state_dict'/'state_dict'. Point 'Checkpoint path' at a "
            f"net_*.pt/last_net_*.pt file from the Train Model tab."
        )
    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()
    return net


def read_net_file(checkpoint_path: str) -> dict:
    """{'D', 'us_factor', 'settings'}: the z slices and up-sampling fixed by the net, and the
    settings saved with it (None for nets saved before they were stored)."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    net = checkpoint.get('net') if isinstance(checkpoint, dict) else None
    if net is None:
        raise ValueError(f"{os.path.basename(checkpoint_path)} isn't a network file saved by the Train Model step.")
    return {'D': int(net.layer10.out_channels), 'us_factor': int(net.us_factor),
            'settings': checkpoint.get('net_settings')}


def newest_trained_net(checkpoint_dir: str):
    """Newest best-network file (net_*.pt, not last_net_*.pt) in checkpoint_dir, or None."""
    if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
        return None
    nets = [os.path.join(checkpoint_dir, f) for f in os.listdir(checkpoint_dir)
            if f.startswith('net_') and f.endswith('.pt')]
    return max(nets, key=os.path.getmtime) if nets else None


def _tile_starts_1d(length: int, patch: int, stride: int) -> list:
    """Sliding-window tile start positions along one axis, root's own construction (ported
    as-is) plus one guard root lacks: raise instead of silently producing an invalid range."""
    if length < patch:
        raise ValueError(f"frame length ({length}) is smaller than the tile size ({patch}).")
    starts = list(range(0, max(1, length - patch + 1), stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def _trusted_bounds_1d(starts: list, patch: int, length: int) -> list:
    """For each tile, the [lo, hi) window of GLOBAL pixel positions it's trusted to report
    detections in. Root computes a fixed margin from stride alone, which assumes every tile is
    exactly `stride` from its neighbor -- broken by the forced final border tile whenever
    stride doesn't evenly divide (length - patch). Using the midpoint between each pair of
    neighboring tile centers as both tiles' shared boundary can never gap or overlap, by
    construction, regardless of how irregularly `starts` is spaced."""
    centers = [s + (patch - 1) / 2.0 for s in starts]
    bounds = []
    for i in range(len(starts)):
        lo = 0 if i == 0 else int(round((centers[i - 1] + centers[i]) / 2.0))
        hi = length if i == len(starts) - 1 else int(round((centers[i] + centers[i + 1]) / 2.0))
        bounds.append((lo, hi))
    return bounds


def render_xyz_to_volume(voxel_ids, voxel_locals, amplitudes, volume_size, blob_r, blob_sigma) -> np.ndarray:
    """Renders discrete points back into a (D,HH,WW) density volume by additive Gaussian-blob
    pasting -- adapted from the identical logic in MyDataset.__getitem__/Sampling.show_volume
    (DS3Dplus/ds3d_utils.py), but taking points as plain arguments instead of reading them off
    self.labels[id]/self.xyzp_batch()'s own random draw. voxel_ids/voxel_locals columns are
    (z,y,x), matching volume_size's own axis order -- NOT xyz_ids' (x,y,z) column order
    elsewhere in this codebase. None/empty input returns an all-zero volume."""
    volume = np.zeros(volume_size, dtype=np.float32)
    if voxel_ids is None or len(voxel_ids) == 0:
        return volume
    volume = np.pad(volume, blob_r)
    pn = 2 * blob_r + 1
    xs = np.linspace(-blob_r, blob_r, pn)
    zz, yy, xx = np.meshgrid(xs, xs, xs, indexing='ij')
    Z, Y, X = volume.shape
    for i in range(len(voxel_ids)):
        z0, y0, x0 = (int(v) for v in voxel_ids[i])
        zl, yl, xl = voxel_locals[i]
        z1, y1, x1 = z0 + pn, y0 + pn, x0 + pn
        if z0 < 0 or y0 < 0 or x0 < 0 or z1 > Z or y1 > Y or x1 > X:
            continue
        blob = np.exp(-0.5 * ((zz - zl) ** 2 + (yy - yl) ** 2 + (xx - xl) ** 2) / blob_sigma ** 2)
        volume[z0:z1, y0:y1, x0:x1] += blob * amplitudes[i]
    return volume[blob_r:-blob_r, blob_r:-blob_r, blob_r:-blob_r]


def _self_consistency_loss(pred_vol, voxel_ids, voxel_locals, conf_rec, param_dict, device) -> float:
    """No ground truth exists for real data, so this compares a tile's raw predicted density
    against a re-render of the discrete points Volume2XYZ decoded from it, via the same
    KDE_loss3D training uses. Not comparable to a held-out validation loss -- the decode's own
    thresholding is lossy, so this metric's floor reflects that, not a true mismatch; useful
    for its trend, and for comparing frames/tiles to each other."""
    D, HH, WW = pred_vol.shape[-3], pred_vol.shape[-2], pred_vol.shape[-1]
    recon = render_xyz_to_volume(
        voxel_ids, voxel_locals, conf_rec, (D, HH, WW),
        param_dict['blob_r'], param_dict['blob_sigma'],
    )
    us_factor = param_dict['us_factor']
    sigma = 1.0 if us_factor == 1 else 0.5 * (us_factor / 2)
    loss_fn = KDE_loss3D(sigma, device)
    pred_bol = pred_vol.reshape(1, D, HH, WW).to(device)
    target_bol = torch.from_numpy(recon).to(device).reshape(1, D, HH, WW)
    return float(loss_fn(pred_bol, target_bol).item())


def _localize_frame(net, volume2xyz, im_full, param_dict, inference_dict, device, collect_debug=False):
    """Shared core for the preview, the full run, and the live debug window. Tiles im_full,
    runs each tile through net -> volume2xyz, converts tile-local um to global um via root's
    exact offset formula, and gates each tile's detections into its own trusted-bounds window
    (the tiling-overlap fix) so overlapping tiles never double-report the same molecule.
    Returns (xyz_um_global, conf) for the whole frame; with collect_debug=True also returns a
    third value -- a list of every tile's own (pred_vol, voxel_ids, voxel_locals, conf_rec),
    straight from the same net/volume2xyz call already made (no extra forward passes)."""
    im_full = subtract_calibrated_background(im_full, param_dict)
    H_full, W_full = im_full.shape
    patch_H, patch_W = param_dict['H'], param_dict['W']
    center_fraction = inference_dict['center_fraction']

    stride_H = max(1, min(int(round(patch_H * center_fraction)), patch_H))
    stride_W = max(1, min(int(round(patch_W * center_fraction)), patch_W))
    y_starts = _tile_starts_1d(H_full, patch_H, stride_H)
    x_starts = _tile_starts_1d(W_full, patch_W, stride_W)
    y_bounds = _trusted_bounds_1d(y_starts, patch_H, H_full)
    x_bounds = _trusted_bounds_1d(x_starts, patch_W, W_full)

    vs_xy = param_dict['vs_xy']
    us = param_dict['us_factor']
    ch_full, cw_full = (H_full - 1) / 2.0, (W_full - 1) / 2.0

    # Fresh LOCAL [-1,1] X/Y coordinate maps over the tile's own size (deviation #4 in the
    # Inference plan): identical to what MyDataset.__getitem__ builds with y0=x0=0 (no _FOV_ in
    # our training filenames, so every training tile used this same position-independent
    # range) -- same for every tile here regardless of position, so computed once and reused.
    yy_local, xx_local = np.mgrid[0:patch_H, 0:patch_W]
    Xmap = (xx_local / (patch_W - 1) * 2 - 1).astype(np.float32)
    Ymap = (yy_local / (patch_H - 1) * 2 - 1).astype(np.float32)
    coord = np.stack([Xmap, Ymap], axis=0)

    all_xyz_um, all_conf, debug_tiles = [], [], []
    eps = 1e-6

    with torch.no_grad():
        for yi, y0 in enumerate(y_starts):
            for xi, x0 in enumerate(x_starts):
                patch = im_full[y0:y0 + patch_H, x0:x0 + patch_W]
                patch_3 = np.concatenate([patch[np.newaxis, :, :].astype(np.float32), coord], axis=0)
                inp = torch.from_numpy(patch_3[np.newaxis]).to(device)
                pred_vol = net(inp)

                decoded = volume2xyz(pred_vol, return_voxel_coords=collect_debug)
                if collect_debug:
                    xyz_patch, conf_patch, voxel_ids, voxel_locals = decoded
                    debug_tiles.append((pred_vol, voxel_ids, voxel_locals, conf_patch))
                else:
                    xyz_patch, conf_patch = decoded

                if xyz_patch is None or len(xyz_patch) == 0:
                    continue

                cy = y0 + (patch_H - 1) / 2.0
                cx = x0 + (patch_W - 1) / 2.0
                x_um_global = xyz_patch[:, 0] + (cx - cw_full) * vs_xy * us
                y_um_global = xyz_patch[:, 1] + (cy - ch_full) * vs_xy * us
                z_um_global = xyz_patch[:, 2]

                x_pix_global = x_um_global / (vs_xy * us) + cw_full
                y_pix_global = y_um_global / (vs_xy * us) + ch_full
                x_lo, x_hi = x_bounds[xi]
                y_lo, y_hi = y_bounds[yi]
                mask_valid = (
                    (x_pix_global >= x_lo - eps) & (x_pix_global < x_hi + eps) &
                    (y_pix_global >= y_lo - eps) & (y_pix_global < y_hi + eps)
                )
                if not np.any(mask_valid):
                    continue

                all_xyz_um.append(np.c_[x_um_global[mask_valid], y_um_global[mask_valid], z_um_global[mask_valid]])
                all_conf.append(conf_patch[mask_valid])

    if all_xyz_um:
        xyz_um_global = np.vstack(all_xyz_um)
        conf = np.concatenate(all_conf)
    else:
        xyz_um_global = np.zeros((0, 3))
        conf = np.zeros((0,))

    if collect_debug:
        return xyz_um_global, conf, debug_tiles
    return xyz_um_global, conf


def list_experimental_data_file_info(path: str) -> int:
    """Cheap existence/content check for a single experimental-data TIFF file: opens it via
    tifffile.TiffFile, which reads only the page directory/metadata, not any pixel data, and
    returns its page (frame) count. Raises FileNotFoundError if `path` isn't a file accessible
    from this server, or ValueError if it can't be read as a TIFF / has zero pages -- both
    callable right after the user enters a path, before committing to actually sampling/reading
    any frame data."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"'{path}' is not a file accessible from this server.")
    try:
        with tifffile.TiffFile(path) as tif:
            n_pages = len(tif.pages)
    except Exception as exc:
        raise ValueError(f"'{path}' could not be read as a TIFF file: {exc}")
    if n_pages == 0:
        raise ValueError(f"'{path}' contains no pages/frames.")
    return n_pages


APP_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_user_path(path: str) -> str:
    """Strips surrounding quotes (Windows "Copy as path") and resolves relative paths from the app folder."""
    path = str(path).strip().strip('"').strip("'").strip()
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(APP_DIR, path))


def list_experimental_frames(path: str) -> list:
    """(file, page) for every frame: a multi-page TIFF, or a folder of TIFFs in natural name order."""
    path = resolve_user_path(path)
    if os.path.isdir(path):
        files = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith((".tif", ".tiff"))]
        files.sort(key=lambda f: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(f))])
        if not files:
            raise ValueError(f"'{path}' contains no .tif/.tiff files.")
        return [(f, i) for f in files for i in range(list_experimental_data_file_info(f))]
    if not os.path.exists(path):
        raise FileNotFoundError(f"'{path}' is not a file or folder accessible from this server.")
    return [(path, i) for i in range(list_experimental_data_file_info(path))]


def sample_experimental_frames(path: str, n_samples: int, attempts: int = 8, base_delay: float = 0.25) -> dict:
    """Opens the single TIFF file at `path` (tifffile.TiffFile -- reads only its page
    directory, not pixel data) and reads just an evenly-spaced SUBSAMPLE of up to n_samples of
    its pages (frames) into memory. The real experimental dataset this points at lives on the
    server hosting the GUI and can be huge (thousands of frames in one file), so this must
    never read the whole file -- only the sampled subset of pages ever touches memory.

    Each returned sample is one page (a TIFF page is always a flat 2D plane), and the returned
    T axis indexes across the SAMPLED pages themselves -- genuine time within this one file.
    Retries opening the file on PermissionError, same rationale as gui.py's
    _read_tiff_with_retry: a file still being written by a live acquisition can be transiently
    locked."""
    frames = list_experimental_frames(path)
    n_pages = len(frames)
    n_samples = max(1, min(int(n_samples), n_pages))
    idxs = sorted(set(np.linspace(0, n_pages - 1, n_samples).round().astype(int).tolist()))

    def _open(f):
        last_exc = None
        for attempt in range(attempts):
            try:
                return tifffile.TiffFile(f)
            except PermissionError as exc:
                last_exc = exc
                time.sleep(base_delay * (attempt + 1))
        raise last_exc

    arrays = []
    ref_hw = None
    for idx in idxs:
        f, page = frames[idx]
        with _open(f) as tif:
            arr = tif.pages[page].asarray()
        if arr.ndim != 2:
            raise ValueError(f"frame {idx} ('{os.path.basename(f)}' page {page}): expected a flat 2D frame, got shape {arr.shape}.")
        if ref_hw is None:
            ref_hw = arr.shape
        elif arr.shape != ref_hw:
            raise ValueError(
                f"frame {idx} is {arr.shape}, but frame {idxs[0]} is {ref_hw} -- all sampled "
                f"frames must be the same size."
            )
        arrays.append(arr.astype(np.float32))

    vmin = min(float(a.min()) for a in arrays)
    vmax = max(float(a.max()) for a in arrays)
    return {
        "arrays": arrays, "indices": idxs, "vmin": vmin, "vmax": vmax,
        "T": len(arrays), "total_pages_in_file": n_pages,
    }


def temporal_noise_baseline(stack: np.ndarray, bbox):
    """Mean/std of the single darkest-mean pixel within bbox, across every frame of `stack`
    (Z,H,W) -- mirrors the AutoDS3D/root pipeline's mu_std_p(): isolates genuine per-pixel
    temporal (read) noise from one fixed pixel's value over time, rather than conflating it
    with spatial pixel-to-pixel non-uniformity (gain/vignetting) across a patch, as a single-
    frame spatial mean/std would. Assumes that pixel is background in every frame."""
    r0, r1, c0, c1 = bbox
    region = stack[:, r0:r1, c0:c1].astype(np.float64)
    mean_map = region.mean(axis=0)
    r_idx, c_idx = np.unravel_index(np.argmin(mean_map), mean_map.shape)
    bg_trace = region[:, r_idx, c_idx]
    return float(bg_trace.mean()), float(bg_trace.std())


def temporal_peak(stack: np.ndarray, bbox, percentile: float = 100.0) -> float:
    """Percentile (100 = max) of the pixel values within bbox across every frame of `stack` (Z,H,W);
    a percentile below 100 ignores a few outlier pixels."""
    r0, r1, c0, c1 = bbox
    return float(np.percentile(stack[:, r0:r1, c0:c1], percentile))


def estimate_signal_range(param_dict: dict, baseline_mu: float, exp_maxv: float, photon_count: float = 1e4):
    """Back-solves an (Nsig_range) photon-count range from a real experimental emitter's peak
    brightness: render a reference on-axis emitter at a known photon_count (mid-z), and compare
    its simulated peak pixel value to the real observed peak-above-baseline
    (exp_maxv - baseline_mu, from a user-marked bright-emitter patch vs. a user-marked
    no-emitter patch) to solve for the true photon count. Returns (sig_min, sig_max), rounded to
    the nearest 1000 like root's func3.

    Deliberately NOT root's mu_std_p() formula (p = photon_count / (sim_peak + mu) * exp_maxv):
    that adds the baseline to the simulated (noise-free) reference peak before dividing, which
    only cancels correctly when photon_count happens to be close to the true photon count being
    solved for -- otherwise it's biased (verified: off by ~4.85x in a synthetic case with
    true_photons=2000, photon_count=1e4, baseline comparable to the true peak-above-baseline).
    Since this tab has the user mark both a no-emitter AND a bright-emitter patch (unlike root's
    GUI, which only marks one ROI), baseline can be subtracted from both the real and simulated
    sides before scaling, which is exact regardless of photon_count's value:
        (exp_maxv - baseline_mu) / true_photons == sim_peak(photon_count) / photon_count
        => true_photons = (exp_maxv - baseline_mu) * photon_count / sim_peak(photon_count)
    """
    model = ImModelBase(param_dict)
    zmin, zmax = param_dict['zrange']
    # Shift by the training NFP, same as _simulate_one_frame's render path, so this reference
    # PSF's phase convention matches what generate_training_data() actually renders.
    z_ref = (zmin + zmax) / 2.0 - param_dict['nfp_training_um']
    xyzp = np.array([[0.0, 0.0, z_ref, photon_count]], dtype=np.float32)
    xyzps = torch.from_numpy(xyzp).to(param_dict['device'])
    sim_peak = float(model.get_psfs(xyzps).detach().cpu().numpy().max())
    if sim_peak <= 0:
        raise ValueError("simulated reference PSF peak is non-positive -- check the fitted phase mask/d")
    p = (exp_maxv - baseline_mu) * photon_count / sim_peak
    if p <= 0:
        raise ValueError(
            f"estimated photon count is non-positive ({p:.1f}) -- the marked bright-emitter "
            f"patch's peak ({exp_maxv:.1f}) isn't brighter than the marked baseline ({baseline_mu:.1f})"
        )
    # Rounding to the nearest integer photon (not the nearest 1000, as root's func3 does) --
    # real single-molecule photon counts are often in the hundreds, and round(0.5*p/1e3)*1e3
    # collapses anything below ~1000 photons to 0, which then makes Sampling.__init__ divide by
    # zero (`blob_maxv / Nsig_range[1]`). p is already guarded > 0 above, so rounding to the
    # nearest integer can never produce exactly 0 for a genuinely positive signal.
    return round(0.5 * p), round(1.1 * p)


def set_tile_axis(model, param_dict, tile_center):
    """Points the PSF model at the calibrated on-axis bead for a canvas centred at tile_center
    (sensor [row, col]): psf_patch_clean measures an emitter's off-axis distance as its
    canvas-centred position minus (centralBeadCoordinates_pixel - canvas/2)."""
    H, W = param_dict['H'], param_dict['W']
    ax_row, ax_col = param_dict['onaxis_sensor_px']
    model.centralBeadCoordinates_pixel = [ax_row - tile_center[0] + H / 2.0, ax_col - tile_center[1] + W / 2.0]


def paste_psf(canvas, patch, r, c):
    """Adds patch centred at canvas pixel (r, c), clipped at the edges."""
    H, W = canvas.shape
    ph, pw = patch.shape
    pr_lo, pc_lo = ph // 2, pw // 2
    rr0, rr1 = max(0, r - pr_lo), min(H, r + (ph - pr_lo))
    cc0, cc1 = max(0, c - pc_lo), min(W, c + (pw - pc_lo))
    if rr0 >= rr1 or cc0 >= cc1:
        return
    pr0, pc0 = rr0 - (r - pr_lo), cc0 - (c - pc_lo)
    canvas[rr0:rr1, cc0:cc1] += patch[pr0:pr0 + (rr1 - rr0), pc0:pc0 + (cc1 - cc0)]


def _simulate_one_frame(model, sampling, param_dict, tile_center=None):
    """One simulated training frame: random emitters -> pasted clean PSF patches -> Poisson
    shot noise + dark offset -> bit-depth clip. Ported from the root pipeline's
    training_data_func, but sized from each patch's own returned shape rather than model.N (the
    optics-derived internal simulation grid, which can differ from the requested (H, W))."""
    xyzps, xyz_ids, blob3d = sampling.xyzp_batch()
    H, W = param_dict['H'], param_dict['W']
    ps_xy = param_dict['ps_camera'] / param_dict['M']
    canvas = np.zeros((H, W), dtype=np.float32)

    # Randomize where THIS frame's canvas sits within the real, larger sensor, so emitters
    # aren't always rendered as if their tile were exactly on-axis. The mask-offset-propagation
    # step in psf_patch_clean converts an emitter's lateral position into a literal shift of
    # which patch of the (spatially fixed, non-uniform) phase mask its light passes through --
    # a tile that's always centered on-axis only ever explores the small range of that shift
    # reachable within one canvas, never the larger shifts a tile far from the true optical axis
    # would see. One draw per frame (not per emitter): a single camera frame corresponds to one
    # fixed position in the real sensor. tile_center overrides this with an explicit (row, col)
    # instead of a fresh random draw -- e.g. the preview renders several samples all sharing one
    # chosen position, to compare against the real data at that same spot.
    if tile_center is not None:
        tile_row, tile_col = tile_center
    else:
        max_offset_px = (param_dict['full_fov_px'] - H) / 2.0
        tile_row = param_dict['full_fov_px'] / 2.0 + (np.random.uniform(-max_offset_px, max_offset_px) if max_offset_px > 0 else 0.0)
        tile_col = param_dict['full_fov_px'] / 2.0 + (np.random.uniform(-max_offset_px, max_offset_px) if max_offset_px > 0 else 0.0)
    set_tile_axis(model, param_dict, (tile_row, tile_col))

    nfp_training_um = param_dict['nfp_training_um']
    for k in range(xyzps.shape[0]):
        x_um, y_um = xyzps[k, 0], xyzps[k, 1]
        c = int(round(x_um / ps_xy + (W - 1) / 2))
        r = int(round(y_um / ps_xy + (H - 1) / 2))
        # Shift only the z fed into the PSF renderer by the training NFP, so emitters render on
        # both sides of focus instead of all adding defocus phase of the same sign; xyz_ids/
        # blob3d (the ground-truth labels) are untouched -- they come from sampling.xyzp_batch()
        # independently of this shifted render-only copy.
        xyzp_render = xyzps[k].copy()
        xyzp_render[2] -= nfp_training_um
        paste_psf(canvas, model.psf_patch_clean(xyzp_render.astype(np.float32)), r, c)

    im = _add_camera_noise(canvas, param_dict)
    return im, xyz_ids, blob3d, (float(tile_row), float(tile_col))


def calibrated_baseline_estimate(param_dict: dict) -> float:
    off_lo, off_hi = param_dict['noise_offset_range']
    return (off_lo + off_hi) / 2.0


def subtract_calibrated_background(frame: np.ndarray, param_dict: dict) -> np.ndarray:
    return frame.astype(np.float32) - calibrated_baseline_estimate(param_dict)


def _add_camera_noise(canvas: np.ndarray, param_dict: dict) -> np.ndarray:
    bg_lo, bg_hi = param_dict['shot_noise_background_range']
    off_lo, off_hi = param_dict['noise_offset_range']
    background = float(np.random.uniform(bg_lo, bg_hi)) ** 2
    offset = float(np.random.uniform(off_lo, off_hi))
    noise = np.random.poisson(np.full_like(canvas, background)) - background
    im = np.abs(canvas + noise + offset - calibrated_baseline_estimate(param_dict))
    return np.clip(im, 0, 2 ** param_dict['bitdepth'] - 1).astype(np.uint16)


def generate_training_frames(param_dict: dict, n: int, tile_center=None) -> list:
    """Renders n sample simulated training frames for the GUI's preview, reusing one
    model/sampling build (cheap -- model's optics grids don't depend on tile_center). With
    tile_center given, every sample shares that one (row, col) instead of each drawing its own
    random position, so several independent emitter/noise draws can be compared side by side
    at the same field position."""
    model = ImModelTraining(param_dict)
    sampling = Sampling(param_dict)
    return [_simulate_one_frame(model, sampling, param_dict, tile_center=tile_center)[0]
            for _ in range(n)]


def generate_training_data(param_dict: dict, out_dir: str, n_ims: int, stop_event=None) -> None:
    """Generates n_ims simulated training frames + ground truth into out_dir/{x/, y.pickle,
    param.pickle}. Starts clean: deletes this function's own earlier outputs (numbered frames in
    x/, y.pickle, param.pickle, tile_centers.json, the training memmap cache) but nothing else in out_dir."""
    x_dir = os.path.join(out_dir, "x")
    os.makedirs(x_dir, exist_ok=True)
    y_pickle_path = os.path.join(out_dir, "y.pickle")
    removed = 0
    for f in os.listdir(x_dir):
        stem, ext = os.path.splitext(f)
        if ext.lower() in ('.tif', '.tiff') and stem.isdigit():
            os.remove(os.path.join(x_dir, f))
            removed += 1
    for f in ("y.pickle", "param.pickle", "x_memmap.dat", "x_ids.npy", "tile_centers.json"):
        if os.path.isfile(os.path.join(out_dir, f)):
            os.remove(os.path.join(out_dir, f))
    if removed:
        print(f"[TD] cleared {removed} frame(s) from an earlier run in {x_dir}")
    start_i = 0

    H, W = param_dict['H'], param_dict['W']
    new_metadata = {
        'volume_size': (param_dict['D'], param_dict['HH'], param_dict['WW']),
        'us_factor': param_dict['us_factor'],
        'blob_r': param_dict['blob_r'],
        'blob_maxv': param_dict['blob_maxv'],
        'tile_grid': (1, 1),
        'camera_size_px': (H, W),
    }

    labels_dict = {}
    tile_centers = {}  # frame -> sensor [row, col] of its centre, for the training monitor

    model = ImModelTraining(param_dict)
    sampling = Sampling(param_dict)
    labels_dict.update(new_metadata)

    n_ims = int(n_ims)
    written = 0
    for k in range(n_ims):
        if stop_event is not None and stop_event.is_set():
            print(f"[TD] stopped at frame {k}/{n_ims}")
            break
        im, xyz_ids, blob3d, tile_center = _simulate_one_frame(model, sampling, param_dict)
        tile_centers[f"{start_i + k:05d}.tif"] = tile_center
        fname = f"{start_i + k:05d}.tif"
        io.imsave(os.path.join(x_dir, fname), im, check_contrast=False)
        labels_dict[fname] = (xyz_ids, blob3d)
        written += 1
        if (k + 1) % 20 == 0 or k + 1 == n_ims:
            print(f"[TD] training image [{k + 1} / {n_ims}]")

    with open(y_pickle_path, "wb") as f:
        pickle.dump(labels_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(out_dir, "param.pickle"), "wb") as f:
        pickle.dump(param_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(out_dir, "tile_centers.json"), "w") as f:
        json.dump(tile_centers, f)
    print(f"[TD] done. wrote {written} frames to {out_dir}.")


# ============================================================
# Train Model
# ============================================================

def maybe_build_x_memmap(td_folder, force_rebuild=False):
    """
    Build or reuse a memmap cache for training_data/x/*.tif.
    Keeps TIFFs on disk for debugging, but training can read from one binary file.

    Returns:
        cache_info: dict with keys enabled, data_path, shape, dtype, ids
    """
    x_folder = os.path.join(td_folder, 'x')
    data_path = os.path.join(td_folder, 'x_memmap.dat')
    ids_path = os.path.join(td_folder, 'x_ids.npy')

    ids = sorted([f for f in os.listdir(x_folder) if f.lower().endswith('.tif')])
    if len(ids) == 0:
        raise RuntimeError(f'No TIFF files found in {x_folder}')

    first_im = io.imread(os.path.join(x_folder, ids[0]))
    H, W = first_im.shape
    dtype = first_im.dtype

    rebuild = force_rebuild
    if (not os.path.exists(data_path)) or (not os.path.exists(ids_path)):
        rebuild = True
    else:
        try:
            cached_ids = np.load(ids_path, allow_pickle=True).tolist()
            if cached_ids != ids:
                rebuild = True
            else:
                expected_bytes = len(ids) * H * W * np.dtype(dtype).itemsize
                actual_bytes = os.path.getsize(data_path)
                if actual_bytes != expected_bytes:
                    rebuild = True
        except Exception:
            rebuild = True

    if rebuild:
        print(f'[memmap] building cache from TIFFs in {x_folder}')
        X = np.memmap(data_path, mode='w+', dtype=dtype, shape=(len(ids), H, W))
        for i, fname in enumerate(ids):
            if i % 1000 == 0:
                print(f'[memmap] packing [{i} / {len(ids)}]')
            im = io.imread(os.path.join(x_folder, fname))
            if im.shape != (H, W):
                raise ValueError(f'Image shape mismatch for {fname}: {im.shape} vs {(H, W)}')
            if im.dtype != dtype:
                raise ValueError(f'Image dtype mismatch for {fname}: {im.dtype} vs {dtype} -- '
                                  f'packing it into the shared memmap would silently cast/rescale its values.')
            X[i] = im
        X.flush()
        np.save(ids_path, np.array(ids, dtype=object), allow_pickle=True)
        print(f'[memmap] cache saved: {data_path}')
    else:
        print(f'[memmap] reusing existing cache: {data_path}')

    return dict(enabled=True, data_path=data_path, shape=(len(ids), H, W),
                dtype=np.dtype(dtype).str, ids=ids)


def load_training_data_metadata(td_folder: str):
    """Loads <td_folder>/param.pickle + y.pickle, written by generate_training_data(). Returns
    None (not an exception) if Generate Training Data hasn't produced them yet, or x/ is empty."""
    param_path = os.path.join(td_folder, "param.pickle")
    y_path = os.path.join(td_folder, "y.pickle")
    x_dir = os.path.join(td_folder, "x")
    if not (os.path.isfile(param_path) and os.path.isfile(y_path) and os.path.isdir(x_dir)):
        return None
    if not any(f.lower().endswith(('.tif', '.tiff')) for f in os.listdir(x_dir)):
        return None
    with open(param_path, "rb") as f:
        param_dict = pickle.load(f)
    with open(y_path, "rb") as f:
        labels = pickle.load(f)
    return {"param_dict": param_dict, "labels": labels}


_TRAINING_DATA_LABEL_METADATA_KEYS = {
    'volume_size', 'us_factor', 'blob_r', 'blob_maxv', 'tile_grid', 'camera_size_px',
}


def check_training_data_folder(td_folder: str, meta: dict) -> list:
    """Minimal sanity checks that td_folder's actual on-disk files match what its own
    param.pickle/y.pickle claim -- catches a folder copied/moved from a different run (wrong
    image size), pointed at the wrong path, or only partially transferred (missing frames),
    with a clear message instead of an opaque failure deep inside the DataLoader once training
    starts. Cheap by design (a set comparison over filenames + reading exactly one sample
    image), not a full per-file validation. Returns a list of warning strings; empty means
    nothing suspicious was found. Never raises -- a failure here should not block loading,
    only warn."""
    warnings = []
    labels = meta['labels']
    x_dir = os.path.join(td_folder, 'x')

    try:
        entries = os.listdir(x_dir)
    except OSError as exc:
        return [f"Could not list {x_dir}: {exc}"]

    tif_files = sorted(f for f in entries if f.lower().endswith(('.tif', '.tiff')))
    other_files = [f for f in entries if os.path.isfile(os.path.join(x_dir, f))
                   and not f.lower().endswith(('.tif', '.tiff'))]
    if other_files:
        warnings.append(f"{len(other_files)} non-TIFF file(s) in x/ (e.g. '{other_files[0]}') -- ignored.")

    expected_frames = set(labels.keys()) - _TRAINING_DATA_LABEL_METADATA_KEYS
    on_disk = set(tif_files)
    missing = expected_frames - on_disk
    extra = on_disk - expected_frames
    if missing:
        sample = ', '.join(sorted(missing)[:3])
        warnings.append(f"{len(missing)} frame(s) listed in y.pickle are missing from x/ (e.g. {sample}).")
    if extra:
        sample = ', '.join(sorted(extra)[:3])
        warnings.append(f"{len(extra)} .tif file(s) in x/ have no matching entry in y.pickle (e.g. {sample}) -- ignored.")

    if tif_files:
        sample_name = tif_files[0]
        try:
            sample_im = io.imread(os.path.join(x_dir, sample_name))
        except Exception as exc:
            warnings.append(f"Could not read '{sample_name}' to check its size: {exc}")
        else:
            expected_hw = labels.get('camera_size_px')
            if expected_hw is not None and tuple(sample_im.shape) != tuple(expected_hw):
                warnings.append(
                    f"Image size mismatch: '{sample_name}' is {tuple(sample_im.shape)}, but "
                    f"y.pickle's camera_size_px is {tuple(expected_hw)}."
                )

    return warnings


def _kde_blur(vol, kernel):
    """Same conv3d KDE_loss3D.forward applies before its MSE; vol is (B, D, H, W)."""
    pad_z = int(np.round((kernel.size(2) - 1) / 2))
    return F.conv3d(vol.unsqueeze(1), kernel, padding=(pad_z, 0, 0))[:, 0]


def _make_post_epoch_fn(live_box, validate_ds, param_dict, t0, sample_viz_every_epochs, loss_fn):
    """Builds the per-epoch callback passed as Trainer.fit(post_epoch_fn=...). Tracks loss/LR
    history and, every epoch, decodes the next validation frame's prediction and renders the
    predicted emitters as PSFs with the training data's own mask and parameters, so the GUI can
    overlay them on the input frame (+ a best-effort Jaccard/RMSE readout).
    sample_viz_every_epochs and loss_fn are unused (kept for the call signature). Never raises."""
    device = param_dict['device']
    train_loss_history, test_loss_history, lr_history = [], [], []
    volume2xyz = psf_model = None
    try:
        volume2xyz = Volume2XYZ(params={
            'blob_r': param_dict['blob_r'], 'vs_xy': param_dict['vs_xy'],
            'vs_z': param_dict['vs_z'], 'zrange': param_dict['zrange'],
            'threshold': param_dict['threshold'], 'device': device,
        })
    except Exception as exc:
        print(f"[TRAIN] WARNING: could not build Volume2XYZ for the debug panel: {exc}")
    tile_centers = {}
    try:
        with open(os.path.join(param_dict['td_folder'], "tile_centers.json")) as f:
            tile_centers = json.load(f)
        psf_model = ImModelTraining(param_dict)
    except Exception as exc:
        print(f"[TRAIN] note: predicted PSFs not shown in the monitor "
              f"(training data predates saved frame positions; regenerate it): {exc}")
    H, W = param_dict['H'], param_dict['W']
    ps_xy = param_dict['ps_camera'] / param_dict['M']
    max_shown = 60

    def render_predicted(xyz_rec, conf, tile_center):
        canvas = np.zeros((H, W), dtype=np.float32)
        set_tile_axis(psf_model, param_dict, tile_center)
        for k in np.argsort(-np.asarray(conf))[:max_shown]:
            x_um, y_um, z_um = (float(v) for v in xyz_rec[k])
            xyzp = np.array([x_um, y_um, z_um - param_dict['nfp_training_um'], 1e4], dtype=np.float32)
            paste_psf(canvas, psf_model.psf_patch_clean(xyzp),
                      int(round(y_um / ps_xy + (H - 1) / 2)), int(round(x_um / ps_xy + (W - 1) / 2)))
        return canvas

    def post_epoch_fn(epoch, total_epochs, train_loss, test_loss, is_best, best_metric,
                       epochs_without_improvement, lr, model):
        train_loss_history.append(train_loss)
        test_loss_history.append(test_loss)
        lr_history.append(lr)

        snapshot = {
            'epoch': epoch, 'total_epochs': total_epochs,
            'train_loss_history': list(train_loss_history), 'test_loss_history': list(test_loss_history),
            'lr_history': list(lr_history), 'lr': lr,
            'best_metric': best_metric, 'epochs_without_improvement': epochs_without_improvement,
            'elapsed_s': time.time() - t0,
        }
        avg_epoch_s = snapshot['elapsed_s'] / max(epoch, 1)
        snapshot['eta_s'] = avg_epoch_s * max(total_epochs - epoch, 0)
        hms = lambda sec: time.strftime('%H:%M:%S', time.gmtime(sec))
        print(f"[TRAIN] Epoch {epoch}/{total_epochs}: training loss {train_loss:,.1f}, "
              f"validation loss {test_loss:,.1f}{' (new best, saved)' if is_best else ''}, "
              f"learning rate {lr:.2g}, elapsed {hms(snapshot['elapsed_s'])}, about {hms(snapshot['eta_s'])} left")

        # a different validation frame every epoch (cycling), so the panel follows training
        if len(validate_ds) > 0:
            try:
                idx = (epoch - 1) % len(validate_ds)
                viz_x, _ = validate_ds[idx]
                frame_id = validate_ds.list_IDs[idx]
                gt_ids = np.asarray(validate_ds.labels[frame_id][0])
                WW, HH = param_dict['WW'], param_dict['HH']
                x_gt = (gt_ids[:, 0] - (WW - 1) / 2) * param_dict['vs_xy']
                y_gt = (gt_ids[:, 1] - (HH - 1) / 2) * param_dict['vs_xy']
                z_gt = (gt_ids[:, 2] + 0.5) * param_dict['vs_z'] + param_dict['zrange'][0]
                snapshot['input_frame'] = viz_x[0]
                snapshot['viz_frame_name'] = frame_id
                snapshot['viz_epoch'] = epoch
                snapshot.update(pred_psf=None, n_predicted=None, sample_jaccard=None,
                                sample_rmse_xy=None, sample_rmse_z=None)  # don't carry over the last frame's
                snapshot['gt_px'] = np.c_[x_gt / ps_xy + (W - 1) / 2, y_gt / ps_xy + (H - 1) / 2]  # (col, row)
                model.eval()
                with torch.no_grad():
                    pred = model(torch.from_numpy(viz_x).unsqueeze(0).to(device))
                if volume2xyz is not None:
                    xyz_rec, conf = volume2xyz(pred)
                    n_rec = 0 if xyz_rec is None else len(xyz_rec)
                    snapshot['n_predicted'] = n_rec
                    if n_rec and psf_model is not None and frame_id in tile_centers:
                        snapshot['pred_psf'] = render_predicted(xyz_rec, conf, tile_centers[frame_id])
                    xyz_gt = np.c_[x_gt, y_gt, z_gt]
                    if n_rec and len(xyz_gt):
                        jacc, rmse_xy, rmse_z, _ = calc_jaccard_rmse(xyz_gt, xyz_rec, 0.1)
                        snapshot['sample_jaccard'] = jacc
                        snapshot['sample_rmse_xy'] = rmse_xy
                        snapshot['sample_rmse_z'] = rmse_z
            except Exception as exc:
                print(f"[TRAIN] WARNING: sample-viz/Jaccard readout failed this epoch: {exc}")
            finally:
                model.train()

        if live_box is not None:
            # Bump version as part of the SAME snapshot dict rather than a second, separate
            # live_box mutation afterward -- the GUI polling thread reads live_box concurrently,
            # and a reader landing between two separate top-level writes could see a torn state
            # (e.g. train_loss_history already updated but test_loss_history not yet, or version
            # bumped before the new histories are actually in place). One dict with everything,
            # applied via one update() call, shrinks that window.
            snapshot['version'] = live_box.get('version', 0) + 1
            live_box.update(snapshot)

    return post_epoch_fn


def train_model(param_dict: dict, training_dict: dict, live_box: dict = None, stop_event=None):
    """Trains a localization CNN (LON) on data written by generate_training_data(), faithfully
    porting the root pipeline's training_func(): same MyDataset/LON/KDE_loss3D/Adam+
    ReduceLROnPlateau/checkpointing/resume/90-10 sequential split behavior. Adds stop_event
    support and a live_box progress-snapshot mechanism (see _make_post_epoch_fn) on top --
    neither changes the training math itself.
    Returns (net_file, fit_file), matching root's own training_func()."""
    np.random.seed(training_dict['numpy_seed'])
    torch.manual_seed(training_dict['torch_seed'])

    device = torch.device(param_dict['device'])
    print(f'device used (train_model): {device}')
    torch.backends.cudnn.benchmark = True

    td_folder = param_dict['td_folder']
    path_save = param_dict['path_save']
    os.makedirs(path_save, exist_ok=True)

    batch_size = training_dict['batch_size']
    lr = training_dict['lr']
    num_epochs = training_dict['num_epochs']
    num_workers = training_dict['num_workers']

    params_train = dict(batch_size=batch_size, num_workers=num_workers,
                         pin_memory=(device.type == 'cuda'))
    if num_workers > 0:
        params_train.update(persistent_workers=True, prefetch_factor=4)
    params_validate = dict(params_train, shuffle=False)

    x_folder = os.path.join(td_folder, 'x')
    x_cache = maybe_build_x_memmap(td_folder, force_rebuild=False)
    x_list = list(x_cache['ids'])
    num_x = len(x_list)

    with open(os.path.join(td_folder, 'y.pickle'), 'rb') as handle:
        labels = pickle.load(handle)

    if training_dict['shuffle_split']:
        rng = np.random.RandomState(training_dict['numpy_seed'])
        x_list = list(x_list)
        rng.shuffle(x_list)

    split = training_dict['train_val_split']
    partition = {'train': x_list[:int(num_x * split)], 'validate': x_list[int(num_x * split):]}
    train_ds = MyDataset(x_folder, partition['train'], labels, cache_info=x_cache)
    validate_ds = MyDataset(x_folder, partition['validate'], labels, cache_info=x_cache)

    train_dl = DataLoader(train_ds, **params_train)
    validate_dl = DataLoader(validate_ds, **params_validate)

    D, us_factor, maxv = labels['volume_size'][0], labels['us_factor'], labels['blob_maxv']

    resume_file = training_dict['resume_net_file']
    if resume_file == 'None':
        resume_file = None

    model = Net(D=D, us_factor=us_factor, maxv=maxv).to(device)
    optimizer = Adam(list(model.parameters()), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=1, min_lr=1e-6)

    start_epoch = 0
    best_metric = None
    epochs_without_improvement = 0
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    resume_checkpoint = None

    if resume_file is not None:
        ckpt_path = os.path.join(path_save, resume_file)
        # weights_only=False: this checkpoint is the app's own locally-created file (contains a
        # raw LON module instance under 'net', not just tensors), and PyTorch 2.6+ defaults
        # torch.load to weights_only=True, which would otherwise refuse to unpickle it.
        resume_checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

        state_dict = resume_checkpoint.get('model_state_dict', resume_checkpoint.get('state_dict'))
        if state_dict is None:
            raise ValueError(
                f"{ckpt_path} doesn't look like a checkpoint this app wrote -- missing both "
                f"'model_state_dict' and 'state_dict'. Point 'Resume from checkpoint' at a "
                f"net_*.pt/last_net_*.pt file from this Train Model tab."
            )
        model.load_state_dict(state_dict)

        if resume_checkpoint.get('optimizer_state_dict') is not None:
            optimizer.load_state_dict(resume_checkpoint['optimizer_state_dict'])
            for pg in optimizer.param_groups:
                pg['lr'] = lr  # force the new run's LR, matching root's deliberate resume behavior
        if resume_checkpoint.get('scheduler_state_dict') is not None:
            scheduler.load_state_dict(resume_checkpoint['scheduler_state_dict'])

        start_epoch = int(resume_checkpoint.get('epoch', 0))
        best_metric = resume_checkpoint.get('best_metric', None)
        epochs_without_improvement = int(resume_checkpoint.get('epochs_without_improvement', 0))
        history = resume_checkpoint.get('fit_history', history)

        rng_state = resume_checkpoint.get('torch_rng_state', None)
        if rng_state is not None:
            try:
                if isinstance(rng_state, torch.Tensor):
                    rng_state = rng_state.detach().cpu()
                    if rng_state.dtype != torch.uint8:
                        rng_state = rng_state.to(torch.uint8)
                    torch.set_rng_state(rng_state)
                elif isinstance(rng_state, np.ndarray):
                    torch.set_rng_state(torch.from_numpy(rng_state.astype(np.uint8)))
                elif isinstance(rng_state, (list, tuple)):
                    torch.set_rng_state(torch.tensor(rng_state, dtype=torch.uint8))
                else:
                    print(f"[resume] skipping torch RNG restore: unsupported type {type(rng_state)}")
            except Exception as e:
                print(f"[resume] skipping torch RNG restore: {e}")

        np_state = resume_checkpoint.get('numpy_rng_state', None)
        if np_state is not None:
            try:
                np.random.set_state(np_state)
            except Exception as e:
                print(f"[resume] skipping NumPy RNG restore: {e}")

        cuda_state = resume_checkpoint.get('cuda_rng_state_all', None)
        if torch.cuda.is_available() and cuda_state is not None:
            try:
                fixed_cuda_state = []
                for st in cuda_state:
                    if isinstance(st, torch.Tensor):
                        st = st.detach().cpu()
                        if st.dtype != torch.uint8:
                            st = st.to(torch.uint8)
                    elif isinstance(st, np.ndarray):
                        st = torch.from_numpy(st.astype(np.uint8))
                    elif isinstance(st, (list, tuple)):
                        st = torch.tensor(st, dtype=torch.uint8)
                    else:
                        raise TypeError(f"unsupported CUDA RNG state type: {type(st)}")
                    fixed_cuda_state.append(st)
                torch.cuda.set_rng_state_all(fixed_cuda_state)
            except Exception as e:
                print(f"[resume] skipping CUDA RNG restore: {e}")

        print(f'[resume] loaded full training state: {ckpt_path}')
        print(f'[resume] continuing from epoch {start_epoch}')
    else:
        print('[resume] starting from scratch')

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'# of trainable parameters: {n_params}')

    tv_z_weight = 0  # dead/inert in root (multiplied by 0 there too) -- ported faithfully as-is
    if param_dict['us_factor'] == 1:
        my_loss_func = KDE_loss3D(sigma=1.0, device=device, tv_z_weight=tv_z_weight)
    else:
        my_loss_func = KDE_loss3D(sigma=0.5 * (param_dict['us_factor'] / 2), device=device,
                                   tv_z_weight=tv_z_weight)

    trainer = TorchTrainer(model, my_loss_func, optimizer, lr_scheduler=scheduler, device=device)
    if live_box is not None:
        # the epoch is recorded with each batch: live_box['epoch'] only advances after an epoch completes
        trainer.batch_progress_fn = lambda phase, done, total: live_box.update(
            batch_progress=(phase, done, total, live_box.get('epoch', 0) + 1))
        live_box.update(epoch=start_epoch, total_epochs=start_epoch + num_epochs)

    if resume_checkpoint is not None:
        best_file_path = resume_checkpoint.get('file_name', None)
        last_file_path = resume_checkpoint.get('last_file_name', None)
        if best_file_path is None:
            time_now = datetime.today().strftime('%m-%d_%H-%M')
            net_file = 'net_' + time_now + '.pt'
            best_file_path = os.path.join(path_save, net_file)
        else:
            net_file = os.path.basename(best_file_path)
        if last_file_path is None:
            last_net_file = ('last_' + net_file if net_file.startswith('net_')
                              else 'last_net_' + datetime.today().strftime('%m-%d_%H-%M') + '.pt')
            last_file_path = os.path.join(path_save, last_net_file)
        else:
            last_net_file = os.path.basename(last_file_path)
    else:
        time_now = datetime.today().strftime('%m-%d_%H-%M')
        net_file = 'net_' + time_now + '.pt'
        last_net_file = 'last_net_' + time_now + '.pt'
        best_file_path = os.path.join(path_save, net_file)
        last_file_path = os.path.join(path_save, last_net_file)

    checkpoints = dict(
        file_name=best_file_path, last_file_name=last_file_path,
        net=Net(D=D, us_factor=us_factor, maxv=maxv), state_dict=None,
        note='resume-capable checkpoint',
        net_settings=dict(zmin=float(param_dict['zrange'][0]), zmax=float(param_dict['zrange'][1]),
                          tile_px=int(param_dict['H']), blob_r=int(param_dict['blob_r']),
                          blob_sigma=float(param_dict['blob_sigma'])),
    )

    # frames for the live monitor's sample panel; train frames if there is no validation split
    viz_ds = validate_ds if partition['validate'] else train_ds

    t0 = time.time()
    post_epoch_fn = _make_post_epoch_fn(
        live_box, viz_ds, param_dict, t0,
        training_dict['sample_viz_every_epochs'], my_loss_func,
    )
    fit_results = trainer.fit(
        train_dl, validate_dl, num_epochs=num_epochs, checkpoints=checkpoints,
        early_stopping=training_dict['early_stopping'],
        start_epoch=start_epoch, history=history, best_metric=best_metric,
        epochs_without_improvement=epochs_without_improvement,
        post_epoch_fn=post_epoch_fn, stop_event=stop_event,
    )

    fit_stamp = datetime.today().strftime('%m-%d_%H-%M')
    fit_file = 'fit_' + fit_stamp + '.pickle'
    with open(os.path.join(path_save, fit_file), 'wb') as handle:
        pickle.dump(fit_results, handle)

    t1 = time.time()
    print(f'training results in {net_file}, {last_net_file} and {fit_file}')
    print(f'finished training in {t1 - t0}s.')


# ============================================================
# Inference
# ============================================================

def preview_inference_frame(param_dict: dict, inference_dict: dict, frame_index: int = 0):
    """Loads the checkpoint, picks one page from experimental_data_file, localizes it, and
    renders a raw-frame-plus-overlay sanity-check figure: imshow the raw frame, scatter
    detected (x,y) in one fixed color. Returns (fig, status_str)."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    device = param_dict['device']
    checkpoint_path = inference_dict['checkpoint_path']
    net = load_inference_checkpoint(checkpoint_path, device)
    if net is None:
        return None, "Enter a valid checkpoint path first."

    exp_file = inference_dict['experimental_data_file']
    if not exp_file or not os.path.exists(resolve_user_path(exp_file)):
        return None, "Enter an experimental data path (multi-frame TIFF or folder of frame TIFFs) first."
    frames = list_experimental_frames(exp_file)
    frame_index = max(0, min(int(frame_index), len(frames) - 1))
    f, page = frames[frame_index]
    with tifffile.TiffFile(f) as tif:
        im_full = tif.pages[page].asarray().astype(np.float32)

    volume2xyz = Volume2XYZ(param_dict)
    xyz_um, conf = _localize_frame(net, volume2xyz, im_full, param_dict, inference_dict, device)

    fig = Figure(figsize=(6, 6), constrained_layout=True)
    FigureCanvasAgg(fig)
    ax = fig.subplots(1, 1)
    ax.imshow(im_full, cmap="gray")
    if xyz_um.shape[0] > 0:
        vs_xy, us = param_dict['vs_xy'], param_dict['us_factor']
        H_full, W_full = im_full.shape
        cw_full, ch_full = (W_full - 1) / 2.0, (H_full - 1) / 2.0
        x_pix = xyz_um[:, 0] / (vs_xy * us) + cw_full
        y_pix = xyz_um[:, 1] / (vs_xy * us) + ch_full
        ax.scatter(x_pix, y_pix, s=20, facecolors='none', edgecolors='red', linewidths=1.2)
    ax.set_title(f"frame {frame_index}/{len(frames) - 1} -- {xyz_um.shape[0]} detection(s)")
    ax.axis("off")
    return fig, f"Preview updated -- {xyz_um.shape[0]} detection(s) on page {frame_index}."


def run_inference(param_dict: dict, inference_dict: dict, live_box: dict = None, stop_event=None) -> dict:
    """Faithful port of root's inference_func2, with the tiling-overlap fix and local per-tile
    coordinate maps (see _localize_frame). If live_box is given, updates progress every frame
    and, throttled by live_viz_every_frames (loss and viz share one cadence -- the self-
    consistency loss is extra work per tile, not worth paying on every frame of a long run),
    adds one loss point and one overlay frame."""
    device = param_dict['device']
    checkpoint_path = inference_dict['checkpoint_path']
    net = load_inference_checkpoint(checkpoint_path, device)
    if net is None:
        raise ValueError(f"No checkpoint found at {checkpoint_path!r}.")
    volume2xyz = Volume2XYZ(param_dict)

    exp_file = inference_dict['experimental_data_file']
    frames = list_experimental_frames(exp_file)
    n_frames = len(frames)

    output_dir = inference_dict['output_dir']
    os.makedirs(output_dir, exist_ok=True)
    time_now = datetime.today().strftime('%m-%d_%H-%M')  # once per run, not recomputed per flush

    header = ['frame', 'x [nm]', 'y [nm]', 'z [nm]', 'intensity [au]']
    chunk_size_frames = max(1, int(inference_dict['save_chunk_frames']))
    live_viz_every = max(1, int(inference_dict['live_viz_every_frames']))
    chunk_id = 0
    rows_buffer = []
    csv_files = []

    def _flush():
        nonlocal chunk_id
        if not rows_buffer:
            return
        chunk_name = os.path.join(output_dir, f'localizations_{time_now}_chunk_{chunk_id:04d}.csv')
        with open(chunk_name, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows_buffer)
        csv_files.append(chunk_name)
        rows_buffer.clear()
        chunk_id += 1

    t0 = time.time()
    total_detections = 0
    frames_processed = 0
    stopped_early = False
    loss_history = []
    recent_frames = []  # rolling buffer of (raw_frame, xyz_um) for the live overlay panels

    tif, tif_path = None, None  # one open file at a time: a single stack or the current folder frame
    try:
        for frame_idx in range(n_frames):
            if stop_event is not None and stop_event.is_set():
                print(f"[INFER] stopped at frame {frame_idx}/{n_frames}")
                stopped_early = True
                break

            f, page = frames[frame_idx]
            if f != tif_path:
                if tif is not None:
                    tif.close()
                tif, tif_path = tifffile.TiffFile(f), f
            im_full = tif.pages[page].asarray().astype(np.float32)
            do_debug = live_box is not None and (frame_idx % live_viz_every == 0)
            result = _localize_frame(net, volume2xyz, im_full, param_dict, inference_dict,
                                      device, collect_debug=do_debug)
            if do_debug:
                xyz_um, conf, debug_tiles = result
            else:
                xyz_um, conf = result

            n_det = xyz_um.shape[0]
            total_detections += n_det
            if n_det > 0:
                frm_col = (frame_idx + 1) * np.ones(n_det)
                nm = xyz_um * 1000.0
                rows_buffer.extend(np.column_stack((frm_col, nm, conf)).tolist())

            frames_processed += 1
            if frames_processed % chunk_size_frames == 0:
                _flush()
            if frames_processed % 100 == 0:
                print(f"[INFER] frame [{frames_processed} / {n_frames}], "
                      f"{total_detections} detection(s) so far")

            if live_box is not None:
                elapsed = time.time() - t0
                snapshot = dict(
                    frame=frames_processed, total_frames=n_frames, elapsed_s=elapsed,
                    eta_s=elapsed / frames_processed * (n_frames - frames_processed),
                    total_detections=total_detections,
                )
                if do_debug:
                    tile_losses = [
                        _self_consistency_loss(pv, vids, vlocs, cr, param_dict, device)
                        for (pv, vids, vlocs, cr) in debug_tiles
                    ]
                    if tile_losses:
                        loss_history.append(float(np.mean(tile_losses)))
                    # Pre-convert to pixel coords here (param_dict is in scope) so the figure
                    # builder on the GUI side only needs to imshow + scatter, not repeat this
                    # unit conversion with no access to param_dict.
                    if xyz_um.shape[0] > 0:
                        vs_xy, us = param_dict['vs_xy'], param_dict['us_factor']
                        H_f, W_f = im_full.shape
                        cw_f, ch_f = (W_f - 1) / 2.0, (H_f - 1) / 2.0
                        x_pix = xyz_um[:, 0] / (vs_xy * us) + cw_f
                        y_pix = xyz_um[:, 1] / (vs_xy * us) + ch_f
                    else:
                        x_pix = np.zeros(0)
                        y_pix = np.zeros(0)
                    recent_frames.append((im_full, x_pix, y_pix))
                    if len(recent_frames) > 4:
                        recent_frames.pop(0)
                    snapshot['loss_history'] = list(loss_history)
                    snapshot['recent_frames'] = list(recent_frames)
                snapshot['version'] = live_box.get('version', 0) + 1
                live_box.update(snapshot)
    finally:
        if tif is not None:
            tif.close()

    _flush()
    elapsed_s = time.time() - t0
    print(f"[INFER] done. {frames_processed} frame(s), {total_detections} detection(s), "
          f"{len(csv_files)} CSV chunk(s), {elapsed_s:.1f}s.")
    return dict(
        csv_files=csv_files, total_frames=frames_processed,
        total_detections=total_detections, elapsed_s=elapsed_s,
        stopped_early=stopped_early,
    )

    return net_file, fit_file
