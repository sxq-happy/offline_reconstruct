"""Targetless 6-DoF (Rcl, Pcl) + dt LiDAR-Camera calibration using clean,
hole-free 3D silhouette edges and 3D plane-intersection wall/floor corners
aligned to oriented image Canny edges.
"""
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    label,
    map_coordinates,
    sobel,
)
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
from skimage.feature import canny


def load_yaml_calibration(mid_path: Path, cam_path: Path):
    cam_txt = cam_path.read_text(encoding="utf-8", errors="ignore")
    mid_txt = mid_path.read_text(encoding="utf-8", errors="ignore")

    def scalar(txt, key):
        m = re.search(rf"{key}\s*:\s*([-+0-9.eE]+)", txt)
        return float(m.group(1))

    def vec(txt, key):
        m = re.search(rf"{key}\s*:\s*\[([^\]]+)\]", txt)
        return np.array([float(x) for x in m.group(1).split(",")], dtype=np.float64)

    w = int(scalar(cam_txt, "width"))
    h = int(scalar(cam_txt, "height"))
    fx = scalar(cam_txt, "fx")
    fy = scalar(cam_txt, "fy")
    cx = scalar(cam_txt, "cx")
    cy = scalar(cam_txt, "cy")
    dist = np.array([scalar(cam_txt, k) for k in ("d0", "d1", "d2", "d3", "k3")], dtype=np.float64)
    Rcl = vec(mid_txt, "Rcl").reshape(3, 3)
    Pcl = vec(mid_txt, "Pcl")
    dt = scalar(mid_txt, "img_time_offset")
    return {
        "w": w, "h": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "dist": dist, "Rcl": Rcl, "Pcl": Pcl, "dt": dt,
    }


def load_camera_poses(csv_path: Path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for r in reader:
            if len(r) < 10:
                continue
            rows.append((
                r[0],
                int(r[1]),
                int(r[2]),
                np.array([float(r[3]), float(r[4]), float(r[5])], dtype=np.float64),
                np.array([float(r[6]), float(r[7]), float(r[8]), float(r[9])], dtype=np.float64),
            ))
    times = np.array([x[2] * 1e-9 for x in rows], dtype=np.float64)
    trans = np.array([x[3] for x in rows], dtype=np.float64)
    quats = np.array([x[4] for x in rows], dtype=np.float64)
    paths = [x[0] for x in rows]
    return paths, times, trans, quats


def project_lidar(pts_lidar, Rcl, Pcl, cal, margin=6.0):
    pc = pts_lidar @ Rcl.T + Pcl
    z = pc[:, 2]
    ok = z > 0.25
    idx = np.nonzero(ok)[0]
    if len(idx) == 0:
        return idx, np.empty(0), np.empty(0), np.empty(0)
    x = pc[idx, 0] / z[idx]
    y = pc[idx, 1] / z[idx]
    r2 = x * x + y * y
    r4 = r2 * r2
    k1, k2, p1, p2, k3 = cal["dist"]
    rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2
    mono = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4 + 7.0 * k3 * r4 * r2
    m = (rad > 0.0) & (mono > 0.0)
    idx, x, y, r2, rad, zv = idx[m], x[m], y[m], r2[m], rad[m], z[idx[m]]
    xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = cal["fx"] * xd + cal["cx"]
    v = cal["fy"] * yd + cal["cy"]
    w, h = cal["w"], cal["h"]
    inb = (u >= margin) & (u < w - margin) & (v >= margin) & (v < h - margin)
    return idx[inb], u[inb], v[inb], zv[inb]


def filter_long_components(mask, min_pixels=18):
    labeled, num = label(mask)
    if num == 0:
        return np.zeros_like(mask, dtype=bool)
    counts = np.bincount(labeled.ravel())
    keep = counts >= min_pixels
    keep[0] = False
    return keep[labeled]


def extract_frame_edges(xyz_world, R_wl, t_wl, cal, img_path):
    """Extract clean, hole-free 3D silhouette contours and wall/floor dihedral creases."""
    w, h = cal["w"], cal["h"]
    diff = xyz_world - t_wl[None, :]
    d2 = np.sum(diff * diff, axis=1)
    near = d2 < 81.0
    pts_w = xyz_world[near]
    pts_l = (pts_w - t_wl[None, :]) @ R_wl

    idx, u, v, zv = project_lidar(pts_l, cal["Rcl"], cal["Pcl"], cal, margin=2.0)
    if len(idx) < 8000:
        return None
    ix = np.rint(u).astype(np.int32)
    iy = np.rint(v).astype(np.int32)

    # Adaptive distance-aware splat so 1cm voxels on near objects (0.8-2.5m) have ZERO holes!
    zmap = np.full((h, w), np.inf, dtype=np.float32)
    imap = np.full((h, w), -1, dtype=np.int32)
    order = np.argsort(-zv)
    zv_s = zv[order].astype(np.float32)
    ix_s = ix[order]
    iy_s = iy[order]
    idx_s = idx[order]

    # Splat by depth band: near (<1.6m) r=4, mid (1.6-3.2m) r=2, far (>3.2m) r=1
    for z_lo, z_hi, rad in ((3.2, 100.0, 1), (1.6, 3.2, 2), (0.2, 1.6, 4)):
        bm = (zv_s >= z_lo) & (zv_s < z_hi)
        if not bm.any():
            continue
        bx, by, bz, bi = ix_s[bm], iy_s[bm], zv_s[bm], idx_s[bm]
        for dy in range(-rad, rad + 1):
            py = np.clip(by + dy, 0, h - 1)
            for dx in range(-rad, rad + 1):
                if dx * dx + dy * dy > rad * rad + 1:
                    continue
                px = np.clip(bx + dx, 0, w - 1)
                # Since ordered far->near within band and bands ordered far->near,
                # direct overwrite is exact min-depth!
                closer = bz < zmap[py, px]
                zmap[py[closer], px[closer]] = bz[closer]
                imap[py[closer], px[closer]] = bi[closer]

    # Re-stamp exact un-splatted centers for maximum 3D point accuracy
    exact_ok = zv_s <= zmap[iy_s, ix_s] + 0.03
    imap[iy_s[exact_ok], ix_s[exact_ok]] = idx_s[exact_ok]

    valid = np.isfinite(zmap) & (imap >= 0)
    z_fin = np.where(valid, zmap, 1e6)

    edge_pts_list = []
    edge_dir_list = []
    edge_kind_list = []

    # 1. Clean foreground depth-discontinuity silhouettes (horizontal & vertical)
    # Require BOTH sides to have valid depth (or true jump > max(0.35m, 0.16*z_fg))
    # AND filter by connected contour length >= 22 px to eliminate all random speckles!
    step = 2
    for dy, dx, nx, ny in ((0, step, 1.0, 0.0), (step, 0, 0.0, 1.0)):
        z1 = z_fin[:-step, :-step]
        z2 = z_fin[dy:h - step + dy, dx:w - step + dx]
        v1 = valid[:-step, :-step]
        v2 = valid[dy:h - step + dy, dx:w - step + dx]
        both = v1 & v2
        z_fg = np.minimum(z1, z2)
        jump = np.abs(z1 - z2)
        is_jump = both & (jump > np.maximum(0.35, 0.16 * z_fg)) & (z_fg < 7.0)
        # Foreground pixel mask in full image coordinates
        fg_mask = np.zeros((h, w), dtype=bool)
        fg1 = is_jump & (z1 < z2)
        fg2 = is_jump & (z2 < z1)
        fg_mask[:-step, :-step] |= fg1
        fg_mask[dy:h - step + dy, dx:w - step + dx] |= fg2
        # Keep only coherent contours >= 22 pixels long!
        fg_clean = filter_long_components(fg_mask, min_pixels=22)
        # Trim image border 10px
        fg_clean[:10, :] = False; fg_clean[-10:, :] = False
        fg_clean[:, :10] = False; fg_clean[:, -10:] = False
        ys, xs = np.nonzero(fg_clean)
        if len(ys) > 0:
            pids = imap[ys, xs]
            ok_p = pids >= 0
            if ok_p.any():
                edge_pts_list.append(pts_l[pids[ok_p]])
                edge_dir_list.append(np.tile(np.array([[nx, ny]], dtype=np.float32), (ok_p.sum(), 1)))
                edge_kind_list.append(np.zeros(ok_p.sum(), dtype=np.int32))

    # 2. Clean 3D plane-intersection creases (wall/floor junctions, wall corners, pillars)
    pmap = np.full((h, w, 3), np.nan, dtype=np.float32)
    pmap[valid] = pts_l[imap[valid]]
    # Compute smooth normals on 2x downsampled grid using 3-pixel span (6px full-res)
    p2 = pmap[::2, ::2]
    dpx = p2[2:-2, 4:] - p2[2:-2, :-4]
    dpy = p2[4:, 2:-2] - p2[:-4, 2:-2]
    nrm = np.cross(dpx, dpy)
    nlen = np.linalg.norm(nrm, axis=2, keepdims=True)
    ok_n = (
        np.isfinite(nlen[:, :, 0]) & (nlen[:, :, 0] > 1e-4) &
        (np.linalg.norm(dpx, axis=2) < 0.25) & (np.linalg.norm(dpy, axis=2) < 0.25)
    )
    nrm_u = np.zeros_like(nrm)
    nrm_u[ok_n] = nrm[ok_n] / nlen[ok_n]
    s2 = 3
    nh, nw = ok_n.shape
    for dy, dx, nx, ny in ((0, s2, 1.0, 0.0), (s2, 0, 0.0, 1.0)):
        n1 = nrm_u[:-s2, :-s2]
        n2 = nrm_u[dy:nh - s2 + dy, dx:nw - s2 + dx]
        o1 = ok_n[:-s2, :-s2]
        o2 = ok_n[dy:nh - s2 + dy, dx:nw - s2 + dx]
        p_a = p2[2:-2 - s2, 2:-2 - s2]
        p_b = p2[2 + dy:2 + dy + n1.shape[0], 2 + dx:2 + dx + n1.shape[1]]
        dist_ab = np.linalg.norm(p_a - p_b, axis=2)
        dot = np.abs(np.sum(n1 * n2, axis=2))
        crease_2x = o1 & o2 & (dot < 0.48) & (dist_ab < 0.16)
        crease_clean = filter_long_components(crease_2x, min_pixels=12)
        ys, xs = np.nonzero(crease_clean)
        if len(ys) > 0:
            fy_i = np.clip((ys + 2 + dy // 2) * 2, 10, h - 11)
            fx_i = np.clip((xs + 2 + dx // 2) * 2, 10, w - 11)
            pids = imap[fy_i, fx_i]
            ok_p = pids >= 0
            if ok_p.any():
                edge_pts_list.append(pts_l[pids[ok_p]])
                edge_dir_list.append(np.tile(np.array([[nx, ny]], dtype=np.float32), (ok_p.sum(), 1)))
                edge_kind_list.append(np.ones(ok_p.sum(), dtype=np.int32))

    if not edge_pts_list:
        return None
    e_pts = np.concatenate(edge_pts_list, axis=0)
    e_dir = np.concatenate(edge_dir_list, axis=0)
    e_kind = np.concatenate(edge_kind_list, axis=0)

    rng = np.random.default_rng(42)
    keep = []
    for k_val, cap in ((0, 500), (1, 500)):
        idxs = np.nonzero(e_kind == k_val)[0]
        if len(idxs) > cap:
            idxs = rng.choice(idxs, size=cap, replace=False)
        keep.append(idxs)
    keep = np.concatenate(keep)
    if len(keep) < 60:
        return None
    e_pts, e_dir, e_kind = e_pts[keep], e_dir[keep], e_kind[keep]

    # Oriented image Canny edge distance transforms
    im = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
    gray = 0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]
    edges_all = canny(gray / 255.0, sigma=1.3, low_threshold=0.04, high_threshold=0.12)
    gx = sobel(gaussian_filter(gray, 1.0), axis=1)
    gy = sobel(gaussian_filter(gray, 1.0), axis=0)
    gmag = np.hypot(gx, gy) + 1e-6
    edges_x = edges_all & (np.abs(gx) / gmag > 0.50)
    edges_y = edges_all & (np.abs(gy) / gmag > 0.50)
    if edges_x.sum() < 80 or edges_y.sum() < 80:
        return None
    dt_x = np.minimum(distance_transform_edt(~edges_x).astype(np.float32), 25.0)
    dt_y = np.minimum(distance_transform_edt(~edges_y).astype(np.float32), 25.0)

    return {
        "pts": e_pts,
        "dir": e_dir,
        "kind": e_kind,
        "dt_x": dt_x,
        "dt_y": dt_y,
        "img_path": img_path,
    }


def eval_residuals(frames, Rcl, Pcl, cal, max_dist=20.0):
    res_list = []
    stats = {"all": [], "near": [], "far": [], "depth": [], "crease": []}
    for fr in frames:
        d_full = np.full(len(fr["pts"]), max_dist, dtype=np.float64)
        idx, u, v, zv = project_lidar(fr["pts"], Rcl, Pcl, cal, margin=2.0)
        if len(idx) > 0:
            is_x = fr["dir"][idx, 0] > 0.5
            d = np.empty(len(idx), dtype=np.float64)
            if is_x.any():
                d[is_x] = map_coordinates(fr["dt_x"], [v[is_x], u[is_x]], order=1, mode="nearest")
            if (~is_x).any():
                d[~is_x] = map_coordinates(fr["dt_y"], [v[~is_x], u[~is_x]], order=1, mode="nearest")
            d_full[idx] = np.minimum(d, max_dist)
            stats["all"].append(d)
            near_m = zv < 2.5
            if near_m.any():
                stats["near"].append(d[near_m])
            if (~near_m).any():
                stats["far"].append(d[~near_m])
            k_val = fr["kind"][idx]
            if (k_val == 0).any():
                stats["depth"].append(d[k_val == 0])
            if (k_val == 1).any():
                stats["crease"].append(d[k_val == 1])
        res_list.append(d_full)
    res = np.concatenate(res_list) if res_list else np.array([max_dist])
    summary = {}
    for k, arr in stats.items():
        if arr:
            cat = np.concatenate(arr)
            inlier = cat < 12.0
            summary[k] = {
                "count": int(len(cat)),
                "median_px": round(float(np.median(cat)), 3),
                "mean_inlier_px": round(float(cat[inlier].mean()), 3) if inlier.any() else 12.0,
                "inlier_frac_3px": round(float((cat <= 3.0).mean()), 4),
                "inlier_frac_2px": round(float((cat <= 2.0).mean()), 4),
            }
    return res, summary


def render_overlay(frames, cal, R_before, P_before, R_after, P_after, out_path):
    rows = []
    # Prefer frames that have rich depth+crease edges
    ordered = sorted(frames, key=lambda fr: len(fr["pts"]), reverse=True)[:6]
    for fr in ordered:
        im = np.array(Image.open(fr["img_path"]).convert("RGB"))
        panels = []
        for R, P, title in ((R_before, P_before, "BEFORE"), (R_after, P_after, "AFTER")):
            canvas = (im.astype(np.float32) * 0.72).astype(np.uint8)
            idx, u, v, zv = project_lidar(fr["pts"], R, P, cal, margin=2.0)
            ix = np.rint(u).astype(np.int32)
            iy = np.rint(v).astype(np.int32)
            kinds = fr["kind"][idx]
            for x, y, k in zip(ix, iy, kinds):
                color = (0, 255, 60) if k == 0 else (255, 220, 0)
                canvas[max(0, y - 1):min(cal["h"], y + 2), max(0, x - 1):min(cal["w"], x + 2)] = color
            pil = Image.fromarray(canvas)
            draw = ImageDraw.Draw(pil)
            draw.text((8, 6), f"{title} {Path(fr['img_path']).name}", fill=(255, 255, 255))
            panels.append(np.array(pil))
        rows.append(np.concatenate(panels, axis=1))
    out = np.concatenate(rows, axis=0)
    Image.fromarray(out).save(out_path, quality=92)
    print(f"Saved edge overlay: {out_path}")


def main():
    t0 = time.time()
    out_dir = Path("offline_19_targetless_calib")
    out_dir.mkdir(exist_ok=True)
    cal = load_yaml_calibration(Path("calibration/current/mid360.yaml"), Path("offline_19/camera_pinhole.yaml"))
    paths, times, trans, quats = load_camera_poses(Path("offline_19_rgb_improved_test/camera_poses.csv"))
    rot_objs = Rotation.from_quat(quats)
    ang_speed = np.zeros(len(times))
    lin_speed = np.zeros(len(times))
    for i in range(1, len(times) - 1):
        dt = max(1e-4, times[i + 1] - times[i - 1])
        rel = rot_objs[i - 1].inv() * rot_objs[i + 1]
        ang_speed[i] = np.degrees(rel.magnitude()) / dt
        lin_speed[i] = np.linalg.norm(trans[i + 1] - trans[i - 1]) / dt

    with open("offline_19_rgb_improved_test/lidar_registered.ply", "rb") as f:
        while True:
            l = f.readline().decode("ascii", errors="ignore").strip()
            if l.startswith("element vertex"):
                n_pts = int(l.split()[-1])
            if l == "end_header":
                break
        dt_ply = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("intensity", "<f4")])
        raw = np.fromfile(f, dtype=dt_ply, count=n_pts)
    xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float64)
    print(f"Loaded {len(xyz)} pts in {time.time()-t0:.1f}s")

    # Select spatially diverse low-rotation frames (ang < 10 deg/s)
    static_candidates = [i for i in range(5, len(times) - 5) if ang_speed[i] < 10.0 and lin_speed[i] < 1.2]
    selected_idx = []
    last_pos, last_rot = None, None
    for i in static_candidates:
        if last_pos is None or np.linalg.norm(trans[i] - last_pos) > 1.6 or np.degrees((last_rot.inv() * rot_objs[i]).magnitude()) > 25.0:
            selected_idx.append(i)
            last_pos, last_rot = trans[i], rot_objs[i]
    if len(selected_idx) > 40:
        step = len(selected_idx) / 40.0
        selected_idx = [selected_idx[int(k * step)] for k in range(40)]

    frames = []
    for i in selected_idx:
        if not Path(paths[i]).is_file():
            continue
        fr = extract_frame_edges(xyz, rot_objs[i].as_matrix(), trans[i], cal, paths[i])
        if fr is not None:
            fr["pose_idx"] = i
            frames.append(fr)
    print(f"Extracted clean contours from {len(frames)} keyframes in {time.time()-t0:.1f}s")

    train_frames = [fr for k, fr in enumerate(frames) if k % 3 != 2]
    val_frames = [fr for k, fr in enumerate(frames) if k % 3 == 2]
    print(f"Train frames: {len(train_frames)}, Held-out val frames: {len(val_frames)}")

    R0 = cal["Rcl"].copy()
    P0 = cal["Pcl"].copy()
    _, before_train = eval_residuals(train_frames, R0, P0, cal)
    _, before_val = eval_residuals(val_frames, R0, P0, cal)
    print("BEFORE (current mid360.yaml):")
    print("  train:", json.dumps(before_train))
    print("  val:  ", json.dumps(before_val))

    # Coarse-to-fine 6-DoF optimization (pulls in up to 15px near-object parallax cleanly!)
    x_cur = np.zeros(6)
    for f_scale, max_nfev in ((6.0, 35), (2.5, 45), (1.2, 45)):
        def resid_6(x):
            R = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
            P = P0 + x[3:6]
            r, _ = eval_residuals(train_frames, R, P, cal)
            # Very gentle physical prior (sigma = 5 deg, 12 cm)
            prior = np.concatenate([x[:3] / np.radians(5.0), x[3:6] / 0.12]) * 1.5
            return np.concatenate([r, prior])
        sol = least_squares(
            resid_6,
            x_cur,
            bounds=(
                np.concatenate([np.radians([-5.0, -5.0, -5.0]), [-0.12, -0.12, -0.12]]),
                np.concatenate([np.radians([5.0, 5.0, 5.0]), [0.12, 0.12, 0.12]]),
            ),
            loss="soft_l1",
            f_scale=f_scale,
            diff_step=1e-4,
            max_nfev=max_nfev,
        )
        x_cur = sol.x
        R_tmp = Rotation.from_rotvec(x_cur[:3]).as_matrix() @ R0
        P_tmp = P0 + x_cur[3:6]
        _, st_v = eval_residuals(val_frames, R_tmp, P_tmp, cal)
        print(f"  stage f_scale={f_scale}: dR_deg={np.degrees(x_cur[:3]).round(3)}, dP_mm={(x_cur[3:6]*1000).round(1)}, val_all={st_v['all']}, val_near={st_v.get('near')}, val_far={st_v.get('far')}")

    R_6 = Rotation.from_rotvec(x_cur[:3]).as_matrix() @ R0
    P_6 = P0 + x_cur[3:6]
    _, s6_train = eval_residuals(train_frames, R_6, P_6, cal)
    _, s6_val = eval_residuals(val_frames, R_6, P_6, cal)
    print(f"FINAL 6-DoF (dR_deg={np.degrees(x_cur[:3]).round(3)}, dP_mm={(x_cur[3:6]*1000).round(1)}):")
    print("  Rcl_new:", np.round(R_6.flatten(), 9).tolist())
    print("  Pcl_new:", np.round(P_6, 6).tolist())
    print("  train:", json.dumps(s6_train))
    print("  val:  ", json.dumps(s6_val))

    # Wide time offset sweep (-60ms .. +40ms) on rotating frames!
    rot_candidates = [i for i in range(10, len(times) - 10) if 14.0 <= ang_speed[i] <= 45.0]
    mov_idx = []
    for i in rot_candidates:
        if not mov_idx or (i - mov_idx[-1]) >= 22:
            mov_idx.append(i)
    mov_idx = mov_idx[:18]
    slerp = Slerp(times, rot_objs)
    dt_results = []
    if mov_idx:
        mov_frames = []
        for i in mov_idx:
            if not Path(paths[i]).is_file():
                continue
            fr = extract_frame_edges(xyz, rot_objs[i].as_matrix(), trans[i], cal, paths[i])
            if fr is not None:
                fr["pose_idx"] = i
                fr["pts_world"] = fr["pts"] @ rot_objs[i].as_matrix().T + trans[i][None, :]
                mov_frames.append(fr)
        print(f"Sweeping time offset across {len(mov_frames)} rotating frames:")
        for ddt_ms in (-60, -50, -40, -30, -20, -15, -10, -5, 0, 5, 10, 20, 30):
            ddt = ddt_ms * 1e-3
            shifted = []
            for fr in mov_frames:
                t_q = np.clip(times[fr["pose_idx"]] + ddt, times[0], times[-1])
                R_q = slerp(t_q).as_matrix()
                t_q_pos = np.array([np.interp(t_q, times, trans[:, k]) for k in range(3)])
                fr2 = dict(fr)
                fr2["pts"] = (fr["pts_world"] - t_q_pos[None, :]) @ R_q
                shifted.append(fr2)
            _, st = eval_residuals(shifted, R_6, P_6, cal)
            row = {
                "ddt_ms": ddt_ms,
                "total_img_time_offset_ms": round(cal["dt"] * 1000 + ddt_ms, 1),
                "median_px": st["all"]["median_px"],
                "inlier_2px": st["all"]["inlier_frac_2px"],
                "inlier_3px": st["all"]["inlier_frac_3px"],
            }
            dt_results.append(row)
            print(" ", row)

    render_overlay(val_frames, cal, R0, P0, R_6, P_6, out_dir / "val_edge_overlay_v2.jpg")
    report = {
        "Rcl_before": R0.flatten().tolist(),
        "Pcl_before": P0.tolist(),
        "Rcl_6dof": R_6.flatten().tolist(),
        "Pcl_6dof": P_6.tolist(),
        "dR_6dof_deg": np.degrees(x_cur[:3]).tolist(),
        "dP_6dof_mm": (x_cur[3:6] * 1000.0).tolist(),
        "before_train": before_train,
        "before_val": before_val,
        "s6_train": s6_train,
        "s6_val": s6_val,
        "dt_sweep": dt_results,
    }
    (out_dir / "report_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
