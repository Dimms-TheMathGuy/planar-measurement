"""Synthetic-but-realistic dataset for the ArUco planar measurement PoC.

Real images are used as the printed surface of 12 planar targets. A virtual
ArUco marker is pasted on each target, then every photo is rendered with a
pinhole camera (per-phone intrinsics + lens distortion) following the same
capture protocol we plan to use for real data:

    12 targets x 3 phones x 3 planned distances x 4 planned angles = 432 photos

Only the ground truth (true size, true camera pose) is invented here.
Every estimated number (distance, angle, width, height) comes from the CV
pipeline: cv2.aruco detection -> solvePnP (IPPE_SQUARE) -> homography.

    python generate.py --seed 0 --out runs/seed0 --save-images
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
IMG_W, IMG_H = 2016, 1512          # half of a 12 MP 4:3 phone photo (for speed)
ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
TAP_SIGMA_PX = 3.0                 # user taps the 4 target corners in the app
LABEL_RELIABLE, LABEL_UNCERTAIN = 0.02, 0.05   # relative size error thresholds

# target_id: (source image, type, width_cm, height_cm, marker_cm, texture)
TARGETS = {
    "T01": ("imageTextN.png",   "dokumen A4",        29.7,  21.0,  5, "rendah"),
    "T02": ("sudoku.png",       "halaman koran",     28.0,  28.0,  5, "sedang"),
    "T03": ("box.png",          "kotak produk",      32.0,  22.0,  5, "tinggi"),
    "T04": ("HappyFish.jpg",    "poster A3",         42.0,  29.7,  5, "rendah"),
    "T05": ("starry_night.jpg", "poster A2",         59.4,  42.0, 10, "tinggi"),
    "T06": ("baboon.jpg",       "bingkai foto",      50.0,  50.0, 10, "tinggi"),
    "T07": ("fruits.jpg",       "papan menu",        60.0,  45.0, 10, "sedang"),
    "T08": ("pic1.png",         "whiteboard",       120.0,  90.0, 10, "rendah"),
    "T09": ("leuvenA.jpg",      "print mural",      100.0,  75.0, 10, "tinggi"),
    "T10": ("building.jpg",     "banner",           150.0, 100.0, 15, "sedang"),
    "T11": ("graf1.png",        "dinding grafiti",  300.0, 240.0, 15, "tinggi"),
    "T12": ("brick.png",        "dinding bata",     200.0, 150.0, 15, "berulang"),
}
BACKGROUNDS = ["basketball1.png", "home.jpg", "aero1.jpg", "messi5.jpg",
               "butterfly.jpg", "orange.jpg"]

# main 1x camera; 35mm-equivalent focal lengths are approximate -> replace with
# your own checkerboard calibration later
DEVICES = {
    "iPhone 16":   dict(f_eq=26.0, k1=0.03, noise=1.0, sharpen=0.6),
    "Xiaomi 14T":  dict(f_eq=23.0, k1=0.05, noise=1.0, sharpen=0.8),
    "Realme 5 Pro": dict(f_eq=26.0, k1=0.08, noise=1.6, sharpen=0.3),
}
DIST_FACTORS = [1.0, 1.6, 2.4]     # near / mid / far, relative to "fits in frame"
ANGLES = [0, 20, 40, 60]
LIGHT = {"terang": 1.0, "redup": 0.45, "gelap": 0.2}


# ---------------------------------------------------------------- targets
def build_target(tid):
    src, kind, w_cm, h_cm, m_cm, texture = TARGETS[tid]
    img = cv2.imread(str(ASSETS / src))
    # crop the photo to the target's aspect ratio
    ih, iw = img.shape[:2]
    ar = w_cm / h_cm
    if iw / ih > ar:
        nw = int(ih * ar); img = img[:, (iw - nw) // 2:(iw - nw) // 2 + nw]
    else:
        nh = int(iw / ar); img = img[(ih - nh) // 2:(ih - nh) // 2 + nh]
    ppcm = min(40.0, 2400.0 / max(w_cm, h_cm))
    tw, th = round(w_cm * ppcm), round(h_cm * ppcm)
    tex = cv2.resize(img, (tw, th), interpolation=cv2.INTER_CUBIC)

    # paste the marker (black square + 1-module white quiet zone) near top-left
    side = round(m_cm * ppcm)
    module = side / 6.0
    off = round(max(2.0, 0.04 * min(w_cm, h_cm)) * ppcm + module)
    quiet = int(np.ceil(module))
    tex[off - quiet:off + side + quiet, off - quiet:off + side + quiet] = 255
    tex[off:off + side, off:off + side] = cv2.cvtColor(
        cv2.aruco.generateImageMarker(ARUCO, 0, side, borderBits=1), cv2.COLOR_GRAY2BGR)

    # ground truth in cm, pixel-centre convention X = (u + 0.5) / ppcm
    w_true, h_true = tw / ppcm, th / ppcm
    m_true = side / ppcm
    mx, my = off / ppcm, off / ppcm
    marker_cm = np.array([[mx, my], [mx + m_true, my],
                          [mx + m_true, my + m_true], [mx, my + m_true]])
    return dict(id=tid, kind=kind, texture=texture, tex=tex, ppcm=ppcm,
                w=w_true, h=h_true, m=m_true, marker_cm=marker_cm,
                corners_cm=np.array([[0, 0], [w_true, 0], [w_true, h_true], [0, h_true]]),
                cache={})


def blurred_texture(t, ratio):
    """Anti-alias the texture before it is shrunk by `ratio` (texture px / image px)."""
    key = round(np.log2(max(ratio, 1.0)) * 4) / 4
    if key not in t["cache"]:
        sigma = 0.45 * 2 ** key
        t["cache"][key] = t["tex"] if sigma < 0.5 else cv2.GaussianBlur(t["tex"], (0, 0), sigma)
    return t["cache"][key]


# ---------------------------------------------------------------- devices
def build_device(name, rng):
    d = DEVICES[name]
    f = IMG_W * d["f_eq"] / 34.6
    K = np.array([[f, 0, IMG_W / 2], [0, f, IMG_H / 2], [0, 0, 1]])
    dist = np.array([d["k1"], 0, 0, 0, 0])
    # calibration we would actually have (checkerboard): small errors
    K_cal = K.copy()
    K_cal[0, 0] *= 1 + rng.normal(0, 0.01); K_cal[1, 1] = K_cal[0, 0]
    K_cal[0, 2] += rng.normal(0, 4); K_cal[1, 2] += rng.normal(0, 4)
    dist_cal = dist * (1 + rng.normal(0, 0.1))
    # for every distorted output pixel: where is it in the ideal (undistorted) image
    gx, gy = np.meshgrid(np.arange(IMG_W, dtype=np.float32), np.arange(IMG_H, dtype=np.float32))
    pts = np.stack([gx.ravel(), gy.ravel()], 1)[:, None]
    ideal = cv2.undistortPoints(pts, K, dist, R=np.eye(3), P=K, criteria=(
        cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-6))
    return dict(name=name, K=K, dist=dist, K_cal=K_cal, dist_cal=dist_cal,
                ideal=ideal.reshape(-1, 2).astype(np.float64), **d)


# ---------------------------------------------------------------- camera pose
def look_at(C, P, roll):
    z = (P - C) / np.linalg.norm(P - C)
    x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    c, s = np.cos(roll), np.sin(roll)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
    return R, -R @ C


def sample_pose(t, dev, d_plan, a_plan, side, rng):
    """Photographer stands roughly at the planned mark; steps back if the target is cut off."""
    centre = np.array([t["w"] / 2, t["h"] / 2, 0])
    aim = centre + np.r_[rng.normal(0, 0.06, 2) * [t["w"], t["h"]], 0]
    d = d_plan * 100 * (1 + rng.normal(0, 0.05))
    a = np.radians(max(0.0, a_plan + rng.normal(0, 4)) if a_plan else abs(rng.normal(0, 3)))
    pitch = np.radians(rng.normal(0, 5))
    roll = np.radians(rng.normal(0, 3))
    stepped_back = 0
    for _ in range(15):
        u = np.array([side * np.sin(a) * np.cos(pitch), np.sin(pitch), -np.cos(a) * np.cos(pitch)])
        C = aim + d * u
        R, tv = look_at(C, aim, roll)
        corners3 = np.c_[t["corners_cm"], np.zeros(4)]
        proj, _ = cv2.projectPoints(corners3, cv2.Rodrigues(R)[0], tv, dev["K"], dev["dist"])
        proj = proj.reshape(-1, 2)
        m = 0.03 * IMG_W
        if (proj[:, 0].min() > m and proj[:, 0].max() < IMG_W - m and
                proj[:, 1].min() > m and proj[:, 1].max() < IMG_H - m):
            return R, tv, C, proj, stepped_back
        d *= 1.1; stepped_back += 1
    return R, tv, C, proj, stepped_back


# ---------------------------------------------------------------- rendering
def render(t, dev, R, tv, bg, light, glare, shadow, rng):
    K = dev["K"]
    zc = (R @ np.array([t["w"] / 2, t["h"] / 2, 0]) + tv)[2]
    ratio = t["ppcm"] / (K[0, 0] / zc)
    tex = blurred_texture(t, ratio)
    p = t["ppcm"]
    A = np.array([[1 / p, 0, 0.5 / p], [0, 1 / p, 0.5 / p], [0, 0, 1]])
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], tv]) @ A          # texture px -> ideal px
    q = np.c_[dev["ideal"], np.ones(len(dev["ideal"]))] @ np.linalg.inv(Hm).T
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = (q[:, 0] / q[:, 2]).reshape(IMG_H, IMG_W).astype(np.float32)
        my = (q[:, 1] / q[:, 2]).reshape(IMG_H, IMG_W).astype(np.float32)
    th, tw = tex.shape[:2]
    inside = (q[:, 2].reshape(IMG_H, IMG_W) > 0) & (mx >= 0) & (mx <= tw - 1) & (my >= 0) & (my <= th - 1)
    warped = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = np.where(inside[..., None], warped, bg)

    lin = (img.astype(np.float32) / 255) ** 2.2
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)
    r2 = ((xx - IMG_W / 2) ** 2 + (yy - IMG_H / 2) ** 2) / (IMG_W / 2) ** 2
    lin *= (1 - 0.25 * r2)[..., None]                               # vignetting
    if shadow:
        ang = rng.uniform(0, np.pi)
        s = (xx - rng.uniform(0.3, 0.7) * IMG_W) * np.cos(ang) + (yy - rng.uniform(0.3, 0.7) * IMG_H) * np.sin(ang)
        lin *= (1 - 0.55 / (1 + np.exp(-s / 25)))[..., None]
    if glare:
        ys, xs = np.nonzero(inside[::8, ::8])
        k = rng.integers(len(ys))
        cy, cx = ys[k] * 8, xs[k] * 8
        sg = rng.uniform(0.04, 0.12) * IMG_W
        lin += (rng.uniform(0.6, 1.6) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sg ** 2)))[..., None]
    gain = LIGHT[light] * rng.uniform(0.85, 1.15)
    lin *= gain

    # optics: hand shake (longer exposure when dark) + focus
    L = min(18.0, rng.exponential(1.2) / np.sqrt(gain))
    if L > 1:
        k = np.zeros((int(L) * 2 + 1,) * 2, np.float32)
        c = int(L); a = rng.uniform(0, np.pi)
        cv2.line(k, (int(c - L * np.cos(a)), int(c - L * np.sin(a))),
                 (int(c + L * np.cos(a)), int(c + L * np.sin(a))), 1, 1)
        lin = cv2.filter2D(lin, -1, k / k.sum())
    focus = rng.uniform(1.5, 3.0) if rng.random() < 0.05 else rng.uniform(0, 1.0)  # 5 % misfocus
    if focus > 0.3:
        lin = cv2.GaussianBlur(lin, (0, 0), focus)

    # sensor noise, then auto-exposure amplifies it
    sigma = dev["noise"] * (0.002 + 0.008 * np.sqrt(np.clip(lin, 0, None)))
    lin = lin + rng.normal(0, 1, lin.shape).astype(np.float32) * sigma
    ae = np.clip(0.18 / max(np.median(lin), 1e-4), 0.5, 4.0)
    out = (np.clip(lin * ae, 0, 1) ** (1 / 2.2) * 255).astype(np.float32)
    blur = cv2.GaussianBlur(out, (0, 0), 1.2)
    out = np.clip(out + dev["sharpen"] * (out - blur), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(88, 96))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR), enc, dict(motion_px=L, focus_sigma=focus, exposure_gain=gain * ae)


# ---------------------------------------------------------------- measurement (CV only)
def detect(gray):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(ARUCO, params).detectMarkers(gray)
    if ids is None or 0 not in ids.ravel():
        return None
    return corners[list(ids.ravel()).index(0)].reshape(4, 2).astype(np.float64)


def cond_number(src, dst):
    def norm(p):
        c = p.mean(0); s = np.sqrt(2) / np.linalg.norm(p - c, axis=1).mean()
        return (p - c) * s
    a, b = norm(src), norm(dst)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    s = np.linalg.svd(np.array(rows), compute_uv=False)
    return s[0] / max(s[7], 1e-12)


def measure(photo, taps, dev, m_cm, clahe_mode):
    """Everything here uses only the photo, the tapped corners, the calibration and the marker size."""
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    used_clahe = 0
    if clahe_mode == "always":
        gray = clahe.apply(gray); used_clahe = 1
    mk = detect(gray)
    if mk is None and clahe_mode == "fallback":
        gray = clahe.apply(gray); used_clahe = 1
        mk = detect(gray)
    row = dict(detected=int(mk is not None), used_clahe=used_clahe)
    if mk is None:
        return row
    K, dist = dev["K_cal"], dev["dist_cal"]
    und = lambda p: cv2.undistortPoints(p.reshape(-1, 1, 2), K, dist, R=np.eye(3), P=K).reshape(-1, 2)
    mk_u, taps_u = und(mk), und(taps)

    h = m_cm / 2   # IPPE_SQUARE order; matches ArUco corner order TL, TR, BR, BL
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, mk_u, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    errs = np.asarray(errs).ravel()
    best = int(np.argmin(errs))
    Rm = cv2.Rodrigues(rvecs[best])[0]
    tm = tvecs[best].ravel()
    normal = Rm[:, 2]
    est_angle = np.degrees(np.arccos(abs(normal @ tm) / np.linalg.norm(tm)))

    # homography image -> marker plane (cm), then measure the tapped quad
    plane = obj[:, :2]
    Hp = cv2.getPerspectiveTransform(mk_u.astype(np.float32), plane.astype(np.float32))
    q = cv2.perspectiveTransform(taps_u.reshape(-1, 1, 2), Hp).reshape(-1, 2)
    width = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    height = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2

    side_px = np.mean([np.linalg.norm(mk[i] - mk[(i + 1) % 4]) for i in range(4)])
    x0, y0 = np.floor(mk.min(0)).astype(int); x1, y1 = np.ceil(mk.max(0)).astype(int)
    roi = gray[max(y0, 0):y1, max(x0, 0):x1]
    quad = np.zeros_like(gray); cv2.fillConvexPoly(quad, taps.astype(np.int32), 255)
    orb = cv2.ORB_create(nfeatures=2000).detect(gray, quad)
    area = max(cv2.contourArea(taps.astype(np.float32)), 1.0)
    row.update(
        est_jarak_m=np.linalg.norm(tm) / 100, est_sudut_deg=est_angle,
        est_lebar_cm=width, est_tinggi_cm=height,
        marker_side_px=side_px, marker_area_frac=side_px ** 2 / (IMG_W * IMG_H),
        pnp_reproj_px=float(errs[best]),
        ippe_ambiguity=float(errs.min() / max(errs.max(), 1e-9)) if len(errs) > 1 else 0.0,
        log_cond=float(np.log10(cond_number(mk_u, plane))),
        extrap_ratio=float(np.linalg.norm(q, axis=1).max() / m_cm),
        blur_marker=float(cv2.Laplacian(roi, cv2.CV_64F).var()),
        brightness_marker=float(roi.mean()), contrast_marker=float(roi.std()),
        saturated_frac=float((gray[quad > 0] >= 250).mean()),
        orb_kp=len(orb), orb_density=len(orb) / area * 1e4,
    )
    return row


# ---------------------------------------------------------------- one photo
TG, DV, BG = {}, {}, {}


def init(seed):
    rng = np.random.default_rng(seed + 999)
    for k in TARGETS:
        TG[k] = build_target(k)
    for k in DEVICES:
        DV[k] = build_device(k, rng)
    for k in BACKGROUNDS:
        b = cv2.resize(cv2.imread(str(ASSETS / k)), (IMG_W, IMG_H))
        BG[k] = cv2.GaussianBlur(b, (0, 0), 4)


def make_photo(job):
    rng = np.random.default_rng(job["rng_seed"])
    t, dev = TG[job["target_id"]], DV[job["device"]]
    R, tv, C, true_px, stepped = sample_pose(t, dev, job["jarak_rencana_m"], job["sudut_rencana_deg"],
                                            1 if job["sisi"] == "kanan" else -1, rng)
    glare, shadow = rng.random() < 0.15, rng.random() < 0.15
    photo, enc, cam = render(t, dev, R, tv, BG[job["background"]], job["cahaya"], glare, shadow, rng)
    if job["save_dir"]:
        (Path(job["save_dir"]) / f"{job['photo_id']}.jpg").write_bytes(enc.tobytes())

    mc = np.r_[t["marker_cm"].mean(0), 0]
    v = C - mc
    taps = true_px + rng.normal(0, TAP_SIGMA_PX, true_px.shape)
    row = dict(job, silau=int(glare), bayangan=int(shadow), mundur_kali=stepped,
               gt_jarak_m=np.linalg.norm(v) / 100,
               gt_sudut_deg=np.degrees(np.arccos(abs(v[2]) / np.linalg.norm(v))),
               gt_lebar_cm=t["w"], gt_tinggi_cm=t["h"], **cam)
    row.pop("save_dir"); row.pop("rng_seed")
    for mode in ["none", "always", "fallback"]:
        m = measure(photo, taps, dev, t["m"], mode)
        sfx = "" if mode == "fallback" else f"__{mode}"
        if m["detected"]:
            m["rel_error"] = max(abs(m["est_lebar_cm"] - t["w"]) / t["w"],
                                 abs(m["est_tinggi_cm"] - t["h"]) / t["h"])
            m["error_cm"] = max(abs(m["est_lebar_cm"] - t["w"]), abs(m["est_tinggi_cm"] - t["h"]))
        if mode == "fallback":
            row.update(m)
        else:
            row.update({f"{k}{sfx}": m.get(k, np.nan) for k in ["detected", "rel_error"]})
    e = row.get("rel_error", np.nan)
    row["label"] = ("Retake" if not row["detected"] or e > LABEL_UNCERTAIN
                    else "Reliable" if e <= LABEL_RELIABLE else "Uncertain")
    return row


def build_jobs(seed, save_dir):
    rng = np.random.default_rng(seed)
    jobs = []
    for ti, (tid, (_, _, w, h, _, _)) in enumerate(TARGETS.items()):
        for di, dname in enumerate(DEVICES):
            f = IMG_W * 26.0 / 34.6        # same tape marks for every phone (26 mm reference)
            fit = max(w / 0.75 / IMG_W, h / 0.75 / IMG_H) * f / 100   # m where target fills 75 %
            session = f"S{ti + 1:02d}{di + 1}"
            light = rng.choice(list(LIGHT), p=[0.5, 0.35, 0.15])
            bg = rng.choice(BACKGROUNDS)
            for fct in DIST_FACTORS:
                step = 0.25 if fit * fct < 1.5 else 0.5             # tape marks on the floor
                d_plan = max(0.3, round(fit * fct / step) * step)
                for a in ANGLES:
                    pid = f"{tid}_{dname.split()[0][:2].upper()}_{d_plan:.1f}m_{a:02d}"
                    jobs.append(dict(photo_id=pid, target_id=tid, session_id=session, device=dname,
                                     jarak_rencana_m=d_plan, sudut_rencana_deg=a,
                                     sisi=rng.choice(["kiri", "kanan"]) if a else "depan",
                                     cahaya=light, background=bg, rng_seed=int(rng.integers(2**31)),
                                     save_dir=str(save_dir) if save_dir else ""))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/seed0")
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    img_dir = out / "photos" if args.save_images else None
    if img_dir: img_dir.mkdir(exist_ok=True)

    jobs = build_jobs(args.seed, img_dir)
    with Pool(args.workers, initializer=init, initargs=(args.seed,)) as pool:
        rows = []
        for i, r in enumerate(pool.imap(make_photo, jobs, chunksize=4)):
            rows.append(r)
            if (i + 1) % 48 == 0: print(f"{i + 1}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "photos.csv", index=False)

    init(args.seed)
    tg = pd.DataFrame([dict(target_id=k, jenis=t["kind"], tekstur=t["texture"], sumber_gambar=TARGETS[k][0],
                            lebar_cm=round(t["w"], 2), tinggi_cm=round(t["h"], 2),
                            marker_size_cm=round(t["m"], 3)) for k, t in TG.items()])
    tg.to_csv(out / "targets.csv", index=False)
    cal = {k: dict(K_true=d["K"].tolist(), dist_true=d["dist"].tolist(),
                   K_calibrated=d["K_cal"].tolist(), dist_calibrated=d["dist_cal"].tolist())
           for k, d in DV.items()}
    (out / "calibration.json").write_text(json.dumps(cal, indent=1))
    print(df.label.value_counts(), f"\ndetected: {df.detected.mean():.3f}")
