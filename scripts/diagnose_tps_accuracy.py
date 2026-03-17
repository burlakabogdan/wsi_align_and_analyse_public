#!/usr/bin/env python3
"""
Diagnose TPS vs Affine accuracy for specific features.

Shows:
  1. Source / affine / TPS coordinates for given GUIDs
  2. TPS warp field src_pts / dst_pts ranges and stats
  3. What affine-M predicts at TPS landmark positions (residual mismatch)
  4. Per-landmark LOO TRE (leave-one-out target registration error)

Usage:
    python scripts/diagnose_tps_accuracy.py
    python scripts/diagnose_tps_accuracy.py --guids fc728532-... 4843156e-...
    python scripts/diagnose_tps_accuracy.py --mpp 0.5
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np

DEFAULT_PROJECT_GUID = "37593a69-b10b-456d-a52a-c17f35058fb6"
DEFAULT_TARGET_ID = 1   # FOXP3
DEFAULT_DONOR_ID  = 2   # CD3
DEFAULT_GUIDS = [
    "fc728532-8004-4157-9430-0062a05a5979",
    "4843156e-b641-4d84-95af-f5aadbc47dde",
]


# ── DB helpers ────────────────────────────────────────────────────────────────

def _resolve_db(repo_root: Path, project_guid: str) -> Path:
    gdb = repo_root / "data" / "global.db"
    con = sqlite3.connect(str(gdb))
    row = con.execute(
        "SELECT db_dir FROM global_projects WHERE guid = ?", (project_guid,)
    ).fetchone()
    con.close()
    if not row:
        raise RuntimeError(f"GUID not found: {project_guid}")
    db_dir = row[0]
    return repo_root / "data" / db_dir / f"{db_dir}.db"


def _slide_row(con: sqlite3.Connection, wsi_id: int) -> dict:
    row = con.execute(
        "SELECT id, pos_x, pos_y, m00, m01, m02, m10, m11, m12 "
        "FROM wsi_files WHERE id = ?", (wsi_id,)
    ).fetchone()
    if not row:
        raise RuntimeError(f"WSI {wsi_id} not found")
    k = ["id", "pos_x", "pos_y", "m00", "m01", "m02", "m10", "m11", "m12"]
    return dict(zip(k, row))


def _slide_T(s: dict) -> np.ndarray:
    """Full 3x3: T(pos_x, pos_y) @ A(m00..m12)."""
    A = np.array([
        [s["m00"], s["m01"], s["m02"]],
        [s["m10"], s["m11"], s["m12"]],
        [0.0,      0.0,      1.0     ],
    ])
    T = np.array([
        [1.0, 0.0, float(s["pos_x"] or 0)],
        [0.0, 1.0, float(s["pos_y"] or 0)],
        [0.0, 0.0, 1.0],
    ])
    return T @ A


def _centroid(geometry_json: str | None) -> tuple[float, float] | None:
    if not geometry_json:
        return None
    try:
        geom = json.loads(geometry_json)
        coords = geom["coordinates"][0]
        if len(coords) > 1 and coords[0] == coords[-1]:
            coords = coords[:-1]
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        return sum(xs) / len(xs), sum(ys) / len(ys)
    except Exception:
        return None


# ── TPS (self-contained, no warp_field import needed) ────────────────────────

def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r2 == 0.0, 0.0, r2 * np.log(r2))


def _tps_predict(src_pts: np.ndarray, dst_pts: np.ndarray,
                 query: np.ndarray, reg: float = 0.0) -> np.ndarray:
    """Minimal TPS: fit on (src_pts, dst_pts), predict at query."""
    src_c = np.mean(src_pts, axis=0)
    src_s = float(np.sqrt(np.mean(np.sum((src_pts - src_c)**2, axis=1))))
    dst_c = np.mean(dst_pts, axis=0)
    dst_s = float(np.sqrt(np.mean(np.sum((dst_pts - dst_c)**2, axis=1))))

    sn = (src_pts - src_c) / src_s
    dn = (dst_pts - dst_c) / dst_s
    qn = (query    - src_c) / src_s

    n = sn.shape[0]
    diff = sn[:, None] - sn[None, :]
    K = _tps_kernel(np.sum(diff**2, axis=2))
    if reg > 0:
        K += reg * np.eye(n)
    P = np.hstack([np.ones((n, 1)), sn])
    L = np.zeros((n+3, n+3))
    L[:n, :n] = K; L[:n, n:] = P; L[n:, :n] = P.T
    cx = np.linalg.solve(L, np.concatenate([dn[:, 0], np.zeros(3)]))
    cy = np.linalg.solve(L, np.concatenate([dn[:, 1], np.zeros(3)]))

    Kq_diff = qn[:, None] - sn[None, :]
    Kq = _tps_kernel(np.sum(Kq_diff**2, axis=2))
    Pq = np.hstack([np.ones((len(qn), 1)), qn])
    phi = np.hstack([Kq, Pq])
    xo = phi @ cx
    yo = phi @ cy
    result_n = np.stack([xo, yo], axis=1)
    return result_n * dst_s + dst_c


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-guid", default=DEFAULT_PROJECT_GUID)
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--target-id", type=int, default=DEFAULT_TARGET_ID)
    ap.add_argument("--donor-id",  type=int, default=DEFAULT_DONOR_ID)
    ap.add_argument("--guids", nargs="*", default=DEFAULT_GUIDS)
    ap.add_argument("--mpp", type=float, default=0.0,
                    help="Microns-per-pixel for error conversion (0 = skip)")
    ap.add_argument("--class-affine", default="cd3_affine")
    ap.add_argument("--class-tps",    default="cd3_parwise")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    db_path = _resolve_db(repo_root, args.project_guid)
    print(f"DB: {db_path}\n")

    con = sqlite3.connect(str(db_path))
    try:
        _run(con, args)
    finally:
        con.close()


def _run(con: sqlite3.Connection, args) -> None:
    src_row = _slide_row(con, args.donor_id)
    tgt_row = _slide_row(con, args.target_id)

    src_T   = _slide_T(src_row)
    tgt_T   = _slide_T(tgt_row)
    tgt_T_inv = np.linalg.inv(tgt_T)
    M = tgt_T_inv @ src_T

    mpp = float(args.mpp)

    # ── Section 1: slide transforms ───────────────────────────────────────────
    print("=" * 64)
    print("SLIDE TRANSFORMS")
    print("=" * 64)
    for label, s in [("SOURCE (donor)", src_row), ("TARGET", tgt_row)]:
        print(f"\n  {label}  id={s['id']}")
        print(f"    pos_x={s['pos_x']:.4f}  pos_y={s['pos_y']:.4f}")
        print(f"    m00={s['m00']:.4f} m01={s['m01']:.4f} m02={s['m02']:.4f}")
        print(f"    m10={s['m10']:.4f} m11={s['m11']:.4f} m12={s['m12']:.4f}")

    print(f"\n  M = tgt_T_inv @ src_T:")
    print(f"    [[{M[0,0]:.4f}, {M[0,1]:.4f}, {M[0,2]:.4f}]")
    print(f"     [{M[1,0]:.4f}, {M[1,1]:.4f}, {M[1,2]:.4f}]]")
    print(f"  → Affine X-shift: {M[0,2]:.2f} px,  Y-shift: {M[1,2]:.2f} px")

    # ── Section 2: TPS warp field ─────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("TPS WARP FIELD")
    print("=" * 64)

    tps_row = con.execute(
        "SELECT warp_data, n_landmarks, regularization "
        "FROM wsi_tps_warp_fields "
        "WHERE moving_wsi_id = ? AND ref_wsi_id = ?",
        (args.donor_id, args.target_id)
    ).fetchone()

    if tps_row is None:
        print("  [!] No TPS warp field found in DB.")
        src_pts = dst_pts = None
        reg = 0.0
    else:
        warp_data = json.loads(tps_row[0])
        reg = float(tps_row[2] or 0)
        src_pts = np.asarray(warp_data["src_pts"], dtype=np.float64)
        dst_pts = np.asarray(warp_data["dst_pts"], dtype=np.float64)
        n = len(src_pts)

        print(f"\n  Landmarks: {n},  regularization: {reg}")
        print(f"  src_pts  x=[{src_pts[:,0].min():.0f}..{src_pts[:,0].max():.0f}]"
              f"  y=[{src_pts[:,1].min():.0f}..{src_pts[:,1].max():.0f}]")
        print(f"  dst_pts  x=[{dst_pts[:,0].min():.0f}..{dst_pts[:,0].max():.0f}]"
              f"  y=[{dst_pts[:,1].min():.0f}..{dst_pts[:,1].max():.0f}]")

        # What does affine-M predict at src_pts?
        ones = np.ones((n, 1))
        src_h = np.hstack([src_pts, ones])           # N×3
        aff_at_ctrl = (M @ src_h.T)[:2].T            # N×2

        dx_aff_vs_dst = aff_at_ctrl[:, 0] - dst_pts[:, 0]
        dy_aff_vs_dst = aff_at_ctrl[:, 1] - dst_pts[:, 1]
        dist_aff_vs_dst = np.linalg.norm(aff_at_ctrl - dst_pts, axis=1)

        print(f"\n  Affine-M at control points vs dst_pts:")
        print(f"    mean |Δ|: {dist_aff_vs_dst.mean():.1f} px"
              + (f"  ({dist_aff_vs_dst.mean()*mpp:.2f} µm)" if mpp else ""))
        print(f"    max  |Δ|: {dist_aff_vs_dst.max():.1f} px")
        print(f"    systematic Δx: {dx_aff_vs_dst.mean():.1f} ± {dx_aff_vs_dst.std():.1f} px")
        print(f"    systematic Δy: {dy_aff_vs_dst.mean():.1f} ± {dy_aff_vs_dst.std():.1f} px")

        # LOO TRE for TPS
        print(f"\n  TPS leave-one-out TRE per landmark:")
        loo_errs = []
        print(f"    {'#':>3}  {'src_x':>8}  {'src_y':>8}  {'dst_x':>8}  {'dst_y':>8}"
              f"  {'TPS_x':>8}  {'TPS_y':>8}  {'|err|':>8}"
              + ("  µm" if mpp else ""))
        print("    " + "─" * (80 if mpp else 72))
        for i in range(n):
            mask = np.arange(n) != i
            pred = _tps_predict(
                src_pts[mask], dst_pts[mask],
                src_pts[i:i+1], reg=reg
            )[0]
            err = float(np.linalg.norm(pred - dst_pts[i]))
            loo_errs.append(err)
            mu = f"  {err*mpp:.2f}" if mpp else ""
            print(f"    {i:>3}  {src_pts[i,0]:>8.0f}  {src_pts[i,1]:>8.0f}"
                  f"  {dst_pts[i,0]:>8.0f}  {dst_pts[i,1]:>8.0f}"
                  f"  {pred[0]:>8.0f}  {pred[1]:>8.0f}  {err:>8.1f}{mu}")
        loo_arr = np.array(loo_errs)
        print(f"\n  LOO TRE — mean: {loo_arr.mean():.1f} px"
              + (f" ({loo_arr.mean()*mpp:.2f} µm)" if mpp else "")
              + f"  max: {loo_arr.max():.1f} px")

    # ── Section 3: specific GUIDs ─────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("SPECIFIC FEATURE GUIDs")
    print("=" * 64)

    for guid in args.guids:
        print(f"\n  GUID: {guid}")

        # source feature
        src_feat = con.execute(
            "SELECT id, geometry_json "
            "FROM features "
            "WHERE guid_qupath = ? AND wsi_id = ? AND is_transferred = 0",
            (guid, args.donor_id)
        ).fetchone()

        # affine transferred feature
        aff_feat = con.execute(
            "SELECT id, exported_geometry_json "
            "FROM features "
            "WHERE guid_qupath = ? AND wsi_id = ? AND is_transferred = 1 "
            "  AND COALESCE(exported_class_name, class_name) = ?",
            (guid, args.target_id, args.class_affine)
        ).fetchone()

        # TPS transferred feature
        tps_feat = con.execute(
            "SELECT id, exported_geometry_json "
            "FROM features "
            "WHERE guid_qupath = ? AND wsi_id = ? AND is_transferred = 1 "
            "  AND COALESCE(exported_class_name, class_name) = ?",
            (guid, args.target_id, args.class_tps)
        ).fetchone()

        # Source centroid
        src_cen = _centroid(src_feat[1] if src_feat else None)
        aff_cen = _centroid(aff_feat[1] if aff_feat else None)
        tps_cen = _centroid(tps_feat[1] if tps_feat else None)

        if src_cen:
            print(f"    SOURCE  (slide-local):  x={src_cen[0]:>10.1f}  y={src_cen[1]:>10.1f}")

            # what does M predict?
            vec = np.array([src_cen[0], src_cen[1], 1.0])
            m_pred = M @ vec
            print(f"    AFFINE-M prediction:    x={m_pred[0]:>10.1f}  y={m_pred[1]:>10.1f}")

            # what does TPS predict?
            if src_pts is not None:
                q = np.array([[src_cen[0], src_cen[1]]])
                tps_pred = _tps_predict(src_pts, dst_pts, q, reg=reg)[0]
                print(f"    TPS prediction:         x={tps_pred[0]:>10.1f}  y={tps_pred[1]:>10.1f}")
                delta_m_tps = tps_pred - m_pred[:2]
                print(f"    TPS - Affine-M:         Δx={delta_m_tps[0]:>+8.1f}  Δy={delta_m_tps[1]:>+8.1f}"
                      + (f"  = {math.hypot(*delta_m_tps)*mpp:.2f} µm" if mpp else
                         f"  = {math.hypot(*delta_m_tps):.1f} px"))
        else:
            print(f"    SOURCE: not found")

        if aff_cen:
            print(f"    AFFINE result (in DB):  x={aff_cen[0]:>10.1f}  y={aff_cen[1]:>10.1f}")
        else:
            print(f"    AFFINE: not found in DB")

        if tps_cen:
            print(f"    TPS result (in DB):     x={tps_cen[0]:>10.1f}  y={tps_cen[1]:>10.1f}")
        else:
            print(f"    TPS: not found in DB")

        if aff_cen and tps_cen:
            dx = tps_cen[0] - aff_cen[0]
            dy = tps_cen[1] - aff_cen[1]
            d  = math.hypot(dx, dy)
            mu = f"  = {d*mpp:.2f} µm" if mpp else ""
            print(f"    TPS - Affine (stored):  Δx={dx:>+8.1f}  Δy={dy:>+8.1f}  |Δ|={d:.1f} px{mu}")

    # ── Section 4: systematic offset summary ──────────────────────────────────
    if src_pts is not None:
        print("\n" + "=" * 64)
        print("ROOT CAUSE ANALYSIS")
        print("=" * 64)

        ones = np.ones((len(src_pts), 1))
        aff_at_ctrl = (M @ np.hstack([src_pts, ones]).T)[:2].T

        mean_dy_tps  = np.mean(dst_pts[:, 1] - src_pts[:, 1])
        mean_dy_aff  = np.mean(aff_at_ctrl[:, 1] - src_pts[:, 1])
        mean_dy_diff = np.mean(dst_pts[:, 1] - aff_at_ctrl[:, 1])

        mean_dx_tps  = np.mean(dst_pts[:, 0] - src_pts[:, 0])
        mean_dx_aff  = np.mean(aff_at_ctrl[:, 0] - src_pts[:, 0])
        mean_dx_diff = np.mean(dst_pts[:, 0] - aff_at_ctrl[:, 0])

        print(f"\n  Mean Y-shift:")
        print(f"    TPS landmarks (dst_y - src_y):          {mean_dy_tps:>+10.2f} px")
        print(f"    Affine-M at ctrl (aff_y - src_y):       {mean_dy_aff:>+10.2f} px")
        print(f"    Landmark residual (dst_y - aff_y):      {mean_dy_diff:>+10.2f} px  ← TPS over-correction")

        print(f"\n  Mean X-shift:")
        print(f"    TPS landmarks (dst_x - src_x):          {mean_dx_tps:>+10.2f} px")
        print(f"    Affine-M at ctrl (aff_x - src_x):       {mean_dx_aff:>+10.2f} px")
        print(f"    Landmark residual (dst_x - aff_x):      {mean_dx_diff:>+10.2f} px")

        print(f"""
  INTERPRETATION:
    If "Landmark residual Y" ≈ +190 px → TPS dst_pts are systematically
    {abs(mean_dy_diff):.0f} px too HIGH compared to what affine predicts.
    Possible causes:
      A) Landmark dialog scale_y bug (thumbnail height mismatch)
      B) Landmarks placed on wrong tiles / with canvas offset included
      C) The actual tissue IS misaligned by ~{abs(mean_dy_diff):.0f} px in Y
         but affine cannot capture it (only canvas pos_y difference is used)

    If cause is (C): affine is systematically WRONG (missing Y alignment),
    TPS is correct, and the viewer shows affine as "better" because both
    slides overlap in canvas at same Y — but features are not truly aligned.

    Run with --mpp <value> to convert px errors to microns.
""")


if __name__ == "__main__":
    main()
