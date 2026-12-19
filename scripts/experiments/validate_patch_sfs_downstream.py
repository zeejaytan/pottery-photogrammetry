#!/usr/bin/env python3
"""Ticket 04 Test 2: SfS++ downstream gap patch validation.

Subcommands:
  prepare  --corpus <dir> --pot <Pot_X> --piece <Pot_X_Piece_NN> --work-dir <dir>
           copies one piece's mesh/point/axis out of the read-only corpus, converts
           the mesh to PLY, checks mm scale from its bounding box, runs the ticket 03
           patch CLI at --mm-per-unit 1, and exports a patched corpus variant plus a
           gap report.  Fails stop with exit 3 if any defect failed or nothing was
           repaired (never works around a patch fault).
  evaluate --piece <Pot_X_Piece_NN> --orig-mesh <obj> --patched-ply <ply>
           --gap-report <json> --orig-bl0 <p1> <p2> <p3>
           --patched-bl0 <p1> <p2> <p3> [--author-bl0 <pcd>] --out-dir <dir>
           compares three original and three patched Bl0 builds against the
           original run-to-run spread and the false-gap / new-rim segments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PIPELINE_DIR = REPO_ROOT / "pipeline"
for _p in (str(PIPELINE_DIR), str(PIPELINE_DIR / "bin"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lib import hole_patch as hp  # noqa: E402

PATCH_CLI = PIPELINE_DIR / "bin" / "patch_clamp_holes.py"
BBOX_MIN_MM = 20.0
BBOX_MAX_MM = 400.0
REMOVED_POINT_TOL_MM = 0.2
GAP_RADIUS_MM = 2.0
INFERRED_RADIUS_MM = 2.0
RIM_RADIUS_MM = 2.0


def md5_file(path):
    h = hashlib.md5()
    with open(str(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_pcd_header(path):
    header = {}
    with open(str(path), "rb") as fh:
        while True:
            line = fh.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").strip()
            if not text or text.startswith("#"):
                continue
            parts = text.split()
            key = parts[0].upper()
            if key == "DATA":
                header["DATA"] = parts[1].lower() if len(parts) > 1 else "ascii"
                header["_data_offset"] = fh.tell()
                break
            header[key] = parts[1:]
    if "DATA" not in header:
        raise ValueError("PCD header missing DATA line: %s" % path)
    fields = header.get("FIELDS") or header.get("FIELD") or []
    header["FIELDS"] = fields
    nf = len(fields)
    header["SIZE"] = [int(x) for x in (header.get("SIZE") or ["4"] * nf)]
    header["TYPE"] = header.get("TYPE") or ["F"] * nf
    header["COUNT"] = [int(x) for x in (header.get("COUNT") or ["1"] * nf)]
    npoints = header.get("POINTS")
    if npoints is not None:
        header["POINTS_N"] = int(npoints[0])
    else:
        w = int((header.get("WIDTH") or ["0"])[0])
        h = int((header.get("HEIGHT") or ["1"])[0])
        header["POINTS_N"] = w * h
    return header


def _dtype_for_pcd(header):
    dt_fields = []
    for name, size, typ, count in zip(
        header["FIELDS"], header["SIZE"], header["TYPE"], header["COUNT"]
    ):
        t = typ.upper()
        if t == "F":
            code = "f%d" % size
        elif t == "I":
            code = "i%d" % size
        elif t == "U":
            code = "u%d" % size
        else:
            code = "u%d" % size
        if count == 1:
            dt_fields.append((name, "<" + code))
        else:
            dt_fields.append((name, "<" + code, (count,)))
    return np.dtype(dt_fields)


def read_pcd(path, keep_tokens=False):
    """Read an ASCII or binary PCD.  Returns dict with xyz/normals/tokens."""
    path = Path(path)
    header = _parse_pcd_header(path)
    fields = header["FIELDS"]
    mode = header["DATA"]
    npoints = int(header["POINTS_N"])
    xyz = np.zeros((npoints, 3), dtype=np.float64)
    normals = np.zeros((npoints, 3), dtype=np.float64)
    has_normals = all(k in fields for k in ("normal_x", "normal_y", "normal_z"))
    tokens = None
    with open(str(path), "rb") as fh:
        fh.seek(int(header["_data_offset"]))
        data = fh.read()
    if mode == "ascii":
        text = data.decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) < npoints:
            npoints = len(lines)
            xyz = xyz[:npoints]
            normals = normals[:npoints]
        arr = np.empty((npoints, len(fields)), dtype=np.float64)
        for i in range(npoints):
            parts = lines[i].split()
            if len(parts) < len(fields):
                parts = parts + ["0"] * (len(fields) - len(parts))
            arr[i] = [float(x) for x in parts[:len(fields)]]
        for k, name in enumerate(fields):
            if name == "x":
                xyz[:, 0] = arr[:, k]
            elif name == "y":
                xyz[:, 1] = arr[:, k]
            elif name == "z":
                xyz[:, 2] = arr[:, k]
            elif name == "normal_x":
                normals[:, 0] = arr[:, k]
            elif name == "normal_y":
                normals[:, 1] = arr[:, k]
            elif name == "normal_z":
                normals[:, 2] = arr[:, k]
        if keep_tokens:
            idx = {name: fields.index(name) for name in
                   ("x", "y", "z", "normal_x", "normal_y", "normal_z") if name in fields}
            tokens = []
            for ln in lines[:npoints]:
                parts = ln.split()
                toks = []
                for name in ("x", "y", "z", "normal_x", "normal_y", "normal_z"):
                    if name in idx and idx[name] < len(parts):
                        toks.append(parts[idx[name]])
                    else:
                        toks.append("0")
                tokens.append(" ".join(toks))
    elif mode in ("binary", "binary_compressed"):
        if mode == "binary_compressed":
            raise ValueError("binary_compressed PCD is not supported: %s" % path)
        dt = _dtype_for_pcd(header)
        arr = np.frombuffer(data, dtype=dt, count=npoints)
        for name in fields:
            col = arr[name]
            if name == "x":
                xyz[:, 0] = np.asarray(col, dtype=np.float64)
            elif name == "y":
                xyz[:, 1] = np.asarray(col, dtype=np.float64)
            elif name == "z":
                xyz[:, 2] = np.asarray(col, dtype=np.float64)
            elif name == "normal_x":
                normals[:, 0] = np.asarray(col, dtype=np.float64)
            elif name == "normal_y":
                normals[:, 1] = np.asarray(col, dtype=np.float64)
            elif name == "normal_z":
                normals[:, 2] = np.asarray(col, dtype=np.float64)
        if keep_tokens:
            tokens = []
            for i in range(npoints):
                tokens.append(" ".join([
                    _num_token(xyz[i, 0]), _num_token(xyz[i, 1]), _num_token(xyz[i, 2]),
                    _num_token(normals[i, 0] if has_normals else 0.0),
                    _num_token(normals[i, 1] if has_normals else 0.0),
                    _num_token(normals[i, 2] if has_normals else 0.0),
                ]))
    else:
        raise ValueError("unsupported PCD DATA mode %r in %s" % (mode, path))
    return {
        "xyz": xyz, "normals": normals, "has_normals": bool(has_normals),
        "tokens": tokens, "n_points": int(npoints), "header": header,
        "fields": fields, "mode": mode,
    }


def _num_token(v):
    f = float(v)
    if abs(f) < 1e-30:
        return "0"
    return repr(f)


def load_pcd_xyz(path):
    return read_pcd(path, keep_tokens=False)["xyz"]


def write_pcd_ascii(path, token_lines):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(token_lines)
    header = [
        "# .PCD v0.7 - Point Cloud Data file format",
        "VERSION 0.7",
        "FIELDS x y z normal_x normal_y normal_z",
        "SIZE 4 4 4 4 4 4",
        "TYPE F F F F F F",
        "COUNT 1 1 1 1 1 1",
        "WIDTH %d" % n,
        "HEIGHT 1",
        "VIEWPOINT 0 0 0 1 0 0 0",
        "POINTS %d" % n,
        "DATA ascii",
    ]
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(header) + "\n")
        for line in token_lines:
            fh.write(line + "\n")


def _load_obj_mesh(path):
    """Pure-Python OBJ reader (avoids trimesh importing PIL via material/texture resolvers)."""
    verts = []
    faces = []
    with open(str(path), "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = []
                n_v = len(verts)
                for tok in parts:
                    vstr = tok.split("/", 1)[0]
                    if not vstr:
                        continue
                    vi = int(vstr)
                    vi = vi - 1 if vi > 0 else n_v + vi
                    idx.append(vi)
                if len(idx) >= 3:
                    a = idx[0]
                    for k in range(1, len(idx) - 1):
                        faces.append((a, idx[k], idx[k + 1]))
    V = np.asarray(verts, dtype=np.float64).reshape((-1, 3)) if verts else np.empty((0, 3), dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64).reshape((-1, 3)) if faces else np.empty((0, 3), dtype=np.int64)
    return trimesh.Trimesh(vertices=V, faces=F, process=False)


def _load_mesh(path):
    if Path(path).suffix.lower() == ".obj":
        return _load_obj_mesh(path)
    m = trimesh.load(str(path), process=False, force="mesh")
    if isinstance(m, trimesh.Scene):
        geoms = list(m.geometry.values())
        m = geoms[0] if len(geoms) == 1 else trimesh.util.concatenate(tuple(geoms))
    if not isinstance(m, trimesh.Trimesh):
        raise RuntimeError("not a triangle mesh: %s" % path)
    return m


def _closest_point_on_mesh(mesh, points):
    """Exact closest point on triangles without rtree (uses cKDTree + trimesh.triangles)."""
    pts = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    n = len(pts)
    if n == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
        )
    V = np.asarray(mesh.vertices, dtype=np.float64).reshape((-1, 3))
    F = np.asarray(mesh.faces, dtype=np.int64).reshape((-1, 3))
    nf = len(F)
    if nf == 0:
        raise RuntimeError("mesh has no faces for closest_point query")
    tris = V[F]
    if nf <= 64:
        cand_all = np.arange(nf, dtype=np.int64)
        closest = np.empty((n, 3), dtype=np.float64)
        dists = np.empty((n,), dtype=np.float64)
        fids = np.empty((n,), dtype=np.int64)
        for i in range(n):
            p_rep = np.repeat(pts[i : i + 1], nf, axis=0)
            q_all = trimesh.triangles.closest_point(tris, p_rep)
            d_all = np.linalg.norm(q_all - pts[i : i + 1], axis=1)
            best = int(np.argmin(d_all))
            closest[i] = q_all[best]
            dists[i] = d_all[best]
            fids[i] = cand_all[best]
        return closest, dists, fids

    centroids = tris.mean(axis=1)
    ct = cKDTree(centroids)
    vt = cKDTree(V)
    v2f = [[] for _ in range(len(V))]
    for fi, (a, b, c) in enumerate(F):
        v2f[int(a)].append(fi)
        v2f[int(b)].append(fi)
        v2f[int(c)].append(fi)
    kc = min(nf, 16)
    kv = min(len(V), 8)
    _, ci_arr = ct.query(pts, k=kc)
    _, vi_arr = vt.query(pts, k=kv)
    if kc == 1:
        ci_arr = ci_arr[:, None]
    if kv == 1:
        vi_arr = vi_arr[:, None]
    closest = np.empty((n, 3), dtype=np.float64)
    dists = np.empty((n,), dtype=np.float64)
    fids = np.empty((n,), dtype=np.int64)
    for i in range(n):
        cset = set(int(x) for x in ci_arr[i])
        for vi in vi_arr[i]:
            cset.update(v2f[int(vi)])
        cidx = np.asarray(sorted(cset), dtype=np.int64)
        p_rep = np.repeat(pts[i : i + 1], len(cidx), axis=0)
        q_all = trimesh.triangles.closest_point(tris[cidx], p_rep)
        d_all = np.linalg.norm(q_all - pts[i : i + 1], axis=1)
        best = int(np.argmin(d_all))
        closest[i] = q_all[best]
        dists[i] = d_all[best]
        fids[i] = cidx[best]
    return closest, dists, fids


def _submesh(V, F, face_ids):
    face_ids = np.asarray(face_ids, dtype=np.int64)
    Fsub = np.asarray(F, dtype=np.int64)[face_ids] if len(face_ids) else np.empty((0, 3), np.int64)
    if len(Fsub) == 0:
        return np.empty((0, 3), np.float64), np.empty((0, 3), np.int64)
    used = np.unique(Fsub.ravel())
    remap = -np.ones(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    return np.asarray(V, dtype=np.float64)[used], remap[Fsub]


def _find_corpus_files(corpus, pot, piece):
    corpus = Path(corpus)
    mesh = None
    for cand in (
        corpus / "Mesh" / pot / (piece + "_Mesh_DS.obj"),
        corpus / "Mesh" / pot / (piece + "_Mesh.obj"),
        corpus / "Mesh" / (piece + "_Mesh_DS.obj"),
        corpus / "Mesh" / (piece + "_Mesh.obj"),
        corpus / (piece + "_Mesh_DS.obj"),
        corpus / (piece + "_Mesh.obj"),
    ):
        if cand.is_file():
            mesh = cand
            break
    if mesh is None:
        hits = sorted(corpus.rglob(piece + "_Mesh*.obj"))
        if hits:
            mesh = hits[0]
    pcd = None
    for cand in (
        corpus / "Point" / pot / (piece + "_Point.pcd"),
        corpus / "Point" / (piece + "_Point.pcd"),
        corpus / (piece + "_Point.pcd"),
    ):
        if cand.is_file():
            pcd = cand
            break
    if pcd is None:
        hits = sorted(corpus.rglob(piece + "_Point.pcd"))
        if hits:
            pcd = hits[0]
    axis = None
    for cand in (
        corpus / "Axes" / (piece + "_Axis.xyz"),
        corpus / "Axes" / pot / (piece + "_Axis.xyz"),
        corpus / (piece + "_Axis.xyz"),
    ):
        if cand.is_file():
            axis = cand
            break
    if axis is None:
        hits = sorted(corpus.rglob(piece + "_Axis.xyz"))
        if hits:
            axis = hits[0]
    return mesh, pcd, axis


def _write_report(work_dir, piece, report):
    path = Path(work_dir) / (piece + "_gap_report.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return path


def _defect_summary(d):
    return {
        "id": d.get("id"),
        "kind": d.get("kind"),
        "outcome": d.get("outcome"),
        "failed": bool(d.get("failed", False)),
        "reason": d.get("reason"),
        "span_mm": d.get("span_mm"),
        "perimeter_mm": d.get("perimeter_mm"),
        "center_mm": d.get("center_mm"),
        "large": bool(d.get("large", False)),
        "n_surfaces": d.get("n_surfaces"),
        "surface_kind": d.get("surface_kind"),
        "inferred_edge_length_mm": d.get("inferred_edge_length_mm"),
    }


def prepare_piece(corpus, pot, piece, work_dir, config=None):
    corpus = Path(corpus).resolve() if Path(corpus).exists() else Path(corpus)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    mesh_path, pcd_path, axis_path = _find_corpus_files(corpus, pot, piece)
    report = {
        "piece": piece, "pot": pot, "corpus": str(corpus),
        "source_mesh": str(mesh_path) if mesh_path else None,
        "source_cloud": str(pcd_path) if pcd_path else None,
        "source_axis": str(axis_path) if axis_path else None,
        "status": "error", "cli_exit_code": None,
        "defects": [], "n_defects": 0, "n_failed": 0, "n_repaired": 0,
        "corpus_md5": {},
    }
    if mesh_path is None:
        report["error"] = "mesh not found in corpus for %s" % piece
        _write_report(work_dir, piece, report)
        print("ERROR: %s" % report["error"], file=sys.stderr)
        return 2
    if pcd_path is None:
        report["error"] = "point cloud not found in corpus for %s" % piece
        _write_report(work_dir, piece, report)
        print("ERROR: %s" % report["error"], file=sys.stderr)
        return 2
    if axis_path is None:
        report["error"] = "axis file not found in corpus for %s" % piece
        _write_report(work_dir, piece, report)
        print("ERROR: %s" % report["error"], file=sys.stderr)
        return 2
    report["corpus_md5"] = {
        str(mesh_path): md5_file(mesh_path),
        str(pcd_path): md5_file(pcd_path),
        str(axis_path): md5_file(axis_path),
    }
    report["corpus_md5_before"] = dict(report["corpus_md5"])
    # Copy inputs into work_dir; never modify corpus.
    copy_dir = work_dir / "input"
    copy_dir.mkdir(parents=True, exist_ok=True)
    mesh_copy = copy_dir / mesh_path.name
    pcd_copy = copy_dir / pcd_path.name
    axis_copy = copy_dir / axis_path.name
    shutil.copy2(str(mesh_path), str(mesh_copy))
    shutil.copy2(str(pcd_path), str(pcd_copy))
    shutil.copy2(str(axis_path), str(axis_copy))
    report["work_inputs"] = {
        "mesh": str(mesh_copy), "cloud": str(pcd_copy), "axis": str(axis_copy),
    }
    # Convert mesh to PLY and check bbox units.
    try:
        mesh = _load_mesh(mesh_copy)
    except Exception as exc:
        report["error"] = "cannot load mesh: %s" % exc
        _write_report(work_dir, piece, report)
        return 2
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    if len(V) == 0 or len(F) == 0:
        report["error"] = "mesh has no geometry"
        _write_report(work_dir, piece, report)
        return 2
    extent = V.max(axis=0) - V.min(axis=0)
    max_extent = float(extent.max())
    report["bbox_extent_mm"] = [float(x) for x in extent]
    report["max_extent_mm"] = max_extent
    report["bbox_check"] = {
        "min_mm": BBOX_MIN_MM, "max_mm": BBOX_MAX_MM,
        "max_extent_mm": max_extent,
    }
    if not (BBOX_MIN_MM <= max_extent <= BBOX_MAX_MM):
        report["status"] = "refused-units"
        report["error"] = (
            "bbox max extent %.6g is outside [%.1f, %.1f] mm; refusing non-mm mesh units"
            % (max_extent, BBOX_MIN_MM, BBOX_MAX_MM)
        )
        _write_report(work_dir, piece, report)
        print("ERROR: %s" % report["error"], file=sys.stderr)
        return 2
    patch_in = work_dir / "patch_in"
    if patch_in.exists():
        shutil.rmtree(str(patch_in))
    patch_in.mkdir(parents=True, exist_ok=True)
    input_ply = patch_in / (piece + ".ply")
    trimesh.Trimesh(vertices=V, faces=F, process=False).export(str(input_ply), file_type="ply")
    report["input_ply"] = str(input_ply)
    cmd = [
        sys.executable, str(PATCH_CLI),
        "--in-dir", str(patch_in), "--out-dir", str(work_dir),
        "--mm-per-unit", "1",
    ]
    if config:
        cmd += ["--config", str(config)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    rc = int(proc.returncode)
    report["cli_exit_code"] = rc
    record_path = work_dir / (piece + "_patched.json")
    record = {}
    if record_path.is_file():
        try:
            with open(str(record_path), "r", encoding="utf-8") as fh:
                record = json.load(fh)
        except Exception:
            record = {}
    defects = record.get("defects") or []
    report["defects"] = [_defect_summary(d) for d in defects]
    report["n_defects"] = len(defects)
    report["n_failed"] = int(sum(1 for d in defects if d.get("failed")))
    report["n_repaired"] = int(sum(1 for d in defects if d.get("outcome") == "repaired" and not d.get("failed")))
    report["patched_ply"] = str(work_dir / (piece + "_patched.ply"))
    report["patched_record"] = str(record_path)
    report["corpus_md5_after"] = {
        str(mesh_path): md5_file(mesh_path),
        str(pcd_path): md5_file(pcd_path),
        str(axis_path): md5_file(axis_path),
    }
    if report["corpus_md5"] != report["corpus_md5_after"]:
        report["status"] = "error-corpus-changed"
        report["error"] = "corpus inputs changed while preparing"
        _write_report(work_dir, piece, report)
        print("ERROR: %s" % report["error"], file=sys.stderr)
        return 2
    if rc == 3 or report["n_failed"] > 0 or report["n_repaired"] == 0:
        report["status"] = "failed" if (rc == 3 or report["n_failed"] > 0) else "no-defects"
        if rc == 3 or report["n_failed"] > 0:
            report["error"] = "patch defect failed (cli exit %d); fail-stop" % rc
        else:
            report["error"] = "0 defects found/repaired; fail-stop"
        _write_report(work_dir, piece, report)
        print("FAIL-STOP %s: %s" % (piece, report["error"]), file=sys.stderr)
        return 3
    if rc != 0:
        report["status"] = "error"
        report["error"] = "patch CLI exited %d" % rc
        _write_report(work_dir, piece, report)
        print("ERROR: %s" % report["error"], file=sys.stderr)
        return rc if rc > 0 else 1
    # Export patched corpus.
    patched_ply = work_dir / (piece + "_patched.ply")
    if not patched_ply.is_file():
        report["status"] = "error"
        report["error"] = "patched PLY missing: %s" % patched_ply
        _write_report(work_dir, piece, report)
        return 2
    Vp, Fp, vattrs, fattrs = hp.load_ply_with_attributes(patched_ply)
    if "origin" not in vattrs or "inferred_edge" not in vattrs:
        report["status"] = "error"
        report["error"] = "patched PLY missing origin/inferred_edge"
        _write_report(work_dir, piece, report)
        return 2
    patched_corpus = work_dir / "patched_corpus"
    mesh_out = patched_corpus / "Mesh" / pot / (piece + "_Mesh.obj")
    point_out = patched_corpus / "Point" / pot / (piece + "_Point.pcd")
    axis_out = patched_corpus / "Axes" / (piece + "_Axis.xyz")
    mesh_out.parent.mkdir(parents=True, exist_ok=True)
    point_out.parent.mkdir(parents=True, exist_ok=True)
    axis_out.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=np.asarray(Vp, float), faces=np.asarray(Fp, np.int64), process=False).export(
        str(mesh_out), file_type="obj"
    )
    shutil.copy2(str(axis_path), str(axis_out))
    # Patched point cloud: preserve original points first, then deterministic patch samples.
    cloud = read_pcd(pcd_copy, keep_tokens=True)
    orig_xyz = cloud["xyz"]
    n_orig = int(cloud["n_points"])
    # Reconstruct removed faces (original faces not kept in patched mesh).
    v_origin = np.asarray(vattrs["origin"], dtype=np.uint8)
    fattr_origin = fattrs.get("origin")
    if fattr_origin is not None and len(fattr_origin) == len(Fp):
        kept_face_flag = np.asarray(fattr_origin, dtype=np.uint8) == 0
    else:
        kept_face_flag = ~np.any(v_origin[Fp] == 1, axis=1)
    removed_ids = np.zeros((0,), dtype=np.int64)
    mapped_ok = False
    try:
        p_orig_idx = np.nonzero(v_origin == 0)[0]
        if len(p_orig_idx) and len(V):
            from scipy.spatial import cKDTree as _KDTree
            tree_orig = _KDTree(np.asarray(V, dtype=np.float64))
            dist_o, nearest_o = tree_orig.query(np.asarray(Vp, dtype=np.float64)[p_orig_idx])
            if float(np.max(dist_o)) <= 1e-2:
                p_to_orig = {int(pi): int(oi) for pi, oi in zip(p_orig_idx, nearest_o)}
                kept_orig_faces = set()
                for fi in np.nonzero(kept_face_flag)[0]:
                    tri_p = Fp[int(fi)]
                    if all(int(x) in p_to_orig for x in tri_p):
                        kept_orig_faces.add(tuple(sorted(int(p_to_orig[int(x)]) for x in tri_p)))
                rem = []
                for fi in range(len(F)):
                    if tuple(sorted(int(x) for x in F[fi])) not in kept_orig_faces:
                        rem.append(fi)
                removed_ids = np.asarray(rem, dtype=np.int64)
                mapped_ok = True
    except Exception:
        mapped_ok = False
    if not mapped_ok:
        def _face_keys(Vm, Fm, ids):
            keys = set()
            for fi in ids:
                tri = Fm[int(fi)]
                pts = Vm[tri]
                key = tuple(sorted(tuple(np.round(pts[j], 6).tolist()) for j in range(3)))
                keys.add(key)
            return keys
        kept_orig_idx = np.nonzero(kept_face_flag & ~np.any(v_origin[Fp] == 1, axis=1))[0]
        kept_keys = _face_keys(Vp, Fp, kept_orig_idx)
        removed_ids = []
        for fi in range(len(F)):
            tri = F[fi]
            key = tuple(sorted(tuple(np.round(V[tri[j]], 6).tolist()) for j in range(3)))
            if key not in kept_keys:
                removed_ids.append(fi)
        removed_ids = np.asarray(removed_ids, dtype=np.int64)
    orig_area = float(trimesh.Trimesh(vertices=V, faces=F, process=False).area)
    keep_token_mask = np.ones(n_orig, dtype=bool)
    excluded_count = 0
    if len(removed_ids) > 0 and len(orig_xyz):
        Vr, Fr = _submesh(V, F, removed_ids)
        rem_mesh = trimesh.Trimesh(vertices=Vr, faces=Fr, process=False)
        cp = _closest_point_on_mesh(rem_mesh, orig_xyz)
        drem = np.asarray(cp[1], dtype=np.float64)
        keep_token_mask = drem > REMOVED_POINT_TOL_MM
        excluded_count = int((~keep_token_mask).sum())
    kept_indices = np.nonzero(keep_token_mask)[0]
    tokens_in = cloud["tokens"]
    kept_tokens = []
    if tokens_in is not None:
        for idx in kept_indices:
            kept_tokens.append(tokens_in[int(idx)])
    else:
        for idx in kept_indices:
            p = orig_xyz[int(idx)]
            n = cloud["normals"][int(idx)] if cloud.get("has_normals") else np.zeros(3)
            kept_tokens.append(" ".join([
                _num_token(p[0]), _num_token(p[1]), _num_token(p[2]),
                _num_token(n[0]), _num_token(n[1]), _num_token(n[2]),
            ]))
    # New faces (origin == 1).
    if fattr_origin is not None and len(fattr_origin) == len(Fp):
        patch_face_mask = np.asarray(fattr_origin, dtype=np.uint8) == 1
    else:
        patch_face_mask = np.any(np.asarray(vattrs["origin"])[Fp] == 1, axis=1)
    patch_ids = np.nonzero(patch_face_mask)[0]
    Vp = np.asarray(Vp, dtype=np.float64)
    Fp = np.asarray(Fp, dtype=np.int64)
    tri = Vp[Fp[patch_ids]] if len(patch_ids) else np.empty((0, 3, 3), np.float64)
    if len(tri):
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        face_areas = 0.5 * np.linalg.norm(cr, axis=1)
        face_normals = np.zeros_like(cr)
        good = np.linalg.norm(cr, axis=1) > 1e-15
        face_normals[good] = cr[good] / np.linalg.norm(cr[good], axis=1, keepdims=True)
    else:
        face_areas = np.zeros((0,), np.float64)
        face_normals = np.zeros((0, 3), np.float64)
    area_added = float(face_areas.sum()) if len(face_areas) else 0.0
    density = float(n_orig / orig_area) if orig_area > 1e-12 else 0.0
    target_new = int(round(density * area_added))
    if len(patch_ids) and n_orig > 0 and area_added > 1e-12 and target_new < 1:
        target_new = 1
    sampled_tokens = []
    if target_new > 0 and len(patch_ids):
        total_area = float(face_areas.sum())
        raw_counts = target_new * face_areas / total_area
        counts = np.floor(raw_counts).astype(np.int64)
        rem = int(target_new - int(counts.sum()))
        if rem > 0:
            order = np.argsort(-(raw_counts - counts), kind="stable")
            counts[order[:rem]] += 1
        rng = np.random.default_rng(20261219)
        for local_i, fi in enumerate(patch_ids):
            cnt = int(counts[local_i])
            if cnt <= 0:
                continue
            t = tri[local_i]
            r1 = rng.random(cnt)
            r2 = rng.random(cnt)
            flip = (r1 + r2) > 1.0
            r1[flip] = 1.0 - r1[flip]
            r2[flip] = 1.0 - r2[flip]
            pts = t[0][None, :] + r1[:, None] * (t[1] - t[0])[None, :] + r2[:, None] * (t[2] - t[0])[None, :]
            n = face_normals[local_i]
            for p in pts:
                sampled_tokens.append(" ".join([
                    _num_token(p[0]), _num_token(p[1]), _num_token(p[2]),
                    _num_token(n[0]), _num_token(n[1]), _num_token(n[2]),
                ]))
    all_tokens = kept_tokens + sampled_tokens
    write_pcd_ascii(point_out, all_tokens)
    report["status"] = "patched"
    report["patched_corpus"] = {
        "root": str(patched_corpus),
        "mesh_obj": str(mesh_out),
        "point_pcd": str(point_out),
        "axis_xyz": str(axis_out),
    }
    report["point_counts"] = {
        "original": int(n_orig),
        "kept_original": int(len(kept_indices)),
        "excluded_original": int(excluded_count),
        "patched_sampled": int(len(sampled_tokens)),
        "output": int(len(all_tokens)),
    }
    report["area"] = {
        "original_mesh_mm2": orig_area,
        "added_patch_mm2": area_added,
        "areal_density_per_mm2": density,
    }
    report["removed_faces"] = int(len(removed_ids))
    report["patched_md5"] = {
        str(mesh_out): md5_file(mesh_out),
        str(point_out): md5_file(point_out),
        str(axis_out): md5_file(axis_out),
    }
    report["outputs"] = {
        "gap_report": str(work_dir / (piece + "_gap_report.json")),
        "result_json": str(record_path),
    }
    _write_report(work_dir, piece, report)
    print("PREPARED %s: defects=%d repaired=%d original=%d kept=%d excluded=%d patched=%d output=%d" % (
        piece, report["n_defects"], report["n_repaired"], n_orig, len(kept_indices),
        excluded_count, len(sampled_tokens), len(all_tokens),
    ))
    return 0


def _submesh_triangles(V, F, ids):
    Vr, Fr = _submesh(V, F, ids)
    if len(Fr) == 0:
        return None
    return trimesh.Trimesh(vertices=Vr, faces=Fr, process=False)


def _dist_to_tri_mesh(mesh, points):
    points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    if len(points) == 0:
        return np.zeros((0,), np.float64)
    if mesh is None or len(mesh.faces) == 0:
        return np.full((len(points),), np.inf, dtype=np.float64)
    cp = _closest_point_on_mesh(mesh, points)
    return np.asarray(cp[1], dtype=np.float64)


def _dist_to_segments(points, segs):
    points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    segs = np.asarray(segs, dtype=np.float64)
    if len(points) == 0:
        return np.zeros((0,), np.float64)
    if segs.size == 0:
        return np.full((len(points),), np.inf, dtype=np.float64)
    segs = segs.reshape((-1, 2, 3))
    a = segs[:, 0, :]
    b = segs[:, 1, :]
    ab = b - a
    l2 = np.maximum((ab * ab).sum(axis=1), 1e-15)
    out = np.full((len(points),), np.inf, dtype=np.float64)
    chunk = max(1, int(2_000_000 / max(1, len(segs))))
    for s in range(0, len(points), chunk):
        P = points[s:s + chunk]
        AP = P[:, None, :] - a[None, :, :]
        t = np.clip((AP * ab[None, :, :]).sum(axis=2) / l2[None, :], 0.0, 1.0)
        proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d = np.sqrt(np.maximum(((P[:, None, :] - proj) ** 2).sum(axis=2), 0.0))
        out[s:s + chunk] = d.min(axis=1)
    return out


def _mst_length(points):
    points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    n = len(points)
    if n <= 1:
        return 0.0
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree
    # Pairwise distance matrix (Bl0 segments are small point sets).
    diff = points[:, None, :] - points[None, :, :]
    D = np.sqrt(np.maximum((diff * diff).sum(axis=2), 0.0))
    mst = minimum_spanning_tree(csr_matrix(D))
    return float(mst.sum())


def _pairwise_spread(builds):
    out = []
    n = len(builds)
    for i in range(n):
        for j in range(i + 1, n):
            a = np.asarray(builds[i], dtype=np.float64).reshape((-1, 3))
            b = np.asarray(builds[j], dtype=np.float64).reshape((-1, 3))
            if len(a) == 0 or len(b) == 0:
                out.append({"pair": [i + 1, j + 1], "hausdorff_mm": None, "median_mm": None})
                continue
            da = cKDTree(b).query(a)[0]
            db = cKDTree(a).query(b)[0]
            haus = float(max(np.max(da), np.max(db)))
            med = float(np.median(np.concatenate([da, db])))
            out.append({"pair": [i + 1, j + 1], "hausdorff_mm": haus, "median_mm": med})
    vals_h = [p["hausdorff_mm"] for p in out if p["hausdorff_mm"] is not None]
    vals_m = [p["median_mm"] for p in out if p["median_mm"] is not None]
    return {
        "pairs": out,
        "max_pairwise_hausdorff_mm": float(max(vals_h)) if vals_h else 0.0,
        "max_pairwise_median_mm": float(max(vals_m)) if vals_m else 0.0,
    }


def evaluate_piece(piece, orig_mesh_path, patched_ply_path, gap_report_path,
                   orig_bl0_paths, patched_bl0_paths, out_dir, author_bl0_path=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_mesh_path = Path(orig_mesh_path)
    patched_ply_path = Path(patched_ply_path)
    gap_report_path = Path(gap_report_path)
    orig_bl0_paths = [Path(p) for p in orig_bl0_paths]
    patched_bl0_paths = [Path(p) for p in patched_bl0_paths]
    if len(orig_bl0_paths) != 3 or len(patched_bl0_paths) != 3:
        raise ValueError("--orig-bl0 and --patched-bl0 each need exactly 3 paths")
    gap_report = {}
    if gap_report_path.is_file():
        with open(str(gap_report_path), "r", encoding="utf-8") as fh:
            gap_report = json.load(fh)
    orig_builds = [load_pcd_xyz(p) for p in orig_bl0_paths]
    patched_builds = [load_pcd_xyz(p) for p in patched_bl0_paths]
    author_points = load_pcd_xyz(author_bl0_path) if author_bl0_path else None
    Vp, Fp, vattrs, fattrs = hp.load_ply_with_attributes(patched_ply_path)
    Vp = np.asarray(Vp, dtype=np.float64)
    Fp = np.asarray(Fp, dtype=np.int64)
    if "origin" not in vattrs or "inferred_edge" not in vattrs:
        raise RuntimeError("patched PLY is missing origin/inferred_edge")
    origin = np.asarray(vattrs["origin"], dtype=np.uint8)
    inferred = np.asarray(vattrs["inferred_edge"], dtype=np.uint8)
    n_inferred = int((inferred == 1).sum())
    # Patch faces.
    fattr_origin = fattrs.get("origin")
    if fattr_origin is not None and len(fattr_origin) == len(Fp):
        patch_face_mask = np.asarray(fattr_origin, dtype=np.uint8) == 1
    else:
        patch_face_mask = np.any(origin[Fp] == 1, axis=1)
    patch_ids = np.nonzero(patch_face_mask)[0]
    patch_mesh = _submesh_triangles(Vp, Fp, patch_ids)
    # Rim boundary edges between a patch face and a non-patch face.
    patch_edge_count = {}
    for fi in range(len(Fp)):
        tri = Fp[fi]
        for u, v in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
            key = (u, v) if u < v else (v, u)
            rec_e = patch_edge_count.setdefault(key, [0, 0])
            rec_e[0] += 1
            if patch_face_mask[fi]:
                rec_e[1] += 1
    rim_seg_list = []
    for (u, v), (cnt, patch_cnt) in patch_edge_count.items():
        # Boundary between a patch face and a non-patch face (or an open patch rim).
        if patch_cnt == 1 and (cnt - patch_cnt >= 1 or cnt == 1):
            rim_seg_list.append([Vp[u], Vp[v]])
    rim_segs = np.asarray(rim_seg_list, dtype=np.float64) if rim_seg_list else np.empty((0, 2, 3), np.float64)
    if len(rim_segs) == 0:
        # fallback: origin==0 vertices in patch faces
        pv = np.unique(Fp[patch_ids].ravel()) if len(patch_ids) else np.array([], dtype=np.int64)
        rim0 = np.asarray([i for i in pv if origin[int(i)] == 0], dtype=np.int64)
        if len(rim0):
            rim_segs = np.repeat(Vp[rim0][:, None, :], 2, axis=1)
    # Inferred edge vertices / segments.
    inf_mask = inferred == 1
    inf_pts = Vp[inf_mask]
    inf_seg_list = []
    if n_inferred > 0:
        edge_set = set()
        for fi in range(len(Fp)):
            tri = Fp[fi]
            for u, v in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
                if inf_mask[u] and inf_mask[v]:
                    key = (u, v) if u < v else (v, u)
                    edge_set.add(key)
        for u, v in sorted(edge_set):
            inf_seg_list.append([Vp[u], Vp[v]])
    if inf_seg_list:
        inf_segs = np.asarray(inf_seg_list, dtype=np.float64)
    elif n_inferred > 0:
        inf_segs = np.repeat(inf_pts[:, None, :], 2, axis=1)
    else:
        inf_segs = np.empty((0, 2, 3), np.float64)
    def _analyze_build(points, is_patched):
        pts = np.asarray(points, dtype=np.float64).reshape((-1, 3))
        res = {"n_points": int(len(pts))}
        if len(pts):
            d_patch = _dist_to_tri_mesh(patch_mesh, pts) if patch_mesh is not None else np.full(len(pts), np.inf)
            d_rim = _dist_to_segments(pts, rim_segs)
            d_inf = _dist_to_segments(pts, inf_segs) if n_inferred > 0 else np.full(len(pts), np.inf)
            gap_mask = (d_patch <= GAP_RADIUS_MM) | (d_rim <= GAP_RADIUS_MM)
            if n_inferred > 0:
                gap_mask &= ~(d_inf <= INFERRED_RADIUS_MM)
            gap_pts = pts[gap_mask]
            res["false_gap"] = {
                "point_count": int(len(gap_pts)),
                "length_mm": float(_mst_length(gap_pts)),
                "present": bool(len(gap_pts) > 0),
            }
            if is_patched:
                rim_mask = (d_rim <= RIM_RADIUS_MM)
                if n_inferred > 0:
                    rim_mask &= ~(d_inf <= INFERRED_RADIUS_MM)
                cand_pts = pts[rim_mask]
                if len(cand_pts):
                    # distance from all original Bl0 builds
                    d_orig = np.full(len(cand_pts), np.inf)
                    for ob in orig_builds:
                        if len(ob):
                            d_orig = np.minimum(d_orig, cKDTree(ob).query(cand_pts)[0])
                    thresh = max(2.0, float(orig_spread["max_pairwise_hausdorff_mm"]))
                    new_mask = d_orig > thresh
                    new_pts = cand_pts[new_mask]
                else:
                    new_pts = np.empty((0, 3), np.float64)
                res["new_rim"] = {
                    "point_count": int(len(new_pts)),
                    "length_mm": float(_mst_length(new_pts)),
                    "distance_threshold_mm": max(2.0, float(orig_spread["max_pairwise_hausdorff_mm"])),
                    "present": bool(len(new_pts) > 0),
                }
            if n_inferred > 0:
                inf_zone = d_inf <= INFERRED_RADIUS_MM
                inf_zone_pts = pts[inf_zone]
                entry = {
                    "point_count": int(len(inf_zone_pts)),
                    "length_mm": float(_mst_length(inf_zone_pts)),
                }
                if author_points is not None and len(inf_zone_pts) and len(author_points):
                    dist = cKDTree(author_points).query(inf_zone_pts)[0]
                    entry["author_median_mm"] = float(np.median(dist))
                    entry["author_p95_mm"] = float(np.percentile(dist, 95))
                res["inferred_edge_segment"] = entry
        else:
            res["false_gap"] = {"point_count": 0, "length_mm": 0.0, "present": False}
            if is_patched:
                res["new_rim"] = {"point_count": 0, "length_mm": 0.0, "distance_threshold_mm": 2.0, "present": False}
        return res
    orig_spread = _pairwise_spread(orig_builds)
    patched_spread = _pairwise_spread(patched_builds)
    orig_metrics = [_analyze_build(b, False) for b in orig_builds]
    patched_metrics = [_analyze_build(b, True) for b in patched_builds]
    orig_present_all = all(m["false_gap"]["present"] for m in orig_metrics)
    patched_absent_all = all(not m["false_gap"]["present"] for m in patched_metrics)
    new_rim_zero_all = all(m["new_rim"]["point_count"] == 0 for m in patched_metrics)
    passed = bool(orig_present_all and patched_absent_all and new_rim_zero_all)
    inferred_report = {
        "n_inferred_edge_vertices": int(n_inferred),
        "touches_real_break": bool(n_inferred > 0),
        "radius_mm": INFERRED_RADIUS_MM,
        "note": "inferred-edge metric is reported separately and never mixed into the edgeline score",
        "orig_builds": [m.get("inferred_edge_segment", {"point_count": 0, "length_mm": 0.0}) for m in orig_metrics] if n_inferred > 0 else [],
        "patched_builds": [m.get("inferred_edge_segment", {"point_count": 0, "length_mm": 0.0}) for m in patched_metrics] if n_inferred > 0 else [],
        "author_bl0": str(author_bl0_path) if author_bl0_path else None,
    }
    if n_inferred > 0 and author_points is not None:
        all_inf_pts = []
        for m, bp in zip(patched_metrics, patched_bl0_paths):
            # recompute combined patched inferred zone points for summary distance
            pts = load_pcd_xyz(bp)
            if len(pts):
                d_inf = _dist_to_segments(pts, inf_segs)
                zp = pts[d_inf <= INFERRED_RADIUS_MM]
                if len(zp):
                    all_inf_pts.append(zp)
        if all_inf_pts and len(author_points):
            cat = np.vstack(all_inf_pts)
            dist = cKDTree(author_points).query(cat)[0]
            inferred_report["author_distance"] = {
                "median_mm": float(np.median(dist)),
                "p95_mm": float(np.percentile(dist, 95)),
                "n_points": int(len(cat)),
            }
    report = {
        "piece": piece,
        "orig_mesh": str(orig_mesh_path),
        "patched_ply": str(patched_ply_path),
        "gap_report": str(gap_report_path),
        "orig_bl0": [str(p) for p in orig_bl0_paths],
        "patched_bl0": [str(p) for p in patched_bl0_paths],
        "author_bl0": str(author_bl0_path) if author_bl0_path else None,
        "orig_spread": orig_spread,
        "patched_spread": patched_spread,
        "orig_spread_mm": float(orig_spread["max_pairwise_hausdorff_mm"]),
        "patched_spread_mm": float(patched_spread["max_pairwise_hausdorff_mm"]),
        "false_gap": {
            "radius_mm": GAP_RADIUS_MM,
            "orig_builds": [m["false_gap"] for m in orig_metrics],
            "patched_builds": [m["false_gap"] for m in patched_metrics],
            "present_all_orig": bool(orig_present_all),
            "absent_all_patched": bool(patched_absent_all),
        },
        "new_rim": {
            "radius_mm": RIM_RADIUS_MM,
            "patched_builds": [m["new_rim"] for m in patched_metrics],
            "zero_all_patched": bool(new_rim_zero_all),
        },
        "inferred_edge": inferred_report,
        "gap_report_summary": {
            "n_defects": gap_report.get("n_defects"),
            "n_repaired": gap_report.get("n_repaired"),
            "defects": gap_report.get("defects"),
        },
        "passed": passed,
    }
    out_json = out_dir / (piece + "_eval.json")
    with open(str(out_json), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    # Render original vs patched Bl0 over the mesh facing the gap.
    try:
        import render_patch_contact_sheet as rpc
        orig_mesh = _load_mesh(orig_mesh_path)
        patched_mesh = trimesh.Trimesh(vertices=Vp, faces=Fp, process=False)
        if len(patch_ids):
            pv = np.unique(Fp[patch_ids].ravel())
            center = Vp[pv].mean(axis=0)
            fn = patched_mesh.face_normals[patch_ids]
            nrm = fn.mean(axis=0)
            ln = float(np.linalg.norm(nrm))
            nrm = nrm / ln if ln > 1e-9 else np.array([0.0, 0.0, 1.0])
        else:
            center = Vp.mean(axis=0)
            nrm = np.array([0.0, 0.0, 1.0])
        png_path = out_dir / (piece + "_bl0_compare.png")
        rpc.render_bl0_compare(
            str(png_path), orig_mesh, patched_mesh,
            np.asarray(orig_builds[0], float), np.asarray(patched_builds[0], float),
            center, nrm, piece=piece,
        )
        report["compare_png"] = str(png_path)
    except Exception as exc:
        print("WARNING: Bl0 compare render failed: %s" % exc, file=sys.stderr)
        report["compare_png"] = None
        report["render_error"] = str(exc)
    # rewrite with render path/error
    with open(str(out_json), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("EVALUATED %s: passed=%s orig_spread=%.4fmm patched_spread=%.4fmm" % (
        piece, passed, report["orig_spread_mm"], report["patched_spread_mm"],
    ))
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Ticket 04 Test 2 SfS++ downstream validation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--corpus", required=True)
    p.add_argument("--pot", required=True)
    p.add_argument("--piece", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--config", default=None)
    e = sub.add_parser("evaluate")
    e.add_argument("--piece", required=True)
    e.add_argument("--orig-mesh", required=True)
    e.add_argument("--patched-ply", required=True)
    e.add_argument("--gap-report", required=True)
    e.add_argument("--orig-bl0", nargs=3, required=True, metavar=("P1", "P2", "P3"))
    e.add_argument("--patched-bl0", nargs=3, required=True, metavar=("P1", "P2", "P3"))
    e.add_argument("--author-bl0", default=None)
    e.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "prepare":
        return prepare_piece(args.corpus, args.pot, args.piece, args.work_dir, args.config)
    return evaluate_piece(
        args.piece, args.orig_mesh, args.patched_ply, args.gap_report,
        args.orig_bl0, args.patched_bl0, args.out_dir, args.author_bl0,
    )


if __name__ == "__main__":
    sys.exit(main())