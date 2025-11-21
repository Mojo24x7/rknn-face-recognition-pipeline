#!/usr/bin/env python3
"""
pipeline_core.py

Core logic for the face pipeline:

- scan filesystem
- HARVEST:
    * detect ALL faces in ALL fotos
    * crop thumbnails into /harvest_faces for manual inspection/labelling
- CLUSTER BY IDENTITY:
    * detect ALL faces in ALL fotos
    * embed each face with AuraFace (NPU)
    * cluster face embeddings into "unique face" clusters
    * for each unique face cluster, create a folder and copy all photos
      where that face appears (group photos go into multiple folders)
- build faces dataset -> /faces (aligned crops per person-dir)
- build DB -> faces_db_auraface.json
- recognition helpers
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple

import cv2
import numpy as np

from auraface_embedder import AuraFaceEmbedder

# ---------------------------------------------------------------------
# Clustering hyperparameters (high-level)
# ---------------------------------------------------------------------

# Interpreted as an INITIAL "same identity" cosine threshold for clustering.
# We'll adapt it automatically to get ~TARGET_UNIQUE_FACES_HINT clusters.
AURAFACE_CLUSTER_THRESHOLD = 0.84

# Filter out weak / tiny detections before clustering to avoid noisy embeddings.
MIN_DET_SCORE = 0.80
MIN_FACE_SIZE = 40  # pixels (min(width, height))

# Rough guess how many unique people we expect in a batch
TARGET_UNIQUE_FACES_HINT = 25  # tweak if needed

# Very strict threshold to treat two face embeddings as "duplicates"
# (same crop / almost identical view). This runs *before* identity clustering.
STRICT_DUP_THR = 0.88

# ---------------------------------------------------------------------
# Paths & config
# ---------------------------------------------------------------------

BASE_DIR = Path(os.environ.get("FACE_PIPELINE_BASE", "/photopipeline")).resolve()
FOTOS_DIR = BASE_DIR / "fotos"
CLUSTERS_DIR = BASE_DIR / "face_clusters"
FACES_DIR = BASE_DIR / "faces"
SESSIONS_DIR = BASE_DIR / "sessions"
LOGS_DIR = BASE_DIR / "logs"
HARVEST_DIR = BASE_DIR / "harvest_faces"  # raw face thumbnails for manual labelling
DB_PATH = BASE_DIR / "faces_db_auraface.json"
MANUAL_FACES_DIR = BASE_DIR / "faces_manual"
MANUAL_FACES_DIR.mkdir(parents=True, exist_ok=True)

SUPER_CLUSTERS_DIR = BASE_DIR / "face_clusters_supervised"
SUPER_CLUSTERS_DIR.mkdir(parents=True, exist_ok=True)

for d in (FOTOS_DIR, CLUSTERS_DIR, FACES_DIR, SESSIONS_DIR, LOGS_DIR, HARVEST_DIR):
    d.mkdir(parents=True, exist_ok=True)

VALID_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def iter_images(root: Path):
    """Yield all image files under a directory tree."""
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in VALID_EXTS:
            yield p


def build_db_from_dir(
    embedder: AuraFaceEmbedder,
    faces_root: Path,
    db_path: Path = DB_PATH,
    threshold_hint: float = 0.7,
) -> Dict[str, Any]:
    start_time = time.time()

    people_entries: List[Dict[str, Any]] = []
    for person_dir in sorted(p for p in faces_root.iterdir() if p.is_dir()):
        label = person_dir.name
        paths = [p for p in iter_images(person_dir)]
        if not paths:
            continue

        embs: List[np.ndarray] = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue

            emb = embedder.embed(img)
            emb = l2_normalize(emb.astype(np.float32))
            embs.append(emb)

        if not embs:
            continue

        mean_emb = l2_normalize(
            np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
        )
        people_entries.append(
            {
                "name": label,
                "embedding": mean_emb.tolist(),
                "count": len(embs),
            }
        )
        print(f"[db] {label}: {len(embs)} faces -> DB entry")

    db = {
        "people": people_entries,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "threshold_hint": threshold_hint,
        "base_dir": str(BASE_DIR),
    }

    db_path.write_text(json.dumps(db, indent=2))
    print(f"[db] wrote {db_path} with {len(people_entries)} identities")

    sess_id = time.strftime("%Y%m%d_%H%M%S")
    sess_path = SESSIONS_DIR / f"{sess_id}_db.json"
    sess_path.write_text(json.dumps(db, indent=2))

    return db


# ---------------------------------------------------------------------
# Clustering primitives
# ---------------------------------------------------------------------


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Assumes a and b are already L2-normalized."""
    return float(np.dot(a, b))


def build_canonical_faces(
    embs: List[np.ndarray],
    dup_thr: float = STRICT_DUP_THR,
) -> Tuple[List[np.ndarray], List[List[int]]]:
    """
    Compress a list of face embeddings into a smaller set of 'canonical' faces.

    - embs: list of L2-normalised embeddings, one per detected face.
    - dup_thr: cosine similarity above which two faces are considered
               near-duplicates (same crop / almost identical view).

    Returns:
      centers:  list of canonical center embeddings
      members:  list of lists; members[k] = indices (in original embs)
                that belong to canonical center `centers[k]`.
    """
    centers: List[np.ndarray] = []
    members: List[List[int]] = []

    for i, emb in enumerate(embs):
        if not centers:
            centers.append(emb.copy())
            members.append([i])
            continue

        sims = [cosine(emb, c) for c in centers]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]

        if best_sim >= dup_thr:
            # attach to existing canonical and update its center
            members[best_idx].append(i)
            member_embs = np.stack([embs[j] for j in members[best_idx]], axis=0)
            center = member_embs.mean(axis=0)
            center = center / (np.linalg.norm(center) + 1e-9)
            centers[best_idx] = center
        else:
            # new canonical face
            centers.append(emb.copy())
            members.append([i])

    print(
        f"[cluster] canonical faces: {len(centers)} from {len(embs)} "
        f"faces (dup_thr={dup_thr:.3f})"
    )
    return centers, members


def _cluster_faces_online_centroid(
    embs: List[np.ndarray],
    threshold: float,
    member_margin: float = 0.02,
) -> List[Dict[str, Any]]:
    """
    Online centroid clustering with an extra consistency check:

    A new face can join a cluster only if:
      - it is close to the cluster center (>= threshold), AND
      - it is clearly similar to at least one existing member
        (>= threshold + member_margin).

    This reduces "bridging" where the centroid drifts between
    two different people and starts pulling in wrong faces.
    """
    clusters: List[Dict[str, Any]] = []

    for i, emb in enumerate(embs):
        if not clusters:
            clusters.append({"center": emb.copy(), "items": [i]})
            continue

        # similarity to cluster centers
        center_sims = [cosine(emb, c["center"]) for c in clusters]
        best_idx = int(np.argmax(center_sims))
        best_center_sim = center_sims[best_idx]

        if best_center_sim >= threshold:
            c = clusters[best_idx]

            # similarity to existing members
            member_indices = c["items"]
            member_sims = [cosine(emb, embs[j]) for j in member_indices]
            best_member_sim = max(member_sims) if member_sims else best_center_sim

            member_thr = threshold + member_margin

            if best_member_sim >= member_thr:
                # accept into this cluster
                c["items"].append(i)

                # update centroid
                member_embs = np.stack([embs[j] for j in c["items"]], axis=0)
                center = member_embs.mean(axis=0)
                center = center / (np.linalg.norm(center) + 1e-9)
                c["center"] = center
            else:
                # center is close, but no strong neighbor: start new cluster
                clusters.append({"center": emb.copy(), "items": [i]})
        else:
            # no sufficiently close center -> new cluster
            clusters.append({"center": emb.copy(), "items": [i]})

    return clusters


def _crop_thumb(src_img: np.ndarray, roi) -> np.ndarray:
    """
    Crop a face thumbnail from original image given ROI.
    roi is ((x1,y1),(x2,y2)) or similar.
    """
    if roi is None:
        return src_img

    (x1, y1), (x2, y2) = roi
    h, w = src_img.shape[:2]
    x1 = max(int(x1), 0)
    y1 = max(int(y1), 0)
    x2 = min(int(x2), w)
    y2 = min(int(y2), h)
    if x2 <= x1 or y2 <= y1:
        return src_img

    face = src_img[y1:y2, x1:x2].copy()
    face = cv2.resize(face, (160, 160), interpolation=cv2.INTER_LINEAR)
    return face


def merge_similar_clusters(
    clusters: List[Dict[str, Any]],
    embs: List[np.ndarray],
    merge_threshold: float = 0.90,
) -> List[Dict[str, Any]]:
    """
    Second-stage clustering over cluster centroids.

    - Treat each cluster center as a node.
    - Connect centers whose cosine similarity >= merge_threshold.
    - Each connected component becomes a merged cluster.
    """
    if len(clusters) <= 1:
        return clusters

    centers = [c["center"] for c in clusters]
    C = np.stack(centers, axis=0).astype(np.float32)
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9

    sim_mat = C @ C.T  # [K, K]
    K = sim_mat.shape[0]

    visited = [False] * K
    new_clusters: List[Dict[str, Any]] = []

    for i in range(K):
        if visited[i]:
            continue

        stack = [i]
        comp_indices: List[int] = []
        visited[i] = True

        while stack:
            u = stack.pop()
            comp_indices.append(u)
            for v in range(K):
                if not visited[v] and u != v and sim_mat[u, v] >= merge_threshold:
                    visited[v] = True
                    stack.append(v)

        merged_items: List[int] = []
        for idx in comp_indices:
            merged_items.extend(clusters[idx]["items"])

        merged_items = sorted(set(merged_items))

        member_embs = np.stack([embs[j] for j in merged_items], axis=0)
        center = member_embs.mean(axis=0)
        center = center / (np.linalg.norm(center) + 1e-9)

        new_clusters.append(
            {
                "center": center,
                "items": merged_items,
            }
        )

    print(
        f"[cluster] centroid-merge: "
        f"{len(clusters)} -> {len(new_clusters)} clusters "
        f"(thr={merge_threshold:.3f})"
    )
    return new_clusters


def clean_cluster_outliers(
    clusters: List[Dict[str, Any]],
    embs: List[np.ndarray],
    base_intra_thr: float = 0.84,
    big_cluster_boost: float = 0.05,
    min_size_for_outliers: int = 4,
) -> List[Dict[str, Any]]:
    """
    More aggressive post-process to remove internal outliers.

    For each cluster:
      - If it has fewer than min_size_for_outliers faces, keep it as-is.
      - Otherwise:
          * compute pairwise cosine similarities
          * for each member, compute avg similarity to other members
          * in BIG clusters, use a higher threshold to keep only tight groups

    Heuristic:
      - For k >= min_size_for_outliers:
          * intra_thr = base_intra_thr (+ boost for k>=6)
          * any member with avg_sim < intra_thr is treated as an outlier and
            moved into its own singleton cluster.
    """
    new_clusters: List[Dict[str, Any]] = []
    outlier_count = 0

    for c_idx, c in enumerate(clusters):
        items = c["items"]
        k = len(items)

        # Small clusters: do not try to be clever
        if k < min_size_for_outliers:
            new_clusters.append(c)
            continue

        member_embs = np.stack([embs[j] for j in items], axis=0).astype(np.float32)
        member_embs /= np.linalg.norm(member_embs, axis=1, keepdims=True) + 1e-9
        sim_mat = member_embs @ member_embs.T  # [k, k]

        avg_sims = []
        for i in range(k):
            row = np.delete(sim_mat[i], i)
            avg_sims.append(float(row.mean()) if row.size > 0 else 1.0)

        intra_thr = base_intra_thr
        if k >= 6:
            intra_thr = base_intra_thr + big_cluster_boost

        keep_indices = []
        outliers = []

        for idx_local, avg_sim in enumerate(avg_sims):
            global_idx = items[idx_local]
            if avg_sim < intra_thr:
                outliers.append(global_idx)
            else:
                keep_indices.append(global_idx)

        if not outliers or len(keep_indices) == 0:
            new_clusters.append(c)
            continue

        outlier_count += len(outliers)

        main_embs = np.stack([embs[j] for j in keep_indices], axis=0)
        center = main_embs.mean(axis=0)
        center = center / (np.linalg.norm(center) + 1e-9)

        new_clusters.append(
            {
                "center": center,
                "items": keep_indices,
            }
        )

        for idx in outliers:
            new_clusters.append(
                {
                    "center": embs[idx].copy(),
                    "items": [idx],
                }
            )

    print(f"[cluster] outlier-clean: moved {outlier_count} faces to singleton clusters")
    print(
        f"[cluster] clusters: {len(clusters)} -> {len(new_clusters)} after outlier clean"
    )
    return new_clusters


# ---------------------------------------------------------------------
# HARVEST FACES (Step 0)
# ---------------------------------------------------------------------


def harvest_faces(
    detector,
    min_score: float = MIN_DET_SCORE,
    min_size: int = MIN_FACE_SIZE,
) -> Dict[str, Any]:
    """
    Step 0: HARVEST faces from /fotos into /harvest_faces as thumbnails.

    - Detect all faces in every photo in /fotos.
    - Filter by score & size (to avoid junk).
    - For each kept face:
        * crop a thumbnail from the original image
        * save as face_000001.jpg, face_000002.jpg, ...
    - Write harvest_meta.json with mapping:
        face_id -> (thumb filename, source image, ROI, score, size, etc.)
    """
    start_time = time.time()
    HARVEST_DIR.mkdir(parents=True, exist_ok=True)

    # Clear previous harvest (thumbs + old meta)
    for p in HARVEST_DIR.iterdir():
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()

    face_meta: List[Dict[str, Any]] = []
    no_face: List[str] = []
    total_faces_detected = 0
    total_faces_kept = 0
    face_idx = 0

    print(f"[harvest] starting from {FOTOS_DIR}")
    print(f"[harvest] min_score={min_score}, min_size={min_size}")

    for img_path in iter_images(FOTOS_DIR):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[harvest] skip (cannot read) {img_path}")
            continue

        dets = detector.detect_all(img)
        if not dets:
            print(f"[harvest] no face in {img_path}")
            no_face.append(str(img_path))
            continue

        kept_this_image = 0
        for det_idx, det in enumerate(dets):
            total_faces_detected += 1

            score = float(det.get("score", 1.0))
            roi = det.get("roi")

            # estimate size
            if roi is not None and len(roi) == 2:
                (x1, y1), (x2, y2) = roi
                w = max(0.0, float(x2) - float(x1))
                h = max(0.0, float(y2) - float(y1))
                min_side = min(w, h)
            else:
                face_img = det.get("img")
                if face_img is None:
                    continue
                h, w = face_img.shape[:2]
                min_side = float(min(w, h))

            if score < min_score or min_side < min_size:
                print(
                    f"[harvest] filtered face in {img_path} "
                    f"(score={score:.3f}, min_side={min_side:.1f})"
                )
                continue

            thumb = _crop_thumb(img, roi)
            face_idx += 1
            fname = f"face_{face_idx:06d}.jpg"
            out_path = HARVEST_DIR / fname
            cv2.imwrite(str(out_path), thumb)

            face_meta.append(
                {
                    "id": face_idx,
                    "filename": fname,
                    "source_img": str(img_path),
                    "roi": roi,
                    "score": score,
                    "min_side": min_side,
                    "det_index": det_idx,
                }
            )

            kept_this_image += 1
            total_faces_kept += 1

        if kept_this_image == 0:
            print(f"[harvest] {img_path}: all faces filtered (score/size)")
        else:
            print(f"[harvest] {img_path}: {len(dets)} detected, {kept_this_image} kept")

    meta = {
        "base_dir": str(BASE_DIR),
        "photos_dir": str(FOTOS_DIR),
        "harvest_dir": str(HARVEST_DIR),
        "faces_detected": total_faces_detected,
        "faces_kept": total_faces_kept,
        "no_face_images": no_face,
        "faces": face_meta,
        "min_score": min_score,
        "min_size": min_size,
        "duration_sec": time.time() - start_time,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    meta_path = HARVEST_DIR / "harvest_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[harvest] wrote {meta_path} with {len(face_meta)} faces")

    return meta


# ---------------------------------------------------------------------
# CLUSTER FOTOS
# ---------------------------------------------------------------------


def cluster_fotos(
    detector,
    embedder: AuraFaceEmbedder,
    threshold: float = AURAFACE_CLUSTER_THRESHOLD,
) -> Dict[str, Any]:
    """
    Cluster photos in /fotos into /face_clusters using:
      - detector.detect_all(img)  (RKNN detector)
      - AuraFace RKNN for embeddings on NPU
      - Online centroid clustering over *face* embeddings with a cosine
        threshold (strictness).

    Each identity cluster becomes:
      /face_clusters/uniqface_XXX
    containing all images where that face appears.
    """
    start_time = time.time()
    CLUSTERS_DIR.mkdir(parents=True, exist_ok=True)

    face_embs: List[np.ndarray] = []
    face_meta: List[Dict[str, Any]] = []
    no_face: List[str] = []
    total_faces_detected = 0
    total_faces_kept = 0

    print(
        f"[cluster] centroid clustering, "
        f"threshold={threshold:.3f}, "
        f"min_score={MIN_DET_SCORE}, min_size={MIN_FACE_SIZE}"
    )

    # 1) Detect & embed all faces
    for img_path in iter_images(FOTOS_DIR):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[cluster] skip (cannot read) {img_path}")
            continue

        dets = detector.detect_all(img)
        if not dets:
            print(f"[cluster] no face in {img_path}")
            no_face.append(str(img_path))
            continue

        kept_this_image = 0
        for det_idx, det in enumerate(dets):
            total_faces_detected += 1

            score = float(det.get("score", 1.0))
            roi = det.get("roi", None)

            # Approximate size from ROI or aligned face
            if roi is not None and len(roi) == 2:
                (x1, y1), (x2, y2) = roi
                w = max(0.0, float(x2) - float(x1))
                h = max(0.0, float(y2) - float(y1))
                min_side = min(w, h)
            else:
                face_img_tmp = det.get("img", None)
                if face_img_tmp is None:
                    continue
                h, w = face_img_tmp.shape[:2]
                min_side = float(min(w, h))

            if score < MIN_DET_SCORE or min_side < MIN_FACE_SIZE:
                print(
                    f"[cluster] filtered face in {img_path} "
                    f"(score={score:.3f}, min_side={min_side:.1f})"
                )
                continue

            face_img = det["img"]
            emb = embedder.embed(face_img)  # AuraFace; returns L2-normalized
            face_embs.append(emb)
            face_meta.append(
                {
                    "img_path": str(img_path),
                    "roi": roi,
                    "score": score,
                    "min_side": min_side,
                    "det_index": det_idx,
                }
            )
            kept_this_image += 1
            total_faces_kept += 1

        if kept_this_image == 0:
            print(f"[cluster] {img_path}: all faces filtered (score/size)")
        else:
            print(f"[cluster] {img_path}: {len(dets)} detected, {kept_this_image} kept")

    print(f"[cluster] total faces detected: {total_faces_detected}")
    print(f"[cluster] total faces kept & embedded: {total_faces_kept}")

    # No faces at all
    if not face_embs:
        meta = {
            "photos_dir": str(FOTOS_DIR),
            "output_dir": str(CLUSTERS_DIR),
            "threshold": threshold,
            "min_score": MIN_DET_SCORE,
            "min_size": MIN_FACE_SIZE,
            "clusters": [],
            "no_face": no_face,
            "faces_detected": total_faces_detected,
            "faces_kept": total_faces_kept,
            "duration_sec": time.time() - start_time,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        meta_path = CLUSTERS_DIR / "clusters_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2))
        return meta

    # 2) DEBUG: similarity stats & top pairs
    sim_debug = {}
    try:
        E = np.stack(face_embs, axis=0)  # [N, D], L2-normalized
        sim_mat = E @ E.T  # [N, N] cosine sim
        N = sim_mat.shape[0]

        mask = ~np.eye(N, dtype=bool)
        sims_off = sim_mat[mask]

        sim_debug["offdiag_min"] = float(sims_off.min())
        sim_debug["offdiag_max"] = float(sims_off.max())
        sim_debug["offdiag_mean"] = float(sims_off.mean())

        # collect top similar pairs (off-diagonal)
        top_pairs: List[Dict[str, Any]] = []
        for i in range(N):
            for j in range(i + 1, N):
                s = float(sim_mat[i, j])
                if s >= 0.80:
                    top_pairs.append(
                        {
                            "i": i,
                            "j": j,
                            "sim": s,
                            "img_i": face_meta[i]["img_path"],
                            "img_j": face_meta[j]["img_path"],
                        }
                    )

        top_pairs.sort(key=lambda x: x["sim"], reverse=True)
        top_pairs = top_pairs[:200]
        sim_debug["top_pairs_count"] = len(top_pairs)
        sim_debug["top_pairs"] = top_pairs

        sim_debug_path = LOGS_DIR / "similarity_debug.json"
        sim_debug_path.write_text(json.dumps(sim_debug, indent=2))
        print(f"[cluster] similarity debug written to {sim_debug_path}")
        print(
            f"[cluster] sim offdiag: min={sim_debug['offdiag_min']:.3f}, "
            f"max={sim_debug['offdiag_max']:.3f}, "
            f"mean={sim_debug['offdiag_mean']:.3f}"
        )
    except Exception as e:
        print(f"[cluster] similarity debug failed: {e}")

    # 3) Build canonical faces (dedup very similar embeddings)
    canonical_centers, canonical_members = build_canonical_faces(
        face_embs,
        dup_thr=STRICT_DUP_THR,
    )

    if not canonical_centers:
        canonical_centers = face_embs
        canonical_members = [[i] for i in range(len(face_embs))]

    # 4) Centroid-based clustering over canonical embeddings (stage 1)
    raw_clusters = _cluster_faces_online_centroid(
        canonical_centers,
        threshold=threshold,
        member_margin=0.01,
    )
    print(
        f"[cluster] FACE-level identity clusters formed (stage1): {len(raw_clusters)}"
    )

    # 4b) Optional centroid-merge (stage 2)
    raw_clusters = merge_similar_clusters(
        raw_clusters,
        canonical_centers,
        merge_threshold=0.82,
    )
    print(
        f"[cluster] FACE-level identity clusters after merge (stage2): {len(raw_clusters)}"
    )

    # 4c) Outlier cleanup (stage 3)
    raw_clusters = clean_cluster_outliers(
        raw_clusters,
        canonical_centers,
        base_intra_thr=0.82,
        big_cluster_boost=0.03,
        min_size_for_outliers=5,
    )
    print(
        f"[cluster] FACE-level identity clusters after outlier clean (stage3): {len(raw_clusters)}"
    )

    # 5) Clean existing cluster dirs
    for p in CLUSTERS_DIR.iterdir():
        if p.is_dir():
            shutil.rmtree(p)

    meta_clusters: List[Dict[str, Any]] = []

    # 6) Materialize clusters on disk
    for idx, cluster in enumerate(raw_clusters, start=1):
        canon_indices = cluster["items"]

        # expand canonical indices back to original face indices
        face_indices: List[int] = []
        for ci in canon_indices:
            face_indices.extend(canonical_members[ci])

        face_indices = sorted(set(face_indices))

        cname = f"uniqface_{idx:03d}"
        cdir = CLUSTERS_DIR / cname
        cdir.mkdir(parents=True, exist_ok=True)

        img_set = {face_meta[i]["img_path"] for i in face_indices}
        img_list = sorted(img_set)

        for src in img_list:
            dst = cdir / Path(src).name
            if not dst.exists():
                shutil.copy2(src, dst)

        thumb_path = cdir / "_cluster_thumb.jpg"
        if face_indices:
            fi = face_indices[0]
            meta_f = face_meta[fi]
            img = cv2.imread(meta_f["img_path"])
            if img is not None:
                thumb = _crop_thumb(img, meta_f["roi"])
                cv2.imwrite(str(thumb_path), thumb)

        faces_count = len(face_indices)
        print(f"[cluster] {cname}: {len(img_list)} images, {faces_count} faces")

        meta_clusters.append(
            {
                "name": cname,
                "images_count": len(img_list),
                "faces_count": faces_count,
                "files": img_list,
            }
        )

    # 7) "no_face" images
    if no_face:
        nf_dir = CLUSTERS_DIR / "no_face"
        nf_dir.mkdir(parents=True, exist_ok=True)
        for src in no_face:
            dst = nf_dir / Path(src).name
            if not dst.exists():
                shutil.copy2(src, dst)
        print(f"[cluster] no_face: {len(no_face)} images")

    meta = {
        "photos_dir": str(FOTOS_DIR),
        "output_dir": str(CLUSTERS_DIR),
        "threshold": threshold,
        "min_score": MIN_DET_SCORE,
        "min_size": MIN_FACE_SIZE,
        "clusters": meta_clusters,
        "no_face": no_face,
        "faces_detected": total_faces_detected,
        "faces_kept": total_faces_kept,
        "canonical_faces": len(canonical_centers),
        "canonical_dup_thr": STRICT_DUP_THR,
        "duration_sec": time.time() - start_time,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sim_debug": sim_debug,
    }
    meta_path = CLUSTERS_DIR / "clusters_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    sess_id = time.strftime("%Y%m%d_%H%M%S")
    sess_path = SESSIONS_DIR / f"{sess_id}_cluster.json"
    sess_path.write_text(json.dumps(meta, indent=2))

    return meta


# ---------------------------------------------------------------------
# Build faces dataset
# ---------------------------------------------------------------------


def build_faces_dataset(detector, quality_filter: bool = True) -> Dict[str, Any]:
    """
    Convert /face_clusters into /faces, per person-dir basis:
      - Skip 'no_face' and hidden dirs
      - Detect a face in each image and save aligned crop
    Folder name is treated as person label (e.g. Atharv, Shankar).

    After step 1 (cluster_fotos), you can rename:
        /face_clusters/uniqface_001  -> /face_clusters/Atharv
        /face_clusters/uniqface_002  -> /face_clusters/Shankar
    and then run this to get nice person names in /faces and DB.
    """
    start_time = time.time()
    FACES_DIR.mkdir(parents=True, exist_ok=True)

    # Clear existing faces directory
    for p in FACES_DIR.iterdir():
        if p.is_dir():
            shutil.rmtree(p)

    people_count = 0
    total_faces = 0
    per_person: List[Dict[str, Any]] = []

    for person_dir in CLUSTERS_DIR.iterdir():
        if not person_dir.is_dir():
            continue
        name = person_dir.name
        if name.startswith(".") or name == "no_face":
            continue

        out_dir = FACES_DIR / name
        out_dir.mkdir(parents=True, exist_ok=True)

        img_count = 0
        for img_path in iter_images(person_dir):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            det = detector.detect_best(img)
            if det is None:
                continue

            face_img = det["img"]  # aligned BGR

            if quality_filter:
                gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
                focus = cv2.Laplacian(gray, cv2.CV_64F).var()
                if focus < 20.0:
                    continue

            dst = out_dir / img_path.name
            cv2.imwrite(str(dst), face_img)
            img_count += 1
            total_faces += 1

        if img_count > 0:
            people_count += 1
            per_person.append({"name": name, "faces": img_count})
            print(f"[faces] {name}: {img_count} faces")

    meta = {
        "faces_dir": str(FACES_DIR),
        "people": per_person,
        "people_count": people_count,
        "total_faces": total_faces,
        "quality_filter": quality_filter,
        "duration_sec": time.time() - start_time,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    sess_id = time.strftime("%Y%m%d_%H%M%S")
    sess_path = SESSIONS_DIR / f"{sess_id}_faces.json"
    sess_path.write_text(json.dumps(meta, indent=2))

    return meta


# ---------------------------------------------------------------------
# Build DB
# ---------------------------------------------------------------------


def l2_normalize(x: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    return x / (np.linalg.norm(x) + eps)


def build_db(embedder: AuraFaceEmbedder, threshold_hint: float = 0.7) -> Dict[str, Any]:
    """
    Build faces_db_auraface.json from /faces/<person> folders.
    """
    start_time = time.time()

    people_entries: List[Dict[str, Any]] = []
    for person_dir in sorted(p for p in FACES_DIR.iterdir() if p.is_dir()):
        label = person_dir.name
        paths = [p for p in iter_images(person_dir)]
        if not paths:
            continue

        embs: List[np.ndarray] = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue

            emb = embedder.embed(img)
            emb = l2_normalize(emb.astype(np.float32))
            embs.append(emb)

        if not embs:
            continue

        mean_emb = l2_normalize(
            np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
        )
        people_entries.append(
            {
                "name": label,
                "embedding": mean_emb.tolist(),
                "count": len(embs),
            }
        )
        print(f"[db] {label}: {len(embs)} faces -> DB entry")

    db = {
        "people": people_entries,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "threshold_hint": threshold_hint,
        "base_dir": str(BASE_DIR),
    }

    DB_PATH.write_text(json.dumps(db, indent=2))
    print(f"[db] wrote {DB_PATH} with {len(people_entries)} identities")

    sess_id = time.strftime("%Y%m%d_%H%M%S")
    sess_path = SESSIONS_DIR / f"{sess_id}_db.json"
    sess_path.write_text(json.dumps(db, indent=2))

    return db


# ---------------------------------------------------------------------
# Recognition helpers
# ---------------------------------------------------------------------


def load_db(db_path: Path = DB_PATH) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    if not db_path.is_file():
        return [], np.zeros((0, 1), dtype=np.float32), {}

    data = json.loads(db_path.read_text())
    people = data.get("people", [])
    labels = [p["name"] for p in people]
    embs = [np.asarray(p["embedding"], dtype=np.float32) for p in people]
    if not embs:
        return [], np.zeros((0, 1), dtype=np.float32), data
    embs = np.stack([l2_normalize(e) for e in embs], axis=0)
    return labels, embs, data


def recognize_image(
    detector,
    embedder: AuraFaceEmbedder,
    bgr_img: np.ndarray,
    threshold: float = 0.7,
) -> Dict[str, Any]:
    labels, db_embs, meta = load_db(DB_PATH)
    if db_embs.shape[0] == 0:
        return {"error": "DB is empty or missing", "faces": []}

    detections = detector.detect_all(bgr_img)
    faces_out: List[Dict[str, Any]] = []

    for det in detections:
        face_img = det["img"]
        roi = det.get("roi")
        emb = embedder.embed(face_img)
        emb = l2_normalize(emb.astype(np.float32))

        sims = db_embs @ emb
        best_idx = int(np.argmax(sims))
        best_label = labels[best_idx]
        best_score = float(sims[best_idx])

        verdict = "unknown"
        if best_score >= threshold:
            verdict = "match"
        elif best_score >= (threshold - 0.1):
            verdict = "borderline"

        faces_out.append(
            {
                "roi": roi,
                "best_label": best_label,
                "score": best_score,
                "verdict": verdict,
            }
        )

    return {
        "faces": faces_out,
        "db_people": len(labels),
        "threshold": threshold,
    }


# ---------------------------------------------------------------------
# Status helper
# ---------------------------------------------------------------------


def get_status() -> Dict[str, Any]:
    fotos_count = sum(1 for _ in iter_images(FOTOS_DIR))
    clusters_dirs = [
        p for p in CLUSTERS_DIR.iterdir() if p.is_dir() and p.name != "no_face"
    ]
    clusters_count = len(clusters_dirs)
    faces_people = [p for p in FACES_DIR.iterdir() if p.is_dir()]
    faces_count = sum(1 for p in faces_people for _ in iter_images(p))

    harvest_images = [
        p for p in HARVEST_DIR.iterdir() if p.is_file() and p.suffix in VALID_EXTS
    ]
    harvest_count = len(harvest_images)

    db_exists = DB_PATH.is_file()
    db_people = 0
    if db_exists:
        data = json.loads(DB_PATH.read_text())
        db_people = len(data.get("people", []))

    return {
        "base_dir": str(BASE_DIR),
        "fotos": {"dir": str(FOTOS_DIR), "images": fotos_count},
        "harvest": {"dir": str(HARVEST_DIR), "faces": harvest_count},
        "clusters": {"dir": str(CLUSTERS_DIR), "people_dirs": clusters_count},
        "faces": {
            "dir": str(FACES_DIR),
            "people_dirs": len(faces_people),
            "total_faces": faces_count,
        },
        "db": {
            "path": str(DB_PATH),
            "exists": db_exists,
            "people": db_people,
        },
    }


def build_db_manual(
    embedder: AuraFaceEmbedder, threshold_hint: float = 0.7
) -> Dict[str, Any]:
    """
    Build DB from /faces_manual/<person> folders (manually labeled crops).
    """
    return build_db_from_dir(embedder, MANUAL_FACES_DIR, DB_PATH, threshold_hint)


def assign_photos_from_db(
    detector,
    embedder: AuraFaceEmbedder,
    assign_threshold: float = 0.80,
) -> Dict[str, Any]:
    """
    Supervised cluster:
      - load faces_db_auraface.json
      - scan /fotos
      - for each face, find best label in DB
      - copy the photo into /face_clusters_supervised/<label>/
        (possibly multiple labels if group photo)
    """
    start_time = time.time()

    labels, db_embs, db_meta = load_db(DB_PATH)
    if db_embs.shape[0] == 0:
        return {"error": "DB is empty or missing", "clusters": []}

    for p in SUPER_CLUSTERS_DIR.iterdir():
        if p.is_dir():
            shutil.rmtree(p)

    per_label_files: Dict[str, set] = {name: set() for name in labels}
    unknown_files: set = set()

    for img_path in iter_images(FOTOS_DIR):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        dets = detector.detect_all(img)
        if not dets:
            continue

        img_labels = set()

        for det in dets:
            face_img = det["img"]
            emb = embedder.embed(face_img)
            emb = l2_normalize(emb.astype(np.float32))

            sims = db_embs @ emb
            best_idx = int(np.argmax(sims))
            best_label = labels[best_idx]
            best_score = float(sims[best_idx])

            if best_score >= assign_threshold:
                img_labels.add(best_label)

        if img_labels:
            for lbl in img_labels:
                per_label_files[lbl].add(str(img_path))
        else:
            unknown_files.add(str(img_path))

    clusters_meta: List[Dict[str, Any]] = []
    for label, files in per_label_files.items():
        if not files:
            continue
        cdir = SUPER_CLUSTERS_DIR / label
        cdir.mkdir(parents=True, exist_ok=True)

        files = sorted(files)
        for src in files:
            dst = cdir / Path(src).name
            if not dst.exists():
                shutil.copy2(src, dst)

        _write_supervised_thumb(label, files, detector)


        clusters_meta.append(
            {
                "name": label,
                "images_count": len(files),
                "faces_count": len(files),
                "files": files,
            }
        )

    if unknown_files:
        unk_dir = SUPER_CLUSTERS_DIR / "unknown"
        unk_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(unknown_files):
            dst = unk_dir / Path(src).name
            if not dst.exists():
                shutil.copy2(src, dst)

        clusters_meta.append(
            {
                "name": "unknown",
                "images_count": len(unknown_files),
                "faces_count": len(unknown_files),
                "files": sorted(unknown_files),
            }
        )

    meta = {
        "photos_dir": str(FOTOS_DIR),
        "output_dir": str(SUPER_CLUSTERS_DIR),
        "assign_threshold": assign_threshold,
        "db_people": len(labels),
        "clusters": clusters_meta,
        "duration_sec": time.time() - start_time,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    sess_id = time.strftime("%Y%m%d_%H%M%S")
    sess_path = SESSIONS_DIR / f"{sess_id}_assign.json"
    sess_path.write_text(json.dumps(meta, indent=2))

    return meta


def _write_supervised_thumb(
    label: str,
    files: List[str],
    detector,
) -> None:
    """
    Write /face_clusters_supervised/<label>/_cluster_thumb.jpg

    Priority:
      1) First image from /faces_manual/<label>  (manual crops)
      2) First image from /faces/<label>        (auto faces dataset)
      3) Fallback: detect best face in first assigned photo
    """
    cdir = SUPER_CLUSTERS_DIR / label
    thumb_path = cdir / "_cluster_thumb.jpg"

    # 1) Try manual labelled crops
    manual_dir = MANUAL_FACES_DIR / label
    if manual_dir.is_dir():
        for p in iter_images(manual_dir):
            img = cv2.imread(str(p))
            if img is not None:
                face = cv2.resize(img, (160, 160), interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(str(thumb_path), face)
                return

    # 2) Try /faces/<label> (auto dataset), if it exists
    auto_dir = FACES_DIR / label
    if auto_dir.is_dir():
        for p in iter_images(auto_dir):
            img = cv2.imread(str(p))
            if img is not None:
                face = cv2.resize(img, (160, 160), interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(str(thumb_path), face)
                return

    # 3) Fallback: use the first assigned photo + detector
    for src in files:
        img = cv2.imread(src)
        if img is None:
            continue
        det = detector.detect_best(img)
        if det is None:
            continue
        thumb = _crop_thumb(img, det.get("roi"))
        cv2.imwrite(str(thumb_path), thumb)
        return
