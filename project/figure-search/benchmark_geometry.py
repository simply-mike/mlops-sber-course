# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "faiss-cpu==1.13.2", "huggingface-hub==1.33.0", "onnxruntime==1.24.4",
#   "opencv-python-headless==4.13.0.92", "pillow==12.1.1", "pyarrow==22.0.0",
# ]
# ///

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import faiss
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

from search import (
    ARTIFACTS, BATCH_SIZE, MODEL, MODEL_REVISION, difference_hash, embed, read_image, screenshot,
    adjust_exposure, camera_artifacts, rectify, screen_optics, screen_projection,
)

CANDIDATES = 100


def gallery_hashes(root, catalog_bytes, images, pool):
    fingerprint = hashlib.sha256(catalog_bytes).hexdigest()
    cache = root / f"dhash-{fingerprint}.npy"
    if cache.exists():
        return np.load(cache, allow_pickle=False)

    def hash_image(path):
        return difference_hash(read_image(path))

    hashes = np.empty((len(images), 64), dtype=bool)
    for start in range(0, len(images), 1000):
        batch = images[start:start + 1000]
        hashes[start:start + len(batch)] = list(pool.map(hash_image, batch))
        if (start + len(batch)) % 20000 == 0:
            print(f"Hashed {start + len(batch):,}/{len(images):,}", flush=True)
    with TemporaryDirectory(dir=root) as staging:
        staged = Path(staging) / "hashes.npy"
        np.save(staged, hashes, allow_pickle=False)
        staged.replace(cache)
    return hashes


def features(image):
    grey = image.convert("L")
    grey.thumbnail((480, 480), Image.Resampling.LANCZOS)
    points, descriptors = cv2.SIFT_create(nfeatures=450).detectAndCompute(np.asarray(grey), None)
    return np.float32([point.pt for point in points]), descriptors


def vectors_for(session, queries):
    return np.concatenate([
        embed(session, queries[start:start + BATCH_SIZE]) for start in range(0, len(queries), BATCH_SIZE)
    ])


def hash_rank(hashes, query, count):
    distances = np.count_nonzero(hashes != difference_hash(query), axis=1)
    return np.argsort(distances, kind="stable")[:count]


def geometry_score(query, candidate):
    query_points, query_desc = query
    candidate_points, candidate_desc = candidate
    if query_desc is None or candidate_desc is None or len(candidate_desc) < 2:
        return 0
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(query_desc, candidate_desc, k=2)
    matches = sorted((a for a, b in pairs if a.distance < 0.75 * b.distance), key=lambda m: m.distance)
    unique = {}
    for match in matches:
        unique.setdefault(match.trainIdx, match)
    if len(unique) < 8:
        return 0
    query_in = np.float32([query_points[m.queryIdx] for m in unique.values()])
    candidate_in = np.float32([candidate_points[m.trainIdx] for m in unique.values()])
    _, mask = cv2.findHomography(query_in, candidate_in, cv2.RANSAC, 3.0)
    if mask is None:
        return 0
    matched = mask.ravel().astype(bool)
    count = int(matched.sum())
    # A match concentrated on an axis or a small label is weak evidence.
    if count < 8 or cv2.contourArea(cv2.convexHull(query_in[matched])) < 200:
        return 0
    return count


def camera_cases(original, item, root):
    base = original.copy()
    base.thumbnail((360, 360), Image.Resampling.LANCZOS)
    rng = random.Random(f"phone-{item}")
    tilted, corners = screen_projection(base, rng)

    def jpeg(image):
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=45)
        data = buffer.getvalue()
        return data, read_image(BytesIO(data))

    def optics(image):
        return camera_artifacts(
            adjust_exposure(screen_optics(image, rng), random.Random(f"exposure-{item}")), item,
        )

    state = rng.getstate()
    encoded, photo = jpeg(optics(tilted))
    assert encoded == (root / "holdout" / f"phone-{item}.jpg").read_bytes()
    rng.setstate(state)
    tilt = jpeg(tilted)[1]
    jitter = np.random.default_rng(item).uniform(-0.015, 0.015, (4, 2)) * min(photo.size)
    clicked = np.clip(np.asarray(corners) + jitter, 0, photo.size)
    approx = rectify(photo, clicked)
    assert approx.tobytes() == read_image(root / "holdout" / f"phone-approx-{item}.png").tobytes()
    return {
        "JPEG": jpeg(base)[1],
        "Tilt": tilt,
        "Tilt corrected": rectify(tilt, corners),
        "Photometry": jpeg(optics(base))[1],
        "Phone": photo,
        "Phone exact corners": rectify(photo, corners),
        "Phone approximate corners": approx,
    }


def final_checks(root, catalog, images, index, session, hashes, expected_ids, pool):
    cases = {}
    for item in expected_ids:
        for condition, query in camera_cases(read_image(images[item]), item, root).items():
            cases.setdefault(condition, []).append(query)
    for condition, queries in cases.items():
        _, dino = index.search(vectors_for(session, queries), 5)
        dense_hits = hash_hits = 0
        distances = []
        for item, image, candidates in zip(expected_ids, queries, dino, strict=True):
            dense_hits += item in candidates
            hash_hits += item in hash_rank(hashes, image, 5)
            distances.append(np.count_nonzero(hashes[item] != difference_hash(image)))
        print(f"Ablation {condition}: DINOv2 {dense_hits}/40; dHash {hash_hits}/40; "
              f"median dHash distance {np.median(distances):g}/64", flush=True)

    order = random.Random(42).sample(range(1000), 1000)
    articles = {}
    for item in order:
        articles.setdefault(catalog[item]["arxiv_id"], item)
    ids = list(articles.values())[80:120]
    assert len(ids) == 40 and not set(ids).intersection(expected_ids)
    originals = [read_image(images[item]) for item in ids]
    output = root / "final-crops"
    output.mkdir(exist_ok=True)
    for fraction in (0.85, 0.65, 0.45):
        baseline_figure = baseline_paper = reranked_figure = reranked_paper = recall = 0
        baseline_times, extra_times = [], []
        for item, original in zip(ids, originals, strict=True):
            data, _ = screenshot(original, "crop", item, fraction)
            path = output / f"crop-{fraction:.2f}-{item}.jpg"
            path.write_bytes(data)
            started = time.perf_counter()
            query = read_image(BytesIO(data))
            _, dense = index.search(embed(session, [query]), CANDIDATES)
            candidates = dense[0].tolist()
            baseline_times.append(time.perf_counter() - started)
            started = time.perf_counter()
            query_features = features(query)

            def score(candidate):
                return geometry_score(query_features, features(read_image(images[candidate])))

            scores = list(pool.map(score, candidates))
            ranked = sorted(zip(scores, candidates, strict=True), key=lambda row: row[0], reverse=True)
            reranked = [candidate for _, candidate in ranked[:5]]
            extra_times.append(time.perf_counter() - started)
            paper = catalog[item]["arxiv_id"]
            baseline_figure += item in candidates[:5]
            reranked_figure += item in reranked
            baseline_paper += any(catalog[candidate]["arxiv_id"] == paper for candidate in candidates[:5])
            reranked_paper += any(catalog[candidate]["arxiv_id"] == paper for candidate in reranked)
            recall += item in candidates
            print(f"{path.name}: expected={item} baseline={candidates[:5]} reranked={reranked}", flush=True)
        print(f"Final crop {fraction:.0%}: figure {baseline_figure}/40 -> {reranked_figure}/40; "
              f"paper {baseline_paper}/40 -> {reranked_paper}/40; recall@100 {recall}/40; "
              f"p50 baseline {np.median(baseline_times) * 1000:.0f} ms; "
              f"p50 rerank extra {np.median(extra_times) * 1000:.0f} ms", flush=True)


def compare(root, final=False):
    catalog_bytes = (root / "catalog.json").read_bytes()
    catalog = json.loads(catalog_bytes)
    images = [root / row["image"] for row in catalog]
    index = faiss.read_index(str(root / "index.faiss"))
    assert index.ntotal == len(images) and len(images) >= CANDIDATES
    paths = sorted((root / "holdout").glob("phone-approx-*.png"))
    if len(paths) != 40:
        raise ValueError(f"Expected 40 rectified holdout photos, found {len(paths)}")
    expected_ids = [int(path.stem.rsplit("-", 1)[-1]) for path in paths]
    queries = [read_image(path) for path in paths]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    model = hf_hub_download(MODEL, "onnx/model.onnx", revision=MODEL_REVISION)
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    _, dino_ids = index.search(vectors_for(session, queries), CANDIDATES)
    hits = {name: [0, 0] for name in (
        "DINOv2", "dHash", "dHash + geometry", "Hybrid + geometry",
    )}
    union_coverage = 0
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = gallery_hashes(root, catalog_bytes, images, pool)
        if final:
            final_checks(root, catalog, images, index, session, hashes, expected_ids, pool)
            return
        originals = [read_image(images[item]) for item in expected_ids]
        for condition in ("jpeg", "crop"):
            transformed = [
                read_image(BytesIO(screenshot(image, condition, item)[0]))
                for image, item in zip(originals, expected_ids, strict=True)
            ]
            _, dense = index.search(vectors_for(session, transformed), 5)
            dino_hits = sum(item in row for item, row in zip(expected_ids, dense, strict=True))
            hash_hits = sum(item in hash_rank(hashes, image, 5)
                            for item, image in zip(expected_ids, transformed, strict=True))
            print(f"{condition}: Hit@5 DINOv2 {dino_hits}/{len(paths)}; dHash {hash_hits}/{len(paths)}", flush=True)

        started = time.monotonic()
        for path, query, dense, expected in zip(paths, queries, dino_ids, expected_ids, strict=True):
            lexical = hash_rank(hashes, query, CANDIDATES)
            union = list(dict.fromkeys([*lexical.tolist(), *dense.tolist()]))
            union_coverage += expected in union
            query_features = features(query)

            def score(item):
                return geometry_score(query_features, features(read_image(images[item])))

            scores = dict(zip(union, pool.map(score, union), strict=True))
            reranked_hash = sorted(lexical.tolist(), key=scores.__getitem__, reverse=True)
            reranked_union = sorted(union, key=scores.__getitem__, reverse=True)
            print(f"{path.name}: expected={expected} dHash={lexical[:5].tolist()} hybrid={reranked_union[:5]}",
                  flush=True)
            for name, ids in (
                ("DINOv2", dense), ("dHash", lexical),
                ("dHash + geometry", reranked_hash), ("Hybrid + geometry", reranked_union),
            ):
                hits[name][0] += expected in ids[:5]
                hits[name][1] += expected in ids
        print(f"Ranking and geometry verification: {time.monotonic() - started:.1f} s")
    for name, (top5, candidates) in hits.items():
        print(f"{name}: Hit@5 {top5}/{len(paths)}; candidate coverage {candidates}/{len(paths)}")
    print(f"Union candidate coverage: {union_coverage}/{len(paths)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare global retrieval and geometric verification")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS / "scale")
    parser.add_argument("--final", action="store_true", help="run phone ablations and independent crop verification")
    args = parser.parse_args()
    compare(args.artifacts, args.final)
