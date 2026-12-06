# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "faiss-cpu==1.13.2", "huggingface-hub==1.33.0", "onnxruntime==1.24.4",
#   "pillow==12.1.1", "pyarrow==22.0.0",
# ]
# ///

import argparse
import hashlib
import json
import random
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import faiss
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL = "Xenova/dinov2-small"
MODEL_REVISION = "c2bb04a51fab207c420665f1946016107bffc701"
DATASET = "MMInstruction/ArxivCap"
DATASET_REVISION = "90655499df31afa45710c4a58ec60267e342fa64"
PILOT_SHARDS = ["arXiv_src_" + part + ".parquet"
                for part in ("2001_001", "2001_002", "0001_001", "2001_003", "2001_004")]
DIMENSIONS = 384
TOP_K = 5
BATCH_SIZE = 16
PREFETCH_SHARDS = 6
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# shortcut: captions approximate figure type, use reviewed figure labels for a plots-only catalog.
PLOT_CAPTION = re.compile(r"\b(plots?|curves?|histograms?|scatter|distributions?|versus|vs\.?)\b", re.I)


def read_image(source):
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image)
        if "A" in image.getbands() or "transparency" in image.info:
            image = image.convert("RGBA")
            return Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")
        return image.convert("RGB") if image.mode != "RGB" else image


def embed(session, images):
    batch = []
    for image in images:
        padded = ImageOps.pad(image, (224, 224), Image.Resampling.BICUBIC, color="white")
        pixels = np.asarray(padded, dtype=np.float32) / 255
        batch.append(((pixels - MEAN) / STD).transpose(2, 0, 1))
    count = len(batch)
    fixed_batch = session.get_inputs()[0].shape[0]
    if isinstance(fixed_batch, int):
        batch.extend([batch[-1]] * (fixed_batch - count))
    tokens, = session.run(["last_hidden_state"], {"pixel_values": np.stack(batch)})
    vectors = np.ascontiguousarray(tokens[:count, 0])
    faiss.normalize_L2(vectors)
    return vectors


def vectors_for(session, images):
    return np.concatenate([
        embed(session, images[start:start + BATCH_SIZE])
        for start in range(0, len(images), BATCH_SIZE)
    ])


def source_paths(local, remotely, resume_from):
    inputs = {path.name: path for path in local}
    if remotely:
        manifest = hf_hub_download(DATASET, "parquet_index.txt", repo_type="dataset", revision=DATASET_REVISION)
        shards = sorted(set(Path(manifest).read_text().split()) - set(PILOT_SHARDS))
        random.Random(42).shuffle(shards)
        for shard in PILOT_SHARDS + shards:
            inputs.setdefault(shard, None)

    names = list(inputs)
    if resume_from:
        names = names[names.index(resume_from):]

    with TemporaryDirectory() as scratch, ThreadPoolExecutor(max_workers=PREFETCH_SHARDS) as pool:
        def download(name):
            return Path(hf_hub_download(
                DATASET, f"data/{name}", repo_type="dataset", revision=DATASET_REVISION, local_dir=scratch,
            ))

        queued = deque()
        names = iter(names)

        def queue(name):
            path = inputs[name]
            queued.append((path, None if path else pool.submit(download, name)))

        for _ in range(PREFETCH_SHARDS):
            shard = next(names, None)
            if shard:
                queue(shard)
        while queued:
            path, job = queued.popleft()
            shard = next(names, None)
            if shard:
                queue(shard)
            if job is None:
                yield path
            else:
                downloaded = job.result()
                yield downloaded
                downloaded.unlink()


def source_figures(sources):
    columns = ["arxiv_id", "title", "caption_images"]
    for source in sources:
        parquet = pq.ParquetFile(source)
        for batch in parquet.iter_batches(columns=columns, batch_size=8):
            for article in batch.to_pylist():
                if not article["arxiv_id"]:
                    continue
                for figure in article["caption_images"] or []:
                    caption = figure["caption"] or ""
                    if not PLOT_CAPTION.search(caption):
                        continue
                    for pair in figure["cil_pairs"] or []:
                        content = (pair["image"] or {}).get("bytes")
                        if content:
                            yield source.name, article["arxiv_id"], article["title"], caption, content


def prepare_figures(sources, compact):
    def prepare(row):
        source, arxiv_id, title, caption, content = row
        try:
            image = read_image(BytesIO(content))
        except (OSError, Image.DecompressionBombError):
            return None
        if min(image.size) < 96:
            return None
        digest = hashlib.sha256(image.tobytes())
        digest.update(str(image.size).encode())
        fingerprint = digest.hexdigest()
        buffer = BytesIO()
        if compact:
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            image.save(buffer, format="WEBP", lossless=True, method=0, quality=0)
            filename = f"figures/{fingerprint}.webp"
        else:
            image.save(buffer, format="PNG")
            filename = f"figures/{fingerprint}.png"
        metadata = {"arxiv_id": arxiv_id, "title": title, "caption": caption, "image": filename, "source": source}
        return fingerprint, metadata, image, buffer.getvalue()

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = source_figures(sources)
        while batch := list(islice(rows, 32)):
            for result in pool.map(prepare, batch):
                if result is not None:
                    yield result


def save_catalog(artifacts, index, catalog):
    assert index.ntotal == len(catalog)
    with TemporaryDirectory(dir=artifacts) as staging:
        staged_index = Path(staging) / "index.faiss"
        staged_catalog = Path(staging) / "catalog.json"
        faiss.write_index(index, str(staged_index))
        with staged_catalog.open("w", encoding="utf-8") as file:
            json.dump(catalog, file, ensure_ascii=False, indent=2)
        staged_index.replace(artifacts / staged_index.name)
        staged_catalog.replace(artifacts / staged_catalog.name)


def build(session, sources, size, artifacts, compact=False, resume=False):
    (artifacts / "figures").mkdir(parents=True, exist_ok=True)
    catalog_path = artifacts / "catalog.json"
    if resume and catalog_path.exists():
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        index = faiss.read_index(str(artifacts / "index.faiss"))
        if index.ntotal < len(catalog) or size <= len(catalog):
            raise ValueError("Resume requires an intact catalog prefix and a larger target size")
        if index.ntotal > len(catalog):
            # The index can be ahead if a checkpoint was interrupted between the two renames.
            prefix = index.reconstruct_n(0, len(catalog))
            index = faiss.IndexFlatIP(DIMENSIONS)
            index.add(prefix)
    else:
        catalog = []
        index = faiss.IndexFlatIP(DIMENSIONS)
    seen = {Path(row["image"]).stem for row in catalog}
    pending = []
    in_flight = None

    def encode_pending(encoder, wait=False):
        nonlocal pending, in_flight
        if in_flight is not None:
            index.add(in_flight.result())
            in_flight = None
        if pending:
            if wait:
                index.add(embed(session, pending))
            else:
                in_flight = encoder.submit(embed, session, pending)
            pending = []

    remote = source_paths(sources, compact, catalog[-1]["source"] if catalog else None)
    with closing(remote), closing(prepare_figures(remote, compact)) as prepared, ThreadPoolExecutor(max_workers=1) as encoder:
        for fingerprint, metadata, image, preview in prepared:
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            (artifacts / metadata["image"]).write_bytes(preview)
            catalog.append(metadata)
            pending.append(image)
            if len(pending) == BATCH_SIZE:
                encode_pending(encoder)
            if len(catalog) % (1000 if compact else 100) == 0:
                print(f"Prepared {len(catalog):,}/{size:,}", flush=True)
            if compact and len(catalog) % 5000 == 0 and len(catalog) < size:
                encode_pending(encoder, wait=True)
                save_catalog(artifacts, index, catalog)
            if len(catalog) == size:
                break
        encode_pending(encoder, wait=True)
    if len(catalog) != size:
        raise ValueError(f"Expected {size:,} unique figures, found {len(catalog):,}")
    save_catalog(artifacts, index, catalog)
    print(f"{index.ntotal:,} figures from {len({x['arxiv_id'] for x in catalog}):,} papers")


def triton_search(server, vector):
    request = Request(
        f"{server.rstrip('/')}/v2/models/neighbors/infer",
        data=json.dumps({"inputs": [{
            "name": "EMBEDDING", "shape": [len(vector)], "datatype": "FP32",
            "data": vector.tolist(),
        }]}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=10) as response:
        output, = json.load(response)["outputs"]
    if (output["name"], output["datatype"], output["shape"]) != ("NEIGHBOR_IDS", "INT64", [TOP_K]):
        raise ValueError(f"Unexpected Triton output: {output}")
    return output["data"]


def difference_hash(image):
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return (pixels[:, 1:] > pixels[:, :-1]).flatten()


def rectangle(size):
    width, height = size
    return [(0, 0), (width, 0), (width, height), (0, height)]


def warp(image, size, source, destination, fillcolor=None):
    equations, targets = [], []
    # Pillow maps output pixels back to the input image.
    for (x, y), (u, v) in zip(destination, source, strict=True):
        equations.extend([[x, y, 1, 0, 0, 0, -u * x, -u * y],
                          [0, 0, 0, x, y, 1, -v * x, -v * y]])
        targets.extend([u, v])
    return image.transform(
        size, Image.Transform.PERSPECTIVE, np.linalg.solve(equations, targets),
        Image.Resampling.BICUBIC, fillcolor=fillcolor,
    )


def rectify(image, corners):
    corners = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    if not np.isfinite(corners).all() or (corners < 0).any() or (corners > image.size).any():
        raise ValueError("Corners must be finite pixel coordinates inside the image")
    sides = np.roll(corners, -1, axis=0) - corners
    next_sides = np.roll(sides, -1, axis=0)
    turns = sides[:, 0] * next_sides[:, 1] - sides[:, 1] * next_sides[:, 0]
    if (turns <= 0).any():
        raise ValueError("Give four convex corners clockwise, starting at the top left")
    lengths = np.linalg.norm(sides, axis=1)
    size = tuple(np.rint((lengths[:2] + lengths[2:]) / 2).astype(int))
    if min(size) < 2:
        raise ValueError("The quadrilateral is too small")
    return warp(image, size, corners, rectangle(size))


def screen_projection(image, rng):
    width, height = image.size
    slant = rng.uniform(0.10, 0.22) * rng.choice((-1, 1))
    corners = [
        (0.08 + max(0, slant), 0.11 + slant / 2),
        (0.92 + min(0, slant), 0.11 - slant / 2),
        (0.91 - max(0, slant) / 2, 0.90 - slant / 4),
        (0.09 - min(0, slant) / 2, 0.90 + slant / 4),
    ]
    corners = [(x * width, y * height) for x, y in corners]
    return warp(image, image.size, rectangle(image.size), corners, fillcolor="#34373c"), corners


def screen_optics(photo, rng):
    width, height = photo.size
    x = np.arange(width, dtype=np.float32)[None, :] / width
    y = np.arange(height, dtype=np.float32)[:, None] / height
    distance = ((x - rng.uniform(0.3, 0.75)) / 0.23) ** 2 + ((y - rng.uniform(0.2, 0.6)) / 0.18) ** 2
    glare = np.exp(-0.5 * distance)[..., None] * rng.uniform(0.40, 0.65)
    pixels = np.asarray(photo, dtype=np.float32)
    photo = Image.fromarray(np.rint(pixels * (1 - glare) + 255 * glare).astype(np.uint8))
    return photo.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.2)))


def adjust_exposure(image, rng):
    stops = rng.uniform(0.7, 1.3) * rng.choice((-1, 1))
    balance = np.array([rng.uniform(0.9, 1.1), 1.0, rng.uniform(0.9, 1.1)])
    linear = (np.asarray(image, dtype=np.float32) / 255) ** 2.2
    adjusted = np.clip(linear * (2 ** stops) * balance, 0, 1) ** (1 / 2.2)
    return Image.fromarray(np.rint(adjusted * 255).astype(np.uint8))


def camera_artifacts(image, item):
    rng = np.random.default_rng(item + 10_000)
    pixels = np.asarray(image, dtype=np.float32)
    rows = np.arange(image.height, dtype=np.float32)[:, None, None]
    signal = np.sin(rows * rng.uniform(0.7, 1.7) + rng.uniform(0, 2 * np.pi))
    noisy = pixels * (1 + signal * rng.uniform(0.03, 0.1))
    noisy += rng.normal(0, rng.uniform(2, 6), pixels.shape)
    return Image.fromarray(np.rint(np.clip(noisy, 0, 255)).astype(np.uint8))


def screenshot(image, condition, item, fraction=0.65):
    image = image.copy()
    if condition == "crop":
        width, height = image.size
        left, top = int(width * (1 - fraction) * 0.7), int(height * (1 - fraction) * 0.3)
        image = image.crop((left, top, left + int(width * fraction), top + int(height * fraction)))
    image.thumbnail((360, 360), Image.Resampling.LANCZOS)
    corners = None
    if condition in ("screen", "exposure", "phone"):
        rng = random.Random(f"phone-{item}" if condition == "phone" else item)
        image, corners = screen_projection(image, rng)
        image = screen_optics(image, rng)
        if condition in ("exposure", "phone"):
            image = adjust_exposure(image, random.Random(f"exposure-{item}"))
        if condition == "phone":
            image = camera_artifacts(image, item)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=45)
    return buffer.getvalue(), corners


def evaluate(session, catalog, search, server, artifacts, cohort):
    if server:
        try:
            search(np.ones(DIMENSIONS - 1, dtype=np.float32))
        except HTTPError as error:
            if error.code != 400:
                raise
        else:
            raise AssertionError("Triton accepted an invalid dimension")

    # Keep the query cohort fixed when the catalog grows.
    prefix_size = min(1000, len(catalog))
    order = random.Random(42).sample(range(prefix_size), prefix_size)
    unique_articles = {}
    for item in order:
        unique_articles.setdefault(catalog[item]["arxiv_id"], item)
    start, directory, conditions = {
        "pilot": (0, "queries", ("jpeg", "crop", "screen", "exposure")),
        "phone": (40, "holdout", ("phone",)),
        "crops": (80, "submission", ("crop",)),
    }[cohort]
    ids = list(unique_articles.values())[start:start + 40]
    if cohort == "crops" and len(ids) != 40:
        raise ValueError("Crop evaluation requires at least 120 different papers in the catalog prefix")
    if len(ids) < 10:
        raise ValueError("Evaluation requires figures from at least 10 different papers")
    originals = [read_image(artifacts / catalog[item]["image"]) for item in ids]
    for item, vector in zip(ids[:10], embed(session, originals[:10]), strict=True):
        returned = search(vector)
        assert len(set(returned)) == TOP_K and all(0 <= i < len(catalog) for i in returned), returned
        assert returned[0] == item, (item, returned)
    print("Self-retrieval: 10/10")

    examples = artifacts / directory
    examples.mkdir(exist_ok=True)
    hashes = None
    if cohort == "crops":
        expected = {f"crop-{item}.jpg": {"image_id": item, "arxiv_id": catalog[item]["arxiv_id"]} for item in ids}
        (examples / "expected-ids.json").write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    else:
        hashes = np.stack([difference_hash(read_image(artifacts / row["image"])) for row in catalog])
    cases = {}
    screen_corners = {}
    for name in conditions:
        for item, image in zip(ids, originals, strict=True):
            screenshot_bytes, corners = screenshot(image, name, item)
            path = examples / f"{name}-{item}.jpg"
            path.write_bytes(screenshot_bytes)
            photo = read_image(BytesIO(screenshot_bytes))
            cases.setdefault(name, []).append((path, photo))
            if corners is None:
                continue
            screen_corners[path.name] = corners
            jitter = np.random.default_rng(item).uniform(-0.015, 0.015, (4, 2)) * min(photo.size)
            clicked = np.clip(np.asarray(corners) + jitter, 0, photo.size)
            variants = [(f"{name}-approx", clicked)]
            if name == "screen":
                variants.insert(0, ("screen-exact", corners))
            for variant, points in variants:
                path = examples / f"{variant}-{item}.png"
                corrected = rectify(photo, points)
                corrected.save(path)
                cases.setdefault(variant, []).append((path, corrected))
    (examples / "corners.json").write_text(json.dumps(screen_corners, indent=2), encoding="utf-8")

    for name, entries in cases.items():
        paths, queries = zip(*entries, strict=True)
        vectors = vectors_for(session, queries)
        exact_hits = paper_hits = hash_hits = 0
        for item, path, query, vector in zip(ids, paths, queries, vectors, strict=True):
            returned = search(vector)
            paper = catalog[item]["arxiv_id"]
            exact_hits += item in returned
            paper_hits += any(catalog[i]["arxiv_id"] == paper for i in returned)
            if hashes is not None:
                hash_ids = np.argsort(np.count_nonzero(hashes != difference_hash(query), axis=1), kind="stable")[:TOP_K]
                hash_hits += item in hash_ids
            if name != "jpeg":
                print(f"{path}  expected {item}, returned {returned}")
        baseline = f", dHash figure Hit@5 {hash_hits}/{len(ids)}" if hashes is not None else ""
        print(f"{name}: figure Hit@5 {exact_hits}/{len(ids)}, paper Hit@5 {paper_hits}/{len(ids)}{baseline}")


def main():
    parser = argparse.ArgumentParser(description="Find the source of a figure screenshot")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build")
    builder.add_argument("sources", type=Path, nargs="*")
    builder.add_argument("--size", type=int, default=1000)
    builder.add_argument("--arxivcap", action="store_true", help="stream pinned ArxivCap shards with compact previews")
    builder.add_argument("--resume", action="store_true", help="extend a previously saved catalog prefix")
    builder.add_argument("--coreml", action="store_true", help="accelerate builds on Apple Silicon")
    query = commands.add_parser("query")
    query.add_argument("image", type=Path)
    query.add_argument("--corners", type=float, nargs=8, metavar="XY",
                       help="four pixel-coordinate pairs, clockwise from the top left")
    evaluation = commands.add_parser("eval")
    cases = evaluation.add_mutually_exclusive_group()
    cases.add_argument("--holdout", dest="cohort", action="store_const", const="phone",
                       help="test 40 simulated phone photos")
    cases.add_argument("--crops", dest="cohort", action="store_const", const="crops",
                       help="test the 40 crops used for submission")
    evaluation.set_defaults(cohort="pilot")
    for command in [query, evaluation]:
        command.add_argument("--triton", help="Triton HTTP URL")
    args = parser.parse_args()
    if args.command == "build" and args.size < TOP_K:
        builder.error(f"--size must be at least {TOP_K}")
    if args.command == "build" and not (args.sources or args.arxivcap):
        builder.error("give local Parquet files or --arxivcap")
    artifacts = args.artifacts.resolve()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    model_path = hf_hub_download(MODEL, "onnx/model.onnx", revision=MODEL_REVISION)
    providers = ["CPUExecutionProvider"]
    if args.command == "build" and args.coreml:
        if "CoreMLExecutionProvider" not in ort.get_available_providers():
            builder.error("CoreML is unavailable")
        for dimension, value in [("batch_size", BATCH_SIZE), ("height", 224), ("width", 224), ("num_channels", 3)]:
            options.add_free_dimension_override_by_name(dimension, value)
        cache = ARTIFACTS / "coreml-cache"
        cache.mkdir(parents=True, exist_ok=True)
        providers.insert(0, ("CoreMLExecutionProvider", {
            "ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU",
            "RequireStaticInputShapes": "1", "ModelCacheDirectory": str(cache),
        }))
    session = ort.InferenceSession(model_path, sess_options=options, providers=providers)
    if args.command == "build":
        build(session, args.sources, args.size, artifacts, compact=args.arxivcap, resume=args.resume)
        return

    catalog = json.loads((artifacts / "catalog.json").read_text(encoding="utf-8"))
    index = None if args.triton else faiss.read_index(str(artifacts / "index.faiss"))

    def search(vector):
        if args.triton:
            return triton_search(args.triton, vector)
        return index.search(vector[None, :], TOP_K)[1][0].tolist()

    if args.command == "eval":
        evaluate(session, catalog, search, args.triton, artifacts, args.cohort)
        return

    image = read_image(args.image)
    if args.corners:
        try:
            image = rectify(image, args.corners)
        except (ValueError, np.linalg.LinAlgError) as error:
            query.error(str(error))
    vector, = embed(session, [image])
    for item in search(vector):
        row = catalog[item]
        print(f"{item}: {row['title']}\n    https://arxiv.org/abs/{row['arxiv_id']}\n    {artifacts / row['image']}")


if __name__ == "__main__":
    main()
