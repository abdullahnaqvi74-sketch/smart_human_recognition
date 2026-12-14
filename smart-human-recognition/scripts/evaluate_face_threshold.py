"""Phase 4 "done when": measure false matches and false rejections, and choose thresholds.

Put test photos of CONSENTING people in folders, one folder per person:
    data/face_eval/
        person_01/  img1.jpg img2.jpg ...
        person_02/  ...
At least 5 people with 5+ photos each gives a first estimate; more is better.
Use photos taken in your real camera setting.

    python scripts/evaluate_face_threshold.py --target-fmr 0.001

Terms:
    FMR  (false match rate)     - different people wrongly accepted as the same
    FNMR (false non-match rate) - the same person wrongly rejected
The script suggests match_threshold at your target FMR and review_threshold at 10x that FMR.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from shr.config import load_settings, resolve_path  # noqa: E402
from shr.face.detector import FaceDetector  # noqa: E402
from shr.face.embedder import FaceEmbedder  # noqa: E402

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/face_eval")
    parser.add_argument("--out", default="reports/face")
    parser.add_argument("--target-fmr", type=float, default=0.001)
    parser.add_argument("--max-impostor-pairs", type=int, default=200_000)
    args = parser.parse_args()

    s = load_settings()
    data, out = resolve_path(args.data), resolve_path(args.out)
    detector = FaceDetector(s.model_path("face_detector"), s.face.detect_score_threshold)
    embedder = FaceEmbedder(s.model_path("face_recognizer"))

    people: dict[str, list[np.ndarray]] = {}
    skipped = 0
    folders = sorted(p for p in data.iterdir() if p.is_dir()) if data.exists() else []
    for folder in folders:
        for img_path in sorted(folder.iterdir()):
            if img_path.suffix.lower() not in IMAGE_TYPES:
                continue
            img = cv2.imread(str(img_path))
            faces = detector.detect(img) if img is not None else []
            if not faces:
                skipped += 1
                continue
            face = max(faces, key=lambda f: f.size)
            people.setdefault(folder.name, []).append(embedder.embed(img, face))
    people = {k: v for k, v in people.items() if len(v) >= 2}
    if len(people) < 2:
        print(f"[!] Need at least 2 people with 2+ usable photos each in {data}.")
        return 1

    genuine = [float(np.dot(a, b)) for embs in people.values() for a, b in itertools.combinations(embs, 2)]
    names = list(people)
    impostor = []
    for i, j in itertools.combinations(range(len(names)), 2):
        for a in people[names[i]]:
            for b in people[names[j]]:
                impostor.append(float(np.dot(a, b)))
    rng = np.random.default_rng(0)
    if len(impostor) > args.max_impostor_pairs:
        impostor = rng.choice(impostor, args.max_impostor_pairs, replace=False).tolist()
    g, imp = np.array(genuine), np.array(impostor)

    thresholds = np.round(np.arange(0.10, 0.81, 0.01), 2)
    rows = [{"threshold": float(t), "FMR": float((imp >= t).mean()), "FNMR": float((g < t).mean())} for t in thresholds]
    eer_row = min(rows, key=lambda r: abs(r["FMR"] - r["FNMR"]))

    def first_at(fmr: float):
        return next((r for r in rows if r["FMR"] <= fmr), rows[-1])

    match = first_at(args.target_fmr)
    review = first_at(args.target_fmr * 10)
    review_t = min(review["threshold"], match["threshold"])

    out.mkdir(parents=True, exist_ok=True)
    report = {"people": len(people), "images": sum(len(v) for v in people.values()), "skipped_images": skipped,
              "genuine_pairs": len(g), "impostor_pairs": len(imp), "eer_threshold": eer_row["threshold"],
              "eer": (eer_row["FMR"] + eer_row["FNMR"]) / 2, "suggested_match_threshold": match["threshold"],
              "fmr_at_match": match["FMR"], "fnmr_at_match": match["FNMR"],
              "suggested_review_threshold": review_t, "table": rows}
    (out / "face_threshold_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.hist(imp, bins=50, alpha=0.7, label="different people", color="#a8530a", density=True)
    ax1.hist(g, bins=50, alpha=0.7, label="same person", color="#0b7a75", density=True)
    ax1.axvline(match["threshold"], color="k", ls="--", label="suggested match")
    ax1.set_xlabel("cosine similarity")
    ax1.legend()
    ax2.plot(thresholds, [r["FMR"] for r in rows], label="FMR", color="#a8530a")
    ax2.plot(thresholds, [r["FNMR"] for r in rows], label="FNMR", color="#0b7a75")
    ax2.set_yscale("log")
    ax2.set_xlabel("threshold")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(out / "face_threshold.png", dpi=120)

    print(f"\nPeople {report['people']}, images {report['images']} (skipped {skipped})")
    print(f"Genuine pairs {len(g)}, impostor pairs {len(imp)}")
    print(f"Equal error rate ~{report['eer']:.3%} at threshold {eer_row['threshold']}")
    print(f"At threshold {match['threshold']}: FMR {match['FMR']:.4%}, FNMR {match['FNMR']:.2%}")
    print("\nSuggested settings (config/settings.yaml):")
    print(f"  face.match_threshold:  {match['threshold']}")
    print(f"  face.review_threshold: {review_t}")
    if len(imp) < 1 / max(args.target_fmr, 1e-9):
        print(f"[!] Only {len(imp)} impostor pairs: too few to measure FMR {args.target_fmr} reliably. Add more people.")
    print(f"Report: {out}/face_threshold_report.json and face_threshold.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
