"""Align external YOLO-format datasets (e.g. Roboflow mawa-all) to the canonical 13-class taxonomy.

Both local checkpoints (``rtdetr-l`` RT-DETR-L and ``yolo26x`` YOLO26x)
share the exact 13-class taxonomy embedded in their model metadata, with
class index ``12`` equal to ``UTILITY``.

Features:
  - Normalizes class names (case, whitespace, punctuation, slashes) and maps
    common Roboflow / Bangladeshi traffic synonyms to canonical IDs (0..12).
  - Supports user overrides via ``--override mapping.json`` (``{"src_name": "TARGET"}``
    or ``{"src_name": null}`` to explicitly drop a class).
  - Dry-run inspection mode (``--dry-run``) to preview mappings and instance
    counts before copying/writing any files.
  - Remaps YOLO ``.txt`` label files (``cls cx cy w h``) across train/val/test
    splits, validates numeric format, and writes an aligned ``data.yaml``.
  - Emits JSON and Markdown alignment reports summarizing class coverage,
    dropped/unmapped labels, and per-split instance counts.

Usage:
    python scripts/align_dataset.py --input path/to/mawa-all --dry-run
    python scripts/align_dataset.py --input path/to/mawa-all --output data/datasets/mawa_aligned
    python scripts/align_dataset.py --input path/to/mawa-all --override my_map.json --output data/datasets/mawa_aligned
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Canonical 13-class taxonomy verified against rtdetr-l.onnx and yolo26x.onnx metadata.
CANONICAL_CLASSES: dict[int, str] = {
    0: "AUTO_RICKSHAW",
    1: "BICYCLE",
    2: "CAR",
    3: "CYCLE_RICKSHAW",
    4: "HEAVY_TRUCK",
    5: "LARGE_BUS",
    6: "MEDIUM_TRUCK",
    7: "MICROBUS",
    8: "MINI_BUS",
    9: "MOTORCYCLE",
    10: "PUSH_CART",
    11: "SMALL_TRUCK",
    12: "UTILITY",
}

CANONICAL_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in CANONICAL_CLASSES.items()}


def normalize_label(name: str) -> str:
    """Normalize a raw dataset class name for fuzzy synonym lookup."""
    text = name.strip().upper()
    text = re.sub(r"[/\\|,]+", " ", text)
    text = re.sub(r"[-_]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Synonym table mapping normalized external names -> canonical class names.
# Note: keep ambiguous labels documented in data/reports/dataset_alignment.md.
SYNONYM_MAP: dict[str, str] = {
    # 0: AUTO_RICKSHAW
    "AUTO RICKSHAW": "AUTO_RICKSHAW",
    "AUTORICKSHAW": "AUTO_RICKSHAW",
    "AUTO": "AUTO_RICKSHAW",
    "CNG": "AUTO_RICKSHAW",
    "CNG AUTO": "AUTO_RICKSHAW",
    "EASY BIKE": "AUTO_RICKSHAW",
    "EASYBIKE": "AUTO_RICKSHAW",
    "THREE WHEELER": "AUTO_RICKSHAW",
    "3 WHEELER": "AUTO_RICKSHAW",
    "TEMPO": "AUTO_RICKSHAW",
    # 1: BICYCLE
    "BICYCLE": "BICYCLE",
    "BIKE": "BICYCLE",
    "CYCLE": "BICYCLE",
    "BYCYCLE": "BICYCLE",
    # 2: CAR
    "CAR": "CAR",
    "SEDAN": "CAR",
    "PRIVATE CAR": "CAR",
    "TAXI": "CAR",
    "HATCHBACK": "CAR",
    # 3: CYCLE_RICKSHAW
    "CYCLE RICKSHAW": "CYCLE_RICKSHAW",
    "RICKSHAW": "CYCLE_RICKSHAW",
    "RICKSWAW": "CYCLE_RICKSHAW",
    "RICKSHAW VAN": "CYCLE_RICKSHAW",
    "PEDAL RICKSHAW": "CYCLE_RICKSHAW",
    # 4: HEAVY_TRUCK
    "HEAVY TRUCK": "HEAVY_TRUCK",
    "LARGE TRUCK": "HEAVY_TRUCK",
    "BIG TRUCK": "HEAVY_TRUCK",
    "TRAILER": "HEAVY_TRUCK",
    "TRAILOR": "HEAVY_TRUCK",
    "TANKER": "HEAVY_TRUCK",
    "LORRY": "HEAVY_TRUCK",
    "ARTICULATED TRUCK": "HEAVY_TRUCK",
    # 5: LARGE_BUS
    "LARGE BUS": "LARGE_BUS",
    "BIG BUS": "LARGE_BUS",
    "BUS": "LARGE_BUS",
    "HEAVY BUS": "LARGE_BUS",
    "COACH": "LARGE_BUS",
    "DOUBLE DECKER": "LARGE_BUS",
    # 6: MEDIUM_TRUCK
    "MEDIUM TRUCK": "MEDIUM_TRUCK",
    "MED TRUCK": "MEDIUM_TRUCK",
    "TRUCK": "MEDIUM_TRUCK",
    "CARGO TRUCK": "MEDIUM_TRUCK",
    # 7: MICROBUS
    "MICROBUS": "MICROBUS",
    "MICRO BUS": "MICROBUS",
    "MICRO": "MICROBUS",
    "MINIVAN": "MICROBUS",
    "MINI VAN": "MICROBUS",
    "HIACE": "MICROBUS",
    # 8: MINI_BUS
    "MINI BUS": "MINI_BUS",
    "MINIBUS": "MINI_BUS",
    "MINIBUS COASTER": "MINI_BUS",
    "COASTER": "MINI_BUS",
    "MEDIUM BUS": "MINI_BUS",
    # 9: MOTORCYCLE
    "MOTORCYCLE": "MOTORCYCLE",
    "MOTOR CYCLE": "MOTORCYCLE",
    "MOTORBIKE": "MOTORCYCLE",
    "MOTOR BIKE": "MOTORCYCLE",
    "MOTO": "MOTORCYCLE",
    "SCOOTER": "MOTORCYCLE",
    "SCOOTY": "MOTORCYCLE",
    # 10: PUSH_CART
    "PUSH CART": "PUSH_CART",
    "PUSHCART": "PUSH_CART",
    "HAND CART": "PUSH_CART",
    "HANDCART": "PUSH_CART",
    "CART": "PUSH_CART",
    "THELA": "PUSH_CART",
    # 11: SMALL_TRUCK
    "SMALL TRUCK": "SMALL_TRUCK",
    "LIGHT TRUCK": "SMALL_TRUCK",
    "PICKUP": "SMALL_TRUCK",
    "PICKUP TRUCK": "SMALL_TRUCK",
    "PICK UP": "SMALL_TRUCK",
    "MINI TRUCK": "SMALL_TRUCK",
    # 12: UTILITY
    "UTILITY": "UTILITY",
    "UTILITY VEHICLE": "UTILITY",
    "SUV": "UTILITY",
    "JEEP": "UTILITY",
    "VAN": "UTILITY",
    "AMBULANCE": "UTILITY",
    "POLICE": "UTILITY",
    "POLICE CAR": "UTILITY",
    "HUMAN HAULER": "UTILITY",
    "LEGUNA": "UTILITY",
    "LAGUNA": "UTILITY",
}


@dataclass
class MappingDecision:
    source_id: int
    source_name: str
    normalized_name: str
    target_id: int | None
    target_name: str | None
    reason: str  # "exact" | "synonym" | "override" | "unmapped" | "dropped_override"


@dataclass
class SplitStats:
    split: str
    label_files: int = 0
    malformed_lines: int = 0
    kept_boxes: int = 0
    dropped_boxes: int = 0
    per_canonical: Counter[str] = field(default_factory=Counter)
    per_unmapped: Counter[str] = field(default_factory=Counter)


def parse_source_names(raw_names: Any) -> dict[int, str]:
    """Parse ``names`` from a YOLO ``data.yaml`` (list or dict) into ``{id: name}``."""
    if isinstance(raw_names, list):
        return {i: str(v) for i, v in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in sorted(raw_names.items(), key=lambda kv: int(kv[0]))}
    raise ValueError(f"Unsupported 'names' field in data.yaml: {type(raw_names).__name__}")


def resolve_class_mapping(
    source_names: dict[int, str],
    overrides: dict[str, str | None] | None = None,
) -> list[MappingDecision]:
    """Build deterministic mapping decisions from source class IDs to canonical IDs."""
    norm_overrides: dict[str, str | None] = {}
    if overrides:
        for k, v in overrides.items():
            norm_key = normalize_label(str(k))
            norm_overrides[norm_key] = v.strip().upper() if isinstance(v, str) else None

    decisions: list[MappingDecision] = []
    for src_id, src_name in sorted(source_names.items()):
        norm = normalize_label(src_name)
        if norm in norm_overrides:
            target = norm_overrides[norm]
            if target is None:
                decisions.append(
                    MappingDecision(src_id, src_name, norm, None, None, "dropped_override")
                )
            elif target in CANONICAL_NAME_TO_ID:
                decisions.append(
                    MappingDecision(
                        src_id,
                        src_name,
                        norm,
                        CANONICAL_NAME_TO_ID[target],
                        target,
                        "override",
                    )
                )
            else:
                raise ValueError(
                    f"Override for '{src_name}' points to unknown canonical class '{target}'. "
                    f"Valid: {sorted(CANONICAL_NAME_TO_ID)}"
                )
            continue

        direct_key = norm.replace(" ", "_")
        if direct_key in CANONICAL_NAME_TO_ID:
            decisions.append(
                MappingDecision(
                    src_id,
                    src_name,
                    norm,
                    CANONICAL_NAME_TO_ID[direct_key],
                    direct_key,
                    "exact",
                )
            )
            continue

        if norm in SYNONYM_MAP:
            target = SYNONYM_MAP[norm]
            decisions.append(
                MappingDecision(
                    src_id,
                    src_name,
                    norm,
                    CANONICAL_NAME_TO_ID[target],
                    target,
                    "synonym",
                )
            )
            continue

        decisions.append(MappingDecision(src_id, src_name, norm, None, None, "unmapped"))

    return decisions


def remap_label_text(
    text: str,
    id_map: dict[int, int | None],
    source_names: dict[int, str],
) -> tuple[list[str], Counter[str], Counter[str], int]:
    """Remap a single YOLO label file's contents.

    Returns ``(output_lines, kept_by_canonical, dropped_by_source, malformed_count)``.
    """
    out_lines: list[str] = []
    kept: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    malformed = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            malformed += 1
            continue
        try:
            src_id = int(parts[0])
            coords = [float(p) for p in parts[1:5]]
        except ValueError:
            malformed += 1
            continue
        if any(c < -1e-6 or c > 1.0 + 1e-6 for c in coords):
            malformed += 1
            continue

        target_id = id_map.get(src_id)
        if target_id is None:
            dropped[source_names.get(src_id, f"UNKNOWN_{src_id}")] += 1
            continue

        target_name = CANONICAL_CLASSES[target_id]
        kept[target_name] += 1
        out_lines.append(f"{target_id} {' '.join(parts[1:])}")

    return out_lines, kept, dropped, malformed


def _find_split_dirs(dataset_root: Path, yaml_data: dict[str, Any]) -> dict[str, tuple[Path, Path]]:
    """Locate (images_dir, labels_dir) pairs for train/val/test splits."""
    splits: dict[str, tuple[Path, Path]] = {}
    for key, canonical_split in (("train", "train"), ("val", "val"), ("valid", "val"), ("test", "test")):
        if key not in yaml_data or not yaml_data[key]:
            continue
        raw = Path(str(yaml_data[key]))
        candidates = [raw, dataset_root / raw]
        # Roboflow exports often write "../train/images" relative to data.yaml.
        if raw.parts and raw.parts[0] == "..":
            candidates.append(dataset_root / Path(*raw.parts[1:]))

        img_dir: Path | None = None
        for cand in candidates:
            resolved = cand.resolve()
            if resolved.is_dir():
                img_dir = resolved
                break
        if img_dir is None:
            continue

        if img_dir.name == "images":
            lbl_dir = img_dir.parent / "labels"
        else:
            lbl_dir = img_dir / "labels"
        if lbl_dir.is_dir():
            splits[canonical_split] = (img_dir, lbl_dir)
    return splits


def align_dataset(
    input_dir: Path,
    output_dir: Path | None = None,
    overrides: dict[str, str | None] | None = None,
    dry_run: bool = False,
    fail_unmapped: bool = False,
    copy_images: bool = True,
) -> dict[str, Any]:
    """Run alignment on a YOLO-format dataset directory."""
    yaml_path = input_dir / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"data.yaml not found in {input_dir}")

    yaml_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    source_names = parse_source_names(yaml_data.get("names", {}))
    decisions = resolve_class_mapping(source_names, overrides=overrides)

    unmapped = [d for d in decisions if d.reason == "unmapped"]
    if fail_unmapped and unmapped:
        names = ", ".join(f"{d.source_id}:{d.source_name}" for d in unmapped)
        raise ValueError(f"Unmapped classes found (--fail-unmapped): {names}")

    id_map = {d.source_id: d.target_id for d in decisions}
    splits = _find_split_dirs(input_dir, yaml_data)
    split_reports: list[SplitStats] = []

    if not dry_run and output_dir is None:
        raise ValueError("--output is required when not using --dry-run")

    for split_name, (img_dir, lbl_dir) in splits.items():
        stats = SplitStats(split=split_name)
        out_img_dir = (output_dir / split_name / "images") if (output_dir and not dry_run) else None
        out_lbl_dir = (output_dir / split_name / "labels") if (output_dir and not dry_run) else None

        if out_lbl_dir is not None:
            out_lbl_dir.mkdir(parents=True, exist_ok=True)
        if out_img_dir is not None and copy_images:
            out_img_dir.mkdir(parents=True, exist_ok=True)

        for lbl_file in sorted(lbl_dir.glob("*.txt")):
            stats.label_files += 1
            text = lbl_file.read_text(encoding="utf-8", errors="replace")
            out_lines, kept, dropped, malformed = remap_label_text(text, id_map, source_names)
            stats.kept_boxes += sum(kept.values())
            stats.dropped_boxes += sum(dropped.values())
            stats.malformed_lines += malformed
            stats.per_canonical.update(kept)
            stats.per_unmapped.update(dropped)

            if out_lbl_dir is not None:
                (out_lbl_dir / lbl_file.name).write_text(
                    "\n".join(out_lines) + ("\n" if out_lines else ""),
                    encoding="utf-8",
                )

        if out_img_dir is not None and copy_images:
            for img_file in sorted(img_dir.iterdir()):
                if img_file.is_file():
                    shutil.copy2(img_file, out_img_dir / img_file.name)

        split_reports.append(stats)

    if output_dir is not None and not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        aligned_yaml: dict[str, Any] = {
            "path": str(output_dir.resolve()),
            "nc": len(CANONICAL_CLASSES),
            "names": dict(CANONICAL_CLASSES),
        }
        for s in ("train", "val", "test"):
            if s in splits:
                aligned_yaml[s] = f"{s}/images"
        (output_dir / "data.yaml").write_text(
            yaml.safe_dump(aligned_yaml, sort_keys=False),
            encoding="utf-8",
        )

    present_canonical = sorted({d.target_name for d in decisions if d.target_name is not None})
    missing_canonical = [name for name in CANONICAL_CLASSES.values() if name not in present_canonical]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(output_dir.resolve()) if (output_dir and not dry_run) else None,
        "dry_run": dry_run,
        "canonical_classes": CANONICAL_CLASSES,
        "source_class_count": len(source_names),
        "mapped_class_count": sum(1 for d in decisions if d.target_id is not None),
        "unmapped_classes": [d.source_name for d in unmapped],
        "missing_canonical_classes": missing_canonical,
        "mappings": [
            {
                "source_id": d.source_id,
                "source_name": d.source_name,
                "target_id": d.target_id,
                "target_name": d.target_name,
                "reason": d.reason,
            }
            for d in decisions
        ],
        "splits": [
            {
                "split": s.split,
                "label_files": s.label_files,
                "kept_boxes": s.kept_boxes,
                "dropped_boxes": s.dropped_boxes,
                "malformed_lines": s.malformed_lines,
                "per_canonical": dict(sorted(s.per_canonical.items())),
                "per_unmapped": dict(sorted(s.per_unmapped.items())),
            }
            for s in split_reports
        ],
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Dataset Alignment Report",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Input: `{report['input_dir']}`",
        f"- Output: `{report['output_dir'] or '(dry-run)'}`",
        f"- Source classes: {report['source_class_count']} "
        f"(mapped: {report['mapped_class_count']}, unmapped: {len(report['unmapped_classes'])})",
        "",
        "## Class Mapping",
        "",
        "| Source ID | Source Name | Canonical ID | Canonical Name | Rule |",
        "|---:|---|---:|---|---|",
    ]
    for m in report["mappings"]:
        tid = "-" if m["target_id"] is None else str(m["target_id"])
        tname = "-" if m["target_name"] is None else f"`{m['target_name']}`"
        lines.append(f"| {m['source_id']} | `{m['source_name']}` | {tid} | {tname} | {m['reason']} |")

    if report["missing_canonical_classes"]:
        lines.extend([
            "",
            "## Canonical Classes Not Covered",
            "",
            ", ".join(f"`{c}`" for c in report["missing_canonical_classes"]),
        ])

    if report["splits"]:
        lines.extend([
            "",
            "## Split Summary",
            "",
            "| Split | Label Files | Kept Boxes | Dropped Boxes | Malformed Lines |",
            "|---|---:|---:|---:|---:|",
        ])
        for s in report["splits"]:
            lines.append(
                f"| `{s['split']}` | {s['label_files']} | {s['kept_boxes']} | "
                f"{s['dropped_boxes']} | {s['malformed_lines']} |"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Align YOLO dataset classes to 13-class taxonomy")
    parser.add_argument("--input", required=True, type=Path, help="Input dataset directory containing data.yaml")
    parser.add_argument("--output", type=Path, default=None, help="Output directory for aligned dataset")
    parser.add_argument("--override", type=Path, default=None, help="Optional JSON override map")
    parser.add_argument("--dry-run", action="store_true", help="Inspect mapping without writing aligned files")
    parser.add_argument("--fail-unmapped", action="store_true", help="Exit with error if any class is unmapped")
    parser.add_argument("--no-copy-images", action="store_true", help="Rewrite labels & data.yaml only")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional JSON report output path")
    parser.add_argument("--report-md", type=Path, default=None, help="Optional Markdown report output path")
    args = parser.parse_args(argv)

    overrides = None
    if args.override is not None:
        overrides = json.loads(args.override.read_text(encoding="utf-8"))

    report = align_dataset(
        input_dir=args.input,
        output_dir=args.output,
        overrides=overrides,
        dry_run=args.dry_run,
        fail_unmapped=args.fail_unmapped,
        copy_images=not args.no_copy_images,
    )

    md = render_markdown_report(report)
    print(md)

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.report_md is not None:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(md, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
