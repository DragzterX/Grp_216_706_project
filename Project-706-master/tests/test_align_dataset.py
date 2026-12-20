from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scripts.align_dataset import (
    CANONICAL_CLASSES,
    align_dataset,
    normalize_label,
    parse_source_names,
    remap_label_text,
    render_markdown_report,
    resolve_class_mapping,
)


def test_canonical_classes_index_12_is_utility():
    assert len(CANONICAL_CLASSES) == 13
    assert CANONICAL_CLASSES[12] == "UTILITY"


def test_normalize_label_and_synonyms():
    assert normalize_label("Minibus/Coaster") == "MINIBUS COASTER"
    assert normalize_label("  motor-cycle  ") == "MOTOR CYCLE"

    src = {
        0: "Big Bus",
        1: "Medium Truck",
        2: "Microbus",
        3: "Minibus/Coaster",
        4: "Motor Cycle",
        5: "UTILITY",
        6: "Pedestrian",
    }
    decisions = resolve_class_mapping(src)
    by_name = {d.source_name: d for d in decisions}

    assert by_name["Big Bus"].target_id == 5
    assert by_name["Big Bus"].target_name == "LARGE_BUS"
    assert by_name["Big Bus"].reason == "synonym"

    assert by_name["Medium Truck"].target_id == 6
    assert by_name["Microbus"].target_id == 7
    assert by_name["Minibus/Coaster"].target_id == 8
    assert by_name["Motor Cycle"].target_id == 9

    assert by_name["UTILITY"].target_id == 12
    assert by_name["UTILITY"].reason == "exact"

    assert by_name["Pedestrian"].target_id is None
    assert by_name["Pedestrian"].reason == "unmapped"


def test_overrides_and_invalid_override():
    src = {0: "Human Hauler", 1: "Noise"}
    decisions = resolve_class_mapping(src, overrides={"Human Hauler": "MINI_BUS", "Noise": None})
    assert decisions[0].target_id == 8
    assert decisions[0].reason == "override"
    assert decisions[1].target_id is None
    assert decisions[1].reason == "dropped_override"

    with pytest.raises(ValueError, match="unknown canonical class"):
        resolve_class_mapping(src, overrides={"Noise": "SPACESHIP"})


def test_parse_source_names_list_and_dict():
    assert parse_source_names(["a", "b"]) == {0: "a", 1: "b"}
    assert parse_source_names({1: "b", 0: "a"}) == {0: "a", 1: "b"}


def test_remap_label_text_drops_unmapped_and_counts_malformed():
    id_map = {0: 5, 1: None}
    src_names = {0: "Big Bus", 1: "Pedestrian"}
    text = "\n".join(
        [
            "0 0.5 0.5 0.2 0.3",
            "1 0.1 0.2 0.1 0.1",
            "0 1.5 0.5 0.2 0.3",  # out of range -> malformed
            "bad line",
        ]
    )
    out_lines, kept, dropped, malformed = remap_label_text(text, id_map, src_names)
    assert out_lines == ["5 0.5 0.5 0.2 0.3"]
    assert dict(kept) == {"LARGE_BUS": 1}
    assert dict(dropped) == {"Pedestrian": 1}
    assert malformed == 2


def test_align_dataset_end_to_end(tmp_path: Path):
    src_root = tmp_path / "mawa_raw"
    (src_root / "valid" / "images").mkdir(parents=True)
    (src_root / "valid" / "labels").mkdir(parents=True)

    (src_root / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "val": "../valid/images",
                "names": ["Big Bus", "Motor Cycle", "Pedestrian"],
            }
        ),
        encoding="utf-8",
    )
    (src_root / "valid" / "images" / "img1.jpg").write_bytes(b"fakejpg")
    (src_root / "valid" / "labels" / "img1.txt").write_text(
        "0 0.5 0.5 0.2 0.3\n1 0.2 0.3 0.1 0.1\n2 0.8 0.8 0.05 0.1\n",
        encoding="utf-8",
    )

    # Dry run does not create output dir.
    out_root = tmp_path / "mawa_aligned"
    dry = align_dataset(src_root, out_root, dry_run=True)
    assert not out_root.exists()
    assert dry["unmapped_classes"] == ["Pedestrian"]
    assert dry["splits"][0]["kept_boxes"] == 2
    assert dry["splits"][0]["dropped_boxes"] == 1
    assert "Dataset Alignment Report" in render_markdown_report(dry)

    # --fail-unmapped raises.
    with pytest.raises(ValueError, match="Unmapped classes"):
        align_dataset(src_root, out_root, dry_run=True, fail_unmapped=True)

    # Real run writes aligned data.yaml, labels, and copies images.
    res = align_dataset(src_root, out_root, overrides={"Pedestrian": None})
    assert res["output_dir"] == str(out_root.resolve())
    aligned_yaml = yaml.safe_load((out_root / "data.yaml").read_text(encoding="utf-8"))
    assert aligned_yaml["nc"] == 13
    assert aligned_yaml["names"][12] == "UTILITY"
    assert (out_root / "val" / "images" / "img1.jpg").is_file()
    remapped = (out_root / "val" / "labels" / "img1.txt").read_text(encoding="utf-8").strip().splitlines()
    assert remapped == ["5 0.5 0.5 0.2 0.3", "9 0.2 0.3 0.1 0.1"]
