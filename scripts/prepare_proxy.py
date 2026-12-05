#!/usr/bin/env python3
"""Prepare the 2R proxy model in the layout expected by the SB3 trainer."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "source"))

from export_proxy_mjcf import build  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/robot/proxy_2r.yaml")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    report = build(config_path)
    source = Path(report["model"])
    output = ROOT / config["experiment"]["output_directory"]
    output.mkdir(parents=True, exist_ok=True)
    target = output / "robot_experiment.xml"
    target.write_bytes(source.read_bytes())
    model_report = dict(
        simulation_only=True,
        model_route=config["experiment"]["model_route"],
        source_model=str(source),
        model=str(target),
        model_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        mass_kg=report["mass_kg"],
        nq=report["nq"],
        nv=report["nv"],
        nu=report["nu"],
        neq=report["neq"],
        keyframe_qpos=report["keyframe_qpos"],
        ground_contact=report["ground_contact"],
        proxy_validation="outputs/proxy/proxy_validation.json",
        proxy_mjcf_report="outputs/proxy/proxy_mjcf_report.json",
    )
    (output / "model_report.json").write_text(json.dumps(model_report, indent=2), encoding="utf-8")
    print(json.dumps(model_report, indent=2))


if __name__ == "__main__":
    main()
