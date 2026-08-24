"""Command-line interface for strict model and explicit demo runs."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .config import ScenePipelineConfig
from .demo import create_demo_input
from .orchestrator import build_scene_hypergraph


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sceneweave",
        description=(
            "Build a model-grounded scene hypergraph. Production runs require a "
            "TOML model configuration and never use heuristic fallback results."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Image, video, or image directory")
    source.add_argument(
        "--demo",
        action="store_true",
        help="Run the explicitly non-model smoke-test backend",
    )
    source.add_argument(
        "--check-config",
        action="store_true",
        help="Validate model configuration and command availability, then exit",
    )
    source.add_argument(
        "--write-config",
        type=Path,
        metavar="PATH",
        help="Write a production model configuration template, then exit",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="TOML model configuration; required with --input or --check-config",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/scene"))
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing non-empty output directory",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.write_config is not None:
        if args.config:
            parser.error("--write-config does not accept --config")
        try:
            target = ScenePipelineConfig.write_template(args.write_config)
        except FileExistsError as exc:
            parser.error(str(exc))
        print(f"Wrote SceneWeave model configuration template: {target}")
        return 0
    if args.demo:
        if args.config:
            parser.error("--demo does not accept --config")
        config = ScenePipelineConfig.demo()
    else:
        if args.config is None:
            parser.error("--config is required for model runs and configuration checks")
        try:
            config = ScenePipelineConfig.from_toml(args.config)
        except (FileNotFoundError, TypeError, ValueError) as exc:
            parser.error(str(exc))

    if args.check_config:
        problems = config.readiness_problems()
        if problems:
            parser.error("; ".join(problems))
        print("SceneWeave model configuration is structurally ready.")
        print("No model was loaded and no endpoint request was sent.")
        return 0

    input_path = (
        create_demo_input(args.output.parent / "demo_input")
        if args.demo
        else args.input
    )
    try:
        result = build_scene_hypergraph(
            input_path,
            args.output,
            config,
            overwrite=args.overwrite,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    stats = result.graph.stats()
    print(f"SceneWeave completed: {result.output_dir}")
    print(
        f"mode={result.summary['mode']}, "
        f"objects={stats['node_kinds']['object']}, "
        f"hyperedges={stats['hyperedges']}, "
        f"points={result.summary['sampled_points']}"
    )
    print(
        f"semantic_provider={result.summary['semantics']['provider']}, "
        f"functional_relations="
        f"{result.summary['hyperedges']['functional_relations']}"
    )
    print(f"graph={result.output_dir / 'graph.json'}")
    return 0
