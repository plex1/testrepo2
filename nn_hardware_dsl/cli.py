"""Command line interface for the neural network hardware DSL."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .dsl_parser import DSLParseError, parse_network
from .verilog_generator import VerilogGenerator


def _read_text(path: Path) -> str:
    try:
        return path.read_text()
    except FileNotFoundError as exc:
        raise SystemExit(f"DSL file not found: {path}") from exc


def _write_text(path: Optional[Path], content: str) -> None:
    if path is None:
        print(content)
        return
    path.write_text(content)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Verilog from a neural network DSL description")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Emit SystemVerilog for a DSL file")
    generate.add_argument("dsl", type=Path, help="Path to the DSL description file")
    generate.add_argument("-o", "--output", type=Path, default=None, help="Destination for the generated Verilog")

    return parser


def handle_generate(args: argparse.Namespace) -> None:
    text = _read_text(args.dsl)
    try:
        network = parse_network(text)
    except DSLParseError as exc:
        raise SystemExit(f"Failed to parse DSL: {exc}") from exc

    generator = VerilogGenerator(network)
    verilog = generator.generate()
    _write_text(args.output, verilog)


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "generate":
        handle_generate(args)
    else:
        parser.error(f"Unsupported command {args.command}")


if __name__ == "__main__":
    main()
