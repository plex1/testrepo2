"""Tools for describing neural-network accelerators and emitting Verilog."""

from .dsl_parser import parse_network, DSLParseError
from .verilog_generator import VerilogGenerator

__all__ = ["parse_network", "DSLParseError", "VerilogGenerator"]
