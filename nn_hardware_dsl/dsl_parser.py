"""DSL parser for describing neural network hardware topologies."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class DSLParseError(RuntimeError):
    """Raised when the DSL input cannot be parsed."""


@dataclass
class InputSpec:
    """Represents the shape and numeric configuration of network inputs."""

    name: str = "input_data"
    shape: Tuple[int, ...] = (1,)
    data_width: Optional[int] = None
    signed: bool = True

    @property
    def size(self) -> int:
        return math.prod(self.shape) if self.shape else 0


@dataclass
class LayerSpec:
    """Represents a single network layer in the parsed DSL."""

    layer_type: str
    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)


@dataclass
class NetworkSpec:
    """Complete representation of a parsed network description."""

    name: str
    input_spec: Optional[InputSpec] = None
    layers: List[LayerSpec] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    clock: str = "clk"
    reset: str = "rst"

    def __post_init__(self) -> None:
        if "data_width" not in self.parameters:
            self.parameters["data_width"] = 16
        if "acc_width" not in self.parameters:
            # Default accumulator width is a power-of-two multiple of the data width.
            self.parameters["acc_width"] = self.parameters["data_width"] * 2

    @property
    def data_width(self) -> int:
        return int(self.parameters.get("data_width", 16))

    @property
    def acc_width(self) -> int:
        return int(
            self.parameters.get(
                "acc_width",
                self.parameters.get("accumulator_width", self.data_width * 2),
            )
        )


# ---------------------------------------------------------------------------
# Tokeniser


_TOKEN_REGEX = re.compile(
    r"""
    (?P<WHITESPACE>[\s]+)
    |(?P<COMMENT>\#.*)
    |(?P<LBRACE>\{)
    |(?P<RBRACE>\})
    |(?P<LPAREN>\()
    |(?P<RPAREN>\))
    |(?P<LBRACKET>\[)
    |(?P<RBRACKET>\])
    |(?P<COMMA>,)
    |(?P<SEMICOLON>;)
    |(?P<EQUALS>=)
    |(?P<NUMBER>-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?)
    |(?P<STRING>"[^"]*"|'[^']*')
    |(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<MISMATCH>.)
    """,
    re.VERBOSE,
)


@dataclass
class Token:
    kind: str
    value: str
    position: int


def _tokenise(text: str) -> List[Token]:
    tokens: List[Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_REGEX.match(text, position)
        if not match:
            raise DSLParseError(f"Unexpected character at position {position}")
        kind = match.lastgroup or "MISMATCH"
        value = match.group()
        if kind in {"WHITESPACE", "COMMENT"}:
            position = match.end()
            continue
        if kind == "MISMATCH":
            raise DSLParseError(f"Unexpected token '{value}' at {position}")
        tokens.append(Token(kind, value, position))
        position = match.end()
    tokens.append(Token("EOF", "", len(text)))
    return tokens


# ---------------------------------------------------------------------------
# Parser implementation


class _Parser:
    def __init__(self, tokens: Sequence[Token]):
        self._tokens = tokens
        self._index = 0

    # Basic token handling -------------------------------------------------
    def _peek(self) -> Token:
        return self._tokens[self._index]

    def _advance(self) -> Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _expect(self, kind: str, value: Optional[str] = None) -> Token:
        token = self._peek()
        if token.kind != kind or (value is not None and token.value != value):
            expected = f"{kind}{' ' + value if value else ''}"
            raise DSLParseError(
                f"Expected {expected} at position {token.position}, found {token.kind} '{token.value}'"
            )
        return self._advance()

    def _match(self, kind: str, value: Optional[str] = None) -> Optional[Token]:
        token = self._peek()
        if token.kind == kind and (value is None or token.value == value):
            return self._advance()
        return None

    # Value parsing --------------------------------------------------------
    def _parse_value(self) -> Any:
        token = self._peek()
        if token.kind == "NUMBER":
            self._advance()
            if "." in token.value:
                return float(token.value)
            return int(token.value)
        if token.kind == "STRING":
            self._advance()
            stripped = token.value[1:-1]
            return stripped
        if token.kind == "IDENT":
            self._advance()
            lowered = token.value.lower()
            if lowered == "true":
                return True
            if lowered == "false":
                return False
            return token.value
        if token.kind == "LPAREN":
            self._advance()
            values = self._parse_value_list("RPAREN")
            self._expect("RPAREN")
            return tuple(values)
        if token.kind == "LBRACKET":
            self._advance()
            values = self._parse_value_list("RBRACKET")
            self._expect("RBRACKET")
            return list(values)
        raise DSLParseError(f"Unexpected token '{token.value}' while parsing value")

    def _parse_value_list(self, terminator: str) -> List[Any]:
        values: List[Any] = []
        first = True
        while True:
            token = self._peek()
            if token.kind == terminator:
                break
            if not first:
                self._expect("COMMA")
            values.append(self._parse_value())
            first = False
        return values

    def _parse_param_dict(self) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        first = True
        while True:
            token = self._peek()
            if token.kind in {"SEMICOLON", "RBRACE", "EOF"}:
                break
            if not first:
                self._match("COMMA")
            key_token = self._expect("IDENT")
            self._expect("EQUALS")
            params[key_token.value] = self._parse_value()
            first = False
        return params

    # Grammar --------------------------------------------------------------
    def parse(self) -> NetworkSpec:
        self._expect("IDENT", "network")
        name = self._expect("IDENT").value
        self._expect("LBRACE")
        network = NetworkSpec(name=name)
        while self._peek().kind != "RBRACE":
            self._parse_statement(network)
        self._expect("RBRACE")
        self._expect("EOF")
        if network.input_spec is None:
            raise DSLParseError("Network description is missing an input specification")
        return network

    def _parse_statement(self, network: NetworkSpec) -> None:
        token = self._peek()
        if token.kind != "IDENT":
            raise DSLParseError(
                f"Unexpected token '{token.value}' at position {token.position}; expected a statement keyword"
            )
        keyword = self._advance().value
        if keyword == "input":
            params = self._parse_param_dict()
            self._expect("SEMICOLON")
            network.input_spec = _build_input_spec(params)
            return
        if keyword == "clock":
            params = self._parse_param_dict()
            self._expect("SEMICOLON")
            name = params.get("name") or params.get("id")
            if not name:
                raise DSLParseError("clock statement requires a 'name' parameter")
            network.clock = str(name)
            return
        if keyword == "reset":
            params = self._parse_param_dict()
            self._expect("SEMICOLON")
            name = params.get("name") or params.get("id")
            if not name:
                raise DSLParseError("reset statement requires a 'name' parameter")
            network.reset = str(name)
            return
        if keyword == "param":
            params = self._parse_param_dict()
            self._expect("SEMICOLON")
            for key, value in params.items():
                network.parameters[key] = value
            return

        # For bare identifiers we need to determine whether we are looking at
        # an assignment (network-level parameter) or a layer specification.
        next_token = self._peek()
        if next_token.kind == "EQUALS":
            self._advance()
            value = self._parse_value()
            self._expect("SEMICOLON")
            network.parameters[keyword] = value
            return

        params = self._parse_param_dict()
        self._expect("SEMICOLON")
        name = params.get("name")
        if not name:
            auto_name = f"{keyword}_{len(network.layers)}"
            params["name"] = auto_name
            name = auto_name
        network.layers.append(LayerSpec(layer_type=keyword, name=str(name), params=params))


def _ensure_tuple(value: Any, length: int, name: str) -> Tuple[int, ...]:
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            value = (value[0],) * length
        elif len(value) != length:
            raise DSLParseError(f"Expected {length} values for '{name}', found {len(value)}")
        return tuple(int(v) for v in value)
    if isinstance(value, (int, float)):
        return (int(value),) * length
    raise DSLParseError(f"Expected integer or tuple for '{name}' parameter")


def _build_input_spec(params: Dict[str, Any]) -> InputSpec:
    name = str(params.get("name", "input_data"))
    signed = bool(params.get("signed", True))
    data_width = params.get("data_width")
    shape: Optional[Tuple[int, ...]] = None

    if "dims" in params:
        raw_dims = params["dims"]
        if not isinstance(raw_dims, (list, tuple)):
            raw_dims = (raw_dims,)
        shape = tuple(int(dim) for dim in raw_dims)
    elif "size" in params:
        size_value = params["size"]
        if isinstance(size_value, (int, float)):
            shape = (int(size_value),)
        else:
            raise DSLParseError("input size must be numeric")
    else:
        channel = params.get("channels") or params.get("c")
        height = params.get("height") or params.get("h")
        width = params.get("width") or params.get("w")
        if channel is not None and height is not None and width is not None:
            shape = (int(channel), int(height), int(width))
    if shape is None:
        raise DSLParseError(
            "input statement requires either 'size', 'dims' or ('channels','height','width') parameters"
        )
    return InputSpec(name=name, shape=shape, signed=signed, data_width=data_width)


def parse_network(text: str) -> NetworkSpec:
    """Parse a network description and return a :class:`NetworkSpec`."""

    tokens = _tokenise(text)
    parser = _Parser(tokens)
    return parser.parse()


__all__ = [
    "DSLParseError",
    "InputSpec",
    "LayerSpec",
    "NetworkSpec",
    "parse_network",
]
