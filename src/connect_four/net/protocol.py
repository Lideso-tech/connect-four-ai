from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 4096
MAX_TEXT = 200
NAME_PATTERN = re.compile(r"^[A-Za-z0-9 _\-]{1,24}$")


class ProtocolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Field:
    kind: type | tuple[type, ...]
    required: bool = True
    minimum: int | None = None
    maximum: int | None = None
    max_length: int | None = None
    choices: tuple[str, ...] | None = None
    pattern: re.Pattern[str] | None = None


CLIENT_SCHEMAS: dict[str, dict[str, Field]] = {
    "hello": {
        "name": Field(str, pattern=NAME_PATTERN),
        "role": Field(str, choices=("player", "bot", "worker", "spectator")),
        "version": Field(int, minimum=1, maximum=100),
    },
    "queue": {"mode": Field(str, required=False, choices=("lan", "arena"))},
    "move": {"game_id": Field(str, max_length=40), "column": Field(int, minimum=0, maximum=6)},
    "chat": {"text": Field(str, max_length=MAX_TEXT)},
    "resign": {"game_id": Field(str, max_length=40)},
    "ping": {"nonce": Field(int, required=False, minimum=0, maximum=2**31)},
    "task": {"have_version": Field(int, minimum=-1, maximum=10**6)},
    "game": {
        "model_version": Field(int, minimum=0, maximum=10**6),
        "moves": Field(list, max_length=42),
        "visits": Field(list, max_length=42),
    },
}

SERVER_TYPES = {
    "welcome",
    "waiting",
    "start",
    "moved",
    "your_turn",
    "end",
    "chat",
    "error",
    "pong",
    "task",
    "model_chunk",
    "ack",
    "rating",
}


def check_field(name: str, value: Any, field: Field) -> None:
    kinds = field.kind if isinstance(field.kind, tuple) else (field.kind,)
    if isinstance(value, bool) and bool not in kinds:
        raise ProtocolError("bad_field", f"field '{name}' has the wrong type")
    if not isinstance(value, kinds):
        raise ProtocolError("bad_field", f"field '{name}' has the wrong type")
    if isinstance(value, int) and not isinstance(value, bool):
        if field.minimum is not None and value < field.minimum:
            raise ProtocolError("bad_field", f"field '{name}' is too small")
        if field.maximum is not None and value > field.maximum:
            raise ProtocolError("bad_field", f"field '{name}' is too large")
    if (
        isinstance(value, str | list)
        and field.max_length is not None
        and len(value) > field.max_length
    ):
        raise ProtocolError("bad_field", f"field '{name}' is too long")
    if field.choices is not None and value not in field.choices:
        raise ProtocolError("bad_field", f"field '{name}' has an invalid value")
    if field.pattern is not None and not field.pattern.fullmatch(value):
        raise ProtocolError("bad_field", f"field '{name}' has invalid characters")


def validate(message: Any, schemas: dict[str, dict[str, Field]] = CLIENT_SCHEMAS) -> dict:
    if not isinstance(message, dict):
        raise ProtocolError("bad_message", "message must be a JSON object")
    kind = message.get("type")
    if not isinstance(kind, str) or kind not in schemas:
        raise ProtocolError("unknown_type", "unknown message type")
    schema = schemas[kind]
    extra = set(message) - set(schema) - {"type"}
    if extra:
        raise ProtocolError("unknown_field", "message contains unknown fields")
    for name, field in schema.items():
        if name not in message:
            if field.required:
                raise ProtocolError("missing_field", f"field '{name}' is required")
            continue
        check_field(name, message[name], field)
    if kind == "game":
        validate_game_payload(message)
    return message


def validate_game_payload(message: dict) -> None:
    moves = message["moves"]
    visits = message["visits"]
    if len(moves) != len(visits) or not moves:
        raise ProtocolError("bad_field", "moves and visits must have the same non-zero length")
    for column in moves:
        if isinstance(column, bool) or not isinstance(column, int) or not 0 <= column <= 6:
            raise ProtocolError("bad_field", "moves must be columns 0-6")
    for row in visits:
        if not isinstance(row, list) or len(row) != 7:
            raise ProtocolError("bad_field", "each visit row needs 7 entries")
        for count in row:
            if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 100:
                raise ProtocolError("bad_field", "visit entries must be integers 0-100")


def decode(line: bytes) -> dict:
    if len(line) > MAX_MESSAGE_BYTES:
        raise ProtocolError("too_large", "message exceeds the size limit")
    try:
        text = line.decode("utf-8").strip()
    except UnicodeDecodeError as error:
        raise ProtocolError("bad_encoding", "message must be UTF-8") from error
    if not text:
        raise ProtocolError("empty", "empty message")
    try:
        message = json.loads(text, parse_constant=reject_constant)
    except (json.JSONDecodeError, ValueError, RecursionError) as error:
        raise ProtocolError("bad_json", "message is not valid JSON") from error
    return validate(message)


def reject_constant(value: str) -> Any:
    raise ValueError(f"constant {value} is not allowed")


def encode(message: dict) -> bytes:
    data = json.dumps(message, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n"
    if len(data) > MAX_MESSAGE_BYTES:
        raise ProtocolError("too_large", "outgoing message exceeds the size limit")
    return data


def error_message(code: str, text: str) -> dict:
    return {"type": "error", "code": code, "message": text}
