"""Versioned record base class, record-type registry and schema migrations.

Every persisted record carries ``schema_name`` and ``schema_version``. :func:`load_record` dispatches on the name,
refuses versions newer than this code understands, upgrades older versions through registered single-step
migrations (v1 -> v2 -> ...), and only then validates. Records are immutable and reject unknown fields.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Mapping, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from ..config.loader import format_validation_error
from ..errors import SchemaError, SchemaVersionError
from ..storage.ids import canonical_json

R = TypeVar("R", bound="Record")
Migration = Callable[[dict[str, Any]], dict[str, Any]]

RECORD_TYPES: dict[str, type["Record"]] = {}
MIGRATIONS: dict[tuple[str, int], Migration] = {}


class ContractModel(BaseModel):
    """Nested (non-top-level) contract object: immutable, no unknown fields."""

    # protected_namespaces=() because contracts legitimately use field names such as model_id / model_revision.
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


def schema_name_of(cls: type[BaseModel]) -> str:
    field = cls.model_fields.get("schema_name")
    return field.default if field is not None else ""


def schema_version_of(cls: type[BaseModel]) -> int:
    field = cls.model_fields.get("schema_version")
    return field.default if field is not None else 0


class Record(ContractModel):
    """Top-level persisted record. Subclasses declare ``schema_name: Literal[...]`` and ``schema_version: Literal[n]``
    with matching defaults and are registered with :func:`register_record`."""

    @classmethod
    def current_schema(cls) -> tuple[str, int]:
        return schema_name_of(cls), schema_version_of(cls)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls: type[R], data: Mapping[str, Any]) -> R:
        record = load_record(data, expected=cls)
        if not isinstance(record, cls):  # pragma: no cover - load_record enforces the type
            raise SchemaError(f"expected {cls.__name__}")
        return record

    @classmethod
    def from_json(cls: type[R], text: str) -> R:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SchemaError(f"invalid JSON: {exc}") from exc
        return cls.from_dict(data)


def register_record(cls: type[R]) -> type[R]:
    name, version = schema_name_of(cls), schema_version_of(cls)
    if not isinstance(name, str) or not name or not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise TypeError(f"{cls.__name__} must declare schema_name/schema_version fields with literal defaults")
    existing = RECORD_TYPES.get(name)
    if existing is not None and existing is not cls:
        raise TypeError(f"schema name {name!r} is already registered by {existing.__name__}")
    RECORD_TYPES[name] = cls
    return cls


def register_migration(schema_name: str, from_version: int) -> Callable[[Migration], Migration]:
    """Register ``fn(data at from_version) -> data at from_version + 1``."""

    def decorator(fn: Migration) -> Migration:
        key = (schema_name, from_version)
        if key in MIGRATIONS:
            raise TypeError(f"a migration for {schema_name} v{from_version} is already registered")
        MIGRATIONS[key] = fn
        return fn

    return decorator


def load_record(data: Any, expected: Optional[type["Record"]] = None) -> "Record":
    if not isinstance(data, Mapping):
        raise SchemaError(f"a record must be a JSON object, got {type(data).__name__}")
    name = data.get("schema_name")
    if not isinstance(name, str) or name not in RECORD_TYPES:
        raise SchemaError(f"unknown or missing schema_name {name!r}; known: {sorted(RECORD_TYPES)}")
    cls = RECORD_TYPES[name]
    if expected is not None and cls is not expected:
        raise SchemaError(f"expected a {schema_name_of(expected)!r} record, got {name!r}")
    version = data.get("schema_version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise SchemaVersionError(f"{name}: schema_version must be a positive integer, got {version!r}")
    current = schema_version_of(cls)
    if version > current:
        raise SchemaVersionError(
            f"{name} record has schema_version {version}, newer than the supported version {current}; upgrade selfcorr"
        )
    payload = dict(data)
    while version < current:
        migration = MIGRATIONS.get((name, version))
        if migration is None:
            raise SchemaVersionError(f"no migration registered for {name} v{version} -> v{version + 1}")
        payload = migration(dict(payload))
        if payload.get("schema_version") != version + 1:
            raise SchemaVersionError(f"migration {name} v{version} did not produce schema_version {version + 1}")
        version += 1
    try:
        return cls.model_validate(payload)
    except ValidationError as exc:
        raise SchemaError(f"invalid {name} v{current} record: {format_validation_error(exc)}") from exc
