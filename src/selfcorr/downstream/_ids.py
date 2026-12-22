"""Content-derived identities of M7 records: the digest of the COMPLETE serialized record (defaults included),
excluding only its own id, provenance and schema header.

A record is built in two FULLY validated passes (never through ``model_construct``): the first validation runs every
validator except the id check, which the ``m7_pending_id`` validation context defers; the id is derived from that
validated content; the second validation checks the real id. A deferred id exists only inside :func:`build_record`.
"""

from __future__ import annotations

from ..storage.ids import ID_HEX_LENGTH, ID_PREFIXES, artifact_id, content_digest

_SKIP = ("provenance", "schema_name", "schema_version")
_PENDING = "m7_pending_id"


def _payload(dump: dict, id_field: str) -> dict:
    return {k: v for k, v in dump.items() if k != id_field and k not in _SKIP}


def record_content_id(rec, id_field: str, kind: str) -> str:
    return artifact_id(kind, {"content": content_digest(_payload(rec.model_dump(mode="json"), id_field))})


def id_pending(info) -> bool:
    """True only during the first pass of :func:`build_record` (the id check is deferred, nothing else)."""
    return bool(getattr(info, "context", None) and info.context.get(_PENDING))


def build_record(cls, id_field: str, kind: str, data: dict, provenance):
    placeholder = f"{ID_PREFIXES[kind]}_{'0' * ID_HEX_LENGTH}"
    draft = cls.model_validate({**data, id_field: placeholder, "provenance": provenance}, context={_PENDING: True})
    real = record_content_id(draft, id_field, kind)
    return cls.model_validate({**draft.model_dump(), id_field: real})
