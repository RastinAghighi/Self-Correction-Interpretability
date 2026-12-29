"""GD-I2.2: the evidence of a characterization is read from the directory that was named, whatever characters its name has."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from selfcorr.dedup.v0 import scope as S
from test_gd_i2_scope import World


@pytest.mark.parametrize("folder", ("case#1", "case%20one", "case%25"))
def test_the_characterization_is_read_from_the_directory_with_exactly_this_name(tmp_path, folder):
    root = tmp_path / folder
    root.mkdir()
    world = World(root)                                                              # reads the digest of the rows
    assert world.run(root / "inventory")["derivation"]["active"] == 13               # and reconciles them
    assert list(tmp_path.iterdir()) == [root]                                        # nothing was made under a shortened or decoded name


def test_the_evidence_is_still_read_as_a_finished_file(tmp_path):
    """``immutable``: no lock is asked for, none is respected, and nothing is written beside the evidence."""
    world = World(tmp_path)
    work = world.char / "work.sqlite"
    before = sorted(p.name for p in world.char.iterdir()), work.read_bytes()
    with closing(sqlite3.connect(work, isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        assert S.evidence_rows_sha256(work) == world.accepted
        other.execute("ROLLBACK")
    with closing(sqlite3.connect(S._immutable_uri(work), uri=True)) as db, pytest.raises(sqlite3.OperationalError, match="readonly"):
        db.execute("DELETE FROM rec")
    assert (sorted(p.name for p in world.char.iterdir()), work.read_bytes()) == before
