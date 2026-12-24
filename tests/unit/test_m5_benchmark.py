"""M5 group I (benchmarks): the bounded benchmark measures through the real storage path, reports unknown values as
unknown (never zero) and keeps derived projections apart from measurements."""

from __future__ import annotations

import pytest

from selfcorr.activations.store.benchmark import (BenchCase, available_backends, derived_projection,
                                                  peak_working_set_bytes, run_case)


@pytest.mark.usefixtures("needs_torch")
def test_micro_benchmark_case_round_trips_through_the_storage_path(tmp_path):
    case = BenchCase(name="micro", traces=2, layers=2, positions=20, hidden=16, block_rows=6, codec="zlib:1")
    res = run_case(case, tmp_path)
    assert res.status == "measured" and res.logical_bytes == 2 * 2 * 20 * 16 * 2
    assert res.blocks == 2 * 2 * 4 and res.shards >= 1 and res.physical_bytes > 0
    assert res.single_position_bytes_read is not None and res.single_position_bytes_read < res.physical_bytes
    assert res.write_seconds > 0 and res.full_read_seconds > 0
    peak = peak_working_set_bytes()
    assert peak is None or peak > 0                          # unknown is None, never 0


def test_derived_projection_is_labelled_and_keeps_unknowns():
    d = derived_projection(layers=32, hidden=4096, positions_per_trace=10, traces=3)
    assert d["kind"] == "derived" and d["bytes_per_vector"] == 8192
    assert d["logical_bytes_total"] == 8192 * 32 * 10 * 3
    assert d["compression_ratio"] == "unknown" and d["production_write_throughput"] == "unknown"
    assert "zarr" in available_backends()
