"""Integrated offline validation and release audit (M8; D-322..D-344).

Read-only inspection over the existing stores, records and validators: :mod:`freshness` (is recorded evidence still
about the current configuration, explained in words), :mod:`lineage` (do records of different components really
belong together), :mod:`leakage` (are populations isolated), :mod:`preflight` (what would an execution need) and
:mod:`acceptance` (the structured offline outcome). Nothing here repairs, deletes, runs or authorizes anything.
"""
