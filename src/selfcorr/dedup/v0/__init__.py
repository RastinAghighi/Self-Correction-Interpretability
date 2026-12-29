"""Production-scale deduplication of the Version 0 discovery universe (GD-I2).

The accepted M2/GD-I1 modules stay the semantic reference; what they decide on a small population is decided here in the same way with
bounded memory, in resumable transactions and with a state whose completeness can be checked independently. One module per step:

``scope``       the active V0 inventory, derived from the approved characterization and screening evidence
``state``       the SQLite state of a run: units, seals, single writer
``records``     memberships, task renderings and identity classes
``vectors``     FP32 embedding shards of complete inputs
``search``      exhaustive blockwise search in three directions, with exact FP64 decisions
``candidates``  deterministic, lexical and semantic observations, recovery of crowded queries, consolidated pairs
``processing``  verdict evidence, the Batch adapter and permission for external processing
``grouping``    canonical questions, leakage groups and the conservative exclusion of what stays unresolved
``release``     the versioned release of a retained subset: streamed construction, independent validation, publication
``lineage``     what a later version may reuse and what it must not forget
``qualify``     sampling design, acceptance decision, pilot design and projections

Nothing here admits a source, selects a threshold, contacts a provider or authorizes a run."""
