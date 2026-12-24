"""Technical validation of the pinned subject model's execution path (TV-I1 and TV-I2, offline).

* :mod:`.fixture`  the frozen, versioned 32-prompt technical fixture and its calibration/qualification partitions;
* :mod:`.plan`     the deterministic plan, its coverage and its resource reconciliation;
* :mod:`.numerics` comparison metrics and provisional three-zone classification;
* :mod:`.reference` validator-owned observation and an independent coordinate oracle;
* :mod:`.execution`, :mod:`.preflight`  what one execution is, and what the local files and this process really are;
* :mod:`.campaign`, :mod:`.campaign_ledger`, :mod:`.monitor`  approved limits, durable accounting, stopping;
* :mod:`.assignments`, :mod:`.runner`, :mod:`.bounded`, :mod:`.compare`, :mod:`.results`  the bounded execution itself;
* :mod:`.inspection` the dry view of the TV-1 smoke and of everything that blocks it;
* :mod:`.evidence` offline evidence summary and its mapping to the existing readiness contracts.

The execution code can load pretrained weights only for an owner-signed technical plan, and no owner identity is
enrolled. Nothing here authorizes an operation, signs or spends anything. Outputs are labelled
``OFFLINE / SYNTHETIC``; validation levels 2-5 stay unestablished and scientific execution stays NO-GO.
"""

BANNER = "OFFLINE / SYNTHETIC - validation levels 2-5 unestablished - scientific execution NO-GO"
