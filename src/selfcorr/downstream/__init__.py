"""M7 downstream compatibility and computational instrumentation (D-287..D-298).

Offline engineering infrastructure that CONSUMES the M4-M6 evidence (original activations, verification checkpoints,
annotation selections, task eligibility, frozen research populations, SAE memberships, intervention provenance and
compute measurements). It never relabels, regenerates, replays, deletes or expands anything, and it authorizes no
scientific operation (classifier or SAE training, steering, final evaluation, pretrained execution): every
consequential entry point calls :func:`selfcorr.downstream.readiness.require_m7_operation`.

Modules (imported explicitly; this package imports nothing eagerly):

* ``readiness``       - M7 offline-only gate and refused scientific operations (D-287..D-298, D-153);
* ``representation``  - activation representation identity, ordered layer stacks and concatenation (D-287, D-290);
* ``observations``    - scientific observations, audit metadata, matched layer coverage, dataset views (D-287, D-290);
* ``retrieval``       - verified original-coordinate retrieval with bounded block reuse and accounting (D-288, D-289);
* ``streaming``       - deterministic ordering, bounded batches, checkpoint resume, completion status (D-289);
* ``weighting``       - trace-balanced weights, global objective aggregation, evaluation semantics (D-291);
* ``normalization``   - training-only weighted streaming moments and scale safeguards (D-292);
* ``contrastive``     - contrastive populations, weighted class means and balance diagnostics (D-293);
* ``coordinates``     - score versus displacement coordinate mathematics and control directions (D-294);
* ``temporal``        - typed temporal windows and read-only pre-retention coverage planning (D-295);
* ``sae``             - framework-independent SAE core / reservoir consumption (D-296);
* ``intervention``    - natural / pre / post intervention states, causal feasibility, comparisons (D-297);
* ``instrumentation`` - measurement status, aggregation, overhead and cost-effectiveness semantics (D-298).
"""
