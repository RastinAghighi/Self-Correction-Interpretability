# Test fixtures

Small, hand-written, test-only inputs. Nothing here is research data.

- `configs/`: deliberately malformed YAML (duplicate keys, syntax errors) for loader tests.

Valid synthetic records are built in code by `selfcorr.testing.builders` (every record is marked `synthetic` in
the `test` namespace). Controlled reasoning fixtures (correct, incorrect, successful correction, unsuccessful
correction, correct-to-incorrect revision, multiple events, truncation, malformed judge output, activations with a
planted direction) are roadmap stage 3.
