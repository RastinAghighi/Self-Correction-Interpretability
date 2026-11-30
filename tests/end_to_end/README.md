# End-to-end tests

Empty on purpose in Stage 1: no pipeline stage beyond configuration validation exists yet, so there is nothing
end to end to exercise. Roadmap stage 10 adds tests here that drive every registered dataset (including the
backup and evaluation sources) through adapters, deduplication, scripted generation, mock annotation, tiny-model
activation extraction, probing and steering on CPU, using small real samples and controlled fixtures.

Tests in this directory must never download research model weights and must run under the `test` profile.

Present: `test_stage5b_smoke.py` (Stage 4 scripted generation -> screening -> sampling -> assignment -> blind
export -> independent native and Label Studio responses -> evidence validation -> adjudication).
