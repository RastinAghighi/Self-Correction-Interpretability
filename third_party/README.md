# Third-party code

Nothing is vendored in Stage 1.

Policy (docs/UPSTREAM_CODE_AUDIT.md):

1. Prefer pinned dependencies over copies. Vendor only small, license-compatible functions that need changes.
2. Every vendored file starts with a header naming the upstream repository, the exact commit, the source file and
   functions, the license, and a list of modifications. The license text is reproduced in `THIRD_PARTY_NOTICES.md`
   (to be created with the first vendored file).
3. Never copy code from repositories without a license (e.g. ReflCtrl, future_probes, unfaithfulness_steering, the
   Omni-MATH and LEMMA GitHub repositories, `jacobpowerr/qmind-coding-eval`).
4. Never unpickle third-party artifacts.

Local audit checkouts go in `third_party/_checkouts/` (git-ignored) or outside the repository.

Planned first vendoring (roadmap stage 5), from `aiejvn/test-time-reasoning` @
`269cdeb34d5c0d5b0dd606fad80c5edf71737466` (MIT, branch `demo/11-20`) via the previous repository's adapted
versions: residual-stream capture, steering/ablation edit hooks, arbitrary-position extraction.
