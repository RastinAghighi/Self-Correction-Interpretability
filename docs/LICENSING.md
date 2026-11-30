# Licensing Status and Recommendation (prepared for D-030; no licence selected)

**Status: D-030 is OPEN. This repository has no licence.** Making a GitHub repository public does not make it open
source. Without a licence, the authors keep all rights:
- others may view the code and fork it on GitHub (GitHub Terms of Service);
- others may **not** reuse, modify or redistribute it.

The owner must choose a licence explicitly. Nothing in this document selects one.

## 1. Publication and redistribution audit (2026-11-30)

| Item | Finding | Obligation |
|---|---|---|
| Project source, tests, configs, docs | Written for this project. No third-party code copied or vendored (`third_party/` holds only a README). | The owner and contributors must agree on the project licence (§3). |
| Designs referenced from other repositories | ProcessBench, Tagged_Span_Annotation and ReasoningFlow code (no licence); PRM800K, GenPRM, ThinkPRM, ppi_py (MIT); SPARE, Label Studio (Apache-2.0); the owner's earlier Self-Correction-Steering repository. Each was reimplemented from documented formats and methods, never copied (`docs/UPSTREAM_CODE_AUDIT.md`, `docs/ANNOTATION_UPSTREAM_AUDIT.md`, `docs/PREVIOUS_REPOSITORY_AUDIT.md`). | Keep the citations and pinned revisions. Copying any code from the unlicensed repositories would need their authors' permission. |
| Quoted third-party text | One PRM800K README step quoted in `docs/rubrics/rubric-dev-v{1,2}.md`, with attribution (MIT). | Attribution is present. |
| Dependencies | Installed by users from PyPI, never redistributed. All permissive (MIT, BSD, Apache-2.0, ISC, PSF; tqdm MPL-2.0 AND MIT). `torch`, `transformers`, `vllm` are optional extras. | None while dependencies are installed rather than bundled. A bundled distribution (wheel with vendored deps, container image) would need their notices. |
| Datasets | None in the repository. Tests use synthetic fixtures in the datasets' formats only. Protected-benchmark items that appeared as abbreviated fixtures were replaced with synthetic rows during the migration. | Real data stays outside the repository (D-040). Each dataset's own licence applies to whoever downloads it (`docs/DATASET_REGISTRY_AUDIT.md`). |
| Models and tokenizers | Referenced by Hub id and revision only; no weights or tokenizer files are included. | None for the repository. Users accept each model's licence when downloading. |
| Browser annotation tool | Own HTML/JS; no third-party scripts, styles or fonts. | none |
| Human annotation data | None included. Demo and annotation stores are git-ignored. | Real annotations must stay out of the public repository unless participants consent. |

## 2. Possible blockers to publication

1. **D-030 (licence) is undecided.** This does not block making the repository *visible*, but it blocks lawful reuse
   by others.
2. **Contributor agreement.** Every person whose work enters the repository (team members, the parallel
   token-intervention team) must agree to the chosen licence before their contributions are merged. Their code
   is not part of this snapshot.
3. **Institutional or organizational policy.** If the project runs under a university, student organization or
   employer, confirm that its intellectual-property policy allows public release under the chosen licence. This
   could not be checked here.
4. **Team identities.** Experiment-slot owners are anonymous identifiers (E01–E07) in the public tree; the mapping
   is kept privately. Publishing names would need the people's consent.

## 3. MIT vs Apache-2.0 for this research repository

| | MIT | Apache-2.0 |
|---|---|---|
| Length and clarity | very short, widely understood | longer, more precise |
| Patent grant | none explicit | explicit grant from each contributor, terminated for those who litigate |
| Contributions | no terms; contributor licensing is implicit | §5: contributions are licensed under Apache-2.0 unless stated otherwise |
| Notices | keep the copyright and permission notice | keep the licence and the NOTICE file (if any); mark modified files |
| Compatibility with this project's dependencies | compatible with all of them | compatible with all of them |
| Typical use in ML research code | very common | common (e.g. Hugging Face libraries, many model repositories) |

**Recommendation (for the owner's decision):** **Apache-2.0** fits best if several teams will contribute (the
component branches and the parallel intervention team). It gives explicit contribution terms and a patent grant,
at little extra cost. **MIT** is the simpler choice if minimal friction and consistency with the earlier
repository (which used MIT, per D-030) matter more.

Either way:
- add the licence file and the `license` field in `pyproject.toml` together, in one reviewed commit;
- record the decision in D-030;
- consider a separate licence for documentation and rubrics (for example CC BY 4.0) only if they are expected to
  be reused apart from the code.
