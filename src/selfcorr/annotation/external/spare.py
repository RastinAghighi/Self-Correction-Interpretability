"""SPARE (UKPLab/aaai2026-spare-prm, ``d1076e02``, Apache-2.0): no annotation corpus is available.

Audit 2026-11-30: the repository at the pinned revision holds training/inference/evaluation code, configs and a
project page, but no annotation data files. The README links two trained process reward models
(``UKPLab/Qwen2.5-3b-spare-prm-math``, ``UKPLab/Llama-3-8b-spare-prm-math``); the Hub lists no UKPLab SPARE dataset.
SPARE is therefore kept as a *reference-guided evaluation baseline* (method and, later, possibly its released PRMs),
not as an annotation source. No replacement corpus is generated and availability is never assumed.
"""

from __future__ import annotations

from typing import NoReturn

from ...errors import ExternalResourceUnavailable

STATUS = {
    "resource": "spare",
    "annotation_corpus_available": False,
    "checked": "2026-11-30",
    "use": "reference_guided_evaluation_baseline",
    "released_artifacts": ["https://huggingface.co/UKPLab/Qwen2.5-3b-spare-prm-math",
                           "https://huggingface.co/UKPLab/Llama-3-8b-spare-prm-math"],
}


def iter_records(*_args, **_kwargs) -> NoReturn:
    raise ExternalResourceUnavailable(
        "SPARE has no released annotation corpus (only trained PRMs); it is a reference-guided baseline, not an "
        "external annotation source. No replacement corpus is generated.")
