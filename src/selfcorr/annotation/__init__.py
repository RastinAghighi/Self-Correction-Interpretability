"""Stage 5A core annotation infrastructure (methodology ``annotation-methodology-v1``).

* :mod:`.segmentation` - deterministic numbered segments (an annotation view; text and ids are never changed);
* :mod:`.alignment` - exact quotation resolution and character -> original-token alignment;
* :mod:`.judges` - run configuration, request building, strict response parsing, interchangeable backends;
* :mod:`.pipeline` - trace -> validated ``TraceAnnotation`` with bounded retries and resumable run stores;
* :mod:`.labels` - trace populations and P1-P5 candidate labels with causal anchors and explicit states;
* :mod:`.tokenizer_validation` - tokenizer-only alignment parity checks (offline on test tokenizers).

Production judge selection, human validation (Stage 5B/5C) and external dataset adapters are not implemented.
"""
