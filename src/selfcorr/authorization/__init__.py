"""Trusted owner authorization (M8; D-327, D-338, D-339).

* :mod:`~selfcorr.authorization.trust` - the owner's public identity, read from a location the execution does not
  control;
* :mod:`~selfcorr.authorization.verify` - verification of owner-signed plans and evidence decisions with the
  established OpenSSH signature implementation (``ssh-keygen -Y verify``);
* :mod:`~selfcorr.authorization.researcher` - the workspace of researcher-controlled execution (TV-1-P3): recorded launches
  and decisions instead of signatures, technical validation only, and one cumulative accounting history;
* :mod:`~selfcorr.authorization.ledger` - durable cumulative accounting of one authorized execution.

This package can only VERIFY. It holds no signing code, no private key handling and no enrolment command, and no
owner identity is enrolled in this repository: every scientific operation stays refused by its own entry point.
"""
