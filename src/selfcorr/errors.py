"""Exception hierarchy. Each class carries the CLI exit code used when it reaches the command line."""


class SelfCorrError(Exception):
    """Base class for all errors raised deliberately by selfcorr."""

    exit_code = 1


class ConfigError(SelfCorrError):
    """A configuration file is missing, malformed or inconsistent with other configuration."""

    exit_code = 2


class SchemaError(SelfCorrError):
    """A data record does not satisfy its versioned contract."""

    exit_code = 2


class SchemaVersionError(SchemaError):
    """A record's schema version is unknown, newer than supported, or has no migration path."""


class ArtifactPathError(SelfCorrError):
    """An artifact path is unsafe (absolute, escaping the root, platform-specific) or misplaced."""

    exit_code = 2


class SafetyGateError(SelfCorrError):
    """A run request was refused by a safety gate (profile, authorization, weights, storage, budget)."""

    exit_code = 3


class BudgetExceededError(SafetyGateError):
    """A data operation would exceed its byte, row, file, disk or retry budget. Raised before the work happens."""


class DataAccessError(SelfCorrError):
    """Upstream data could not be accessed. Never replaced by synthetic data."""

    exit_code = 5


class AccessBlockedError(DataAccessError):
    """Upstream access requires user action (gated terms, missing or invalid token)."""


class UpstreamUnavailableError(DataAccessError):
    """Upstream failed after the bounded retry budget (timeouts, rate limits, server errors, offline mode)."""


class SourceRevisionError(DataAccessError):
    """The pinned revision (or pinned package version) could not be resolved or does not match."""


class DependencyUnavailableError(DataAccessError):
    """An optional dependency needed for this operation is not installed or cannot be imported here."""


class StageNotImplementedError(SelfCorrError, NotImplementedError):
    """A pipeline stage that has not been implemented yet was requested."""

    exit_code = 4


class LeakageError(SafetyGateError):
    """Data would cross a protected boundary: problem groups shared between evaluation roles or sample purposes,
    active-development items entering acceptance data, or external records entering natural collection quotas."""


class IndependenceError(SafetyGateError):
    """An annotator would see another annotator's (or the judge's) labels before submitting independently."""


class ExternalResourceUnavailable(DataAccessError):
    """An external annotation resource has no confirmed, accessible artifact for the requested use."""
