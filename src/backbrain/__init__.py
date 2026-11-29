"""Back Brain core: schemas, policy evaluator, and CLI.

This package must never contain owner-derived content (concept names,
people, claims, embeddings). It operates on a separate owner repository.
"""

__version__ = "0.1.0"
EXTRACTOR_VERSION = "extract-positions/0.1.0"
TURN_EXTRACTOR_VERSION = "extract-turns/0.1.0"  # speaker-attributed artifacts (2026-10-21 amendment)
CLASSIFIER_VERSION = "classify-starters/0.1.0"
ENTITY_PROPOSER_VERSION = "propose-entities/0.1.0"
SPEC_PROPOSER_VERSION = "propose-specs/0.1.0"
PATTERN_PROPOSER_VERSION = "propose-patterns/0.1.0"
PEOPLE_PROPOSER_VERSION = "propose-people/0.2.0"  # 0.2.0: claim links (people phase 2)
