"""The six executable policy specs from the build brief, plus fail-closed."""

from __future__ import annotations

import pytest

from backbrain import auth
from backbrain.auth import Context, Principal, Resource, authorize

EOC = "engines-of-change"
AGENT = Principal(id="extractor", role="agent")
DELEGATE = Principal(id="josh", role="delegate")
CURATOR = Principal(id="andy", role="curator")
PUBLIC = Principal(id="anon", role="public")


def res(owner=EOC, sensitivity="public", published=True, policies=()):
    return Resource(owner=owner, sensitivity=sensitivity, policies=tuple(policies), publication_permission=published)


def test_1_same_owner_retrieval_succeeds():
    assert authorize(AGENT, "retrieve", res(owner=EOC), Context(owner_scope=EOC)).allowed


def test_2_cross_owner_retrieval_fails():
    result = authorize(AGENT, "retrieve", res(owner="example-studio"), Context(owner_scope=EOC))
    assert not result.allowed
    assert result.reason == "owner mismatch"


def test_3_agent_cannot_promote():
    assert not authorize(AGENT, "promote", res(), Context(owner_scope=EOC)).allowed


def test_4_delegate_cannot_promote():
    assert not authorize(DELEGATE, "promote", res(), Context(owner_scope=EOC)).allowed


def test_5_public_cannot_retrieve_unapproved_artifact():
    result = authorize(PUBLIC, "retrieve", res(sensitivity="public", published=False), Context(owner_scope=EOC))
    assert not result.allowed
    assert authorize(PUBLIC, "retrieve", res(sensitivity="public", published=True), Context(owner_scope=EOC)).allowed
    assert not authorize(
        PUBLIC, "retrieve", res(sensitivity="internal", published=True), Context(owner_scope=EOC)
    ).allowed


def test_6_unresolved_owner_cannot_be_retrieved():
    assert not authorize(CURATOR, "retrieve", res(owner="unresolved"), Context(owner_scope=EOC)).allowed
    assert not authorize(CURATOR, "retrieve", res(owner=None), Context(owner_scope=EOC)).allowed
    assert not authorize(CURATOR, "retrieve", res(owner="unresolved"), Context(owner_scope="unresolved")).allowed


def test_evaluation_error_is_deny(monkeypatch: pytest.MonkeyPatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("policy store unavailable")

    monkeypatch.setattr(auth, "_evaluate", boom)
    result = authorize(CURATOR, "retrieve", res(), Context(owner_scope=EOC))
    assert not result.allowed
    assert result.reason == "evaluation error"
    assert result.errors


def test_default_deny_on_unknown_inputs():
    assert not authorize(Principal("x", "superuser"), "retrieve", res(), Context(owner_scope=EOC)).allowed
    assert not authorize(CURATOR, "delete", res(), Context(owner_scope=EOC)).allowed
    assert not authorize(CURATOR, "retrieve", res(sensitivity="secret"), Context(owner_scope=EOC)).allowed


def test_curator_is_owner_bound_too():
    assert not authorize(CURATOR, "retrieve", res(owner="example-studio"), Context(owner_scope=EOC)).allowed
    assert authorize(CURATOR, "promote", res(), Context(owner_scope=EOC)).allowed


# 2026-11-25 amendment: one named admin may promote on the curator's behalf; nobody else may.
VENUE = "example-venue"


def test_admin_may_promote_for_the_curator():
    ctx = Context(owner_scope=VENUE, curator="bar-lead", admin="andy")
    result = authorize(CURATOR, "promote", res(owner=VENUE), ctx)
    assert result.allowed
    assert "on behalf of curator bar-lead" in result.reason


def test_without_an_admin_only_the_curator_promotes():
    assert not authorize(CURATOR, "promote", res(owner=VENUE), Context(owner_scope=VENUE, curator="bar-lead")).allowed


def test_admin_rule_admits_only_the_named_admin_and_stays_owner_bound():
    ctx = Context(owner_scope=VENUE, curator="bar-lead", admin="andy")
    assert not authorize(Principal("someone", "curator"), "promote", res(owner=VENUE), ctx).allowed
    assert not authorize(Principal("andy", "delegate"), "promote", res(owner=VENUE), ctx).allowed
    assert not authorize(CURATOR, "promote", res(owner="example-studio"), ctx).allowed
