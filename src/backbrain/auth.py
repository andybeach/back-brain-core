"""The single authorization interface for Back Brain.

Every archive operation that touches owner content passes through
``authorize``. Do not add checks elsewhere. The six policy specs in
``tests/test_authorize.py`` are the authoritative statement of behaviour;
this module is their implementation.

Rules (in evaluation order):

    default                                 -> deny
    evaluation error / bad input            -> deny
    resource.owner unresolved               -> deny
    resource.owner != context.owner_scope   -> deny
    role not permitted to perform action    -> deny
    promote when the context names the partition's curator and the
      principal is neither that curator nor the partition's admin -> deny
    public retrieve needs sensitivity == public AND publication_permission
    otherwise                               -> allow
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Role = Literal["curator", "delegate", "agent", "public"]
Action = Literal["retrieve", "extract", "nominate", "promote", "publish"]
Sensitivity = Literal["public", "internal", "confidential", "privileged"]

ROLES: frozenset[str] = frozenset({"curator", "delegate", "agent", "public"})
ACTIONS: frozenset[str] = frozenset({"retrieve", "extract", "nominate", "promote", "publish"})
SENSITIVITIES: frozenset[str] = frozenset({"public", "internal", "confidential", "privileged"})

UNRESOLVED_OWNER = "unresolved"

# Which actions each role may ever perform. Promotion and publication are
# curator-only. Agents extract and nominate; delegates only read and propose.
ROLE_ACTIONS: dict[str, frozenset[str]] = {
    "curator": frozenset({"retrieve", "extract", "nominate", "promote", "publish"}),
    "delegate": frozenset({"retrieve", "nominate"}),
    "agent": frozenset({"retrieve", "extract", "nominate"}),
    "public": frozenset({"retrieve"}),
}


@dataclass(frozen=True)
class Principal:
    id: str
    role: str


@dataclass(frozen=True)
class Resource:
    owner: str | None
    sensitivity: str
    policies: tuple[str, ...] = ()
    publication_permission: bool = False


@dataclass(frozen=True)
class Context:
    owner_scope: str | None
    # The partition's curator (brain.json ``curator.id``). When set, only that
    # principal (or the admin below) may ``promote``; paths that do not set it are unchanged.
    curator: str | None = None
    # The partition's admin (brain.json ``admin.id``, 2026-11-25 amendment): one named person who may
    # promote on the curator's behalf. Every promotion keeps who made it (``promoted_by``), so an admin
    # decision is always distinguishable from the curator's own. None means no admin.
    admin: str | None = None


@dataclass(frozen=True)
class AuthorizationResult:
    allowed: bool
    reason: str
    errors: tuple[str, ...] = field(default_factory=tuple)

    def __bool__(self) -> bool:
        return self.allowed


def _deny(reason: str, *errors: str) -> AuthorizationResult:
    return AuthorizationResult(allowed=False, reason=reason, errors=tuple(errors))


def _allow(reason: str) -> AuthorizationResult:
    return AuthorizationResult(allowed=True, reason=reason)


def _evaluate(principal: Principal, action: str, resource: Resource, context: Context) -> AuthorizationResult:
    if principal.role not in ROLES:
        return _deny("unknown role", f"role={principal.role!r}")
    if action not in ACTIONS:
        return _deny("unknown action", f"action={action!r}")
    if resource.sensitivity not in SENSITIVITIES:
        return _deny("unknown sensitivity", f"sensitivity={resource.sensitivity!r}")

    if not resource.owner or resource.owner == UNRESOLVED_OWNER:
        return _deny("resource owner unresolved")
    if not context.owner_scope or context.owner_scope == UNRESOLVED_OWNER:
        return _deny("session owner scope unresolved")
    if resource.owner != context.owner_scope:
        return _deny("owner mismatch", f"resource={resource.owner} scope={context.owner_scope}")

    if action not in ROLE_ACTIONS[principal.role]:
        return _deny(f"role {principal.role} may not {action}")
    if action == "promote" and context.curator is not None and principal.id != context.curator:
        if context.admin is None or principal.id != context.admin:
            return _deny(
                "only the partition's curator may promote",
                f"curator={context.curator} principal={principal.id}",
            )
        if principal.role != "curator":
            return _deny("the admin promotes only with the curator role", f"role={principal.role}")
        return _allow(f"admin {principal.id} may promote on behalf of curator {context.curator}")

    if principal.role == "public":
        if resource.sensitivity != "public":
            return _deny("public principal may only read public material")
        if not resource.publication_permission:
            return _deny("artifact not approved for publication")

    return _allow(f"{principal.role} may {action} within owner {resource.owner}")


def authorize(principal: Principal, action: str, resource: Resource, context: Context) -> AuthorizationResult:
    """Evaluate a single request. Any exception is converted into a deny."""
    try:
        return _evaluate(principal, action, resource, context)
    except Exception as exc:  # noqa: BLE001 - fail closed on anything
        return _deny("evaluation error", repr(exc))


class Unauthorized(PermissionError):
    def __init__(self, result: AuthorizationResult):
        super().__init__(result.reason)
        self.result = result


def require(principal: Principal, action: str, resource: Resource, context: Context) -> AuthorizationResult:
    """Like ``authorize`` but raises ``Unauthorized`` on deny. CLI commands use this."""
    result = authorize(principal, action, resource, context)
    if not result.allowed:
        raise Unauthorized(result)
    return result
