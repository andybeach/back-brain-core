"""``brain``: the phase-one commands, the curate desk (``export-queue``, ``apply-decisions``, ``recommend``)
and ``bind-curator``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .auth import Principal
from .llm import LLMError
from .store import OwnerRepo, OwnerRepoError, open_repo


def _principal(args: argparse.Namespace) -> Principal:
    return Principal(id=args.actor, role=args.role)


def _open(args: argparse.Namespace) -> OwnerRepo:
    """Open the owner repository; the actor defaults to the partition's curator."""
    repo = open_repo(args.repo)
    args.actor = args.actor or repo.curator
    return repo


def cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest import ingest_directory

    repo = _open(args)
    source = Path(args.source_directory)
    if not source.is_dir():
        print(f"error: {source} is not a directory", file=sys.stderr)
        return 2
    result = ingest_directory(repo, source, default_published=args.published, actor=args.actor)
    for m in result.created:
        print(f"created {m['id']}  {m['evidence_date']}  {m['title']}")
    for path, why in result.skipped:
        print(f"skipped {path.name}: {why}")
    for w in result.warnings:
        print(f"warning: {w}", file=sys.stderr)
    print(f"{len(result.created)} created, {len(result.skipped)} skipped")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    from .extract import extract_all
    from .llm import get_llm

    repo = _open(args)
    if args.audit_canon:
        return _audit_canon(repo, args)
    result = extract_all(
        repo, get_llm(), principal=_principal(args), artifact_ids=args.artifact or None, force=args.force
    )
    for w in result.warnings:
        print(f"warning: {w}", file=sys.stderr)
    for d in result.denied:
        print(f"denied: {d}", file=sys.stderr)
    for f in result.failed:
        print(f"failed: {f}", file=sys.stderr)
    print(
        f"{len(result.processed)} artifacts processed, {len(result.skipped)} skipped, "
        f"{len(result.failed)} failed, {result.claims_added} claims staged, {len(result.classified)} starters classified, "
        f"{result.proposed_added} concepts proposed, {result.nominations} nominations queued"
    )
    print(f"nomination queue: {repo.nominations_path}")
    if result.concepts_seeded:
        print(f"{result.concepts_seeded} seed concepts from the profile: {repo.concepts_path}")
    if result.entity_sources or result.venue_sources or result.people_sources:
        print(
            f"{len(result.entity_sources)} starters, {len(result.venue_sources)} menus or spec sheets and "
            f"{len(result.people_sources)} artifacts read for people, {result.entity_proposals} new entity "
            f"proposals, {result.entities_flagged} flagged for individual review: {repo.proposed_entities_path}"
        )
    if result.patterns_proposed:
        print(f"{result.patterns_proposed} house patterns proposed: {repo.patterns_path}")
    return 1 if result.failed else 0


def _audit_canon(repo, args: argparse.Namespace) -> int:
    from .conflicts import run_canon_audit
    from .llm import get_llm

    result = run_canon_audit(repo, get_llm(), principal=_principal(args))
    for d in result.denied:
        print(f"denied: {d}", file=sys.stderr)
    for f in result.failed:
        print(f"failed: {f}", file=sys.stderr)
    print(
        f"{result.candidates} candidate pairs, {result.labelled} labelled, {result.shown} conflicts to review, "
        f"{result.queued} queued for later runs, {len(result.failed)} failed"
    )
    print(f"conflict queue: {repo.conflicts_path}")
    return 1 if result.failed else 0


def cmd_commit_nominations(args: argparse.Namespace) -> int:
    from .entity_decisions import commit_entity_decisions
    from .nominations import commit_nominations
    from .patterns import commit_patterns

    repo = _open(args)
    result = commit_nominations(repo, principal=_principal(args), actor=args.actor)
    entities = commit_entity_decisions(repo, principal=_principal(args), actor=args.actor)
    patterns = commit_patterns(repo, principal=_principal(args), actor=args.actor)
    for c in result.promoted:
        print(f"promoted {c['id']}  valid_from={c['valid_from']}  {c['statement'][:80]}")
    for cid in result.rejected:
        print(f"rejected {cid}")
    for cid in result.deferred:
        print(f"deferred {cid}")
    for line in result.merged:
        print(f"evidence added {line}")
    for line in result.conflicts_applied:
        print(f"conflict: applied {line}")
    for cid in result.conflicts_deferred:
        print(f"conflict: deferred {cid}")
    for e in result.errors:
        print(f"error: {e}", file=sys.stderr)
    print(
        f"{len(result.promoted)} promoted, {len(result.merged)} added as evidence, {len(result.rejected)} rejected, "
        f"{len(result.deferred)} deferred, {len(result.conflicts_applied)} conflicts decided, "
        f"{len(result.relations)} relations recorded, {len(result.errors)} errors"
    )
    for line in entities.applied:
        print(f"entity: applied {line}")
    for line in entities.refused:
        print(f"entity: refused {line}", file=sys.stderr)
    for line in entities.waiting:
        print(f"entity: waiting {line}")
    for e in entities.errors:
        print(f"error: {e}", file=sys.stderr)
    if entities.applied or entities.refused or entities.waiting or entities.errors:
        print(
            f"entity decisions: {len(entities.applied)} applied, {len(entities.refused)} refused, "
            f"{len(entities.waiting)} waiting, {len(entities.errors)} errors"
        )
    for c in patterns.confirmed:
        print(f"pattern: confirmed {c['pattern_id']} -> {c['id']}  valid_from={c['valid_from']}  {c['statement'][:70]}")
    for pid in patterns.rejected:
        print(f"pattern: no {pid} (never proposed again)")
    for pid in patterns.deferred:
        print(f"pattern: deferred {pid}")
    for e in patterns.errors:
        print(f"error: {e}", file=sys.stderr)
    return 1 if result.errors or entities.errors or patterns.errors else 0


def cmd_export_queue(args: argparse.Namespace) -> int:
    from .entity_queue import write_entity_queue
    from .nominations import write_queue

    repo = _open(args)
    queue = write_queue(repo)
    print(f"{len(queue['nominations'])} pending nominations: {repo.queue_path}")
    if repo.curator_person and "curator_person" not in queue:
        print(
            f"warning: curator.person {repo.curator_person} is not an active person entity; left out of the queues",
            file=sys.stderr,
        )
    entities = write_entity_queue(repo)
    if entities is not None:
        print(f"{len(entities['proposals'])} pending entity proposals: {repo.entity_queue_path}")
    return 0


def cmd_apply_decisions(args: argparse.Namespace) -> int:
    from .curate import DecisionPayloadError, apply_decisions, parse_full_payload

    repo = _open(args)
    if args.file == "-":
        text = sys.stdin.read()
    else:
        path = Path(args.file)
        if not path.is_file():
            print(f"error: {path} not found", file=sys.stderr)
            return 2
        text = path.read_text(encoding="utf-8")
    try:
        decisions, amendments = parse_full_payload(text)
    except DecisionPayloadError as exc:
        print(f"error: decision payload: {exc}", file=sys.stderr)
        return 2
    result = apply_decisions(repo, decisions, amendments)
    for r in result.refused:
        print(
            f"refused {r['decision_id']} {r.get('nomination') or r.get('drink')} {r['action']}: {r['detail']}",
            file=sys.stderr,
        )
    for e in result.errors:
        print(f"error: {e}", file=sys.stderr)
    print(result.summary())
    return 1 if result.errors else 0


def cmd_bind_curator(args: argparse.Namespace) -> int:
    from .about import BindError, bind_curator, declare_curator_person
    from .entity_queue import write_entity_queue
    from .nominations import write_queue

    repo = _open(args)
    if args.alias and not args.create:
        print("error: --alias goes with --create", file=sys.stderr)
        return 2
    created = None
    try:
        if args.create:
            created, proposal = declare_curator_person(repo, args.create, args.alias or (), principal=_principal(args))
            how = f"accepted proposal {proposal} as" if proposal else "created"
            print(f"{how} {created} ({' '.join(args.create.split())}), person, internal, not publishable")
        target = created or (None if args.clear else args.person)
        person = bind_curator(repo, target, principal=_principal(args))
    except BindError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if created:
            repo = open_repo(repo.root)
            write_queue(repo)
            write_entity_queue(repo)
        return 2
    repo = open_repo(repo.root)
    write_queue(repo)
    write_entity_queue(repo)
    print(f"curator {repo.curator} bound to {person}" if person else f"curator {repo.curator} unbound")
    return 0


def cmd_recommend(args: argparse.Namespace) -> int:
    from .curate import recommend
    from .llm import get_llm

    repo = _open(args)
    failed: list[str] = []
    out = recommend(repo, get_llm(), failed=failed)
    for f in failed:
        print(f"failed: {f}", file=sys.stderr)
    print(f"{len(out['recommendations'])} recommendations: {repo.recommendations_path}")
    return 1 if failed else 0


def cmd_connect(args: argparse.Namespace) -> int:
    from .connect import connect_note
    from .llm import get_llm

    repo = _open(args)
    note = Path(args.note)
    if not note.is_file():
        print(f"error: {note} not found", file=sys.stderr)
        return 2
    if args.starters:
        from .starters import suggest_starters

        output = suggest_starters(
            repo, note.read_text(encoding="utf-8"), get_llm(), principal=_principal(args), max_starters=args.max
        )
    else:
        output = connect_note(repo, note, get_llm(), principal=_principal(args), max_connections=args.max)
    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(output, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="brain", description="Back Brain phase-one CLI. Runs against one owner repository."
    )
    p.add_argument("--repo", default=".", help="owner repository directory (default: current directory)")
    p.add_argument(
        "--actor", default=None, help="principal id recorded in events (default: the partition's curator, else andy)"
    )
    p.add_argument(
        "--role", default="curator", choices=["curator", "delegate", "agent"], help="principal role (default: curator)"
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("ingest", help="ingest Markdown source files into artifacts")
    s.add_argument("source_directory")
    s.add_argument(
        "--published", action="store_true", help="default publication_permission=true when front matter is silent"
    )
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("extract", help="extract positions into the staging layer and regenerate the nomination queue")
    s.add_argument("--artifact", action="append", help="limit to an artifact id (repeatable)")
    s.add_argument("--force", action="store_true", help="re-extract even if this extractor version already ran")
    s.add_argument(
        "--audit-canon",
        action="store_true",
        help="instead of extracting, propose relations between active canon pairs in nominations/conflicts.md",
    )
    s.set_defaults(func=cmd_extract)

    s = sub.add_parser(
        "commit-nominations",
        help=(
            "apply curator decisions from nominations/nominations.md, nominations/conflicts.md, "
            "nominations/patterns.md and staging/entity-decisions.jsonl"
        ),
    )
    s.set_defaults(func=cmd_commit_nominations)

    s = sub.add_parser("export-queue", help="(re)write nominations/queue.json from nominations.md; no model call")
    s.set_defaults(func=cmd_export_queue)

    s = sub.add_parser(
        "apply-decisions",
        help="apply curate-desk decisions (JSON payload) to the queue; log to nominations/applied-decisions.jsonl",
    )
    s.add_argument("--file", required=True, help="decision payload JSON, or - for stdin")
    s.set_defaults(func=cmd_apply_decisions)

    s = sub.add_parser(
        "bind-curator",
        help="bind the partition's curator to their own person entity (brain.json curator.person)",
    )
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--person", help="the curator's accepted person entity id (ent_...)")
    g.add_argument(
        "--create",
        metavar="FULL_NAME",
        help="create the curator's own accepted person record (or accept the matching pending proposal) and bind it",
    )
    g.add_argument("--clear", action="store_true", help="remove the binding")
    s.add_argument("--alias", action="append", help="with --create: another name for the curator (repeatable)")
    s.set_defaults(func=cmd_bind_curator)

    s = sub.add_parser(
        "recommend", help="suggest an action per pending nomination into nominations/recommendations.json (model call)"
    )
    s.set_defaults(func=cmd_recommend)

    s = sub.add_parser("connect", help="surface prior connections for a note, or starters for a request (--starters)")
    s.add_argument("note")
    s.add_argument("--out", help="write Markdown output to this file instead of stdout")
    s.add_argument("--max", type=int, default=3, help="maximum connections or starters to return (default 3)")
    s.add_argument(
        "--starters",
        action="store_true",
        help="treat the note as a request: return starters to build from, with the owner's positions that apply",
    )
    s.set_defaults(func=cmd_connect)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except OwnerRepoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
