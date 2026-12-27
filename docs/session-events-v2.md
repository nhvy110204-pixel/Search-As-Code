# Session events V2

Chat free-loop turns commit milestones to `session_events` as they occur.
The existing settle path reconciles committed events and writes the terminal
message and status. A failed realtime write stops further realtime writes for
that turn; settlement retains the in-memory events where available.

## Flags

* `SESSION_EVENT_REALTIME_ENABLED` defaults to true. Set it to false to
  return free-loop turns to the V1 settle-time writer.
* `HISTORY_EVENT_PROJECTOR_ENABLED` defaults to true for the free-loop chat
  path. When enabled, history is projected from session events; empty,
  incomplete, or failed projections fall back to the existing branch history.
  Shadow comparison still records event-derived content, tool records, tool
  order, and citations. Grounded modes remain unchanged.

Older turns may be incomplete until backfilled. Event sequence is per session
and branch selection continues to follow message parent IDs. Archived events
are rehydrated from sha256-verified cold archives for both chat projection and
the session-events API.

## Maintenance

Run from the backend directory using the project Python environment.

```text
python scripts/backfill_session_events.py --dry-run
python scripts/backfill_session_events.py --limit-sessions 10
python scripts/retention_session_events.py            # dry-run by default
python scripts/retention_session_events.py --no-dry-run --delete-rows
```

The old `scripts/session_event_maintenance.py` was removed: its backfill
path duplicated `backfill_session_events.py` (without parent ordering) and
its ad-hoc archive export is superseded by the lifecycle service
(`app/services/chat/session_event_lifecycle.py`), also driven hourly/daily
by `app/tasks/session_event_tasks.py` beat tasks. Backfill adds missing
message content (plus tool pairs rebuilt from stored `tool_records`); it
cannot reconstruct historical tool calls that were never recorded. Cold
archives are sha256-verified gzip JSONL indexed in
`session_event_archives`; read them back with
`load_archived_session_events`. Retention deletes rows only for
soft-deleted sessions past `SESSION_EVENT_PAYLOAD_RETENTION_DAYS`.
The archive task runs at 00:00 UTC and payload purge at 01:00 UTC via
Celery crontab schedules. Lifecycle task results and partial failures are
exposed through `session_event_lifecycle_total`.

## Recovery boundaries

At settlement or stale-run reclamation, an unmatched call gets a synthetic
result. Calls marked dispatched have unknown outcome. Calls without a dispatch
marker are marked aborted before dispatch. A batch dispatch marker covers
the submitted batch, so an interrupted batch can conservatively report unknown
for calls that did not finish.

The journal records model-request inputs and loop milestones. It does not yet
restore a running graph or a pending Plan approval after process restart.
The existing stale-run handler still marks the run failed. Automatic resume
needs durable execution checkpoints and interaction state beyond this journal.

The recorded provider/model on `loop.model_request` is the requested resolved
route, which may differ from a gateway retry route.
