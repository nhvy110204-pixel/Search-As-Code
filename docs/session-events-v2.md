# Session events V2

Chat free-loop turns commit milestones to `session_events` as they occur.
The existing settle path reconciles committed events and writes the terminal
message and status. A failed realtime write stops further realtime writes for
that turn; settlement retains the in-memory events where available.

## Flags

* `SESSION_EVENT_REALTIME_ENABLED` defaults to true. Set it to false to
  return free-loop turns to the V1 settle-time writer.
* `HISTORY_EVENT_PROJECTOR_ENABLED` defaults to false. When enabled, the
  chat path compares event-derived content, tool records, tool order and
  citations with the existing branch history. It logs match, mismatch or
  incomplete. Live prompts and the grounded path remain unchanged.

The projector comparison is intentionally shadow-only. Older turns may be
incomplete until backfilled. Event sequence is per session and branch selection
continues to follow message parent IDs.

## Maintenance

Run from the backend directory using the project Python environment.

```text
python -m scripts.session_event_maintenance backfill SESSION_UUID
python -m scripts.session_event_maintenance backfill SESSION_UUID --apply
python -m scripts.session_event_maintenance stats SESSION_UUID
python -m scripts.session_event_maintenance archive SESSION_UUID --older-than-days 90 --output events.jsonl.gz
```

Backfill defaults to a count-only dry run and adds missing message content.
It cannot reconstruct historical tool calls that were never recorded.
Archive exports old rows to a new compressed JSONL file. It leaves database
rows intact so branch projection remains available. Retention deletion requires
an archive-aware reader and a separate operational policy.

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
