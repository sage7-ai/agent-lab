# Sync troubleshooting

## E-SYNC-409: conflicting edits
Two devices edited the same note while offline. Quillbox keeps both versions; the older one is saved as "conflicted copy".
Ask the customer to open the conflicted copy and merge by hand. Priority P3.

## E-SYNC-503: sync service unavailable
The sync service is unavailable. If one customer reports it, ask them to retry after five minutes and check status.quillbox.example.
If several customers report it within an hour, treat it as an outage: priority P1, escalate to engineering_oncall.

## Notes missing after sync
If notes are missing after a sync, ask the customer not to sign out. Deleted notes stay in Trash for 30 days.
If the notes are not in Trash, this is possible data loss: priority P1, escalate to engineering_oncall.
