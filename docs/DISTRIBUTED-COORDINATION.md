# Distributed Coordination Safety Model — 0.3.0 foundation

The deterministic coordination core enforces monotonically increasing terms, one vote per term, candidate log freshness, majority quorum, and monotonic commit-index advancement.

## Safety rules
- Membership is an explicit trusted configuration. UDP discovery is never membership or a vote.
- A candidate log must be at least as up-to-date as the voter's log.
- A voter grants at most one vote in a term.
- A leader exists only after a majority of configured members votes for it.
- A two-member cluster requires both members; if either is unavailable, election cannot succeed. A third independent witness is recommended for two full installations.
- Observing a higher term immediately clears local leadership and any active election.
- Commit advancement requires majority acknowledgements and cannot move backwards.
- Loss of quorum means no new replicated commits. Heartbeat timeout alone never authorizes promotion.

## Restart behavior
SQLite persists term, vote, and commit index keyed by the Dragon identity. Coordination::restore accepts those hard-state values, validates that any recorded vote is for a configured member, and deliberately restores no leader or in-flight election. The database primitive and state machine are not yet joined by a serialized runtime coordinator.

## Implementation boundary
The state machine is deterministic and tested, but it is not connected to authenticated peer transport or a runtime election loop. Dragon therefore remains standalone and does not automatically promote replicas.
