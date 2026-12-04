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

## Implementation boundary
`src/coordination.rs` implements and tests the safety state machine. It is not yet connected to authenticated peer transport or durable vote/term storage. Dragon therefore remains standalone and does not automatically promote replicas. These are release gates before network leadership can be enabled.

## Durable hard state

SQLite now stores consensus hard state keyed by the stable Dragon UUID: current term, vote for that term, and committed log index. Updates are transactional and reject term/commit regression and conflicting same-term votes. This persistence primitive is not yet wired into the network election path; restart-safe elections remain disabled until the state machine and transport are joined under one serialized coordinator.
