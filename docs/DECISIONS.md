# Design choices

MissionGuard — implementation rationale and tradeoffs.

| Choice | Why it fits this project | Cost or boundary |
| --- | --- | --- |
| Statistical and neural comparisons | Give forecasting models a readable reference detector and show false-alarm tradeoffs. | A more complex model is not automatically a better detector. |
| Chronological windows and backend model service | Keep time-series preparation separate from the interactive dashboard. | Historical evaluation does not validate flight operations or future missions. |
| Full-stack visualization | Let readers inspect telemetry and model output together. | Hosted frontend availability does not establish backend uptime or model quality. |

## Evidence and scope

Existing telemetry study and model-comparison documentation; no new evaluation in this profile update. Historical research, not an operational spacecraft monitoring or safety system.

Ownership: **Original implementation**. Attribution and source notices remain in the [README](../README.md).

See [architecture](ARCHITECTURE.md) and [portfolio notes](../README.md) for implementation details and existing evidence. This documentation update does not add a new benchmark or training run.
