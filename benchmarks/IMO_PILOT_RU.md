# IMO pilot manifests

`imo_canary_3.jsonl` contains the first three telemetry-only IMO-Bench/IMO Shortlist examples.
`imo_pilot_10.jsonl` contains ten telemetry-only examples.

They are diagnostic manifests. Their records intentionally use `expected_level=UNCHECKED` and
`metadata.evaluation_mode=telemetry_only`; v0.11.2 therefore reports observed levels and complete
agent outputs without converting them into a misleading pass rate.

For scored evaluation, create a separate manifest with an explicit expected verdict/verification
level or a domain-specific answer checker.
