# Report, defense, and publication checklist

## Ready now

- Final capstone report and defense deck can use the verified historical
  reproduction, offline result, and fixed-budget GPU evaluation.
- Scope the paper as an empirical study of software-injected activation
  faults and model-dependent replay scheduling.
- Retain the MobileNet target miss as a primary result. Separate replay
  cost from complete serving latency and observed rates from guarantees.

## Before a conference or journal submission

1. Confirm the authors, affiliations, target venue, and formatting with
   the supervisor. Verify every related-work citation against the
   primary source and document experiment and artifact availability.
2. Freeze a new protocol before collecting the next returns. Use a
   separate development split and fresh held-out inputs, fixed policy
   definitions, fixed replay budgets, and a declared 10% per-model harm
   criterion. State whether the criterion applies to a point estimate or
   an uncertainty bound. Choose sample size at the input-group level
   from development evidence and predeclare the stopping rule.
3. Repeat on another GPU or an independent setup. Compare static,
   random, confidence, and state or output-based methods at equal
   budgets where the required signals are available. Log first
   inference, acquisition, buffering, scoring, replay, and wall-clock
   throughput separately.
4. Keep shift and hardware claims conditional on separately tested
   evidence. Exercise fail-safe behavior on known shifts and native
   quantized INT8 execution only if these are part of the paper's scope.
5. Preserve the original artifacts and publish reviewed reproducibility
   material alongside any submission, with personal paths removed.

The next experiment with the highest payoff is independent replication
of model-specific harm under matched budgets. It directly tests the
paper's central finding without requiring unsupported hardware claims.
