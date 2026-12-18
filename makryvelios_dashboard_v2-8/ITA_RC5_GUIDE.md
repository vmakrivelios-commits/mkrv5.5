# ITA-PB RC5 staging candidate

Development candidate, not an independently validated full ITA protocol. The
existing scoped research profile and human gate approvals are retained. The
legacy PB route remains available. Private research settings, datasets and
manuscripts are supplied only in the approved research session, not this repo.

## Optional round-specific PB parameters
The existing `ita_advanced` route accepts an explicit PB fragment with the
following keys: need_column, need_threshold, category_column, scenarios,
rounds, final_candidates, fixation, objective_tolerance, alternative_optima,
stress_tests. Scenario IDs must be unique and each scenario must specify id,
lambda, kind, q, category (null except catshare). Policy types are none, ratio,
abs, count, catshare. The first nested family includes all scenarios. The
ordered final candidates must be a subset of the last family. Each surviving
scenario is freshly optimized in each successive family. Only solver-proven
infeasible settings are removed; time limits/errors block execution. With
representative_verified fixation, each surviving solution must preserve its
own unrestricted optimum within the approved absolute objective tolerance.
No all-optima certification follows from representative unanimity.

Target-specific forced-opposite checks and deterministic sensitivity tests
require separately specified inputs and a sufficient approved solver budget.
All alternative settings, thresholds, weights, offsets and fallback choices
require preapproval. The solver must report optimal. Expressions and figure
paths are not arbitrary code execution routes. The full ITA profile remains
blocked pending scientific validation. See native test fixtures for synthetic
parameter examples; no fixture constitutes an empirical claim.

## Output
Gate 3 registers screening, round-level, scenario/equity, project decision
matrix, call outcomes and optional stress/forced-opposite tables. Optional
native figure exports are PNG, SVG, PDF and an archive. Gate 4 supports
editable Markdown pipe tables and registered native PNGs in Word using
`![Caption](native:ANALYSIS_ID_pb_rounds.png)`. Evidence, review and privacy
controls remain mandatory. A completed candidate package is not evidence of
journal acceptance or independent scientific certification.

## Staging
Use a new private run with the pinned code/runtime. Do not restore an RC4
checkpoint in a modified application. Test using synthetic data only:
`python tests/test_rc5_native.py`; then the integration and regression
tests in the staging QA workflow. Actual research data and the proposed
scientific plan are deliberately excluded from this public branch.
