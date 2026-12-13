# Income Research Lab

An offline Python CLI for three research questions: Which past opportunities
would a time-aware classifier have selected? What can a settled cash account
afford? How sensitive are withdrawals to the order in which trades occur?
The tools return research reports from supplied inputs.
Money is denominated in USD cents. Selection and sustainability preserve exact fractional
cents as integers or rational strings; the whole-unit allocator requires integer cents.
Synthetic checks are engineering
evidence. Exposed development inputs require an explicit analysis release. Sealed
confirmation inputs are rejected by the modeling commands.

## Run

Create an isolated environment with Python 3.12, the version used for the
project checks.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the bundled synthetic examples from this directory:

```powershell
.\Run.ps1 select -InputPath examples/select.json -OutputPath selection.json
.\Run.ps1 allocate -InputPath examples/allocate.json -OutputPath allocation.json
.\Run.ps1 sustain -InputPath examples/sustain.json -OutputPath sustainability.json
.\.venv\Scripts\python.exe -B -m unittest -v
```

On Linux or macOS, use `.venv/bin/python income_lab.py` with the same
subcommand and `--input` and `--output` arguments.

Outputs are created exclusively: an existing output is never overwritten. Exit 0
means a report was written, exit 2 means invalid inputs, refused output overwrite or
an unsuccessful solver. All reports bind input/code SHA256. The environment is
isolated from the trading projects. `requirements.txt` pins its installed packages.
Input JSON requires an object, unique keys, and finite numbers. Reports are
serialized before the output file is opened, so a serialization error leaves
the destination available for a corrected run.

## 1. Trade selection: chronological supervised learning

Regularized logistic regression learns the probability that a completed opportunity
has positive after-cost P&L. Standardization is fitted only on each training window.
The test windows and selection threshold are supplied before evaluation.

Training requires both entry and outcome-availability clocks strictly before the
test start minus an optional time embargo. An overlapping or unpublished outcome
cannot enter training. Features require an availability timestamp no later than
entry. Values themselves still need trustworthy upstream point-in-time construction.
No automatic hyperparameter search or threshold optimization occurs.

Input:

- `source_kind`: `synthetic` or `exposed_development`, `source_ref`,
  `released_for_analysis: true` (shared by all three commands).
- `feature_names`, fixed `threshold`, optional `min_train_rows` (default 30)
  and `embargo_seconds` (default 0).
- `test_windows`: ordered, nonoverlapping `{start,end}` timestamps, end exclusive.
- `trades`: unique `id`, `entry_at`, `exit_at`, `features_available_at`,
  `outcome_known_at`, numeric `features`, `costs_included: true`, `net_pnl_cents`.
  Every opportunity must have a qualified outcome. Missing outcomes are rejected.

Outputs include every test decision, probabilities, standardized coefficients,
Brier score and a training-prior probability control. Reported dollar sums are
opportunity outcomes, **not a cash account**: overlapping trades, selection-dependent
execution, settlement and withdrawals must be replayed in the existing account ledger.
Account P&L, drawdown and withdrawals are therefore explicitly null.

Interview topics: label leakage, chronological evaluation, calibration measurement,
class imbalance, feature availability, and why classifier accuracy differs from income.

## 2. Allocation: mixed-integer mathematical optimization

SciPy/HiGHS solves for whole units and binary order activation. The objective is
assumed net gain after variable costs, less fixed round-trip fees. Entry cash includes
per-unit and fixed entry fees. Constraints enforce settled cash above the floor,
remaining deployment capacity, a conservative loss budget and optional group caps.
Unsettled proceeds are reported but never available to buy.

`account` requires `settled_cash_cents`, `unsettled_cash_cents`,
`existing_marked_value_cents`, `equity_cents`, `cash_floor_cents`,
`deployment_cap_cents`, `existing_deployed_cents`, `loss_budget_cents`,
and `existing_risk_cents`. Cash + unsettled + existing marked value must equal equity.
Deployment is acquisition cost; marked value is a separate snapshot field.

Each `candidates` item requires unique `id`, `group`, `price_cents`, `max_units`,
`entry_fee_per_unit_cents`, `fixed_entry_fee_cents`, `fixed_roundtrip_fee_cents`,
`loss_per_unit_cents`, and `unit_net_gain_before_fixed_fee_cents`.
The last field already includes variable trading costs but excludes the separate fixed
round-trip fee. Loss per unit is the supplied conservative loss before fixed fees.
`group_remaining_caps_cents` maps group names to remaining all-in entry capacity.

The solver has a 10-second limit. Only a successful optimum is returned. Every
constraint, activation and unit bound is independently rechecked with Python integers
after the floating-point solver returns. No rounding a fractional relaxation into orders.
Cash is a valid allocation when all proposed trades have negative objective values.

This is a planning tool. Assumed returns and loss budgets do not establish alpha,
correlations, liquidity or actual executable quantities. Existing managers supply
individually qualified candidate assumptions before any joint allocation study.

Interview topics: integer vs continuous optimization, fixed transaction costs,
cash settlement, infeasibility, tolerances and exact post-solver verification.

## 3. Sustainability: moving-block bootstrap with cash accounting

Resamples contiguous blocks of ordered, nonoverlapping historical trade episodes.
Each episode contains actual modeled daily marked P&L, including its final after-cost
exit outcome. Fixed dollar sizes are retained. Only one episode is open at a time;
the account waits for explicitly modeled settlement before starting another.

`config` requires `starting_cash_cents`, `cash_floor_cents`,
`deployment_cap_cents`, `drawdown_limit_cents`, `withdrawal_cents`,
`withdrawal_fee_cents`, `months`, `sessions_per_month`, `bank_delay_sessions`,
`paths`, `seed` and `block_episodes`. Optional `extra_trade_cost_cents` stresses each
sampled entry without deducting the original costs twice. Total capital plus that
extra cost must fit the deployment cap and cash floor.

Each ordered `episodes` item requires unique `id`, `entry_at`, `exit_at`,
`capital_cents`, nonempty daily `mark_pnl_cents`, `settlement_lag_sessions`,
and `costs_included: true`. The final mark is net trade P&L. Each mark is relative
to the episode's original capital, not a daily change. No mark may imply a liability
beyond the fully funded capital. Raw fills without qualified daily marks are insufficient.

Withdrawals occur only at modeled month ends and require cumulative **settled**
realized gains after previous withdrawals and payment fees. Starting principal and
receivables cannot fund them. Requested payments and bank credits have separate
counts and amounts. A payment due beyond the horizon remains bank-pending.

```
net including withdrawals = ending account equity + requested withdrawals - initial cash
```

Both account drawdown (withdrawals included) and wealth drawdown (withdrawals added
back) are reported. A breach of the account drawdown limit stops new entries and
withdrawals; the current sampled episode finishes, because no early liquidation fill
is available. Open positions retain their final available mark and pending proceeds
remain owned but unspendable. Fees remain a loss in both the account and net result.

Reports include distributions and conditional scenario frequencies for all requested
months funded, all payments credited, ending capital preservation and drawdown breaches.
These are conditional on the supplied observed episodes, not forecast probabilities.
Equal-length session months are an explicit simplification, not an exchange holiday
calendar. The model cannot infer missing failures, intraday losses, new market regimes
or simultaneous strategy cash conflicts. Joint portfolios need joint ledger episodes.

### Sale-gain repair and profile boundary (December 9)

`config.eligible_gain_basis` is now required. Choose `NET_EPISODE_CASH_GAIN` only
for a generic episode whose entire net result is eligible. Choose
`SIGNED_SETTLED_SALE_ONLY_EXCLUDING_DISTRIBUTIONS` to distinguish sale losses/gains
from distribution wealth. The latter requires `eligible_sale_gain_cents`,
`distribution_entitlements_cents` and `distribution_events` in each episode. Their
sum must reconcile to the final net P&L. Distributions already in marks are not added
to wealth a second time and cannot fund sale-gain-only withdrawals.

Distribution events now use explicit entitlement and cash-credit mark offsets. Cash may
arrive during a holding period or after the sale. Marks must already include the entitled
distribution. Cash credits and final sale proceeds are adjusted so total wealth counts
the distribution once. Receivables remain owned but unspendable before cash credit.
`minimum_ticket_cents` and `retained_principal_cents` can tighten
admission and payouts; retained principal defaults to initial cash. Unknown config or
episode fields are rejected, rather than silently ignored.

The reported profile is `generic_fixed_episode_v2` or the explicitly conditional
`conditional_recorded_cash_close_marks_v1`, always with
`exact_original_account_profile: false`. Optional `session_dates` supplies an ordered
session calendar; `payout_dates` must be a unique subset with exactly `months` entries.
Only those dates permit payouts. Without them, equal-session months remain explicit.
`risk_drawdown_basis` can be `ACCOUNT_EQUITY` or `WEALTH_PAID_INCLUSIVE`;
`halt_on_equal` controls whether reaching the limit is also a breach.

Sustainability now supports exact fractional-cent strings, for example `"2/5"` cents,
without monetary float conversions. Quantiles are exact empirical nearest-rank order
statistics. `entry_reserve_cents` can exceed actual `capital_cents`; admission requires
both reservation plus additional stress cost to fit cash and the deployment cap.
`entry_dates` restricts entries to supplied session slots, `max_entry_attempts` bounds
copied-ticket attempts, and optional top-level `episode_sequences` supplies exhaustive
ordered ID draws without any random sampling. Sequence count must equal `paths`.
Optional `sale_credit_dates` maps an exit session date to its explicit cash-availability
date, and `bank_credit_dates` maps a request date to its external bank-credit date.
These override constant session lags. Missing dates inside the supplied calendar are
rejected; explicit dates beyond the horizon remain pending. They are supplied facts
or declared scenario assumptions, never inferred holiday rules.

Original AN1/Q dynamic resizing, finite next-open exits and missing opening/intraday
marks are not reproduced. Copied entries are refused instead of resized. The risk stop
finishes the sampled episode. Do not claim original-policy conformance or run observed
AN1/Q resampling until the existing owner qualifies and freezes an explicitly bounded
compatible or separately scoped conditional analysis. The repaired
fabricated sale-loss/dividend counterexample passes, which does not establish full
original-profile conformance. The original failed witness and pre-fix code are preserved
under `outputs/income-research-tools-20261209`.

Interview topics: dependent returns, moving-block vs IID bootstrap, selection bias,
sequence risk, settlement, withdrawal policy and Monte Carlo uncertainty.

## Verify a traced timeline

Run `python check_trace_release.py` inside the project environment. The check compares the baseline with the versioned trace tool and verifies exact cash conservation across entry, settlement, and withdrawal events.

## Reviewed public copy

The public baseline and trace entry points reject duplicate JSON keys and malformed timestamp types before computing or writing a report. Oversized integer features become validation errors. The trace copy now uses the same CLI boundary as the baseline; its dated filename describes its origin, not an unchanged historical hash. Original private study tools and their receipts remain separate and unchanged.
