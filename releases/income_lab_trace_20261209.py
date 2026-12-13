"""Offline decision tools. No network, orders, automatic data discovery or promotion."""
import argparse
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from fractions import Fraction


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(value, name, minimum=0, maximum=10**10):
    require(type(value) is int and minimum <= value <= maximum, f"Invalid integer {name}")
    return value


def finite(value, name):
    require(type(value) in (float, int), f"Invalid finite {name}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"Invalid finite {name}") from None
    require(math.isfinite(number), f"Invalid finite {name}")
    return number


def money(value, name, minimum=0, maximum=10**10):
    """Exact cents, including fractional cents. Floats are never a money input."""
    require(type(value) in (int, str, Fraction), f'Invalid exact money {name}')
    require(not isinstance(value, str) or len(value) <= 128, 'Money text bound')
    try:
        number = Fraction(value)
    except (ValueError, ZeroDivisionError):
        raise ValueError(f'Invalid exact money {name}') from None
    require(number.numerator.bit_length() <= 512 and number.denominator.bit_length() <= 512
            and minimum <= number <= maximum, f'Exact money bound {name}')
    return number


def json_exact(value):
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else f'{value.numerator}/{value.denominator}'
    raise TypeError(f'Unsupported JSON type {type(value).__name__}')


def clock(value):
    require(type(value) is str and len(value) <= 128, 'Timestamp must be bounded text')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    require(parsed.tzinfo is not None, 'Timestamp requires timezone')
    return parsed.astimezone(timezone.utc)


def provenance(data):
    require(data.get('source_kind') in ('synthetic', 'exposed_development'),
            'Only synthetic or explicitly released exposed development inputs accepted')
    require(isinstance(data.get('source_ref'), str) and data['source_ref'].strip(), 'Missing source_ref')
    require(data.get('released_for_analysis') is True, 'Explicit analysis release required')
    return dict(source_kind=data['source_kind'], source_ref=data['source_ref'],
                independent_confirmation=False, financial_authority=False)


def bounded_bytes(path):
    with Path(path).open('rb') as source:
        raw = source.read(32*1024*1024+1)
    require(len(raw) <= 32*1024*1024, 'Input exceeds 32MiB')
    return raw


def read_json_object(raw):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f'Duplicate JSON key: {key}')
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f'Nonfinite JSON constant: {value}')

    data = json.loads(raw, object_pairs_hook=unique_keys, parse_constant=reject_constant)
    require(isinstance(data, dict), 'JSON root must be an object')
    return data


def select_trades(data):
    """Expanding, label-purged logistic model, threshold fixed before evaluation."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    meta = provenance(data)
    features = data['feature_names']
    require(1 <= len(features) <= 64 and len(set(features)) == len(features)
            and all(isinstance(f, str) and f for f in features), 'Invalid feature names')
    threshold = finite(data['threshold'], 'threshold')
    require(0 < threshold < 1, 'Threshold must be between zero and one')
    embargo = integer(data.get('embargo_seconds', 0), 'embargo', maximum=365*86400)
    minimum = integer(data.get('min_train_rows', 30), 'min_train_rows', 10)
    rows = data['trades']
    require(1 <= len(rows) <= 100000, 'Trade count bound')
    require(len({r['id'] for r in rows}) == len(rows), 'Duplicate trade ID')
    parsed = []
    for r in rows:
        entry, exit_, available, known = map(clock, (r['entry_at'], r['exit_at'],
                                                     r['features_available_at'], r['outcome_known_at']))
        require(available <= entry <= exit_ <= known, 'Future feature or invalid outcome clock')
        require(set(r['features']) == set(features), 'Feature schema mismatch')
        x = [finite(r['features'][f], f) for f in features]
        pnl = money(r['net_pnl_cents'], 'net_pnl_cents', -10**10)
        require(r.get('costs_included') is True, 'Net trade outcomes must include modeled costs')
        parsed.append((entry, known, x, pnl, r['id']))
    require(all(a[0] <= b[0] for a, b in zip(parsed, parsed[1:])), 'Trades must be ordered')
    windows = [(clock(w['start']), clock(w['end'])) for w in data['test_windows']]
    require(1 <= len(windows) <= 20, 'Test window count bound')
    require(all(a < b for a, b in windows) and all(a[1] <= b[0] for a, b in zip(windows, windows[1:])),
            'Test windows overlap or are unordered')
    folds, decisions = [], []
    with threadpool_limits(limits=1):
        for start, end in windows:
            cutoff = start - timedelta(seconds=embargo)
            train = [r for r in parsed if r[0] < cutoff and r[1] < cutoff]
            test = [r for r in parsed if start <= r[0] < end]
            require(len(train) >= minimum and test, 'Insufficient training or empty test window')
            y = [int(r[3] > 0) for r in train]
            require(len(set(y)) == 2, 'Training needs both profitable and nonprofitable outcomes')
            model = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, solver='lbfgs',
                                                                       max_iter=1000, random_state=0))
            model.fit([r[2] for r in train], y)
            require(model[-1].n_iter_[0] < 1000, 'Model failed to converge')
            probabilities = model.predict_proba([r[2] for r in test])[:, 1]
            labels = np.array([r[3] > 0 for r in test], dtype=float)
            prior = sum(y) / len(y)
            folds.append(dict(start=start.isoformat(), end=end.isoformat(), train_count=len(train),
                              train_outcomes_before=cutoff.isoformat(), test_count=len(test),
                              brier=float(np.mean((probabilities-labels)**2)),
                              constant_prior_brier=float(np.mean((prior-labels)**2)),
                              intercept=float(model[-1].intercept_[0]),
                              training_feature_means=dict(zip(features, model[0].mean_.tolist())),
                              training_feature_scales=dict(zip(features, model[0].scale_.tolist())),
                              coefficients=dict(zip(features, model[-1].coef_[0].tolist()))))
            decisions.extend(dict(id=r[4], entry_at=r[0].isoformat(), probability=float(p),
                                  selected=bool(p >= threshold), net_pnl_cents=r[3])
                             for r, p in zip(test, probabilities))
    return dict(**meta, engine='purged_walk_forward_logistic', threshold=threshold, folds=folds,
                decisions=decisions, completed_test_opportunities=len(decisions),
                selected_count=sum(r['selected'] for r in decisions),
                selected_opportunity_net_cents=sum(r['net_pnl_cents'] for r in decisions if r['selected']),
                all_opportunity_net_cents=sum(r['net_pnl_cents'] for r in decisions),
                account_net_cents=None, drawdown_cents=None, withdrawals_cents=None,
                limits=['Opportunity sums do not establish account returns. Replay selected trades in the existing cash ledger.',
                        'Caller feature values/provenance are not independently authenticated.',
                        'Fixed model and threshold, no hyperparameter search. Exposed development only.'])


def allocate(data):
    """Integer units plus binary activation fees, rechecked using exact integers."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    meta = provenance(data)
    a = data['account']
    cash, floor, cap, deployed, risk, current_risk = [integer(a[k], k) for k in
        ('settled_cash_cents', 'cash_floor_cents', 'deployment_cap_cents', 'existing_deployed_cents',
         'loss_budget_cents', 'existing_risk_cents')]
    unsettled = integer(a['unsettled_cash_cents'], 'unsettled_cash_cents')  # Never available to buy.
    marked = integer(a['existing_marked_value_cents'], 'existing_marked_value_cents')
    equity = integer(a['equity_cents'], 'equity_cents')
    require(cash+unsettled+marked == equity, 'Account snapshot does not reconcile')
    require(cash >= floor and deployed <= cap and current_risk <= risk, 'Existing account violates limits')
    rows = data['candidates']
    require(1 <= len(rows) <= 100 and len({r['id'] for r in rows}) == len(rows), 'Invalid candidates')
    n = len(rows)
    for r in rows:
        integer(r['price_cents'], 'price', 1)
        integer(r['max_units'], 'max_units', 1, 100000)
        for k in ('entry_fee_per_unit_cents', 'fixed_entry_fee_cents', 'fixed_roundtrip_fee_cents',
                  'loss_per_unit_cents'):
            integer(r[k], k)
        integer(r['unit_net_gain_before_fixed_fee_cents'], 'unit_net_gain', -10**10)
        require(r['fixed_roundtrip_fee_cents'] >= r['fixed_entry_fee_cents'], 'Roundtrip fee below entry fee')
        require(isinstance(r['group'], str) and r['group'], 'Missing exposure group')
    cash_vector = [r['price_cents']+r['entry_fee_per_unit_cents'] for r in rows] + [r['fixed_entry_fee_cents'] for r in rows]
    loss_vector = [r['loss_per_unit_cents'] for r in rows] + [r['fixed_roundtrip_fee_cents'] for r in rows]
    objective = [r['unit_net_gain_before_fixed_fee_cents'] for r in rows] + [-r['fixed_roundtrip_fee_cents'] for r in rows]
    constraints = [cash_vector, cash_vector, loss_vector]
    upper = [cash-floor, cap-deployed, risk-current_risk]
    # x <= max_units*y and y <= x make fees apply exactly when an order is used.
    for i, r in enumerate(rows):
        v = [0] * (2*n); v[i] = 1; v[n+i] = -r['max_units']
        constraints.append(v); upper.append(0)
        v = [0] * (2*n); v[i] = -1; v[n+i] = 1
        constraints.append(v); upper.append(0)
    for group, limit in data.get('group_remaining_caps_cents', {}).items():
        integer(limit, 'group remaining cap')
        constraints.append([v if rows[i % n]['group'] == group else 0 for i, v in enumerate(cash_vector)])
        upper.append(limit)
    result = milp(-np.array(objective, dtype=float), integrality=np.ones(2*n),
                  bounds=Bounds(np.zeros(2*n), [r['max_units'] for r in rows] + [1]*n),
                  constraints=LinearConstraint(np.array(constraints, dtype=float), -np.inf, upper),
                  options={'time_limit': 10.0, 'mip_rel_gap': 0.0})
    require(result.success and result.x is not None, 'No certified optimal allocation within solver limits')
    require(all(abs(v-round(v)) < 1e-5 for v in result.x), 'Noninteger solver result')
    units = [int(round(v)) for v in result.x]
    require(all(sum(x*y for x, y in zip(v, units)) <= u for v, u in zip(constraints, upper)),
            'Exact-integer constraint recheck failed')
    require(all(0 <= units[i] <= r['max_units'] and units[n+i] == int(units[i] > 0)
                for i, r in enumerate(rows)), 'Exact unit bound recheck failed')
    spent = sum(x*y for x, y in zip(cash_vector, units))
    return dict(**meta, engine='whole_unit_mixed_integer_allocation',
                orders=[dict(id=r['id'], units=units[i]) for i, r in enumerate(rows) if units[i]],
                reserved_entry_cash_cents=spent, remaining_settled_cash_cents=cash-spent,
                ignored_unsettled_cash_cents=a['unsettled_cash_cents'],
                resulting_deployed_cents=deployed+spent,
                modeled_loss_budget_used_cents=current_risk+sum(x*y for x, y in zip(loss_vector, units)),
                assumed_net_gain_cents=sum(x*y for x, y in zip(objective, units)),
                limits=['Planning only. Expected gains and loss budgets are caller assumptions, not measured alpha.',
                        'No execution, covariance inference or future settlement prediction.',
                        'Group caps are remaining capacity after existing holdings. No borrowing or fractional units.'])


def sustain(data):
    """Moving-block bootstrap of fixed-dollar flat-to-flat, daily-marked episodes."""
    import numpy as np
    data = deepcopy(data)  # Normalize exact money without mutating the frozen caller's input.
    meta = provenance(data)
    c = data['config']
    allowed_config = set(('starting_cash_cents cash_floor_cents deployment_cap_cents drawdown_limit_cents '
        'withdrawal_cents withdrawal_fee_cents months sessions_per_month bank_delay_sessions paths seed '
        'block_episodes extra_trade_cost_cents minimum_ticket_cents retained_principal_cents '
        'eligible_gain_basis profile session_dates payout_dates risk_drawdown_basis halt_on_equal '
        'entry_dates max_entry_attempts sale_credit_dates bank_credit_dates trace_paths').split())
    require(not (set(c)-allowed_config), 'Unsupported account profile fields: '+str(sorted(set(c)-allowed_config)))
    profile = c.get('profile', 'generic_fixed_episode_v2')
    require(profile in ('generic_fixed_episode_v2', 'conditional_recorded_cash_close_marks_v1'),
            'Unsupported original account profile; generic episode model only')
    basis = c['eligible_gain_basis']
    require(basis in ('NET_EPISODE_CASH_GAIN', 'SIGNED_SETTLED_SALE_ONLY_EXCLUDING_DISTRIBUTIONS'),
            'Unsupported eligible gain basis')
    start, floor, cap, dd_limit, payout, fee = [money(c[k], k) for k in
        ('starting_cash_cents', 'cash_floor_cents', 'deployment_cap_cents', 'drawdown_limit_cents',
         'withdrawal_cents', 'withdrawal_fee_cents')]
    require(start >= floor and 0 < cap <= start-floor and payout > 0, 'Invalid account')
    minimum_ticket = money(c.get('minimum_ticket_cents', 0), 'minimum ticket', 0, cap)
    retained_principal = money(c.get('retained_principal_cents', start), 'retained principal', floor)
    months = integer(c['months'], 'months', 1, 60)
    sessions = integer(c['sessions_per_month'], 'sessions_per_month', 1, 31)
    bank_delay = integer(c['bank_delay_sessions'], 'bank_delay', 0, 63)
    extra_cost = money(c.get('extra_trade_cost_cents', 0), 'extra_trade_cost', 0, cap)
    paths = integer(c['paths'], 'paths', 1, 10000)
    trace_paths = c.get('trace_paths', [])
    require(isinstance(trace_paths, list) and len(trace_paths) <= 64 and
            len(set(trace_paths)) == len(trace_paths) and
            all(type(i) is int and 0 <= i < paths for i in trace_paths), 'Invalid trace path selection')
    integer(c['seed'], 'seed', 0, 2**32-1)
    horizon = months*sessions
    calendar = c.get('session_dates')
    if calendar is not None:
        require(1 <= len(calendar) <= 1860 and all(type(d) is str for d in calendar), 'Calendar bound/type')
        dates = [date.fromisoformat(d) for d in calendar]
        require(all(a < b for a, b in zip(dates, dates[1:])), 'Calendar must be unique and ordered')
        payout_dates = c['payout_dates']
        require(len(payout_dates) == months and len(set(payout_dates)) == months and
                set(payout_dates) <= set(calendar), 'Explicit payout date denominator mismatch')
        horizon = len(calendar)
        payout_days = {i for i, d in enumerate(calendar) if d in payout_dates}
    else:
        require('payout_dates' not in c, 'Payout dates require explicit sessions')
        payout_days = set(range(sessions-1, horizon, sessions))
    if 'entry_dates' in c:
        require(calendar is not None, 'Entry slots require explicit session dates')
        require(len(c['entry_dates']) == len(set(c['entry_dates'])) and
                set(c['entry_dates']) <= set(calendar), 'Invalid explicit entry slots')
        entry_days = {i for i, d in enumerate(calendar) if d in c['entry_dates']}
    else:
        entry_days = set(range(horizon))
    max_attempts = integer(c.get('max_entry_attempts', horizon), 'max entry attempts', 1, 1860)
    def resolve_credit_day(mapping_name, day, fallback_lag):
        mapping = c.get(mapping_name)
        if mapping is None:
            return day+fallback_lag
        require(calendar is not None and isinstance(mapping, dict) and len(mapping) <= 1860,
                'Credit date map requires explicit calendar')
        require(calendar[day] in mapping, f'Missing explicit {mapping_name} for {calendar[day]}')
        target = mapping[calendar[day]]
        require(date.fromisoformat(target) >= date.fromisoformat(calendar[day]), 'Credit precedes source cash event')
        if target in calendar:
            return calendar.index(target)
        require(date.fromisoformat(target) > date.fromisoformat(calendar[-1]), 'Credit date missing inside calendar')
        return horizon+1  # Explicit credit beyond this horizon remains pending.
    risk_basis = c.get('risk_drawdown_basis', 'ACCOUNT_EQUITY')
    require(risk_basis in ('ACCOUNT_EQUITY', 'WEALTH_PAID_INCLUSIVE'), 'Unsupported risk basis')
    require(type(c.get('halt_on_equal', False)) is bool, 'Invalid risk comparison')
    halt_equal = c.get('halt_on_equal', False)
    require(paths*horizon <= 5000000, 'Simulation work bound exceeded')
    episodes = data['episodes']
    require(1 <= len(episodes) <= 100000 and len({e['id'] for e in episodes}) == len(episodes), 'Invalid episodes')
    block = integer(c['block_episodes'], 'block_episodes', 1, len(episodes))
    sequences = data.get('episode_sequences')
    if sequences is not None:
        identities = {e['id']: i for i, e in enumerate(episodes)}
        require(len(sequences) == paths and all(isinstance(s, list) and 1 <= len(s) <= max_attempts
                and all(name in identities for name in s) for s in sequences), 'Invalid explicit episode sequences')
        sequences = [[identities[name] for name in s] for s in sequences]
    previous_exit = None
    for e in episodes:
        allowed_episode = set(('id entry_at exit_at capital_cents mark_pnl_cents settlement_lag_sessions '
                               'costs_included eligible_sale_gain_cents distribution_entitlements_cents '
                               'distribution_events entry_reserve_cents').split())
        require(not (set(e)-allowed_episode), 'Unsupported episode fields: '+str(sorted(set(e)-allowed_episode)))
        require(e.get('costs_included') is True, 'Episode marks must include modeled trade costs')
        capital = money(e['capital_cents'], 'episode capital', 1, cap)
        e['capital_cents'] = capital
        e['entry_reserve_cents'] = money(e.get('entry_reserve_cents', capital), 'entry reserve', capital, cap)
        require(capital >= minimum_ticket, 'Episode below minimum ticket')
        require(1 <= len(e['mark_pnl_cents']) <= 1260, 'Missing daily episode marks')
        e['mark_pnl_cents'] = [money(mark, 'marked pnl', -capital) for mark in e['mark_pnl_cents']]
        integer(e['settlement_lag_sessions'], 'settlement lag', 0, 63)
        if basis == 'SIGNED_SETTLED_SALE_ONLY_EXCLUDING_DISTRIBUTIONS':
            sale_gain = money(e['eligible_sale_gain_cents'], 'eligible sale gain', -10**10)
            distributions = money(e['distribution_entitlements_cents'], 'distribution total')
            e['eligible_sale_gain_cents'], e['distribution_entitlements_cents'] = sale_gain, distributions
            events = e['distribution_events']
            require(sale_gain+distributions == e['mark_pnl_cents'][-1], 'Sale/distribution identity mismatch')
            total = 0
            for event in events:
                require(set(event) == {'amount_cents', 'entitlement_mark_offset', 'cash_credit_mark_offset',
                                       'eligible_sale_gain_cents'}, 'Unsupported distribution event')
                event['amount_cents'] = money(event['amount_cents'], 'distribution cash')
                total += event['amount_cents']
                entitled = integer(event['entitlement_mark_offset'], 'entitlement offset', 0, len(e['mark_pnl_cents'])-1)
                credit = integer(event['cash_credit_mark_offset'], 'distribution cash offset', 0, 1323)
                require(credit >= entitled, 'Distribution credit precedes entitlement')
                require(type(event['eligible_sale_gain_cents']) is int and
                        event['eligible_sale_gain_cents'] == 0, 'Distribution is not eligible sale gain')
            require(total == distributions, 'Missing or double-counted distribution credits')
        else:
            require(not ({'eligible_sale_gain_cents', 'distribution_entitlements_cents', 'distribution_events'} & set(e)),
                    'Explicit sale/distribution fields require SALE_ONLY gain basis')
        entry, exit_ = clock(e['entry_at']), clock(e['exit_at'])
        require(entry <= exit_ and (previous_exit is None or previous_exit < entry),
                'Bootstrap episodes must be ordered and nonoverlapping')
        previous_exit = exit_
    rng = np.random.default_rng(c['seed']) if sequences is None else None
    outcomes = []
    event_ledgers = {}
    # ponytail: sequential fixed-dollar episodes; concurrent sleeves require joint ledger paths.
    for path_index in range(paths):
        events = []
        def emit(kind, **facts):
            if path_index in trace_paths:
                events.append(dict(kind=kind, model_session_index=day,
                    model_session_date=calendar[day] if calendar is not None else None, **facts))
        cash, equity, peak, wealth_peak = start, start, start, start
        max_dd = wealth_dd = paid = paid_count = credited = credited_count = realized = 0
        stopped = False
        active = None; pending = None; deliveries = []; sampled = []; completed = rejected = cap_rejected = 0
        distributions_pending = []; distribution_cash = {}; ticket = attempts = 0
        if sequences is not None:
            sampled = list(sequences[path_index])
        attempt_limit = len(sampled) if sequences is not None else max_attempts
        for day in range(horizon):
            for amount, credit_day in deliveries:
                if credit_day == day:
                    credited += amount; credited_count += 1
                    emit('BANK_CREDIT', amount_cents=amount, total_credited_cents=credited)
            if pending is not None and pending[2] <= day:
                emit('SALE_CREDIT', proceeds_cents=pending[0], eligible_sale_gain_cents=pending[1])
                cash += pending[0]; realized += pending[1]; pending = None
            if active is None and pending is None and not stopped and day in entry_days and attempts < attempt_limit:
                attempts += 1
                if not sampled:
                    index = int(rng.integers(0, len(episodes)-block+1))
                    sampled = list(range(index, index+block))
                e = episodes[sampled.pop(0)]
                if e['entry_reserve_cents']+extra_cost <= min(cash-floor, cap):
                    ticket += 1; distribution_cash[ticket] = 0
                    cash -= e['capital_cents']+extra_cost; active = (e, 0, ticket)
                    emit('ENTRY', ticket=ticket, episode_id=e['id'], capital_cents=e['capital_cents'],
                         reserve_cents=e['entry_reserve_cents'], extra_cost_cents=extra_cost, cash_after_cents=cash)
                    for event in e.get('distribution_events', []):
                        distributions_pending.append((ticket, event['amount_cents'],
                            day+event['entitlement_mark_offset'], day+event['cash_credit_mark_offset']))
                else:
                    emit('ENTRY_REFUSED', episode_id=e['id'], reserve_plus_cost_cents=e['entry_reserve_cents']+extra_cost,
                         available_cents=cash-floor, deployment_cap_cents=cap)
                    rejected += int(e['entry_reserve_cents']+extra_cost > cash-floor)
                    cap_rejected += int(e['entry_reserve_cents']+extra_cost > cap)
            retained_distributions = []
            for owner, amount, entitlement_day, cash_day in distributions_pending:
                if entitlement_day == day:
                    emit('DISTRIBUTION_ENTITLEMENT', ticket=owner, amount_cents=amount)
                if cash_day == day:
                    cash += amount; distribution_cash[owner] += amount
                    emit('DISTRIBUTION_CREDIT', ticket=owner, amount_cents=amount, cash_after_cents=cash)
                else:
                    retained_distributions.append((owner, amount, entitlement_day, cash_day))
            distributions_pending = retained_distributions
            if active is not None:
                e, offset, owner = active
                outside_receivables = sum(amount for identity, amount, entitled, _ in distributions_pending
                                          if identity != owner and entitled <= day)
                proceeds = e['capital_cents'] + e['mark_pnl_cents'][offset]
                # Marks include entitled distributions; moving them to cash must not create wealth.
                equity = cash+proceeds-distribution_cash[owner]+outside_receivables
                if offset == len(e['mark_pnl_cents'])-1:
                    completed += 1; active = None
                    eligible = (e['eligible_sale_gain_cents'] if basis ==
                                'SIGNED_SETTLED_SALE_ONLY_EXCLUDING_DISTRIBUTIONS' else e['mark_pnl_cents'][-1])
                    sale_proceeds = proceeds-e.get('distribution_entitlements_cents', 0)
                    require(sale_proceeds >= 0, 'Negative fully funded sale proceeds')
                    pending = (sale_proceeds, eligible-extra_cost,
                               resolve_credit_day('sale_credit_dates', day, e['settlement_lag_sessions']))
                    emit('EXIT', ticket=owner, episode_id=e['id'], sale_proceeds_cents=sale_proceeds,
                         eligible_sale_gain_cents=eligible-extra_cost, usable_credit_session_index=pending[2])
                    if pending[2] == day:
                        emit('SALE_CREDIT', proceeds_cents=pending[0], eligible_sale_gain_cents=pending[1])
                        cash += pending[0]; realized += pending[1]; pending = None
                else:
                    active = (e, offset+1, owner)
            else:
                equity = cash+(pending[0] if pending else 0)+sum(
                    amount for _, amount, entitled, _ in distributions_pending if entitled <= day)
            # Drawdown is checked before a payout; finish an active episode after a breach.
            peak = max(peak, equity); wealth_peak = max(wealth_peak, equity+paid)
            max_dd = max(max_dd, peak-equity); wealth_dd = max(wealth_dd, wealth_peak-equity-paid)
            risk_dd = max_dd if risk_basis == 'ACCOUNT_EQUITY' else wealth_dd
            if risk_dd > dd_limit or (halt_equal and risk_dd == dd_limit):
                if not stopped:
                    emit('RISK_HALT_FINISH_EPISODE', drawdown_cents=risk_dd, basis=risk_basis)
                stopped = True
            if day in payout_days and not stopped:
                due = payout+fee
                if realized-paid-paid_count*fee >= due and cash-floor >= due and equity-due >= retained_principal:
                    cash -= due; equity -= due; paid += payout; paid_count += 1
                    bank_day = resolve_credit_day('bank_credit_dates', day, bank_delay)
                    emit('WITHDRAWAL_REQUEST', amount_cents=payout, fee_cents=fee,
                         bank_credit_session_index=bank_day, cash_after_cents=cash)
                    if bank_day == day:
                        credited += payout; credited_count += 1
                        emit('BANK_CREDIT', amount_cents=payout, total_credited_cents=credited)
                    else:
                        deliveries.append((payout, bank_day))
            max_dd = max(max_dd, peak-equity)
            wealth_dd = max(wealth_dd, wealth_peak-equity-paid)
            risk_dd = max_dd if risk_basis == 'ACCOUNT_EQUITY' else wealth_dd
            if risk_dd > dd_limit or (halt_equal and risk_dd == dd_limit):
                if not stopped:
                    emit('RISK_HALT_FINISH_EPISODE', drawdown_cents=risk_dd, basis=risk_basis)
                stopped = True
            require(cash >= floor, 'Simulation cash-floor invariant failed')
            sale_pending = pending[0] if pending else 0
            dividend_pending = sum(amount for _, amount, entitled, _ in distributions_pending if entitled <= day)
            emit('SESSION_MARK', cash_cents=cash, sale_pending_cents=sale_pending,
                 distribution_receivable_cents=dividend_pending,
                 position_mark_cents=equity-cash-sale_pending-dividend_pending, equity_cents=equity,
                 eligible_settled_sale_gain_cents=realized, requested_cents=paid, credited_cents=credited,
                 bank_pending_cents=paid-credited, account_drawdown_cents=max_dd,
                 wealth_drawdown_cents=wealth_dd, stopped=stopped)
        if path_index in trace_paths:
            event_ledgers[str(path_index)] = events
        outcomes.append(dict(ending_equity_cents=equity, net_including_withdrawals_cents=equity+paid-start,
                             requested_withdrawals_cents=paid, paid_months=paid_count,
                             credited_withdrawals_cents=credited, credited_payout_count=credited_count,
                             bank_pending_cents=paid-credited, account_drawdown_cents=max_dd,
                             wealth_drawdown_cents=wealth_dd, risk_stop=stopped,
                             completed_episodes=completed, rejected_for_cash=rejected,
                             rejected_for_deployment_cap=cap_rejected,
                             entry_attempts=attempts,
                             ending_unsettled_cents=pending[0] if pending else 0,
                             ending_distribution_receivables_cents=sum(amount for _, amount, entitled, _
                                 in distributions_pending if entitled <= horizon-1),
                             ending_settled_cash_cents=cash,
                             ending_open_position=active is not None))
    def summary(key):
        values = sorted(r[key] for r in outcomes)
        return {label: values[max(0, (pct*len(values)+99)//100-1)] for label, pct in
                (('p05', 5), ('median', 50), ('p95', 95))}
    return dict(**meta, engine='moving_block_episode_bootstrap', paths=paths, seed=c['seed'],
                profile=profile, exact_original_account_profile=False,
                calendar_mode='EXPLICIT_INPUT_SESSIONS' if calendar is not None else 'EQUAL_SESSION_MONTHS',
                money_representation='Exact rational USD cents; integer or numerator/denominator JSON string',
                quantile_method='Exact empirical nearest rank; no monetary float conversion',
                sequence_mode='EXPLICIT_NO_RANDOM_DRAWS' if sequences is not None else 'MOVING_BLOCK_BOOTSTRAP',
                eligible_gain_basis=basis,
                historical_episode_count=len(episodes), block_episodes=block,
                simulated_session_count=horizon,
                probability_all_months_funded=sum(r['paid_months'] == months for r in outcomes)/paths,
                probability_all_payments_credited=sum(r['credited_payout_count'] == months for r in outcomes)/paths,
                probability_ending_at_least_start=sum(r['ending_equity_cents'] >= start for r in outcomes)/paths,
                probability_drawdown_breach=sum(r['risk_stop'] for r in outcomes)/paths,
                distributions={k: summary(k) for k in ('net_including_withdrawals_cents', 'ending_equity_cents',
                    'paid_months', 'credited_withdrawals_cents', 'account_drawdown_cents', 'wealth_drawdown_cents')},
                path_results=outcomes,
                event_ledgers=event_ledgers,
                trace_scope='Model session ledger only, not original broker or missing OHLC evidence',
                config=c,
                limits=['Conditional resampling scenarios, not forecast probabilities or independent confirmation.',
                        'Fixed-dollar, sequential nonoverlapping episodes, no compounding or concurrent positions.',
                        'Calendar and session-lag credits are caller supplied or equal-session assumptions, not inferred broker settlement.',
                        'Daily marks exclude unrecorded intraday losses. Risk stop finishes current episode, no invented liquidation fill.',
                        'Original AN1/Q profile and finite next-open exits are not reproduced; close marks cannot certify missing opening/intraday risk.',
                        'Input marks must include entitlement at the exact event offset, and terminal P&L must reconcile sale plus distributions.',
                        'Missing fees, failed exits, delisted assets or missing episodes cannot be reconstructed.'])


def inspect_release(data):
    """Read only the one hashed, released schema fixture, with no financial rescore."""
    require(data.get('state') == 'ONE_RELEASED_VIEWED_DEVELOPMENT_EXPORT_IDENTIFIED_ENGINEERING_COMPATIBILITY_ONLY',
            'Unsupported release role')
    raw = bounded_bytes(data['path'])
    require(hashlib.sha256(raw).hexdigest() == data['sha256'], 'Released export hash mismatch')
    book = read_json_object(raw)
    actual = {key: len(book[key]) for key in ('daily', 'trades')}
    require(actual['daily'] == data['schema']['daily_records'] and
            actual['trades'] == data['schema']['trade_records'], 'Released row count mismatch')
    return dict(engine='released_export_schema_conformance', source_kind='exposed_development',
                financial_runs=0, independent_confirmation=False, source_ref=data['path'],
                verified_export_sha256=data['sha256'], rows=actual,
                daily_fields=sorted({k for row in book['daily'] for k in row}),
                trade_fields=sorted({k for row in book['trades'] for k in row}),
                select_ready=False, allocate_ready=False, sustain_ready=False,
                reasons=dict(select='No causal feature and label-availability table.',
                             allocate='One historical path is not a current joint account/candidate snapshot.',
                             sustain='No normalized nonoverlapping daily-marked flat-to-flat episode export.'),
                preserves='Paid-inclusive wealth, corporate actions and unsettled cash remain in original book; no inferred returns.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('select', 'allocate', 'sustain', 'inspect-release'))
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        require(not args.output.exists(), 'Output already exists; choose a new report path')
        raw = bounded_bytes(args.input)
        data = read_json_object(raw)
        result = {'select': select_trades, 'allocate': allocate, 'sustain': sustain,
                  'inspect-release': inspect_release}[args.command](data)
        result['input_sha256'] = hashlib.sha256(raw).hexdigest()
        result['code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        payload = json.dumps(result, indent=2, allow_nan=False, default=json_exact)
        with args.output.open('x', encoding='utf-8') as handle:
            handle.write(payload)
        print(json.dumps(dict(output=str(args.output.resolve()), engine=result['engine'],
                              source_kind=result['source_kind'])))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
