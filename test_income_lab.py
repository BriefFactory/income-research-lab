"""Focused money and temporal-leakage checks, run with python -m unittest -v."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import itertools
import contextlib
import io
from pathlib import Path
import tempfile
from fractions import Fraction
import unittest
from unittest.mock import patch

from income_lab import allocate, main, select_trades, sustain


def meta():
    return dict(source_kind='synthetic', source_ref='deterministic engineering fixtures', released_for_analysis=True)


def selector_fixture():
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(100):
        entry = start+timedelta(days=i)
        feature = (i % 10)-4.5
        rows.append(dict(id=f't{i}', entry_at=entry.isoformat(),
                         features_available_at=(entry-timedelta(seconds=1)).isoformat(),
                         exit_at=(entry+timedelta(hours=1)).isoformat(),
                         outcome_known_at=(entry+timedelta(hours=2)).isoformat(),
                         features=dict(signal=feature), costs_included=True,
                         net_pnl_cents=1200 if feature > 0 else -1000))
    return dict(**meta(), feature_names=['signal'], threshold=.55, min_train_rows=30,
                trades=rows, embargo_seconds=86400,
                test_windows=[dict(start=(start+timedelta(days=60)).isoformat(),
                                   end=(start+timedelta(days=80)).isoformat()),
                              dict(start=(start+timedelta(days=80)).isoformat(),
                                   end=(start+timedelta(days=100)).isoformat())])


def allocation_fixture():
    def candidate(name, price, gain, units, fee=100):
        return dict(id=name, group='stocks', price_cents=price, max_units=units,
                    entry_fee_per_unit_cents=10, fixed_entry_fee_cents=50,
                    fixed_roundtrip_fee_cents=fee, loss_per_unit_cents=price//4,
                    unit_net_gain_before_fixed_fee_cents=gain)
    return dict(**meta(), account=dict(settled_cash_cents=500000, unsettled_cash_cents=0,
                existing_marked_value_cents=0, equity_cents=500000, cash_floor_cents=50000,
                deployment_cap_cents=450000, existing_deployed_cents=0,
                loss_budget_cents=150000, existing_risk_cents=0),
                candidates=[candidate('A', 100000, 5000, 5), candidate('B', 60000, 2900, 8)],
                group_remaining_caps_cents={'stocks': 400000})


def sustainability_fixture(pnl=1000):
    return dict(**meta(), config=dict(starting_cash_cents=500000, cash_floor_cents=50000,
                deployment_cap_cents=450000, drawdown_limit_cents=150000, withdrawal_cents=10000,
                withdrawal_fee_cents=100, months=12, sessions_per_month=21, bank_delay_sessions=2,
                paths=10, seed=42, block_episodes=1, extra_trade_cost_cents=0,
                eligible_gain_basis='NET_EPISODE_CASH_GAIN'),
                episodes=[dict(id='flat-episode', capital_cents=100000, mark_pnl_cents=[pnl],
                    settlement_lag_sessions=0, costs_included=True,
                    entry_at='2024-01-01T10:00:00Z', exit_at='2024-01-01T16:00:00Z')])


class TemporalTests(unittest.TestCase):
    def test_invalid_json_is_rejected_without_creating_a_report(self):
        cases = [
            ('[]', 'JSON root must be an object'),
            ('{"cash": 1, "cash": 2}', 'Duplicate JSON key'),
            ('{"nested": {"cash": 1, "cash": 2}}', 'Duplicate JSON key'),
            ('{"cash": NaN}', 'Nonfinite JSON constant'),
            ('{"cash": Infinity}', 'Nonfinite JSON constant'),
        ]
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'input.json'
            report = Path(temp) / 'report.json'
            argv = ['income_lab.py', 'select', '--input', str(source), '--output', str(report)]
            for raw, message in cases:
                with self.subTest(raw=raw):
                    source.write_text(raw, encoding='utf-8')
                    with patch('sys.argv', argv), contextlib.redirect_stderr(io.StringIO()) as errors:
                        self.assertEqual(main(), 2)
                    self.assertIn(message, errors.getvalue())
                    self.assertFalse(report.exists())

    def test_serialization_failure_does_not_leave_a_partial_report(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'input.json'
            source.write_text('{}', encoding='utf-8')
            report = Path(temp) / 'report.json'
            argv = ['income_lab.py', 'select', '--input', str(source), '--output', str(report)]
            with patch('income_lab.select_trades', return_value={'invalid': object()}):
                with patch('sys.argv', argv), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(), 2)
            self.assertFalse(report.exists())

    def test_existing_report_refused_before_any_data_read_or_fit(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp)/'report.json'
            report.write_text('original')
            argv = ['income_lab.py', 'select', '--input', str(Path(temp)/'missing.json'), '--output', str(report)]
            with patch('sys.argv', argv), contextlib.redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(main(), 2)
            self.assertIn('Output already exists', errors.getvalue())
            self.assertEqual(report.read_text(), 'original')

    def test_future_labels_do_not_change_first_fold_decisions(self):
        data = selector_fixture()
        a = select_trades(data)
        changed = deepcopy(data)
        for row in changed['trades'][60:]:
            row['net_pnl_cents'] *= -1
        b = select_trades(changed)
        self.assertEqual([r['probability'] for r in a['decisions'][:20]],
                         [r['probability'] for r in b['decisions'][:20]])
        self.assertEqual(a['completed_test_opportunities'], 40)
        self.assertIsNone(a['account_net_cents'])

    def test_purge_labels_not_available_before_cutoff(self):
        data = selector_fixture()
        for row in data['trades'][:10]:
            row['outcome_known_at'] = '2025-01-01T00:00:00Z'
        report = select_trades(data)
        self.assertEqual(report['folds'][0]['train_count'], 49)

    def test_future_features_and_missing_outcomes_rejected(self):
        data = selector_fixture()
        data['trades'][0]['features_available_at'] = '2025-01-01T00:00:00Z'
        with self.assertRaises(ValueError): select_trades(data)
        data = selector_fixture(); data['trades'][0]['net_pnl_cents'] = None
        with self.assertRaises(ValueError): select_trades(data)

    def test_overlapping_windows_and_protected_inputs_rejected(self):
        data = selector_fixture(); data['test_windows'][1] = data['test_windows'][0]
        with self.assertRaises(ValueError): select_trades(data)
        data = selector_fixture(); data['source_kind'] = 'sealed_confirmation'
        with self.assertRaises(ValueError): select_trades(data)


class AllocationTests(unittest.TestCase):
    def test_matches_exhaustive_integer_solution_with_activation_fees(self):
        data = allocation_fixture(); report = allocate(data)
        best = 0
        for x, y in itertools.product(range(6), range(9)):
            units = [x, y]
            spent = sum(q*(r['price_cents']+r['entry_fee_per_unit_cents']) + bool(q)*r['fixed_entry_fee_cents']
                        for q, r in zip(units, data['candidates']))
            loss = sum(q*r['loss_per_unit_cents'] + bool(q)*r['fixed_roundtrip_fee_cents']
                       for q, r in zip(units, data['candidates']))
            gain = sum(q*r['unit_net_gain_before_fixed_fee_cents'] - bool(q)*r['fixed_roundtrip_fee_cents']
                       for q, r in zip(units, data['candidates']))
            if spent <= 400000 and loss <= 150000:
                best = max(best, gain)
        self.assertEqual(report['assumed_net_gain_cents'], best)
        self.assertGreaterEqual(report['remaining_settled_cash_cents'], 50000)

    def test_unsettled_cash_cannot_fund_orders(self):
        data = allocation_fixture()
        data['account'].update(settled_cash_cents=50000, unsettled_cash_cents=450000)
        self.assertEqual(allocate(data)['orders'], [])

    def test_negative_objective_chooses_cash(self):
        data = allocation_fixture()
        for r in data['candidates']: r['unit_net_gain_before_fixed_fee_cents'] = -1
        self.assertEqual(allocate(data)['orders'], [])

    def test_invalid_snapshot_rejected(self):
        data = allocation_fixture(); data['account']['equity_cents'] += 1
        with self.assertRaises(ValueError): allocate(data)


class SustainabilityTests(unittest.TestCase):
    def test_fractional_cent_money_is_exact_through_quantiles_and_json(self):
        import json
        from income_lab import json_exact
        data = sustainability_fixture()
        data['config'].update(months=1,sessions_per_month=3,extra_trade_cost_cents='1/5')
        data['episodes'][0]['mark_pnl_cents'] = ['1/3']
        r = sustain(data)
        self.assertEqual(r['path_results'][0]['net_including_withdrawals_cents'],Fraction(2,5))
        self.assertEqual(r['distributions']['net_including_withdrawals_cents']['median'],Fraction(2,5))
        self.assertIn('"2/5"',json.dumps(r,default=json_exact))
        self.assertEqual(data['episodes'][0]['mark_pnl_cents'],['1/3'])

    def test_explicit_entry_slots_and_reserve_gate(self):
        data=sustainability_fixture()
        data['config'].update(months=1,session_dates=['2024-01-02','2024-01-03','2024-01-04'],
            payout_dates=['2024-01-04'],entry_dates=['2024-01-03'],max_entry_attempts=1)
        data['episodes'][0].update(entry_reserve_cents=450000)
        p=sustain(data)['path_results'][0]
        self.assertEqual(p['completed_episodes'],1)
        self.assertEqual(p['entry_attempts'],1)
        data=sustainability_fixture(-10000)
        second=deepcopy(data['episodes'][0])
        second.update(id='reserve-sensitive',entry_at='2024-01-02T10:00:00Z',
            exit_at='2024-01-02T16:00:00Z',capital_cents='42943735130848/100000000',
            entry_reserve_cents='4499999984512/10000000',mark_pnl_cents=[1000])
        data['episodes'].append(second)
        data['config'].update(months=1,sessions_per_month=2,block_episodes=2,max_entry_attempts=2)
        p=sustain(data)['path_results'][0]
        self.assertEqual(p['completed_episodes'],1)
        self.assertEqual(p['rejected_for_cash'],1)

    def test_explicit_sequences_preserve_draws_and_stop_at_three_attempts(self):
        data=sustainability_fixture(1000)
        data['config'].update(paths=2,months=1,sessions_per_month=21,max_entry_attempts=3)
        data['episode_sequences']=[['flat-episode']*3,['flat-episode']]
        r=sustain(data)
        self.assertEqual(r['sequence_mode'],'EXPLICIT_NO_RANDOM_DRAWS')
        self.assertEqual([p['completed_episodes'] for p in r['path_results']],[3,1])

    def test_stress_cost_can_refuse_fixed_ticket_without_invalidating_input(self):
        data=sustainability_fixture(1000)
        data['config'].update(months=1,sessions_per_month=1,extra_trade_cost_cents=1)
        data['episodes'][0]['entry_reserve_cents']=450000
        p=sustain(data)['path_results'][0]
        self.assertEqual(p['completed_episodes'],0)
        self.assertEqual(p['rejected_for_deployment_cap'],1)
        self.assertEqual(p['ending_equity_cents'],500000)

    def test_explicit_sale_and_bank_dates_are_used_instead_of_constant_lag(self):
        data=sustainability_fixture(20000)
        data['config'].update(months=1,session_dates=['2024-01-02','2024-01-03','2024-01-05','2024-01-08'],
            payout_dates=['2024-01-05'],entry_dates=['2024-01-02'],max_entry_attempts=1,
            sale_credit_dates={'2024-01-02':'2024-01-05'},bank_credit_dates={'2024-01-05':'2024-01-08'})
        p=sustain(data)['path_results'][0]
        self.assertEqual(p['completed_episodes'],1)
        self.assertEqual(p['ending_equity_cents'],509900)
        self.assertEqual(p['credited_payout_count'],1)
        self.assertEqual(p['ending_settled_cash_cents'],509900)

    def test_unknown_account_profile_fields_are_rejected(self):
        data = sustainability_fixture()
        data['config']['risk_exit_policy'] = 'NEXT_THREE_OPENS'
        with self.assertRaisesRegex(ValueError, 'Unsupported account profile'):
            sustain(data)

    def test_distribution_credit_cannot_precede_entitlement(self):
        data = sustainability_fixture()
        data['config']['eligible_gain_basis'] = 'SIGNED_SETTLED_SALE_ONLY_EXCLUDING_DISTRIBUTIONS'
        data['episodes'][0].update(mark_pnl_cents=[0,1000], eligible_sale_gain_cents=-1000,
            distribution_entitlements_cents=2000,
            distribution_events=[dict(amount_cents=2000, entitlement_mark_offset=1,
                                      cash_credit_mark_offset=0, eligible_sale_gain_cents=0)])
        with self.assertRaisesRegex(ValueError, 'precedes entitlement'):
            sustain(data)

    def test_distribution_after_sale_is_owned_then_credited_once_not_sale_gain(self):
        data = sustainability_fixture()
        data['config'].update(eligible_gain_basis='SIGNED_SETTLED_SALE_ONLY_EXCLUDING_DISTRIBUTIONS',
                              months=1, sessions_per_month=1)
        data['episodes'][0].update(eligible_sale_gain_cents=-10000, distribution_entitlements_cents=20000,
            mark_pnl_cents=[10000], distribution_events=[dict(amount_cents=20000,
                entitlement_mark_offset=0, cash_credit_mark_offset=2, eligible_sale_gain_cents=0)])
        p = sustain(data)['path_results'][0]
        self.assertEqual(p['ending_equity_cents'], 510000)
        self.assertEqual(p['ending_settled_cash_cents'], 490000)
        self.assertEqual(p['ending_distribution_receivables_cents'], 20000)
        self.assertEqual(p['requested_withdrawals_cents'], 0)

    def test_mid_trade_distribution_credit_conserves_wealth_and_sale_gain(self):
        data = sustainability_fixture()
        data['config'].update(eligible_gain_basis='SIGNED_SETTLED_SALE_ONLY_EXCLUDING_DISTRIBUTIONS',
                              months=1,sessions_per_month=3)
        data['episodes'][0].update(eligible_sale_gain_cents=-10000, distribution_entitlements_cents=20000,
            mark_pnl_cents=[0,20000,10000],settlement_lag_sessions=2,
            distribution_events=[dict(amount_cents=20000, entitlement_mark_offset=1,
                cash_credit_mark_offset=2, eligible_sale_gain_cents=0)])
        p = sustain(data)['path_results'][0]
        self.assertEqual(p['ending_equity_cents'],510000)
        self.assertEqual(p['ending_settled_cash_cents'],420000)
        self.assertEqual(p['ending_unsettled_cents'],90000)
        self.assertEqual(p['requested_withdrawals_cents'],0)

    def test_explicit_calendar_payout_and_wealth_drawdown_equality_halt(self):
        data = sustainability_fixture(-1000)
        data['config'].update(months=1,session_dates=['2024-01-02','2024-01-03','2024-01-05'],
            payout_dates=['2024-01-05'],risk_drawdown_basis='WEALTH_PAID_INCLUSIVE',
            halt_on_equal=True,drawdown_limit_cents=1000)
        p = sustain(data)['path_results'][0]
        self.assertEqual(p['completed_episodes'],1)
        self.assertTrue(p['risk_stop'])
        self.assertEqual(p['ending_equity_cents'],499000)

    def test_zero_gains_never_withdraw_principal(self):
        report = sustain(sustainability_fixture(0))
        for p in report['path_results']:
            self.assertEqual(p['ending_equity_cents'], 500000)
            self.assertEqual(p['requested_withdrawals_cents'], 0)

    def test_net_includes_payouts_and_bank_delay_is_not_delivery(self):
        report = sustain(sustainability_fixture())
        for p in report['path_results']:
            self.assertEqual(p['net_including_withdrawals_cents'], 252000-1200)
            self.assertEqual(p['requested_withdrawals_cents'], 120000)
            self.assertEqual(p['paid_months'], 12)
            self.assertEqual(p['credited_payout_count'], 11)
            self.assertEqual(p['bank_pending_cents'], 10000)

    def test_settlement_delays_cannot_fund_early_withdrawal(self):
        data = sustainability_fixture(20000)
        data['config'].update(months=1, sessions_per_month=1)
        data['episodes'][0]['settlement_lag_sessions'] = 2
        p = sustain(data)['path_results'][0]
        self.assertEqual(p['paid_months'], 0)
        self.assertEqual(p['ending_unsettled_cents'], 120000)

    def test_cost_stress_is_charged_and_risk_stop_preserves_loss(self):
        data = sustainability_fixture(1000)
        data['config'].update(extra_trade_cost_cents=1100)
        p = sustain(data)['path_results'][0]
        self.assertEqual(p['net_including_withdrawals_cents'], -25200)
        self.assertEqual(p['paid_months'], 0)
        data = sustainability_fixture(-100000)
        p = sustain(data)['path_results'][0]
        self.assertTrue(p['risk_stop'])
        self.assertEqual(p['completed_episodes'], 2)
        self.assertEqual(p['ending_equity_cents'], 300000)

    def test_open_position_marks_and_reproducibility(self):
        data = sustainability_fixture()
        data['config'].update(months=1, sessions_per_month=1)
        data['episodes'][0]['mark_pnl_cents'] = [-500, 2000]
        a = sustain(data); b = sustain(data)
        self.assertEqual(a, b)
        self.assertEqual(a['path_results'][0]['ending_equity_cents'], 499500)
        self.assertTrue(a['path_results'][0]['ending_open_position'])

    def test_overlapping_episode_panel_is_not_silently_serialized(self):
        data = sustainability_fixture()
        row = deepcopy(data['episodes'][0]); row['id'] = 'overlap'
        data['episodes'].append(row)
        with self.assertRaises(ValueError): sustain(data)

    def test_blocks_preserve_dependence_in_alternating_episode_fixture(self):
        data = sustainability_fixture(1000)
        second = deepcopy(data['episodes'][0])
        second.update(id='loss', entry_at='2024-01-02T10:00:00Z', exit_at='2024-01-02T16:00:00Z',
                      mark_pnl_cents=[-1000])
        data['episodes'].append(second)
        data['config'].update(paths=100, months=2, withdrawal_cents=100000, block_episodes=2)
        block = sustain(data)
        self.assertEqual({r['net_including_withdrawals_cents'] for r in block['path_results']}, {0})
        data['config']['block_episodes'] = 1
        iid = sustain(data)
        self.assertGreater(len({r['net_including_withdrawals_cents'] for r in iid['path_results']}), 1)


class BoundaryReview(unittest.TestCase):
    def test_malformed_clocks_and_overflow_are_validation_errors(self):
        import income_lab as tool
        for value in (None, 42, {}, []):
            with self.subTest(value=value), self.assertRaises(ValueError):
                tool.clock(value)
        with self.assertRaises(ValueError):
            tool.finite(10**400, "feature")


class TraceBoundaryReview(unittest.TestCase):
    def test_trace_cli_refuses_duplicate_keys_before_output(self):
        import subprocess,sys
        root=Path(__file__).resolve().parent
        for entry in (root/"income_lab.py",root/"releases/income_lab_trace_20261209.py"):
            with self.subTest(entry=entry.name), tempfile.TemporaryDirectory() as tmp:
                source=Path(tmp)/"input.json";output=Path(tmp)/"output.json"
                source.write_text('{"source_kind":"synthetic","source_kind":"exposed_development"}')
                result=subprocess.run([sys.executable,"-B",str(entry),"sustain","--input",str(source),"--output",str(output)],capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,2)
                self.assertIn("Duplicate JSON key",result.stderr)
                self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()

