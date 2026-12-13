"""One changed-risk check: exact event cash ledger and unchanged numerical model."""
from copy import deepcopy
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
from test_income_lab import sustainability_fixture
import income_lab as baseline

def main():
    path=Path(__file__).resolve().parent/'releases/income_lab_trace_20261209.py'
    spec=importlib.util.spec_from_file_location('income_trace',path)
    tool=importlib.util.module_from_spec(spec); spec.loader.exec_module(tool)
    data=sustainability_fixture()
    data['config'].update(months=1,sessions_per_month=3,paths=1,
                         eligible_gain_basis='SIGNED_SETTLED_SALE_ONLY_EXCLUDING_DISTRIBUTIONS')
    data['episodes'][0].update(mark_pnl_cents=[0,20000,10000],eligible_sale_gain_cents=-10000,
        distribution_entitlements_cents=20000,settlement_lag_sessions=2,
        distribution_events=[dict(amount_cents=20000,entitlement_mark_offset=1,cash_credit_mark_offset=2,
                                 eligible_sale_gain_cents=0)])
    original=baseline.sustain(data)
    data['config']['trace_paths']=[0]
    traced=tool.sustain(data)
    assert original['path_results']==traced['path_results']
    ledger=traced['event_ledgers']['0']
    assert len([e for e in ledger if e['kind']=='ENTRY'])==1
    assert len([e for e in ledger if e['kind']=='EXIT'])==1
    assert len([e for e in ledger if e['kind']=='DISTRIBUTION_CREDIT'])==1
    assert not any(e['kind']=='WITHDRAWAL_REQUEST' for e in ledger)
    for e in ledger:
        if e['kind']=='SESSION_MARK':
            assert e['cash_cents']+e['sale_pending_cents']+e['distribution_receivable_cents']+e['position_mark_cents']==e['equity_cents']
    rational=sustainability_fixture()
    rational['config'].update(paths=1,months=1,sessions_per_month=3,trace_paths=[0])
    rational['episodes'][0]['mark_pnl_cents']=['1/3']
    exact=tool.sustain(rational)
    assert exact['path_results'][0]['net_including_withdrawals_cents']==1
    assert exact['event_ledgers']['0'][-1]['equity_cents']==500001
    json.dumps(exact,default=tool.json_exact)
    print(json.dumps(dict(state='PASS_EXACT_TRACE_CONSERVATION_AND_NUMERICAL_PARITY',observed_scenarios=0)))

if __name__=='__main__':
    main()
