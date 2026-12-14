"""
Example runs for EUnixOptima.

    python run_eunixoptima.py                       # planning run on INPUT_FILE
    python run_eunixoptima.py compare               # same system as all 4 system types
    python run_eunixoptima.py rolling               # plan, then 48h/24h rolling operation

Solver: 'highs' (free: pip install highspy), 'cplex', 'gurobi', 'cbc', 'glpk'.
"""
import os
import sys

import eunixoptima as eo

INPUT_FILE = 'cover_heat+elec_iron.xlsx'     # or 'microgrid_template.xlsx'
SOLVER = 'auto'                              # best available: gurobi > cplex > highs > cbc > glpk
MIPGAP = 0.01                                # 1 % is plenty for planning studies


def single_run(input_file=INPUT_FILE, **kwargs):
    """Plan (or operate) one system and write report + figures."""
    result_name = os.path.splitext(os.path.split(input_file)[1])[0]
    result_dir = eo.prepare_result_directory('result', result_name)
    prob = eo.run_optima(input_file, opt=SOLVER, mipgap=MIPGAP, **kwargs)
    eo.report(prob, result_dir)
    eo.result_figures(result_dir, prob=prob, show=False)
    print(eo.get_kpis(prob).to_string())
    return prob


def compare_system_types(input_file='microgrid_template.xlsx', **kwargs):
    """Size the same site as standalone / grid-connected system."""
    import pandas as pd
    rows = {}
    for stype in ['grid-microgrid', 'islanded-microgrid']:
        prob = single_run(input_file, system_type=stype, **kwargs)
        _, cpro, csto = eo.get_constants(prob)
        k = eo.get_kpis(prob)['Value']
        row = {'total cost EUR/a': prob.optima_result.costs.sum()}
        row.update({f'{p} kW': v for (p, n), v in cpro['pro_cap'].items()})
        row.update({f'{s} kWh': v for (s, c, n), v in csto['sto_cap_e'].items()})
        row['unserved fraction'] = k.get(('Commodity elec', 'Unserved fraction'), 0)
        row['renewable fraction'] = k.get(('Commodity elec', 'Renewable fraction of supply'), 0)
        rows[stype] = row
    print(pd.DataFrame(rows).round(3).to_string())


def plan_then_operate(input_file='microgrid_template.xlsx', **kwargs):
    """Size the system, then run it with a 48 h / 24 h receding horizon.

    Replace `forecast` with your own forecasting (prices, load, PV) to use the
    scheduler for day-ahead / intraday trading.
    """
    plan = single_run(input_file, **kwargs)
    caps = eo.get_capacities(plan)       # or eo.read_capacities(resultfile)

    def forecast(xls_data, t_start, t_end):
        # e.g. replace xls_data['ext_import'], ['demand'], ['supim'] rows
        # t_start..t_end with forecasts available at t_start
        return xls_data

    R = eo.run_rolling_horizon(input_file, horizon=48, step=24, capacities=caps,
                                  forecast=forecast, opt=SOLVER, mipgap=MIPGAP,
                                  start=kwargs.get('start'), end=kwargs.get('end'),
                                  system_type=kwargs.get('system_type'))
    result_dir = eo.prepare_result_directory('result', 'rolling')
    eo.report(R, result_dir)
    eo.result_figures(result_dir, prob=R)
    return R


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'single'
    if what == 'compare':
        compare_system_types()
    elif what == 'rolling':
        plan_then_operate()
    else:
        single_run()
