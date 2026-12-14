"""
EUnixOptima - optimisation of local energy systems: households and microgrids
=============================================================================

Derived from the open-source model "ficus" (TUM, github.com/yabata/ficus);
keep its licence and copyright notice when redistributing.

A (mixed-integer) linear optimisation model, written in Pyomo, that covers

* standalone (off-grid) households
* grid-connected households (prosumers)
* islanded microgrids
* grid-connected microgrids (including grid outages / islanding events)

and can be used in two ways:

* **planning**  - optimal sizing (capacity expansion) plus dispatch over a
                  representative period or a full year
* **operation** - dispatch only, with capacities fixed (from the input file or
                  from a previous planning run), either over the whole horizon
                  or as a receding-horizon (rolling / MPC) scheduler for
                  day-ahead or intraday trading - see ``run_rolling_horizon``.

The model reads the original ficus input workbooks unchanged.
All new features are switched on through OPTIONAL sheets/columns:

    System            key/value sheet: system-type, grid-connected, mode, ...
    Reliability       per commodity: value of lost load, max. unserved
                      fraction, dump cost, operating-reserve requirements
    Grid-Availability timeseries 0..1 per external commodity (outages,
                      curtailment of the grid connection)
    MIP-Equations     extra optional row "Grid In-Out" (no simultaneous
                      import/export)
    Process           extra optional columns "min-up-time", "min-down-time" (h)

See README.md for the full input reference.
"""

import math
import os
import time
import warnings
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import pyomo.environ as pyen
from pyomo.opt import SolverManagerFactory, check_optimal_termination

INF = float('inf')

############################################################################
# CONSTANTS / DEFAULTS
############################################################################

SYSTEM_TYPES = {
    'standalone-household': {'grid-connected': False},
    'grid-household': {'grid-connected': True},
    'islanded-microgrid': {'grid-connected': False},
    'grid-microgrid': {'grid-connected': True},
    'custom': {},
}

DEFAULT_SYSTEM = {
    'system-type': 'custom',
    'grid-connected': None,       # None = use Ext-Commodities limits as given
    'grid-commodity': 'elec',     # comma separated list allowed
    'mode': 'planning',           # planning | operation
    'project-lifetime': 20,       # years, for NPC
    'discount-rate': 0.05,        # for NPC
    'voll-default': 10.0,         # EUR/kWh, used for off-grid systems if no
                                  # Reliability row is given for the grid
                                  # commodity
    'terminal-soc': 'cyclic',     # cyclic | min | free | value
}

PRO_DEFAULTS = {
    'class': None, 'cost-inv': 0.0, 'cost-fix': 0.0, 'cost-var': 0.0,
    'cap-installed': 0.0, 'cap-new-min': 0.0, 'cap-new-max': 0.0,
    'partload-min': 0.0, 'start-up-energy': 0.0, 'initial-power': 0.0,
    'depreciation': 20.0, 'wacc': 0.05,
    'min-up-time': 0.0, 'min-down-time': 0.0,
}

STO_DEFAULTS = {
    'cost-inv-p': 0.0, 'cost-inv-e': 0.0, 'cost-fix-p': 0.0, 'cost-fix-e': 0.0,
    'cost-var': 0.0, 'cap-installed-p': 0.0, 'cap-new-min-p': 0.0,
    'cap-new-max-p': 0.0, 'cap-installed-e': 0.0, 'cap-new-min-e': 0.0,
    'cap-new-max-e': 0.0, 'max-p-e-ratio': INF, 'eff-in': 1.0, 'eff-out': 1.0,
    'self-discharge': 0.0, 'cycles-max': INF, 'lifetime': 20.0, 'DOD': 1.0,
    'initial-soc': 0.0, 'depreciation': 20.0, 'wacc': 0.05,
}

EXT_DEFAULTS = {
    'demand-rate': 0.0, 'time-interval-demand-rate': None, 'p-max-initial': 0.0,
    'import-max': INF, 'export-max': INF, 'operating-hours-min': 0.0,
}

REL_DEFAULTS = {
    'voll': INF, 'max-unserved-fraction': INF, 'dump-cost': INF,
    'reserve-load': 0.0, 'reserve-supim': 0.0, 'reserve-penalty': None,
}

BASE_COST_TYPES = ['Import', 'Export', 'Demand charges', 'Invest', 'Fix costs',
                   'Var costs', 'Process fee', 'Pro subsidy']


############################################################################
# RUN FUNCTIONS
############################################################################

def run_optima(input_file, opt='highs', Threads=2, neos=False, tee=True,
              mipgap=None, timelimit=None, **kwargs):
    """Read input data, create the model, solve it.

    Args:
        input_file: path of the input workbook (or dict from read_xlsdata)
        opt: solver name ('highs', 'cplex', 'gurobi', 'cbc', 'glpk', ...)
        Threads: number of solver threads (where supported)
        neos: solve on the NEOS server
        tee: print solver log
        mipgap: relative MIP gap (e.g. 0.01)
        timelimit: solver time limit in seconds
        **kwargs: passed to prepare_modeldata, e.g. start=, end=,
            system_type=, mode=, grid_connected=, capacities=

    Returns:
        prob: solved Pyomo model. ``prob.optima_result`` holds a OptimaResult
        with all results (used by report/result_figures).
    """
    t0 = time.time()
    print('Reading Data...')
    xls_data = read_xlsdata(input_file) if not isinstance(input_file, dict) else input_file
    print(f'Data Read. Time: {time.time() - t0:.1f} s')

    t = time.time()
    print('Preparing Data...')
    data = prepare_modeldata(xls_data, **kwargs)
    print(f'Data Prepared ({len(data["T"])} timesteps, system type '
          f'"{data["system"]["system-type"]}", mode "{data["system"]["mode"]}"). '
          f'Time: {time.time() - t:.1f} s')

    t = time.time()
    print('Defining Model...')
    prob = create_model(data)
    print(f'Model Defined. Time: {time.time() - t:.1f} s')

    t = time.time()
    print('Solving Model...')
    solve_model(prob, opt=opt, threads=Threads, neos=neos, tee=tee,
                mipgap=mipgap, timelimit=timelimit)
    print(f'Model Solved. Time: {time.time() - t:.1f} s')

    prob.optima_result = extract_results(prob)
    print(f'Total cost: {prob.optima_result.costs.sum():,.0f} EUR/a')
    print(f'Total Time: {time.time() - t0:.1f} s\n')
    return prob


def run_from_excel(input_file, opt):
    """Run model directly from Excel with macro."""
    result_name = os.path.splitext(os.path.split(input_file)[1])[0]
    result_folder = os.path.join(os.path.split(input_file)[0], 'result')
    result_dir = prepare_result_directory(result_folder, result_name)

    neos = 'neos' in opt
    if neos:
        opt = 'cbc' if 'cbc' in opt else ('mosek' if 'mosek' in opt else opt)

    prob = run_optima(input_file, opt=opt, neos=neos)
    report(prob, result_dir)
    result_figures(result_dir, prob=prob, show=True)
    input("Press Enter to close figures and cmd window...\n")


def run_rolling_horizon(input_file, horizon=48, step=24, capacities=None,
                        forecast=None, start=None, end=None, opt='highs',
                        system_type=None, grid_connected=None, tee=False,
                        mipgap=None, timelimit=None, verbose=True):
    """Receding-horizon (MPC) operation, e.g. for day-ahead / intraday trading.

    In every iteration a window of ``horizon`` hours is optimised with fixed
    capacities; the first ``step`` hours are committed, the state (storage
    content, unit on/off, peak demand so far) is carried to the next window.
    The value of energy left in storage at the window end is credited with the
    mean import price of the window (terminal value) so the optimiser does not
    empty the storage at every window boundary.

    Args:
        input_file: workbook path or dict from read_xlsdata
        horizon: optimisation window length in hours
        step: committed hours per iteration (<= horizon)
        capacities: fixed capacities, e.g. get_capacities(planning_prob) or
            read_capacities(resultfile). None = installed capacities of input.
        forecast: optional callable ``forecast(xls_data, t_start, t_end)``
            returning a (modified copy of) xls_data whose timeseries contain
            the forecasts available at t_start (prices, demand, SupIm). The
            committed schedule is optimised on these forecasts.
        start, end: timestep range (defaults from Time-Settings)

    Returns:
        OptimaResult with the committed schedule over the full range and the
        realised costs (evaluated on the ORIGINAL input data).
    """
    X = read_xlsdata(input_file) if not isinstance(input_file, dict) else input_file
    common = dict(mode='operation', capacities=capacities,
                  system_type=system_type, grid_connected=grid_connected)
    D_full = prepare_modeldata(X, start=start, end=end, terminal='free', **common)
    tb = D_full['tb']
    H = max(1, int(round(horizon * 3600 / tb)))
    S = max(1, min(H, int(round(step * 3600 / tb))))
    st, en = D_full['start'], D_full['end']

    merged = defaultdict(dict)
    duals = {}
    state = None
    caps = None
    t = st
    it = 0
    t_start = time.time()
    while t <= en:
        w_end = min(t + H - 1, en)
        c_end = min(t + S - 1, en)
        Xw = forecast(X, t, w_end) if forecast is not None else X
        D = prepare_modeldata(Xw, start=t, end=w_end, initial_state=state,
                              terminal='value', **common)
        m = create_model(D)
        solve_model(m, opt=opt, tee=tee, mipgap=mipgap, timelimit=timelimit)
        R = extract_results(m)
        if forecast is not None:
            # planned (nominated) grid position from the forecast run
            for name in ('ext_in', 'ext_out'):
                for k, v in R.sched[name].items():
                    if t <= k[-1] <= c_end:
                        merged[name + '_plan'][k] = v
            # realisation on ACTUAL data: unit commitment from the forecast
            # run is kept, storage/flexible units/grid are re-dispatched
            st_real = dict(state or {})
            st_real['fix_run'] = {k: v for k, v in R.sched['run'].items()
                                  if t <= k[-1] <= c_end}
            st_real['terminal_value'] = D['terminal_value']
            Dr = prepare_modeldata(X, start=t, end=c_end, initial_state=st_real,
                                   terminal='value', **common)
            mr = create_model(Dr)
            solve_model(mr, opt=opt, tee=tee, mipgap=mipgap, timelimit=timelimit)
            R = extract_results(mr)
        caps = R.caps
        for name, values in R.sched.items():
            for k, v in values.items():
                if st <= k[-1] <= c_end and k[-1] >= t:
                    merged[name][k] = v
                elif name in ('sto_e', 'run') and k[-1] == t - 1 and it == 0:
                    merged[name][k] = v          # initial state
        for k, v in R.duals.items():
            if t <= k[-1] <= c_end:
                duals[k] = v
        state = _state_at(R, c_end, state)
        it += 1
        if verbose:
            print(f'  window {it}: t={t}..{w_end}, committed {t}..{c_end}, '
                  f'window objective {pyen.value(m.obj):,.0f}')
        t = c_end + 1

    R_full = OptimaResult(D_full, caps, dict(merged), None, duals,
                         status='rolling-horizon')
    R_full.costs = evaluate_costs(D_full, R_full)
    if verbose:
        print(f'Rolling horizon finished: {it} windows in '
              f'{time.time() - t_start:.1f} s; realised cost '
              f'{R_full.costs.sum():,.0f} EUR/a')
    return R_full


############################################################################
# SOLVER
############################################################################

SOLVER_ALIASES = {
    'highs': ['appsi_highs', 'highs'],
    'cplex': ['cplex', 'cplex_direct', 'cplex_persistent', 'appsi_cplex'],
    'gurobi': ['gurobi', 'gurobi_direct', 'gurobi_persistent', 'appsi_gurobi'],
    'cbc': ['cbc', 'appsi_cbc'],
    'glpk': ['glpk'],
}
SOLVER_PREFERENCE = ['gurobi', 'cplex', 'highs', 'cbc', 'glpk']


def _try_solver(opt):
    for name in SOLVER_ALIASES.get(opt, [opt]):
        try:
            solver = pyen.SolverFactory(name)
            if solver is not None and solver.available(exception_flag=False):
                return name, solver
        except Exception:
            continue
    return None


def available_solvers():
    """List the solvers Pyomo can use on this machine."""
    out = []
    for opt in SOLVER_PREFERENCE:
        found = _try_solver(opt)
        if found:
            out.append(f'{opt} (via {found[0]})')
    return out


def _get_solver(opt):
    """Return (name, solver). opt='auto' picks the best available solver;
    if the requested solver is missing, falls back with a warning."""
    if opt != 'auto':
        found = _try_solver(opt)
        if found:
            return found
    for alt in SOLVER_PREFERENCE:
        found = _try_solver(alt)
        if found:
            if opt != 'auto':
                warnings.warn(
                    f"Solver '{opt}' is not available to Pyomo on this machine; "
                    f"using '{alt}' instead. (For CPLEX, Pyomo needs either the "
                    f"'cplex' executable on PATH or the CPLEX Python API: "
                    f"pip install cplex / setup.py in <CPLEX>/python.)")
            print(f'Using solver: {found[0]}')
            return found
    raise RuntimeError(
        f"No MILP solver available to Pyomo (requested '{opt}'). Install the free "
        f"HiGHS solver with:  pip install highspy\n"
        f"For CPLEX under Linux/WSL, the Linux CPLEX binary must be on PATH "
        f"(a Windows installation is not visible from WSL), or install its "
        f"Python API (pip install cplex; the free pip edition is size-limited).")


def solve_model(m, opt='highs', threads=None, neos=False, tee=True,
                mipgap=None, timelimit=None):
    """Solve model m in place; raises RuntimeError if no solution was found."""
    if neos:
        solver = pyen.SolverFactory(opt)
        res = SolverManagerFactory('neos').solve(m, opt=solver, tee=tee)
    else:
        name, solver = _get_solver(opt)
        _set_solver_options(solver, name, threads, mipgap, timelimit)
        try:
            res = solver.solve(m, tee=tee)
        except Exception as e:
            msg = str(e).lower()
            if 'size-limited' in msg or 'license' in msg or 'licence' in msg \
                    or 'promotional' in msg or '1016' in msg:
                raise RuntimeError(
                    f"Solver '{name}' refused the model because of its licence: {e}\n"
                    f"The free pip editions of Gurobi (2000 vars/constraints) and "
                    f"CPLEX (1000) are far too small for EUnixOptima models. Install a full "
                    f"licence (Gurobi: grbgetkey or a WLS licence in ~/gurobi.lic), or "
                    f"run with opt='highs' (pip install highspy).") from e
            raise

    if not _ok(res):
        status = _termination(res)
        if 'infeasible' in status.lower():
            raise RuntimeError(
                'Model is infeasible. Typical causes: demand cannot be met '
                '(add a Reliability row with a finite "voll" to allow load '
                'shedding), too small cap-new-max, grid disconnected without '
                'local generation, or inconsistent storage initial/final SOC.')
        warnings.warn(f'Solver terminated with status "{status}". Results may '
                      f'be suboptimal.')
    m.solver_status = _termination(res)
    return res


def _set_solver_options(solver, name, threads, mipgap, timelimit):
    opts = {}
    if name.startswith('gurobi'):
        opts = {'Threads': threads, 'MIPGap': mipgap, 'TimeLimit': timelimit}
    elif name.startswith('cplex'):
        opts = {'threads': threads, 'mipgap': mipgap, 'timelimit': timelimit}
    elif 'highs' in name:
        opts = {'threads': threads, 'mip_rel_gap': mipgap, 'time_limit': timelimit}
        cfg = getattr(solver, 'config', None)
        if cfg is not None:
            try:
                if mipgap is not None:
                    cfg.mip_gap = mipgap
                if timelimit is not None:
                    cfg.time_limit = timelimit
                if threads is not None and hasattr(solver, 'highs_options'):
                    solver.highs_options['threads'] = threads
                return
            except Exception:
                pass
    elif name == 'cbc':
        opts = {'threads': threads, 'ratio': mipgap, 'seconds': timelimit}
    elif name == 'glpk':
        opts = {'mipgap': mipgap, 'tmlim': timelimit}
    for k, v in opts.items():
        if v is not None:
            try:
                solver.options[k] = v
            except Exception:
                pass


def _termination(res):
    try:
        return str(res.solver.termination_condition)
    except AttributeError:
        return str(getattr(res, 'termination_condition', 'unknown'))


def _ok(res):
    try:
        if check_optimal_termination(res):
            return True
    except Exception:
        pass
    return 'optimal' in _termination(res).lower()


############################################################################
# DATA: READ
############################################################################

def _read_workbook_cached(input_file):
    """Read all sheets; cache the parsed result next to the workbook so that
    repeated runs skip the slow Excel parsing (cache invalidated on change)."""
    import pickle
    st = os.stat(input_file)
    stamp = (st.st_size, st.st_mtime_ns, pd.__version__)
    folder = os.path.join(os.path.dirname(os.path.abspath(input_file)), '.eunixoptima_cache')
    cache = os.path.join(folder, os.path.basename(input_file) + '.pkl')
    try:
        with open(cache, 'rb') as f:
            saved_stamp, sheets = pickle.load(f)
        if saved_stamp == stamp:
            return sheets
    except Exception:
        pass
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)      # openpyxl extensions
        sheets = pd.read_excel(input_file, sheet_name=None)
    sheets = {k.strip(): _clean(v) for k, v in sheets.items()}
    try:
        os.makedirs(folder, exist_ok=True)
        with open(cache, 'wb') as f:
            pickle.dump((stamp, sheets), f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass
    return sheets


def read_xlsdata(input_file):
    """Read all sheets of the input workbook into a dictionary."""
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file '{input_file}' not found")
    sheets = _read_workbook_cached(input_file)

    def need(name):
        if name not in sheets:
            raise ValueError(f"Input file '{input_file}' is missing sheet '{name}'")
        return sheets[name]

    X = {'input_file': input_file}
    X['time-settings'] = need('Time-Settings').set_index('Info')
    X['mip-equations'] = need('MIP-Equations').set_index('Equations')
    X['ext-co'] = need('Ext-Commodities').set_index('Commodity')
    X['ext_import'] = need('Ext-Import').set_index('Time')
    X['ext_export'] = need('Ext-Export').set_index('Time')
    X['demandrate_factor'] = need('Demand-Rate-Factor').set_index('Time')
    X['process'] = need('Process').set_index('Process')
    X['process_commodity'] = need('Process-Commodity').set_index(
        ['Process', 'Commodity', 'Direction'])
    X['process_class'] = need('Process-Class').set_index(['Class', 'Commodity'])
    X['storage'] = need('Storage').set_index(['Storage', 'Commodity'])
    X['demand'] = need('Demand').set_index('Time')
    X['supim'] = need('SupIm').set_index('Time')

    # optional sheets
    X['system'] = {}
    if 'System' in sheets and sheets['System'].shape[1] >= 2:
        s = sheets['System']
        for k, v in zip(s.iloc[:, 0], s.iloc[:, 1]):
            if isinstance(k, str) and k.strip():
                X['system'][k.strip()] = v
    X['reliability'] = (sheets['Reliability'].set_index('Commodity')
                        if 'Reliability' in sheets else pd.DataFrame())
    X['grid_availability'] = (sheets['Grid-Availability'].set_index('Time')
                              if 'Grid-Availability' in sheets else pd.DataFrame())
    return X


def _clean(df):
    df = df.copy()
    df.columns = [c.strip() if isinstance(c, str) else c for c in df.columns]
    df = df.loc[:, [not (isinstance(c, str) and c.startswith('Unnamed'))
                    for c in df.columns]]
    return df.dropna(how='all')


############################################################################
# DATA: PREPARE
############################################################################

def prepare_modeldata(xls_data, start=None, end=None, system_type=None,
                      mode=None, grid_connected=None, capacities=None,
                      initial_state=None, terminal=None):
    """Validate the input and convert it into plain dictionaries for the model.

    Args:
        xls_data: dict from read_xlsdata
        start, end: override Time-Settings start/end timestep
        system_type: override System sheet (see SYSTEM_TYPES)
        mode: 'planning' or 'operation' (operation: no new capacity)
        grid_connected: True/False, override
        capacities: fixed capacities (dict from get_capacities/read_capacities)
        initial_state: dict with 'sto_e', 'run', 'p_max' (used by rolling horizon)
        terminal: storage terminal condition 'cyclic'|'min'|'free'|'value'
    """
    X = xls_data
    D = {'input_file': X['input_file']}

    # ---------------- system settings ----------------
    sysp = dict(DEFAULT_SYSTEM)
    sysp.update({k: v for k, v in X.get('system', {}).items() if not _isnan(v)})
    if system_type is not None:
        sysp['system-type'] = system_type
    stype = str(sysp['system-type']).strip().lower()
    if stype not in SYSTEM_TYPES:
        raise ValueError(f"Unknown system-type '{stype}'. Valid: {list(SYSTEM_TYPES)}")
    sysp['system-type'] = stype
    preset = SYSTEM_TYPES[stype]
    if grid_connected is not None:
        sysp['grid-connected'] = grid_connected
    elif sysp['grid-connected'] is None and 'grid-connected' in preset:
        sysp['grid-connected'] = preset['grid-connected']
    sysp['grid-connected'] = (True if sysp['grid-connected'] is None
                              else _yes(sysp['grid-connected']))
    if mode is not None:
        sysp['mode'] = mode
    sysp['mode'] = str(sysp['mode']).strip().lower()
    if sysp['mode'] not in ('planning', 'operation'):
        raise ValueError("System 'mode' must be 'planning' or 'operation'")
    if terminal is not None:
        sysp['terminal-soc'] = terminal
    grid_cos = [c.strip() for c in str(sysp['grid-commodity']).split(',') if c.strip()]
    sysp['grid-commodity'] = grid_cos
    for k in ('project-lifetime', 'discount-rate', 'voll-default'):
        sysp[k] = float(sysp[k])
    D['system'] = sysp

    # ---------------- time ----------------
    ts = X['time-settings']
    tb = int(ts.loc['Time', 'timebase'])
    st = int(start if start is not None else ts.loc['Time', 'start'])
    en = int(end if end is not None else ts.loc['Time', 'end'])
    if en < st:
        raise ValueError(f'end ({en}) must be >= start ({st})')
    T = list(range(st, en + 1))
    D.update(tb=tb, start=st, end=en, T=T, t_init=st - 1, p2e=tb / 3600.0,
             year_factor=len(T) * tb / (365 * 24 * 3600))

    mip = X['mip-equations']
    flags = {
        'partload': _flag(mip, 'Partload'),
        'mincap': _flag(mip, 'Min-Cap'),
        'sto_inout': _flag(mip, 'Storage In-Out'),
        'grid_inout': _flag(mip, 'Grid In-Out'),
    }
    D['flags'] = flags

    # ---------------- processes ----------------
    P = {}
    for name, row in X['process'].iterrows():
        if _isnan(name):
            continue
        num = int(_num(row.get('Num', 1), 1))
        base = _params(row, PRO_DEFAULTS, f"Process '{name}'")
        base['class'] = None if _isnan(row.get('class', None)) else str(row['class'])
        base['annuity_factor'] = annuity_factor(base['depreciation'], base['wacc'])
        for n in range(1, num + 1):
            P[(str(name), n)] = dict(base)

    caps_pro = (capacities or {}).get('process', {})
    for k, p in P.items():
        if k in caps_pro:
            p['cap-installed'] = float(caps_pro[k])
            p['cap-new-max'] = 0.0
            p['cap-new-min'] = 0.0
        elif sysp['mode'] == 'operation':
            p['cap-new-max'] = 0.0
            p['cap-new-min'] = 0.0
        if not flags['mincap']:
            p['cap-new-min'] = 0.0
        if p['cap-new-min'] > p['cap-new-max']:
            raise ValueError(f'Process {k}: cap-new-min > cap-new-max')
        p['cap-abs-max'] = p['cap-installed'] + p['cap-new-max']

    r_in, r_out, rpl_in, rpl_out = {}, {}, {}, {}
    pc = X['process_commodity'].reset_index()
    for _, row in pc.iterrows():
        pname, co, direction = str(row['Process']), str(row['Commodity']), str(row['Direction'])
        nums = [k[1] for k in P if k[0] == pname]
        if not nums:
            continue                  # process not in sheet Process: ignore
        r = _num(row.get('ratio'), None)
        if r is None or r < 0:
            raise ValueError(f"Process-Commodity {pname}/{co}: invalid 'ratio'")
        rpl = _num(row.get('ratio-partload', np.nan), None)
        for n in nums:
            key = (pname, n, co)
            if direction.lower().startswith('in'):
                r_in[key], rpl_in[key] = float(r), rpl
            elif direction.lower().startswith('out'):
                r_out[key], rpl_out[key] = float(r), rpl
            else:
                raise ValueError(f"Process-Commodity {pname}/{co}: Direction must be In or Out")
    for k in P:
        if not any(x[:2] == k for x in r_out):
            warnings.warn(f'Process {k} has no output commodity')

    # part load: binaries only for processes that need them
    pro_pl = []
    if flags['partload']:
        for k, p in P.items():
            if p['cap-abs-max'] <= 0:
                continue
            if (p['partload-min'] > 0 or p['start-up-energy'] > 0
                    or p['min-up-time'] > 0 or p['min-down-time'] > 0):
                if not 0 <= p['partload-min'] < 1:
                    raise ValueError(f'Process {k}: partload-min must be in [0, 1)')
                if not math.isfinite(p['cap-abs-max']):
                    raise ValueError(f'Process {k}: part load needs finite cap-new-max')
                pro_pl.append(k)
    pl_set = set(pro_pl)
    slope_in, off_in, slope_out, off_out = {}, {}, {}, {}
    for (rr, rpl, slope, off) in ((r_in, rpl_in, slope_in, off_in),
                                  (r_out, rpl_out, slope_out, off_out)):
        for key, r in rr.items():
            pk = key[:2]
            pmin = P[pk]['partload-min']
            if pk in pl_set and pmin > 0:
                if rpl[key] is None:
                    raise ValueError(f"'ratio-partload' missing for {key[0]}/{key[2]} "
                                     f"(needed because Partload is active)")
                slope[key] = (r - rpl[key] * pmin) / (1 - pmin)
                off[key] = r - slope[key]
            else:
                slope[key], off[key] = r, 0.0

    supim_df = X['supim']
    supim_cols = [str(c) for c in supim_df.columns]
    co_supim = sorted({k[2] for k in r_in if k[2] in supim_cols})
    pro_ren = sorted({k[:2] for k in r_in if k[2] in co_supim})

    pro_mc = [k for k, p in P.items() if flags['mincap'] and p['cap-new-min'] > 0]
    for k in pro_mc:
        if not math.isfinite(P[k]['cap-new-max']):
            raise ValueError(f'Process {k}: Min-Cap needs finite cap-new-max')

    D.update(pro=P, pro_list=list(P), r_in=r_in, r_out=r_out,
             slope_in=slope_in, off_in=off_in, slope_out=slope_out, off_out=off_out,
             pro_pl=pro_pl, pro_mc=pro_mc, pro_ren=pro_ren, co_supim=co_supim)

    # ---------------- storage ----------------
    S = {}
    caps_sto = (capacities or {}).get('storage', {})
    for idx, row in X['storage'].iterrows():
        sname, co = str(idx[0]), str(idx[1])
        num = int(_num(row.get('Num', 1), 1))
        base = _params(row, STO_DEFAULTS, f"Storage '{sname}'")
        base['annuity_factor'] = annuity_factor(base['depreciation'], base['wacc'])
        for n in range(1, num + 1):
            s = dict(base)
            key = (sname, co, n)
            if key in caps_sto:
                s['cap-installed-p'], s['cap-installed-e'] = map(float, caps_sto[key])
                for c in ('cap-new-max-p', 'cap-new-max-e', 'cap-new-min-p', 'cap-new-min-e'):
                    s[c] = 0.0
            elif sysp['mode'] == 'operation':
                for c in ('cap-new-max-p', 'cap-new-max-e', 'cap-new-min-p', 'cap-new-min-e'):
                    s[c] = 0.0
            if not flags['mincap']:
                s['cap-new-min-p'] = s['cap-new-min-e'] = 0.0
            if not (0 < s['eff-in'] <= 1 and 0 < s['eff-out'] <= 1):
                raise ValueError(f'Storage {key}: eff-in/eff-out must be in (0, 1]')
            if not 0 < s['DOD'] <= 1:
                raise ValueError(f'Storage {key}: DOD must be in (0, 1]')
            s['soc-min'] = 1 - s['DOD']
            s['initial-soc'] = max(s['initial-soc'], s['soc-min'])
            s['p-abs-max'] = s['cap-installed-p'] + s['cap-new-max-p']
            S[key] = s
    sto_mc = [k for k, s in S.items() if flags['mincap']
              and (s['cap-new-min-p'] > 0 or s['cap-new-min-e'] > 0)]
    D.update(sto=S, sto_list=list(S), sto_mc=sto_mc)

    # ---------------- external commodities ----------------
    ext_co = X['ext-co']
    co_in = [str(c) for c in X['ext_import'].columns]
    co_out = [str(c) for c in X['ext_export'].columns]
    E = {}
    for co in sorted(set(co_in) | set(co_out)):
        if co not in ext_co.index:
            raise ValueError(f"Commodity '{co}' has import/export prices but no "
                             f"row in sheet Ext-Commodities")
        E[co] = _params(ext_co.loc[co], EXT_DEFAULTS, f"Ext-Commodities '{co}'")
        if E[co]['time-interval-demand-rate'] is None:
            E[co]['time-interval-demand-rate'] = tb
    init = initial_state or {}
    for co, pmax in init.get('p_max', {}).items():
        if co in E:
            E[co]['p-max-initial'] = max(E[co]['p-max-initial'], pmax)

    price_in = {co: _series(X['ext_import'], co, T, 'Ext-Import') for co in co_in}
    price_out = {co: _series(X['ext_export'], co, T, 'Ext-Export') for co in co_out}
    ga = X.get('grid_availability', pd.DataFrame())
    avail = {}
    for co in E:
        if co in ga.columns:
            avail[co] = _series(ga, co, T, 'Grid-Availability')
        else:
            avail[co] = None
        if co in grid_cos and not sysp['grid-connected']:
            avail[co] = {t: 0.0 for t in T}

    def ub_series(co, cap):
        a = avail[co]
        if a is None:
            return {t: (cap if math.isfinite(cap) else None) for t in T}
        return {t: (0.0 if a[t] <= 0 else (cap * a[t] if math.isfinite(cap) else None))
                for t in T}

    imp_ub = {co: ub_series(co, E[co]['import-max']) for co in co_in}
    exp_ub = {co: ub_series(co, E[co]['export-max']) for co in co_out}

    co_dr = [co for co in co_in
             if E[co]['demand-rate'] != 0 or E[co]['operating-hours-min'] > 0]
    drf, dr_int = {}, {}
    for co in co_dr:
        drf[co] = _series(X['demandrate_factor'], co, T, 'Demand-Rate-Factor', default=1.0)
        t_rel = E[co]['time-interval-demand-rate'] / tb
        if abs(t_rel - round(t_rel)) > 1e-9 or t_rel < 1:
            raise ValueError(f"Ext-Commodities '{co}': time-interval-demand-rate must "
                             f"be a multiple of the timebase ({tb} s)")
        t_rel = int(round(t_rel))
        groups = defaultdict(list)
        for t in T:
            groups[(t - 1) // t_rel].append(t)
        dr_int[co] = [(g[-1], g) for g in groups.values()]
    D.update(ext=E, co_in=co_in, co_out=co_out, price_in=price_in,
             price_out=price_out, imp_ub=imp_ub, exp_ub=exp_ub, co_dr=co_dr,
             drf=drf, dr_int=dr_int)

    # ---------------- demand, supim ----------------
    dem_df = X['demand']
    co_dem = [str(c) for c in dem_df.columns]
    demand = {co: _series(dem_df, co, T, 'Demand') for co in co_dem}
    supim = {co: _series(supim_df, co, T, 'SupIm') for co in co_supim}
    for co, s in supim.items():
        if min(s.values()) < 0:
            raise ValueError(f"SupIm '{co}' contains negative values")
    D.update(co_dem=co_dem, demand=demand, supim=supim)

    # ---------------- commodities ----------------
    co_all = set(co_dem) | {k[2] for k in r_in} | {k[2] for k in r_out} \
        | set(co_in) | set(co_out) | {k[1] for k in S}
    co_bal = sorted(c for c in co_all if c not in co_supim)
    D['co_all'] = sorted(co_all)
    D['co_bal'] = co_bal

    # ---------------- reliability ----------------
    rel_df = X.get('reliability', pd.DataFrame())
    REL = {}
    for co in co_bal:
        if co in rel_df.index:
            REL[co] = _params(rel_df.loc[co], REL_DEFAULTS, f"Reliability '{co}'")
        else:
            REL[co] = dict(REL_DEFAULTS)
            if (co in grid_cos and not sysp['grid-connected'] and co in co_dem
                    and math.isfinite(sysp['voll-default'])):
                REL[co]['voll'] = sysp['voll-default']
    for co, r in REL.items():
        if r['reserve-penalty'] is None:
            r['reserve-penalty'] = r['voll']          # INF = hard constraint
    co_shed = [c for c in co_bal if c in co_dem and math.isfinite(REL[c]['voll'])]
    co_dump = [c for c in co_bal if math.isfinite(REL[c]['dump-cost'])]
    co_res = [c for c in co_bal
              if REL[c]['reserve-load'] > 0 or REL[c]['reserve-supim'] > 0]
    co_resshort = [c for c in co_res if math.isfinite(REL[c]['reserve-penalty'])]
    D.update(rel=REL, co_shed=co_shed, co_dump=co_dump, co_res=co_res,
             co_resshort=co_resshort)

    # ---------------- process classes ----------------
    PCL = {}
    for idx, row in X['process_class'].iterrows():
        cl, co = str(idx[0]), str(idx[1])
        d = {'Direction': str(row.get('Direction', 'Out')),
             'fee': _num(row.get('fee', 0), 0.0),
             'cap-max': _num(row.get('cap-max', INF), INF),
             'energy-max': _num(row.get('energy-max', INF), INF)}
        src = r_in if d['Direction'].lower().startswith('in') else r_out
        d['members'] = [k for k in src if k[2] == co and P[k[:2]]['class'] == cl]
        PCL[(cl, co)] = d
    D['proclass'] = PCL

    # ---------------- binaries ----------------
    D['co_stoexcl'] = (sorted({k[1] for k, s in S.items() if s['p-abs-max'] > 0})
                       if flags['sto_inout'] else [])
    D['co_gridexcl'] = (sorted(set(co_in) & set(co_out)) if flags['grid_inout'] else [])
    peak = sum(max(abs(v) for v in demand[c].values()) for c in co_dem) if co_dem else 0
    finite_caps = sum(p['cap-abs-max'] * max([r_out[k] for k in r_out if k[:2] == pk] or [0])
                      for pk, p in P.items() if math.isfinite(p['cap-abs-max']))
    finite_sto = sum(s['p-abs-max'] for s in S.values() if math.isfinite(s['p-abs-max']))
    D['bigM'] = 2 * (peak + finite_caps + finite_sto) + 1.0

    # ---------------- states / terminal ----------------
    D['init_state'] = init
    term = str(sysp['terminal-soc']).lower()
    if term not in ('cyclic', 'min', 'free', 'value'):
        raise ValueError("terminal-soc must be cyclic | min | free | value")
    D['terminal'] = term
    # value of energy left in storage at the horizon end (terminal='value'):
    # cheapest alternative supply of the commodity (grid import or fuel cost
    # of a dispatchable process), but at least the export price
    gen_mc = {}
    for pk, p in P.items():
        if pk in pro_ren or p['cap-abs-max'] <= 0:
            continue
        ins = [k for k in r_in if k[:2] == pk]
        if not all(k[2] in price_in for k in ins):
            continue
        fuel = sum(r_in[k] * np.mean(list(price_in[k[2]].values())) for k in ins)
        for k in r_out:
            if k[:2] == pk and r_out[k] > 0:
                mc = (fuel + p['cost-var']) / r_out[k]
                gen_mc[k[2]] = min(gen_mc.get(k[2], INF), mc)
    tval = {}
    for k, s in S.items():
        co = k[1]
        imp = INF
        if co in price_in and max(imp_ub[co][t] is None or imp_ub[co][t] > 0 for t in T):
            imp = float(np.mean(list(price_in[co].values())))
        v = min(imp, gen_mc.get(co, INF))
        if co in price_out:
            exp_mean = float(np.mean(list(price_out[co].values())))
            v = max(v, exp_mean) if math.isfinite(v) else exp_mean
        tval[k] = (v if math.isfinite(v) else 0.0) * s['eff-out']
    tval.update(init.get('terminal_value', {}))
    D['terminal_value'] = tval

    _check_supply(D)
    return D


def _check_supply(D):
    """Fail early with a clear message if a demand commodity has no source."""
    for co in D['co_dem']:
        if co not in D['co_bal']:
            continue
        if not any(D['demand'][co].values()):
            continue
        has = (any(k[2] == co for k in D['r_out']) or co in D['co_in']
               or co in D['co_shed']
               or any(k[1] == co for k in D['sto']))
        if not has:
            raise ValueError(f"Commodity '{co}' has demand but no process, import, "
                             f"storage or load shedding can supply it")


def _series(df, col, T, sheet, default=None):
    if col not in df.columns:
        if default is None:
            raise ValueError(f"Sheet '{sheet}' has no column '{col}'")
        return {t: float(default) for t in T}
    s = pd.to_numeric(df[col], errors='coerce')
    s = s[~s.index.duplicated()].reindex(T)
    if s.isna().any():
        bad = s.index[s.isna()]
        raise ValueError(f"Sheet '{sheet}', column '{col}': missing or invalid values "
                         f"for {len(bad)} timesteps (first t={bad[0]}). The sheet "
                         f"must cover timesteps {T[0]}..{T[-1]}.")
    return dict(zip(T, s.to_numpy(dtype=float)))


def _params(row, defaults, what):
    out = {}
    for k, dv in defaults.items():
        v = row.get(k, dv) if hasattr(row, 'get') else dv
        if isinstance(dv, (int, float)) or dv is None:
            v = _num(v, dv)
            if v is None and dv is not None:
                raise ValueError(f"{what}: invalid value for '{k}'")
        out[k] = v
    return out


def _num(v, default):
    if v is None:
        return default
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ('inf', 'infinity', '+inf'):
            return INF
        if s in ('-inf', '-infinity'):
            return -INF
        try:
            v = float(s)
        except ValueError:
            return default
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(v) else v


def _isnan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def _yes(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float)):
        return v != 0
    return str(v).strip().lower() in ('yes', 'y', 'true', '1', 'on')


def _flag(mip, name):
    if name in mip.index:
        return _yes(mip.loc[name, 'Active'])
    return False


def _fin(x):
    return x is not None and math.isfinite(x)


def annuity_factor(n, i):
    """Annuity factor from depreciation period n (years) and interest rate i."""
    n = max(float(n), 1e-9)
    if i == 0:
        return 1.0 / n
    return (1 + i) ** n * i / ((1 + i) ** n - 1)


############################################################################
# MODEL
############################################################################

def create_model(D):
    """Create the Pyomo model from prepared data D (see prepare_modeldata)."""
    m = pyen.ConcreteModel(name='EUnixOptima')
    m.D = D
    m.inputfile = D['input_file']
    m.tb = D['tb']
    T, p2e, yf = D['T'], D['p2e'], D['year_factor']
    t_init, t_end = D['t_init'], D['T'][-1]
    P, S, E, REL = D['pro'], D['sto'], D['ext'], D['rel']
    init = D['init_state']
    NNR = pyen.NonNegativeReals

    # ---- index helpers
    in_by_co, out_by_co, sto_by_co = defaultdict(list), defaultdict(list), defaultdict(list)
    for k in D['r_in']:
        in_by_co[k[2]].append(k)
    for k in D['r_out']:
        out_by_co[k[2]].append(k)
    for k in S:
        sto_by_co[k[1]].append(k)
    pl_set, ren_set = set(D['pro_pl']), set(D['pro_ren'])

    # ================= SETS =================
    m.t = pyen.Set(initialize=T, ordered=True, doc='timesteps')
    m.t0 = pyen.Set(initialize=[t_init] + T, ordered=True, doc='timesteps incl. initial')
    m.pro = pyen.Set(initialize=D['pro_list'], dimen=2, ordered=True, doc='processes (name, num)')
    m.pro_in = pyen.Set(initialize=list(D['r_in']), dimen=3, ordered=True)
    m.pro_out = pyen.Set(initialize=list(D['r_out']), dimen=3, ordered=True)
    m.pro_pl = pyen.Set(initialize=D['pro_pl'], dimen=2, ordered=True, doc='part-load processes')
    m.pro_mc = pyen.Set(initialize=D['pro_mc'], dimen=2, ordered=True, doc='min-cap processes')
    m.sto = pyen.Set(initialize=D['sto_list'], dimen=3, ordered=True, doc='storages (name, co, num)')
    m.sto_mc = pyen.Set(initialize=D['sto_mc'], dimen=3, ordered=True)
    m.co_bal = pyen.Set(initialize=D['co_bal'], ordered=True)
    m.co_in = pyen.Set(initialize=D['co_in'], ordered=True)
    m.co_out = pyen.Set(initialize=D['co_out'], ordered=True)
    m.co_dr = pyen.Set(initialize=D['co_dr'], ordered=True)
    m.co_shed = pyen.Set(initialize=D['co_shed'], ordered=True)
    m.co_dump = pyen.Set(initialize=D['co_dump'], ordered=True)
    m.co_res = pyen.Set(initialize=D['co_res'], ordered=True)
    m.co_stoexcl = pyen.Set(initialize=D['co_stoexcl'], ordered=True)
    m.co_gridexcl = pyen.Set(initialize=D['co_gridexcl'], ordered=True)
    m.dr_idx = pyen.Set(initialize=[(co, te) for co in D['co_dr'] for te, _ in D['dr_int'][co]],
                        dimen=2, ordered=True)
    sto_res = [k for k in S if k[1] in D['co_res']]
    m.sto_res_set = pyen.Set(initialize=sto_res, dimen=3, ordered=True)

    cost_types = list(BASE_COST_TYPES)
    if D['co_shed']:
        cost_types.append('Unserved energy')
    if D['co_dump']:
        cost_types.append('Dump')
    if D['co_resshort']:
        cost_types.append('Reserve shortfall')
    if D['terminal'] == 'value' and S:
        cost_types.append('Terminal value')
    m.cost_type = pyen.Set(initialize=cost_types, ordered=True)

    # ================= VARIABLES =================
    # processes
    m.pro_cap = pyen.Var(m.pro, within=NNR, doc='capacity (kW)')
    m.pro_cap_new = pyen.Var(m.pro, within=NNR, doc='new capacity (kW)',
                             bounds=lambda m, *k: (0, _ub(P[k]['cap-new-max'])))
    m.pro_build = pyen.Var(m.pro_mc, within=pyen.Binary, doc='1 if new capacity built')
    m.pro_p_flow = pyen.Var(m.pro, m.t, within=NNR, doc='throughput (kW)')
    m.pro_p_in = pyen.Var(m.pro_in, m.t, within=NNR, doc='input power (kW)')
    m.pro_p_out = pyen.Var(m.pro_out, m.t, within=NNR, doc='output power (kW)')
    m.pro_run = pyen.Var(m.pro_pl, m.t0, within=pyen.Binary, doc='1 if running')
    m.pro_on_cap = pyen.Var(m.pro_pl, m.t, within=NNR, doc='cap * run (linearised)')
    m.pro_startup = pyen.Var(m.pro_pl, m.t, within=NNR, bounds=(0, 1), doc='start-up indicator')
    sue = [k for k in D['pro_pl'] if P[k]['start-up-energy'] > 0]
    m.pro_sue_set = pyen.Set(initialize=sue, dimen=2, ordered=True)
    m.pro_su_cap = pyen.Var(m.pro_sue_set, m.t, within=NNR, doc='cap * startup (linearised)')
    for k in D['pro_pl']:
        p = P[k]
        run0 = init.get('run', {}).get(k)
        if run0 is None:
            run0 = 1 if (p['initial-power'] > 0 and
                         p['initial-power'] >= p['cap-installed'] * p['partload-min']) else 0
        m.pro_run[k + (t_init,)].fix(int(round(run0)))
    for k, v in init.get('fix_run', {}).items():
        if k[:2] in pl_set and k[-1] in m.t:
            m.pro_run[k].fix(int(round(v)))

    # storage
    m.sto_cap_e = pyen.Var(m.sto, within=NNR, doc='energy capacity (kWh)')
    m.sto_cap_e_new = pyen.Var(m.sto, within=NNR,
                               bounds=lambda m, *k: (0, _ub(S[k]['cap-new-max-e'])))
    m.sto_cap_p = pyen.Var(m.sto, within=NNR, doc='power capacity (kW)')
    m.sto_cap_p_new = pyen.Var(m.sto, within=NNR,
                               bounds=lambda m, *k: (0, _ub(S[k]['cap-new-max-p'])))
    m.sto_build = pyen.Var(m.sto_mc, within=pyen.Binary)
    m.sto_p_in = pyen.Var(m.sto, m.t, within=NNR, doc='charge power (kW)')
    m.sto_p_out = pyen.Var(m.sto, m.t, within=NNR, doc='discharge power (kW)')
    m.sto_e_cont = pyen.Var(m.sto, m.t0, within=NNR, doc='energy content (kWh)')
    m.sto_charge = pyen.Var(m.co_stoexcl, m.t, within=pyen.Binary)
    m.sto_res = pyen.Var(m.sto_res_set, m.t, within=NNR, doc='reserve from storage (kW)')

    # external
    m.ext_p_in = pyen.Var(m.co_in, m.t, within=NNR, doc='import (kW)',
                          bounds=lambda m, co, t: (0, D['imp_ub'][co][t]))
    m.ext_p_out = pyen.Var(m.co_out, m.t, within=NNR, doc='export (kW)',
                           bounds=lambda m, co, t: (0, D['exp_ub'][co][t]))
    m.ext_dr_max = pyen.Var(m.co_dr, within=NNR, doc='peak for demand charges (kW)',
                            bounds=lambda m, co: (E[co]['p-max-initial'], None))
    m.grid_dir = pyen.Var(m.co_gridexcl, m.t, within=pyen.Binary, doc='1 if importing')

    # reliability
    m.unserved = pyen.Var(m.co_shed, m.t, within=NNR, doc='unserved demand (kW)',
                          bounds=lambda m, co, t: (0, max(D['demand'][co][t], 0.0)))
    m.dump = pyen.Var(m.co_dump, m.t, within=NNR, doc='dumped surplus (kW)')
    m.co_resshort = pyen.Set(initialize=D['co_resshort'], ordered=True)
    m.res_short = pyen.Var(m.co_resshort, m.t, within=NNR, doc='reserve shortfall (kW)')

    m.costs = pyen.Var(m.cost_type, within=pyen.Reals, doc='costs by type (EUR/a)')

    # ================= PROCESS CONSTRAINTS =================
    m.pro_cap_abs = pyen.Constraint(m.pro, rule=lambda m, *k:
        m.pro_cap[k] == m.pro_cap_new[k] + P[k]['cap-installed'])

    m.pro_cap_new_max_mc = pyen.Constraint(m.pro_mc, rule=lambda m, *k:
        m.pro_cap_new[k] <= m.pro_build[k] * P[k]['cap-new-max'])
    m.pro_cap_new_min_mc = pyen.Constraint(m.pro_mc, rule=lambda m, *k:
        m.pro_cap_new[k] >= m.pro_build[k] * P[k]['cap-new-min'])

    m.pro_p_flow_max = pyen.Constraint(m.pro, m.t, rule=lambda m, p, n, t:
        m.pro_p_flow[p, n, t] <= m.pro_cap[p, n])

    def supim_rule(m, p, n, co, t):
        if co not in D['supim']:
            return pyen.Constraint.Skip
        return m.pro_p_in[p, n, co, t] <= m.pro_cap[p, n] * (D['supim'][co][t] * D['r_in'][p, n, co])
    m.pro_p_supim = pyen.Constraint(m.pro_in, m.t, rule=supim_rule)

    def p_in_rule(m, p, n, co, t):
        k = (p, n, co)
        expr = D['slope_in'][k] * m.pro_p_flow[p, n, t]
        if (p, n) in pl_set:
            if D['off_in'][k] != 0:
                expr = expr + D['off_in'][k] * m.pro_on_cap[p, n, t]
            if P[p, n]['start-up-energy'] > 0:
                expr = expr + (P[p, n]['start-up-energy'] / p2e * D['r_in'][k]) \
                    * m.pro_su_cap[p, n, t]
        return m.pro_p_in[p, n, co, t] == expr
    m.pro_p_input = pyen.Constraint(m.pro_in, m.t, rule=p_in_rule)

    def p_out_rule(m, p, n, co, t):
        k = (p, n, co)
        expr = D['slope_out'][k] * m.pro_p_flow[p, n, t]
        if (p, n) in pl_set and D['off_out'][k] != 0:
            expr = expr + D['off_out'][k] * m.pro_on_cap[p, n, t]
        return m.pro_p_out[p, n, co, t] == expr
    m.pro_p_output = pyen.Constraint(m.pro_out, m.t, rule=p_out_rule)

    # ---- part load / unit commitment (only processes in pro_pl)
    def cmax(p, n):
        return P[p, n]['cap-abs-max']
    m.pl_oncap_1 = pyen.Constraint(m.pro_pl, m.t, rule=lambda m, p, n, t:
        m.pro_on_cap[p, n, t] <= m.pro_cap[p, n])
    m.pl_oncap_2 = pyen.Constraint(m.pro_pl, m.t, rule=lambda m, p, n, t:
        m.pro_on_cap[p, n, t] <= cmax(p, n) * m.pro_run[p, n, t])
    m.pl_oncap_3 = pyen.Constraint(m.pro_pl, m.t, rule=lambda m, p, n, t:
        m.pro_on_cap[p, n, t] >= m.pro_cap[p, n] - cmax(p, n) * (1 - m.pro_run[p, n, t]))
    m.pl_flow_max = pyen.Constraint(m.pro_pl, m.t, rule=lambda m, p, n, t:
        m.pro_p_flow[p, n, t] <= m.pro_on_cap[p, n, t])
    m.pl_flow_min = pyen.Constraint(m.pro_pl, m.t, rule=lambda m, p, n, t:
        m.pro_p_flow[p, n, t] >= P[p, n]['partload-min'] * m.pro_on_cap[p, n, t])
    m.pl_start_1 = pyen.Constraint(m.pro_pl, m.t, rule=lambda m, p, n, t:
        m.pro_startup[p, n, t] >= m.pro_run[p, n, t] - m.pro_run[p, n, t - 1])
    m.pl_start_2 = pyen.Constraint(m.pro_pl, m.t, rule=lambda m, p, n, t:
        m.pro_startup[p, n, t] <= m.pro_run[p, n, t])
    m.pl_start_3 = pyen.Constraint(m.pro_pl, m.t, rule=lambda m, p, n, t:
        m.pro_startup[p, n, t] <= 1 - m.pro_run[p, n, t - 1])
    m.pl_sucap_1 = pyen.Constraint(m.pro_sue_set, m.t, rule=lambda m, p, n, t:
        m.pro_su_cap[p, n, t] >= m.pro_cap[p, n] - cmax(p, n) * (1 - m.pro_startup[p, n, t]))
    m.pl_sucap_2 = pyen.Constraint(m.pro_sue_set, m.t, rule=lambda m, p, n, t:
        m.pro_su_cap[p, n, t] <= cmax(p, n) * m.pro_startup[p, n, t])
    m.pl_sucap_3 = pyen.Constraint(m.pro_sue_set, m.t, rule=lambda m, p, n, t:
        m.pro_su_cap[p, n, t] <= m.pro_cap[p, n])

    def steps(hours):
        return int(math.ceil(hours * 3600 / D['tb'] - 1e-9))

    def min_up_rule(m, p, n, t):
        L = steps(P[p, n]['min-up-time'])
        if L <= 1:
            return pyen.Constraint.Skip
        window = [k for k in range(t - L + 1, t + 1) if k >= T[0]]
        return pyen.quicksum(m.pro_startup[p, n, k] for k in window) <= m.pro_run[p, n, t]
    m.pl_min_up = pyen.Constraint(m.pro_pl, m.t, rule=min_up_rule)

    def min_down_rule(m, p, n, t):
        L = steps(P[p, n]['min-down-time'])
        if L <= 1 or t - L < t_init:
            return pyen.Constraint.Skip
        window = [k for k in range(t - L + 1, t + 1) if k >= T[0]]
        return pyen.quicksum(m.pro_startup[p, n, k] for k in window) <= 1 - m.pro_run[p, n, t - L]
    m.pl_min_down = pyen.Constraint(m.pro_pl, m.t, rule=min_down_rule)

    # ================= PROCESS CLASS =================
    m.pcl = pyen.Set(initialize=list(D['proclass']), dimen=2, ordered=True)

    def pcl_cap_rule(m, cl, co):
        d = D['proclass'][cl, co]
        if not d['members'] or not math.isfinite(d['cap-max']):
            return pyen.Constraint.Skip
        rr = D['r_in'] if d['Direction'].lower().startswith('in') else D['r_out']
        return pyen.quicksum(m.pro_cap[k[:2]] * rr[k] for k in d['members']) <= d['cap-max']
    m.proclass_cap_max = pyen.Constraint(m.pcl, rule=pcl_cap_rule)

    def pcl_energy(m, cl, co):
        d = D['proclass'][cl, co]
        var = m.pro_p_in if d['Direction'].lower().startswith('in') else m.pro_p_out
        return pyen.quicksum(var[k + (t,)] * p2e for k in d['members'] for t in T)

    def pcl_e_rule(m, cl, co):
        d = D['proclass'][cl, co]
        if not d['members'] or not math.isfinite(d['energy-max']):
            return pyen.Constraint.Skip
        return pcl_energy(m, cl, co) <= d['energy-max'] * yf
    m.proclass_e_max = pyen.Constraint(m.pcl, rule=pcl_e_rule)

    # ================= STORAGE =================
    m.sto_cap_e_abs = pyen.Constraint(m.sto, rule=lambda m, *k:
        m.sto_cap_e[k] == m.sto_cap_e_new[k] + S[k]['cap-installed-e'])
    m.sto_cap_p_abs = pyen.Constraint(m.sto, rule=lambda m, *k:
        m.sto_cap_p[k] == m.sto_cap_p_new[k] + S[k]['cap-installed-p'])

    def sto_mc_rules(kind, which):
        col_max, col_min = f'cap-new-max-{kind}', f'cap-new-min-{kind}'
        var = m.sto_cap_e_new if kind == 'e' else m.sto_cap_p_new

        def rule(m, *k):
            if which == 'max':
                if not math.isfinite(S[k][col_max]):
                    raise ValueError(f'Storage {k}: Min-Cap needs finite {col_max}')
                return var[k] <= m.sto_build[k] * S[k][col_max]
            return var[k] >= m.sto_build[k] * S[k][col_min]
        return rule
    m.sto_mc_e_max = pyen.Constraint(m.sto_mc, rule=sto_mc_rules('e', 'max'))
    m.sto_mc_e_min = pyen.Constraint(m.sto_mc, rule=sto_mc_rules('e', 'min'))
    m.sto_mc_p_max = pyen.Constraint(m.sto_mc, rule=sto_mc_rules('p', 'max'))
    m.sto_mc_p_min = pyen.Constraint(m.sto_mc, rule=sto_mc_rules('p', 'min'))

    def pe_rule(m, *k):
        if not math.isfinite(S[k]['max-p-e-ratio']):
            return pyen.Constraint.Skip
        return m.sto_cap_p[k] <= m.sto_cap_e[k] * S[k]['max-p-e-ratio']
    m.sto_cap_p_e_ratio = pyen.Constraint(m.sto, rule=pe_rule)

    init_e = init.get('sto_e', {})

    def e_init_rule(m, *k):
        if k in init_e:
            return m.sto_e_cont[k + (t_init,)] == init_e[k]
        return m.sto_e_cont[k + (t_init,)] == S[k]['initial-soc'] * m.sto_cap_e[k]
    m.sto_e_init = pyen.Constraint(m.sto, rule=e_init_rule)

    def e_final_rule(m, *k):
        if D['terminal'] in ('free', 'value'):
            return pyen.Constraint.Skip
        lhs = m.sto_e_cont[k + (t_end,)]
        rhs = m.sto_e_cont[k + (t_init,)]
        return lhs == rhs if D['terminal'] == 'cyclic' else lhs >= rhs
    m.sto_e_final = pyen.Constraint(m.sto, rule=e_final_rule)

    m.sto_p_in_max = pyen.Constraint(m.sto, m.t, rule=lambda m, s, c, n, t:
        m.sto_p_in[s, c, n, t] <= m.sto_cap_p[s, c, n])
    m.sto_p_out_max = pyen.Constraint(m.sto, m.t, rule=lambda m, s, c, n, t:
        m.sto_p_out[s, c, n, t] <= m.sto_cap_p[s, c, n])

    def e_dyn_rule(m, s, c, n, t):
        x = S[s, c, n]
        return m.sto_e_cont[s, c, n, t] == \
            m.sto_e_cont[s, c, n, t - 1] * (1 - x['self-discharge'] * p2e) \
            + m.sto_p_in[s, c, n, t] * (x['eff-in'] * p2e) \
            - m.sto_p_out[s, c, n, t] * (p2e / x['eff-out'])
    m.sto_e_dyn = pyen.Constraint(m.sto, m.t, rule=e_dyn_rule)

    m.sto_e_max = pyen.Constraint(m.sto, m.t, rule=lambda m, s, c, n, t:
        m.sto_e_cont[s, c, n, t] <= m.sto_cap_e[s, c, n])

    def e_min_rule(m, s, c, n, t):
        if S[s, c, n]['soc-min'] <= 0:
            return pyen.Constraint.Skip
        return m.sto_e_cont[s, c, n, t] >= S[s, c, n]['soc-min'] * m.sto_cap_e[s, c, n]
    m.sto_e_min = pyen.Constraint(m.sto, m.t, rule=e_min_rule)

    def cycle_rule(m, *k):
        x = S[k]
        # lifetime cycle budget: planning only (in short operation windows
        # use 'cost-var' of the storage as degradation cost instead)
        if (not math.isfinite(x['cycles-max']) or x['lifetime'] <= 0
                or D['system']['mode'] != 'planning'):
            return pyen.Constraint.Skip
        return pyen.quicksum(m.sto_p_in[k + (t,)] * p2e for t in T) <= \
            m.sto_cap_e[k] * (x['DOD'] * x['cycles-max'] * yf / x['lifetime'])
    m.sto_max_cycle = pyen.Constraint(m.sto, rule=cycle_rule)

    def sto_excl_in(m, s, c, n, t):
        if c not in D['co_stoexcl']:
            return pyen.Constraint.Skip
        M = S[s, c, n]['p-abs-max'] if math.isfinite(S[s, c, n]['p-abs-max']) else D['bigM']
        return m.sto_p_in[s, c, n, t] <= M * m.sto_charge[c, t]

    def sto_excl_out(m, s, c, n, t):
        if c not in D['co_stoexcl']:
            return pyen.Constraint.Skip
        M = S[s, c, n]['p-abs-max'] if math.isfinite(S[s, c, n]['p-abs-max']) else D['bigM']
        return m.sto_p_out[s, c, n, t] <= M * (1 - m.sto_charge[c, t])
    m.sto_p_in_not_out = pyen.Constraint(m.sto, m.t, rule=sto_excl_in)
    m.sto_p_out_not_in = pyen.Constraint(m.sto, m.t, rule=sto_excl_out)

    # storage contribution to operating reserve
    m.sto_res_p = pyen.Constraint(m.sto_res_set, m.t, rule=lambda m, s, c, n, t:
        m.sto_res[s, c, n, t] <= m.sto_cap_p[s, c, n] - m.sto_p_out[s, c, n, t])
    m.sto_res_e = pyen.Constraint(m.sto_res_set, m.t, rule=lambda m, s, c, n, t:
        m.sto_res[s, c, n, t] * (p2e / S[s, c, n]['eff-out']) <=
        m.sto_e_cont[s, c, n, t] - S[s, c, n]['soc-min'] * m.sto_cap_e[s, c, n])

    # ================= EXTERNAL / GRID =================
    def grid_excl_in(m, co, t):
        ub = D['imp_ub'][co][t]
        return m.ext_p_in[co, t] <= (ub if _fin(ub) else D['bigM']) * m.grid_dir[co, t]

    def grid_excl_out(m, co, t):
        ub = D['exp_ub'][co][t]
        return m.ext_p_out[co, t] <= (ub if _fin(ub) else D['bigM']) * (1 - m.grid_dir[co, t])
    m.grid_in_not_out = pyen.Constraint(m.co_gridexcl, m.t, rule=grid_excl_in)
    m.grid_out_not_in = pyen.Constraint(m.co_gridexcl, m.t, rule=grid_excl_out)

    dr_members = {(co, te): ts for co in D['co_dr'] for te, ts in D['dr_int'][co]}

    def dr_rule(m, co, te):
        ts = dr_members[co, te]
        return m.ext_dr_max[co] >= (D['drf'][co][te] / len(ts)) * \
            pyen.quicksum(m.ext_p_in[co, t] for t in ts)
    m.demandrate_max = pyen.Constraint(m.dr_idx, rule=dr_rule)

    def op_hours_rule(m, co):
        h = E[co]['operating-hours-min']
        if h <= 0:
            return pyen.Constraint.Skip
        return pyen.quicksum(m.ext_p_in[co, t] * (D['drf'][co][t] * p2e) for t in T) >= \
            m.ext_dr_max[co] * (h * yf)
    m.ext_min_operation_hours = pyen.Constraint(m.co_dr, rule=op_hours_rule)

    # ================= RELIABILITY =================
    def unserved_frac_rule(m, co):
        f = REL[co]['max-unserved-fraction']
        if not math.isfinite(f) or D['system']['mode'] != 'planning':
            return pyen.Constraint.Skip
        total = sum(max(D['demand'][co][t], 0.0) for t in T)
        return pyen.quicksum(m.unserved[co, t] for t in T) <= f * total
    m.unserved_max = pyen.Constraint(m.co_shed, rule=unserved_frac_rule)

    def reserve_rule(m, co, t):
        rl, rs = REL[co]['reserve-load'], REL[co]['reserve-supim']
        req = rl * D['demand'].get(co, {}).get(t, 0.0)
        if co in D['co_shed'] and rl > 0:
            req = req - rl * m.unserved[co, t]          # only served load
        if rs > 0:
            req = req + rs * pyen.quicksum(m.pro_p_out[k + (t,)] for k in out_by_co[co]
                                           if k[:2] in ren_set)
        head = []
        if co in D['co_in']:
            ub = D['imp_ub'][co][t]
            if ub is None:
                return pyen.Constraint.Skip           # unlimited grid headroom
            if ub > 0:
                head.append(ub - m.ext_p_in[co, t])
        for k in out_by_co[co]:
            pk = k[:2]
            if pk in ren_set:
                continue
            cap = m.pro_on_cap[pk + (t,)] if pk in pl_set else m.pro_cap[pk]
            head.append(D['r_out'][k] * (cap - m.pro_p_flow[pk + (t,)]))
        head += [m.sto_res[s + (t,)] for s in sto_by_co[co]]
        if co in D['co_resshort']:
            head.append(m.res_short[co, t])
        if not head:
            raise ValueError(f"Operating reserve for '{co}' requested, but no "
                             f"dispatchable process, storage or grid can provide it")
        return pyen.quicksum(head) >= req
    m.reserve = pyen.Constraint(m.co_res, m.t, rule=reserve_rule)

    # ================= COMMODITY BALANCE =================
    # supply - consumption == demand   (dual = marginal cost of the commodity)
    def balance_rule(m, co, t):
        terms = []
        terms += [m.pro_p_out[k + (t,)] for k in out_by_co[co]]
        terms += [-m.pro_p_in[k + (t,)] for k in in_by_co[co]]
        terms += [m.sto_p_out[s + (t,)] - m.sto_p_in[s + (t,)] for s in sto_by_co[co]]
        if co in D['co_in']:
            terms.append(m.ext_p_in[co, t])
        if co in D['co_out']:
            terms.append(-m.ext_p_out[co, t])
        if co in D['co_shed']:
            terms.append(m.unserved[co, t])
        if co in D['co_dump']:
            terms.append(-m.dump[co, t])
        dem = D['demand'].get(co, {}).get(t, 0.0)
        if not terms:
            if abs(dem) > 1e-9:
                raise ValueError(f"Demand for '{co}' at t={t} cannot be supplied")
            return pyen.Constraint.Skip
        return pyen.quicksum(terms) == dem
    m.co_balance = pyen.Constraint(m.co_bal, m.t, rule=balance_rule)

    # ================= COSTS =================
    def cost_rule(m, ct):
        if ct == 'Invest':
            expr = pyen.quicksum(m.pro_cap_new[k] * (P[k]['cost-inv'] * P[k]['annuity_factor'])
                                 for k in P) \
                + pyen.quicksum(m.sto_cap_p_new[k] * (S[k]['cost-inv-p'] * S[k]['annuity_factor'])
                                + m.sto_cap_e_new[k] * (S[k]['cost-inv-e'] * S[k]['annuity_factor'])
                                for k in S)
        elif ct == 'Fix costs':
            expr = pyen.quicksum(m.pro_cap[k] * P[k]['cost-fix'] for k in P) \
                + pyen.quicksum(m.sto_cap_p[k] * S[k]['cost-fix-p']
                                + m.sto_cap_e[k] * S[k]['cost-fix-e'] for k in S)
        elif ct == 'Var costs':
            expr = pyen.quicksum(m.pro_p_flow[k + (t,)] * (P[k]['cost-var'] * p2e / yf)
                                 for k in P if P[k]['cost-var'] != 0 for t in T) \
                + pyen.quicksum((m.sto_p_in[k + (t,)] + m.sto_p_out[k + (t,)])
                                * (S[k]['cost-var'] * p2e / yf)
                                for k in S if S[k]['cost-var'] != 0 for t in T)
        elif ct == 'Import':
            expr = pyen.quicksum(m.ext_p_in[c, t] * (D['price_in'][c][t] * p2e / yf)
                                 for c in D['co_in'] for t in T)
        elif ct == 'Export':
            expr = -pyen.quicksum(m.ext_p_out[c, t] * (D['price_out'][c][t] * p2e / yf)
                                  for c in D['co_out'] for t in T)
        elif ct == 'Demand charges':
            expr = pyen.quicksum(m.ext_dr_max[c] * E[c]['demand-rate'] for c in D['co_dr'])
        elif ct in ('Process fee', 'Pro subsidy'):
            sign = 1 if ct == 'Process fee' else -1
            expr = pyen.quicksum(pcl_energy(m, *key) * (d['fee'] / yf)
                                 for key, d in D['proclass'].items()
                                 if d['members'] and d['fee'] * sign > 0)
        elif ct == 'Unserved energy':
            expr = pyen.quicksum(m.unserved[c, t] * (REL[c]['voll'] * p2e / yf)
                                 for c in D['co_shed'] for t in T)
        elif ct == 'Dump':
            expr = pyen.quicksum(m.dump[c, t] * (REL[c]['dump-cost'] * p2e / yf)
                                 for c in D['co_dump'] for t in T)
        elif ct == 'Reserve shortfall':
            expr = pyen.quicksum(m.res_short[c, t] * (REL[c]['reserve-penalty'] * p2e / yf)
                                 for c in D['co_resshort'] for t in T)
        elif ct == 'Terminal value':
            expr = -pyen.quicksum(m.sto_e_cont[k + (t_end,)] * (D['terminal_value'][k] / yf)
                                  for k in S)
        else:
            raise NotImplementedError(f'Unknown cost type {ct}')
        return m.costs[ct] == expr
    m.cost_sum = pyen.Constraint(m.cost_type, rule=cost_rule)

    m.obj = pyen.Objective(expr=pyen.quicksum(m.costs[c] for c in cost_types),
                           sense=pyen.minimize, doc='total annualised cost')

    # duals (marginal prices) are only meaningful for pure LPs
    is_mip = bool(D['pro_pl'] or D['pro_mc'] or D['sto_mc']
                  or D['co_stoexcl'] or D['co_gridexcl'])
    m.is_mip = is_mip
    if not is_mip:
        m.dual = pyen.Suffix(direction=pyen.Suffix.IMPORT)
    return m


def _ub(x):
    return float(x) if _fin(x) else None


############################################################################
# RESULTS
############################################################################

class OptimaResult:
    """Solver-independent container for all results of one run."""

    def __init__(self, D, caps, sched, costs, duals, status='optimal'):
        self.D = D
        self.caps = caps
        self.sched = sched
        self.costs = costs
        self.duals = duals
        self.status = status
        self.inputfile = D['input_file']
        self.tb = D['tb']


def _vals(var):
    return {k: (0.0 if v is None else float(v)) for k, v in var.extract_values().items()}


def extract_results(m):
    """Pull all relevant values out of a solved model into a OptimaResult."""
    D = m.D
    caps = {
        'pro_cap': _vals(m.pro_cap), 'pro_cap_new': _vals(m.pro_cap_new),
        'sto_cap_p': _vals(m.sto_cap_p), 'sto_cap_p_new': _vals(m.sto_cap_p_new),
        'sto_cap_e': _vals(m.sto_cap_e), 'sto_cap_e_new': _vals(m.sto_cap_e_new),
    }
    sched = {
        'pro_flow': _vals(m.pro_p_flow), 'pro_in': _vals(m.pro_p_in),
        'pro_out': _vals(m.pro_p_out), 'ext_in': _vals(m.ext_p_in),
        'ext_out': _vals(m.ext_p_out), 'sto_in': _vals(m.sto_p_in),
        'sto_out': _vals(m.sto_p_out), 'sto_e': _vals(m.sto_e_cont),
        'unserved': _vals(m.unserved), 'dump': _vals(m.dump), 'run': _vals(m.pro_run),
        'res_short': _vals(m.res_short),
    }
    costs = pd.Series(_vals(m.costs), name='costs')
    costs.index.name = 'cost_type'
    duals = {}
    if hasattr(m, 'dual'):
        f = D['year_factor'] / D['p2e']
        for idx, con in m.co_balance.items():
            try:
                v = m.dual.get(con)
            except Exception:
                v = None
            if v is not None:
                duals[idx] = float(v) * f
    return OptimaResult(D, caps, sched, costs, duals,
                       status=getattr(m, 'solver_status', 'optimal'))


def _as_result(prob):
    if isinstance(prob, OptimaResult):
        return prob
    if getattr(prob, 'optima_result', None) is None:
        prob.optima_result = extract_results(prob)
    return prob.optima_result


def _state_at(R, t, prev):
    """State at the end of timestep t, for the next rolling-horizon window."""
    D = R.D
    state = {'sto_e': {k: R.sched['sto_e'][k + (t,)] for k in D['sto']},
             'run': {k: R.sched['run'].get(k + (t,), 0) for k in D['pro_pl']},
             'p_max': dict((prev or {}).get('p_max', {}))}
    for co in D['co_dr']:
        peak = state['p_max'].get(co, D['ext'][co]['p-max-initial'])
        for te, ts in D['dr_int'][co]:
            done = [x for x in ts if x <= t]
            if done:
                v = D['drf'][co][te] * np.mean([R.sched['ext_in'][co, x] for x in done])
                peak = max(peak, v)
        state['p_max'][co] = peak
    return state


def evaluate_costs(D, R):
    """Recompute annualised costs from a schedule (used for rolling horizon)."""
    T, p2e, yf = D['T'], D['p2e'], D['year_factor']
    P, S, E, REL = D['pro'], D['sto'], D['ext'], D['rel']
    sc, cp = R.sched, R.caps
    c = dict.fromkeys(BASE_COST_TYPES, 0.0)
    c['Invest'] = sum(cp['pro_cap_new'].get(k, 0) * P[k]['cost-inv'] * P[k]['annuity_factor']
                      for k in P) + \
        sum(cp['sto_cap_p_new'].get(k, 0) * S[k]['cost-inv-p'] * S[k]['annuity_factor']
            + cp['sto_cap_e_new'].get(k, 0) * S[k]['cost-inv-e'] * S[k]['annuity_factor']
            for k in S)
    c['Fix costs'] = sum(cp['pro_cap'].get(k, 0) * P[k]['cost-fix'] for k in P) + \
        sum(cp['sto_cap_p'].get(k, 0) * S[k]['cost-fix-p']
            + cp['sto_cap_e'].get(k, 0) * S[k]['cost-fix-e'] for k in S)
    c['Var costs'] = sum(sc['pro_flow'].get(k + (t,), 0) * P[k]['cost-var'] for k in P for t in T) \
        * p2e / yf + sum((sc['sto_in'].get(k + (t,), 0) + sc['sto_out'].get(k + (t,), 0))
                         * S[k]['cost-var'] for k in S for t in T) * p2e / yf
    c['Import'] = sum(sc['ext_in'].get((co, t), 0) * D['price_in'][co][t]
                      for co in D['co_in'] for t in T) * p2e / yf
    c['Export'] = -sum(sc['ext_out'].get((co, t), 0) * D['price_out'][co][t]
                       for co in D['co_out'] for t in T) * p2e / yf
    for co in D['co_dr']:
        peak = E[co]['p-max-initial']
        for te, ts in D['dr_int'][co]:
            peak = max(peak, D['drf'][co][te] * np.mean([sc['ext_in'].get((co, x), 0) for x in ts]))
        c['Demand charges'] += peak * E[co]['demand-rate']
    for key, d in D['proclass'].items():
        name = 'in' if d['Direction'].lower().startswith('in') else 'out'
        e = sum(sc['pro_' + name].get(k + (t,), 0) for k in d['members'] for t in T) * p2e
        if d['fee'] > 0:
            c['Process fee'] += e * d['fee'] / yf
        elif d['fee'] < 0:
            c['Pro subsidy'] += e * d['fee'] / yf
    if D['co_shed']:
        c['Unserved energy'] = sum(sc['unserved'].get((co, t), 0) * REL[co]['voll']
                                   for co in D['co_shed'] for t in T) * p2e / yf
    if D['co_resshort']:
        c['Reserve shortfall'] = sum(sc.get('res_short', {}).get((co, t), 0) * REL[co]['reserve-penalty']
                                     for co in D['co_resshort'] for t in T) * p2e / yf
    if D['co_dump']:
        c['Dump'] = sum(sc['dump'].get((co, t), 0) * REL[co]['dump-cost']
                        for co in D['co_dump'] for t in T) * p2e / yf
    s = pd.Series(c, name='costs')
    s.index.name = 'cost_type'
    return s


def get_capacities(prob):
    """Capacities as dict, to be passed as ``capacities=`` for operation runs."""
    R = _as_result(prob)
    return {'process': dict(R.caps['pro_cap']),
            'storage': {k: (R.caps['sto_cap_p'][k], R.caps['sto_cap_e'][k])
                        for k in R.caps['sto_cap_e']}}


def read_capacities(resultfile):
    """Read capacities from an EUnixOptima result workbook (for operation runs)."""
    xls = pd.ExcelFile(resultfile)
    cpro = xls.parse('Process caps')
    csto = xls.parse('Storage caps')
    return {'process': {(str(r['pro_name']), int(r['pro_num'])): float(r['pro_cap'])
                        for _, r in cpro.iterrows()},
            'storage': {(str(r['storage_name']), str(r['commodity']), int(r['storage_num'])):
                        (float(r['sto_cap_p']), float(r['sto_cap_e']))
                        for _, r in csto.iterrows()}}


def get_constants(prob):
    """costs (Series), cpro, csto (DataFrames) of a solved model/result."""
    R = _as_result(prob)
    D = R.D
    cpro = pd.DataFrame(
        [(k[0], k[1], R.caps['pro_cap'][k], R.caps['pro_cap_new'][k],
          D['pro'][k]['cap-installed']) for k in D['pro']],
        columns=['pro_name', 'pro_num', 'pro_cap', 'pro_cap_new', 'pro_cap_installed']
    ).set_index(['pro_name', 'pro_num'])
    csto = pd.DataFrame(
        [(k[0], k[1], k[2], R.caps['sto_cap_p'][k], R.caps['sto_cap_p_new'][k],
          R.caps['sto_cap_e'][k], R.caps['sto_cap_e_new'][k]) for k in D['sto']],
        columns=['storage_name', 'commodity', 'storage_num', 'sto_cap_p', 'sto_cap_p_new',
                 'sto_cap_e', 'sto_cap_e_new']
    ).set_index(['storage_name', 'commodity', 'storage_num'])
    return R.costs, cpro, csto


def _label(k):
    return f'{k[0]}' if k[1] == 1 else f'{k[0]}#{k[1]}'


def get_timeseries(prob, timesteps=None):
    """Wide timeseries DataFrames: demand, ext, pro, sto (index = timestep)."""
    R = _as_result(prob)
    D = R.D
    T = timesteps if timesteps is not None else D['T']
    sc = R.sched
    demand = pd.DataFrame({co: [D['demand'][co][t] for t in T] for co in D['co_dem']}, index=T)
    ext = {}
    for co in D['co_in']:
        ext[f'import {co}'] = [sc['ext_in'].get((co, t), 0) for t in T]
    for co in D['co_out']:
        ext[f'export {co}'] = [sc['ext_out'].get((co, t), 0) for t in T]
    if 'ext_in_plan' in sc:            # rolling horizon with forecasts
        for co in D['co_in']:
            ext[f'import {co} (plan)'] = [sc['ext_in_plan'].get((co, t), 0) for t in T]
        for co in D['co_out']:
            ext[f'export {co} (plan)'] = [sc['ext_out_plan'].get((co, t), 0) for t in T]
    for co in D['co_shed']:
        ext[f'unserved {co}'] = [sc['unserved'].get((co, t), 0) for t in T]
    for co in D['co_dump']:
        ext[f'dump {co}'] = [sc['dump'].get((co, t), 0) for t in T]
    ext = pd.DataFrame(ext, index=T)
    pro = {}
    for k in D['r_in']:
        pro[f'{_label(k[:2])} {k[2]} in'] = [sc['pro_in'].get(k + (t,), 0) for t in T]
    for k in D['r_out']:
        pro[f'{_label(k[:2])} {k[2]} out'] = [sc['pro_out'].get(k + (t,), 0) for t in T]
    for k in D['pro_pl']:
        pro[f'{_label(k)} run'] = [sc['run'].get(k + (t,), 0) for t in T]
    pro = pd.DataFrame(pro, index=T)
    sto = {}
    for k in D['sto']:
        lab = f'{k[0]}' if k[2] == 1 else f'{k[0]}#{k[2]}'
        sto[f'{lab} {k[1]} charge'] = [sc['sto_in'].get(k + (t,), 0) for t in T]
        sto[f'{lab} {k[1]} discharge'] = [sc['sto_out'].get(k + (t,), 0) for t in T]
        sto[f'{lab} {k[1]} content'] = [sc['sto_e'].get(k + (t,), 0) for t in T]
    sto = pd.DataFrame(sto, index=T)
    for df in (demand, ext, pro, sto):
        df.index.name = 't'
    return demand, ext, pro, sto


def get_balance(prob, co, timesteps=None):
    """Signed power balance of commodity co (supply +, consumption -, kW).

    Column 'Demand' holds the (positive) demand; all other columns sum up to
    the demand in every timestep.
    """
    R = _as_result(prob)
    D = R.D
    T = timesteps if timesteps is not None else D['T']
    sc = R.sched
    cols = {'Demand': [D['demand'].get(co, {}).get(t, 0.0) for t in T]}

    def add(name, vals):
        if name in cols:
            cols[name] = [a + b for a, b in zip(cols[name], vals)]
        else:
            cols[name] = vals
    if co in D['co_in']:
        add('Import', [sc['ext_in'].get((co, t), 0) for t in T])
    for k in D['r_out']:
        if k[2] == co:
            add(k[0], [sc['pro_out'].get(k + (t,), 0) for t in T])
    for k in D['sto']:
        if k[1] == co:
            add(k[0], [sc['sto_out'].get(k + (t,), 0) - sc['sto_in'].get(k + (t,), 0) for t in T])
    if co in D['co_shed']:
        add('Unserved', [sc['unserved'].get((co, t), 0) for t in T])
    for k in D['r_in']:
        if k[2] == co:
            name = k[0] if k[0] not in cols else f'{k[0]} (in)'
            add(name, [-sc['pro_in'].get(k + (t,), 0) for t in T])
    if co in D['co_out']:
        add('Export', [-sc['ext_out'].get((co, t), 0) for t in T])
    if co in D['co_dump']:
        add('Dump', [-sc['dump'].get((co, t), 0) for t in T])
    df = pd.DataFrame(cols, index=T)
    df.index.name = 't'
    return df


def get_soc(prob, co, timesteps=None):
    """Energy content (kWh) of all storages of commodity co, summed per name."""
    R = _as_result(prob)
    D = R.D
    T = timesteps if timesteps is not None else D['T']
    cols = defaultdict(lambda: np.zeros(len(T)))
    for k in D['sto']:
        if k[1] == co:
            cols[k[0]] = cols[k[0]] + np.array([R.sched['sto_e'].get(k + (t,), 0) for t in T])
    df = pd.DataFrame(dict(cols), index=T)
    df.index.name = 't'
    return df


def get_prices(prob):
    """Marginal cost (EUR/kWh) of each balanced commodity, LP only."""
    R = _as_result(prob)
    if not R.duals:
        return pd.DataFrame()
    df = pd.Series(R.duals).unstack(0)
    df.index.name = 't'
    return df


def get_kpis(prob):
    """HOMER-style key performance indicators (annualised values)."""
    R = _as_result(prob)
    D = R.D
    T, p2e, yf = D['T'], D['p2e'], D['year_factor']
    sc = R.sched
    total = float(R.costs.sum())
    sysp = D['system']
    i, n = sysp['discount-rate'], sysp['project-lifetime']
    crf = annuity_factor(n, i)
    rows = [
        ('General', 'System type', sysp['system-type'], ''),
        ('General', 'Mode', sysp['mode'], ''),
        ('General', 'Grid connected', 'yes' if sysp['grid-connected'] else 'no', ''),
        ('General', 'Simulated period', len(T) * D['tb'] / 3600, 'h'),
        ('General', 'Annualisation factor (period/year)', yf, '-'),
        ('Economics', 'Total annualised cost', total, 'EUR/a'),
        ('Economics', f'Net present cost ({n:g} a, {i:.1%})', total / crf, 'EUR'),
    ]
    served_all = 0.0
    for co in D['co_bal']:
        dem = sum(D['demand'].get(co, {}).get(t, 0.0) for t in T) * p2e / yf
        uns = sum(sc['unserved'].get((co, t), 0) for t in T) * p2e / yf
        served_all += max(dem - uns, 0) if co in D['co_dem'] else 0
        imp = sum(sc['ext_in'].get((co, t), 0) for t in T) * p2e / yf if co in D['co_in'] else 0
        exp = sum(sc['ext_out'].get((co, t), 0) for t in T) * p2e / yf if co in D['co_out'] else 0
        prod = sum(sc['pro_out'].get(k + (t,), 0) for k in D['r_out'] if k[2] == co
                   for t in T) * p2e / yf
        ren = sum(sc['pro_out'].get(k + (t,), 0) for k in D['r_out']
                  if k[2] == co and k[:2] in set(D['pro_ren']) for t in T) * p2e / yf
        if dem == 0 and imp == 0 and prod == 0:
            continue
        g = f'Commodity {co}'
        rows += [(g, 'Demand', dem, 'kWh/a'),
                 (g, 'Unserved demand', uns, 'kWh/a'),
                 (g, 'Unserved fraction', uns / dem if dem > 0 else 0.0, '-'),
                 (g, 'Local production', prod, 'kWh/a'),
                 (g, 'Renewable production', ren, 'kWh/a'),
                 (g, 'Renewable fraction of supply',
                  ren / (prod + imp) if prod + imp > 0 else 0.0, '-')]
        if co in D['co_in']:
            peak = max(sc['ext_in'].get((co, t), 0) for t in T)
            rows += [(g, 'Import', imp, 'kWh/a'), (g, 'Peak import', peak, 'kW')]
        if co in D['co_out']:
            rows += [(g, 'Export', exp, 'kWh/a')]
        if co in D['co_resshort']:
            rows += [(g, 'Operating reserve shortfall',
                      sum(sc.get('res_short', {}).get((co, t), 0) for t in T) * p2e / yf, 'kWh/a')]
        if co in D['co_dump']:
            rows += [(g, 'Dumped surplus',
                      sum(sc['dump'].get((co, t), 0) for t in T) * p2e / yf, 'kWh/a')]
        curt = 0.0
        for k in D['r_out']:
            if k[2] != co or k[:2] not in set(D['pro_ren']):
                continue
            for ki in D['r_in']:
                if ki[:2] == k[:2] and ki[2] in D['supim']:
                    ratio = D['r_out'][k] / D['r_in'][ki]
                    cap = R.caps['pro_cap'][k[:2]]
                    curt += sum(max(cap * D['supim'][ki[2]][t] * D['r_in'][ki]
                                    - sc['pro_in'].get(ki + (t,), 0), 0) for t in T) * ratio
        if curt > 0:
            rows.append((g, 'Curtailed renewable potential', curt * p2e / yf, 'kWh/a'))
        for k in D['sto']:
            if k[1] != co:
                continue
            thr = sum(sc['sto_out'].get(k + (t,), 0) for t in T) * p2e / yf
            ce = R.caps['sto_cap_e'][k]
            rows += [(g, f'Storage {_label((k[0], k[2]))} throughput', thr, 'kWh/a'),
                     (g, f'Storage {_label((k[0], k[2]))} equiv. full cycles',
                      thr / (ce * D['sto'][k]['DOD']) if ce > 1e-6 else 0.0, '1/a')]
    rows.insert(7, ('Economics', 'Cost per kWh of served demand (all demand commodities)',
                    total / served_all if served_all > 0 else float('nan'), 'EUR/kWh'))
    return pd.DataFrame(rows, columns=['Group', 'KPI', 'Value', 'Unit']).set_index(['Group', 'KPI'])


############################################################################
# SAVE RESULTS
############################################################################

def prepare_result_directory(result_folder, result_name):
    """Create a time-stamped directory 'result_folder/result_name-TIMESTAMP'."""
    now = datetime.now().strftime('%Y%m%dT%H%M%S')
    result_dir = os.path.join(result_folder, f'{result_name}-{now}')
    os.makedirs(result_dir, exist_ok=True)
    return result_dir


def _sheet(name):
    for ch in '[]:*?/\\':
        name = name.replace(ch, '_')
    return name[:31]


def report(prob, dir):
    """Write all results to an Excel workbook in dir; returns its path."""
    print('Save Results to Reportfile...')
    t0 = time.time()
    R = _as_result(prob)
    D = R.D
    inputfilename = os.path.splitext(os.path.split(str(R.inputfile))[1])[0]
    now = datetime.now().strftime('%Y%m%dT%H%M%S')
    resultfile = os.path.join(dir, f'result-{inputfilename}-{now}.xlsx')

    info = pd.DataFrame({'Data': [time.asctime(), R.inputfile, R.tb, D['start'], D['end'],
                                  R.status, ','.join(D['co_dem'])]},
                        index=['Date', 'Input File Name', 'timebase', 'start', 'end',
                               'solver status', 'demand commodities'])
    costs, cpro, csto = get_constants(R)
    demand, ext, pro, sto = get_timeseries(R)

    with pd.ExcelWriter(resultfile) as writer:
        info.to_excel(writer, sheet_name='Info')
        get_kpis(R).to_excel(writer, sheet_name='KPIs', merge_cells=False)
        costs.to_frame().to_excel(writer, sheet_name='Costs')
        cpro.to_excel(writer, sheet_name='Process caps', merge_cells=False)
        csto.to_excel(writer, sheet_name='Storage caps', merge_cells=False)
        for co in D['co_bal']:
            bal = get_balance(R, co)
            if (bal.abs().to_numpy().sum()) > 0:
                bal.to_excel(writer, sheet_name=_sheet(f'Balance {co}'))
            soc = get_soc(R, co)
            if not soc.empty:
                soc.to_excel(writer, sheet_name=_sheet(f'SOC {co}'))
        prices = get_prices(R)
        if not prices.empty:
            prices.to_excel(writer, sheet_name='Marginal prices')
        ext.to_excel(writer, sheet_name='External timeseries')
        pro.to_excel(writer, sheet_name='Process timeseries')
        sto.to_excel(writer, sheet_name='Storage timeseries')
        demand.to_excel(writer, sheet_name='Demand timeseries')

    print(f'Results Saved to {resultfile}. Time: {time.time() - t0:.1f} s')
    return resultfile


############################################################################
# PLOT
############################################################################

COLOURS = {
    0: 'lightsteelblue', 1: 'cornflowerblue', 2: 'royalblue', 3: 'lightgreen',
    4: 'salmon', 5: 'mediumseagreen', 6: 'orchid', 7: 'burlywood',
    8: 'palegoldenrod', 9: 'darkkhaki', 10: 'lightskyblue', 11: 'firebrick',
    12: 'blue', 13: 'darkgreen'}
_PALETTE = ['#f28e2b', '#59a14f', '#edc948', '#e15759', '#76b7b2', '#b07aa1',
            '#9c755f', '#ff9da7', '#bab0ac', '#86bcb6', '#d37295', '#4e79a7']
_FIXED = {'Import': COLOURS[1], 'Export': COLOURS[2], 'Unserved': 'firebrick',
          'Dump': 'dimgray', 'Demand': 'k'}


def _colour(name, names):
    if name in _FIXED:
        return _FIXED[name]
    base = name.replace(' (in)', '')
    others = sorted({n.replace(' (in)', '') for n in names if n not in _FIXED})
    return _PALETTE[others.index(base) % len(_PALETTE)] if base in others else 'gray'


def _plot_source(prob, resultfile):
    if (prob is None) == (resultfile is None):
        raise ValueError('please specify EITHER "prob" or "resultfile"')
    return _as_result(prob) if prob is not None else pd.ExcelFile(resultfile)


def _load_balance(src, co, timesteps):
    if isinstance(src, OptimaResult):
        bal, soc, tb = get_balance(src, co), get_soc(src, co), src.tb
    else:
        names = src.sheet_names
        bal = src.parse(_sheet(f'Balance {co}'), index_col=0)
        soc = (src.parse(_sheet(f'SOC {co}'), index_col=0)
               if _sheet(f'SOC {co}') in names else pd.DataFrame(index=bal.index))
        tb = float(src.parse('Info', index_col=0).loc['timebase'].values[0])
    if timesteps is not None:
        bal, soc = bal.loc[list(timesteps)], soc.loc[list(timesteps)]
    return bal, soc, tb


def plot_timeseries(co, prob=None, resultfile=None, timesteps=None, fontsize=16, show=True):
    """Stacked power balance of commodity co plus storage content."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    src = _plot_source(prob, resultfile)
    bal, soc, tb = _load_balance(src, co, timesteps)
    demand = bal.pop('Demand')
    bal = bal.loc[:, bal.abs().max() > 1e-3]
    created = bal.clip(lower=0)
    consumed = (-bal).clip(upper=None).clip(lower=0)
    created = created.loc[:, created.max() > 1e-3]
    consumed = consumed.loc[:, consumed.max() > 1e-3]
    soc = soc.loc[:, soc.max() > 1e-3] if not soc.empty else soc
    names = list(bal.columns)
    x = bal.index.to_numpy()

    fig = plt.figure(figsize=(11, 7))
    if soc.empty:
        gs = mpl.gridspec.GridSpec(1, 2, width_ratios=[5, 1])
    else:
        gs = mpl.gridspec.GridSpec(2, 2, height_ratios=[2, 1], width_ratios=[5, 1])
    ax0 = plt.subplot(gs[0])
    handles = [mpl.lines.Line2D([0], [0], color='k', lw=2)]
    labels = ['Demand']
    if not created.empty:
        sp = ax0.stackplot(step_edit_x(x), step_edit_y(created.to_numpy().T), linewidth=0.15)
        for k, name in enumerate(created.columns):
            sp[k].set_facecolor(_colour(name, names))
            sp[k].set_edgecolor((.5, .5, .5))
            handles.append(mpl.patches.Rectangle((0, 0), 0, 0, facecolor=_colour(name, names)))
            labels.append(name)
    if not consumed.empty:
        sp = ax0.stackplot(step_edit_x(x), step_edit_y(-consumed.to_numpy().T), linewidth=0.15)
        for k, name in enumerate(consumed.columns):
            sp[k].set_facecolor(_colour(name, names))
            sp[k].set_edgecolor((.5, .5, .5))
            if name not in labels:
                handles.append(mpl.patches.Rectangle((0, 0), 0, 0, facecolor=_colour(name, names)))
                labels.append(name)
    ax0.plot(step_edit_x(x), step_edit_y(demand.to_numpy()), lw=1.6, color='k')
    axes = [ax0]
    if not soc.empty:
        ax1 = plt.subplot(gs[2], sharex=ax0)
        sp = ax1.stackplot(step_edit_x(x), step_edit_y(soc.to_numpy().T), linewidth=0.15)
        for k, name in enumerate(soc.columns):
            sp[k].set_facecolor(_colour(name, names))
        ax1.set_ylabel('Energy (kWh)', fontsize=fontsize)
        axes.append(ax1)
    ax0.legend(handles, labels, frameon=False, loc=2, bbox_to_anchor=(1.0, 1.0),
               borderaxespad=0., fontsize=fontsize - 4)
    ax0.set_title(f'Power balance of commodity {co}', fontsize=fontsize)
    ax0.set_ylabel('Power (kW)', fontsize=fontsize)
    fmt = mpl.ticker.FuncFormatter(lambda v, pos: f'{int(v):,d}')
    for ax in axes:
        ax.set_xlim((x[0], x[-1] + 1))
        ax.grid(alpha=0.4)
        ax.tick_params(labelsize=fontsize - 2)
        ax.yaxis.set_major_formatter(fmt)
        if ax is axes[-1]:
            ax.set_xlabel('Time (h)', fontsize=fontsize)
            ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(
                lambda v, pos: f'{int(v * tb / 3600.0):,d}'))
        else:
            plt.setp(ax.get_xticklabels(), visible=False)
    fig.tight_layout()
    _show(show)
    return fig


def plot_energy(co, prob=None, resultfile=None, timesteps=None, fontsize=16, show=True):
    """Bar plot of produced/imported vs. consumed/exported energy of co."""
    import matplotlib.pyplot as plt
    src = _plot_source(prob, resultfile)
    bal, soc, tb = _load_balance(src, co, timesteps)
    demand = bal.pop('Demand')
    e = tb / 3600.0
    created = bal.clip(lower=0).sum() * e
    consumed = (-bal).clip(lower=0).sum() * e
    consumed = pd.concat([pd.Series({'Demand': demand.sum() * e}), consumed])
    created, consumed = created[created > 1e-1], consumed[consumed > 1e-1]
    names = list(bal.columns)

    fig, (ax0, ax1) = plt.subplots(1, 2, sharey=True, figsize=(11, 7))
    fig.suptitle(f'Energy balance of commodity {co}', fontsize=fontsize)
    for ax, series, label in ((ax0, created, 'produced / imported / discharged'),
                              (ax1, consumed, 'consumed / exported / charged')):
        bottom = 0
        for name, v in series.items():
            ax.bar(1, v, bottom=bottom, color=('lightgray' if name == 'Demand'
                                               else _colour(name, names)), label=name)
            bottom += v
        h, l = ax.get_legend_handles_labels()
        ax.legend(h[::-1], l[::-1], fontsize=fontsize - 4)
        ax.set_xlabel(label, fontsize=fontsize - 2)
        ax.set_xticks([])
        ax.grid(axis='y', alpha=0.4)
    ax0.set_ylabel('Energy (kWh) in simulated period', fontsize=fontsize - 2)
    fig.tight_layout()
    _show(show)
    return fig


def plot_cap(prob=None, resultfile=None, fontsize=16, show=True):
    """Horizontal bars of installed and new capacities."""
    import matplotlib.pyplot as plt
    src = _plot_source(prob, resultfile)
    if isinstance(src, OptimaResult):
        _, cpro, csto = get_constants(src)
    else:
        cpro = src.parse('Process caps', index_col=[0, 1])
        csto = src.parse('Storage caps', index_col=[0, 1, 2])
    cpro = cpro.groupby(level=0).sum() if not cpro.empty else cpro
    csto = csto.groupby(level=0).sum() if not csto.empty else csto
    cpro = cpro[cpro['pro_cap'] > 1e-1] if not cpro.empty else cpro
    csto = csto[csto['sto_cap_e'] > 1e-1] if not csto.empty else csto

    panels = []
    if not cpro.empty:
        panels.append(('Process power capacity (kW)', cpro['pro_cap'], cpro['pro_cap_new']))
    if not csto.empty:
        panels.append(('Storage power capacity (kW)', csto['sto_cap_p'], csto['sto_cap_p_new']))
        panels.append(('Storage energy capacity (kWh)', csto['sto_cap_e'], csto['sto_cap_e_new']))
    fig = plt.figure(figsize=(11, 7))
    if not panels:
        return fig
    for i, (title, tot, new) in enumerate(panels):
        ax = fig.add_subplot(len(panels), 1, i + 1)
        y = np.arange(len(tot))
        ax.barh(y, tot - new, color=COLOURS[1], label='Installed')
        ax.barh(y, new, left=tot - new, color=COLOURS[3], label='New')
        ax.set_yticks(y)
        ax.set_yticklabels(tot.index, fontsize=fontsize - 4)
        ax.set_xlabel(title, fontsize=fontsize - 2)
        ax.grid(axis='x', alpha=0.4)
        if i == 0:
            ax.legend(fontsize=fontsize - 4)
    fig.tight_layout()
    _show(show)
    return fig


def plot_costs(prob=None, resultfile=None, fontsize=16, show=True):
    """Expenses, revenues and total annual cost."""
    import matplotlib.pyplot as plt
    src = _plot_source(prob, resultfile)
    costs = src.costs if isinstance(src, OptimaResult) else \
        src.parse('Costs', index_col=0).iloc[:, 0]
    costs = costs[costs.abs() > 1e-6]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 7),
                             gridspec_kw={'width_ratios': [2, 2, 1]})
    fig.suptitle('Annual costs', fontsize=fontsize)
    names = list(costs.index)
    for ax, sel, label in ((axes[0], costs[costs > 0], 'expenses'),
                           (axes[1], -costs[costs < 0], 'revenues')):
        bottom = 0
        for name, v in sel.items():
            ax.bar(1, v, bottom=bottom, label=name, color=_PALETTE[names.index(name) % 12])
            bottom += v
        if len(sel):
            h, l = ax.get_legend_handles_labels()
            ax.legend(h[::-1], l[::-1], fontsize=fontsize - 4)
        ax.set_xlabel(label, fontsize=fontsize)
    total = costs.sum()
    axes[2].bar(1, total, color='steelblue')
    axes[2].text(1, total * 1.02, f'{int(total):,d}', ha='center', fontsize=fontsize - 2)
    axes[2].set_xlabel('total', fontsize=fontsize)
    axes[0].set_ylabel('EUR/a', fontsize=fontsize - 2)
    for ax in axes:
        ax.set_xticks([])
        ax.grid(axis='y', alpha=0.4)
    fig.tight_layout()
    _show(show)
    return fig


def _show(show):
    if show:
        import matplotlib.pyplot as plt
        try:
            plt.show(block=False)
        except TypeError:
            plt.show()


def result_figures(dir, prob=None, resultfile=None, timesteps=None, fontsize=16, show=False):
    """Create and save all standard plots to dir."""
    import matplotlib.pyplot as plt
    src = _plot_source(prob, resultfile)
    if isinstance(src, OptimaResult):
        commodities = [c for c in src.D['co_bal']
                       if get_balance(src, c).abs().to_numpy().sum() > 0]
    else:
        commodities = [s[len('Balance '):] for s in src.sheet_names if s.startswith('Balance ')]
    kw = dict(prob=prob, resultfile=resultfile, fontsize=fontsize, show=show)
    for co in commodities:
        for fn, suffix in ((plot_timeseries, 'timeseries'), (plot_energy, 'energy')):
            fig = fn(co, timesteps=timesteps, **kw)
            fig.savefig(os.path.join(dir, f'{co}-{suffix}.png'), dpi=110)
            if not show:
                plt.close(fig)
    for fn, name in ((plot_cap, 'capacities'), (plot_costs, 'costs')):
        fig = fn(**kw)
        fig.savefig(os.path.join(dir, f'{name}.png'), dpi=110)
        if not show:
            plt.close(fig)


def step_edit_x(x):
    """[1 2 3] -> [1 2 2 3 3 4] for step-shaped stack plots."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    dx = x[1] - x[0] if len(x) > 1 else 1.0
    edges = np.append(x, x[-1] + dx)
    return np.repeat(edges, 2)[1:-1]


def step_edit_y(y):
    """Repeat every value twice (1D or 2D, along the last axis)."""
    return np.repeat(np.asarray(y, dtype=float), 2, axis=-1)


############################################################################
# BACKWARD COMPATIBILITY (old ficus names)
############################################################################

run_ficus = run_optima
FicusResult = OptimaResult
