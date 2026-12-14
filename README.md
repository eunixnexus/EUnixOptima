# EUnixOptima: optimisation of households and microgrids

Optimization framework for microgrid, local grid, and industrial multi-commodity energy system planning. This project is still in progress and will be fully documented once it's done. Please contact the developer if you wish to discuss the project.

EUnixOptima is derived from the open-source energy system model **ficus** (TU München, github.com/yabata/ficus). See the License section at the end.

A Pyomo-based (MI)LP model for **sizing and operating** local energy systems:

| System type (`System` sheet → `system-type`) | Grid | Typical use |
|---|---|---|
| `standalone-household` | cut | off-grid home: PV + battery + backup genset |
| `grid-household` | connected | prosumer: self-consumption, dynamic tariffs, feed-in |
| `islanded-microgrid` | cut | village / site microgrid, diesel hybridisation |
| `grid-microgrid` | connected (with outages) | resilience, peak shaving, market participation |
| `custom` | as given in `Ext-Commodities` | the original ficus behaviour (default) |

There are two modes. **Planning** sizes the system and dispatches it at the same time (capacity expansion). **Operation** dispatches fixed capacities. Operation can run over the whole horizon or as a receding-horizon scheduler (`run_rolling_horizon`) for day-ahead or intraday trading.

All your existing workbooks run unchanged. Every new feature is switched on through **optional** sheets and columns.

---

## 1. Review of the original `ficus.py`

### Bugs that stop the model from building or make it wrong

| # | Where | Problem |
|---|---|---|
| 1 | `co_energy_consumption` | Indexed over `co_consumed × t` (4 indices) but the variable has 3. `energy_consumption()` returns a sum over all *t*. **Crashes at build time.** |
| 2 | `co_energy_production` | References `m.co_e_produced_detail`, which does not exist. **AttributeError.** |
| 3 | `get_pro_outputs` | Has no `return`, so `m.co_produced` is initialised with `None`. |
| 4 | 27+ of 49 constraints, incl. the objective | Defined **without `rule=`**: `co_power_balance`, `pro_p_input`/`output`, `pro_p_supim_input`, `pro_cap_new_min`, start-up equations, almost all storage equations, grid / demand-rate equations, `cost_sum`, `obj` … The old code relied on Pyomo's implicit `<name>_rule` lookup, which **Pyomo 6 removed**. On a current Pyomo these constraints are empty. The model would "solve" with no energy balance and no cost definition. |
| 5 | Commodity balance | For SupIm commodities the rule returns `0 == 0`. Pyomo rejects trivial boolean constraints. |
| 6 | Storage `DOD` | Used as the **upper** SOC bound (`e ≤ DOD·cap`), but depth of discharge is a **lower** bound (`e ≥ (1-DOD)·cap`). Results are the same only when DOD = 1. |
| 7 | `ext_min_operation_hours` | Sums interval *means* × p2e. Energy is under-counted by the factor `interval/timebase` (4× for gas with 3600 s / 900 s). |
| 8 | `initial-start` in `prepare_modeldata` | Operator precedence: `a & (b > 0) * 1` evaluates as `a & ((b>0)*1)`. |
| 9 | Process class capacity | Adds input **and** output capacities regardless of the class `Direction`. |
| 10 | `annuity_factor` | Defined twice. Divides by zero for `wacc = 0`. |

### Compatibility (pandas ≥ 2, Python 3, Linux/Mac)
`writer.save()`, `to_excel(writer, 'Sheet')` (positional sheet name), `DataFrame.as_matrix()`, chained assignment `info.loc['Date']['Data'] = …`, `Index | Index`, `random.choice(dict.keys())`, Pyomo `iteritems()`, and Windows-only paths `dir + '\\' + name` are all removed or broken in current versions.

### Performance and robustness
* Partload / Min-Cap binaries were created for **every** process and timestep as soon as the flag was on. They are now created only for processes that need them (`partload-min > 0`, start-up energy, min up/down time, `cap-new-min > 0`).
* `process.loc[...]` and `demand.loc[t][co]` were called inside loops over all timesteps. All data is now converted to dictionaries once.
* Missing or short timeseries gave a `KeyError` deep inside Pyomo. Now there is a clear message naming the sheet, column and first missing timestep. An infeasible model produces a message listing the usual causes.

---

## 2. What is new

| Feature | How to use | Notes |
|---|---|---|
| **System types** | `System` sheet, or `run_optima(..., system_type='islanded-microgrid')` | Off-grid types cut import/export of `grid-commodity`. Other fuels (diesel) stay purchasable. |
| **Grid outages / islanding events** | `Grid-Availability` sheet: Time × commodity, 0..1 | Multiplies import/export limits. 0 = outage. |
| **Load shedding (value of lost load)** | `Reliability` → `voll` (EUR/kWh) | Prevents infeasibility. Unserved energy is reported. Off-grid systems get `voll-default` if no row is given. |
| **Max. unserved fraction** | `Reliability` → `max-unserved-fraction` | HOMER's "maximum annual capacity shortage". Planning only. |
| **Operating reserve** | `Reliability` → `reserve-load`, `reserve-supim` | Spinning reserve = x % of load + y % of renewable output. Covered by headroom of **running** units, storage (power- and energy-limited) and grid import headroom. Shortfall is penalised with `reserve-penalty` (default = `voll`; empty voll = hard constraint). |
| **Dump load** | `Reliability` → `dump-cost` | Lets surplus (e.g. CHP heat) be dumped at a cost. |
| **Unit commitment** | `Process` → `partload-min`, `start-up-energy`, new `min-up-time`, `min-down-time` (h) | Tighter formulation than before: one linearised `cap·run` term per process instead of four big-M constraints per commodity. |
| **No simultaneous import/export** | `MIP-Equations` → row `Grid In-Out` = yes | Needed with negative prices. |
| **Operation mode** | `mode='operation'`, `capacities=get_capacities(prob)` or `read_capacities(resultfile)` | Dispatch only. Lifetime cycle limits are skipped; use storage `cost-var` as the degradation cost. |
| **Rolling horizon / MPC** | `run_rolling_horizon(file, horizon=48, step=24, capacities=…, forecast=fn)` | Carries SOC, unit status and the demand-charge peak between windows. Stored energy at the window end is valued at the cheapest alternative supply. With `forecast=`, each day is planned on forecasts and then **re-dispatched on actual data** (unit commitment kept). Planned vs. realised grid positions are reported. |
| **Marginal prices** | `get_prices(prob)` / sheet `Marginal prices` | Duals of the commodity balances in EUR/kWh (LP runs only). Use them as the internal value of energy for bidding. |
| **KPIs (HOMER-style)** | `get_kpis(prob)` / sheet `KPIs` | Total annualised cost, NPC, cost per kWh served, renewable fraction, unserved energy, curtailment, import/export and peak, battery throughput and equivalent cycles. |
| **Solver handling** | `opt='highs'` (default, free), `cplex`, `gurobi`, `cbc`, `glpk`; `mipgap=`, `timelimit=` | |
| **Time window override** | `run_optima(file, start=…, end=…)` | Quick tests on a few weeks of a yearly file. |

### Results workbook
`Info`, `KPIs`, `Costs`, `Process caps`, `Storage caps`, `Balance <commodity>` (signed power balance per timestep: supply +, consumption −), `SOC <commodity>`, `Marginal prices` (LP), `External / Process / Storage / Demand timeseries` (wide format, one column per flow).

---

## 3. Input reference for the new optional sheets

**System** (columns `Parameter`, `Value`)

| Parameter | Default | Meaning |
|---|---|---|
| system-type | custom | see table at the top |
| grid-connected | from type | yes / no, overrides the preset |
| grid-commodity | elec | commodity (or comma-separated list) cut when off-grid |
| mode | planning | planning / operation |
| project-lifetime | 20 | years, for NPC |
| discount-rate | 0.05 | for NPC |
| voll-default | 10 | EUR/kWh, off-grid systems without a Reliability row |
| terminal-soc | cyclic | storage end condition: cyclic / min / free / value |

**Reliability** (one row per commodity): `Commodity`, `voll`, `max-unserved-fraction`, `dump-cost`, `reserve-load`, `reserve-supim`, `reserve-penalty`. Empty cells mean "off".

**Grid-Availability**: `Time` plus one column per external commodity, values 0..1.

**MIP-Equations**: optional extra row `Grid In-Out`.

**Process**: optional columns `min-up-time`, `min-down-time` (hours).

---

## 4. Files

* `eunixoptima.py`: the model (`import eunixoptima as eo`; old names `run_ficus` and `FicusResult` still work)
* `run_eunixoptima.py`: examples (single run, system-type comparison, plan-then-operate with rolling horizon)
* `microgrid_template.xlsx`: 60 households, PV, wind, diesel genset, battery, 150 kW grid connection with 8 outages, hourly for one year
* `household_template.xlsx`: a single household with PV, battery and backup genset
* `make_templates.py`: regenerates both templates. Solar is the measured profile from `steel_mill_example.xlsx`. Load, wind, prices and outages are synthetic. Replace them with your data.

## 5. Practical notes
* For full-year 15-min models with binaries use CPLEX/Gurobi and `mipgap=0.01`. Closing the last 0.1 % of the gap usually costs far more time than it is worth.
* `Storage In-Out` binaries use big-M = `cap-installed-p + cap-new-max-p`. Realistic `cap-new-max-p` values (not 500000) make these MIPs much faster.
* Costs are annualised (EUR/a). Operating costs of a shorter horizon are scaled by `8760 h / horizon`, as in the original ficus.

---

## License

EUnixOptima is derived from **ficus** (Copyright (C) 2015 Dennis Atabay, github.com/yabata/ficus),
which is licensed under the GNU General Public License, version 3 or later. EUnixOptima is
therefore distributed under the same licence (GPL-3.0-or-later); see `LICENSE`.