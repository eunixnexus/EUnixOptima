"""
Generate EUnixOptima example input workbooks for households and microgrids.

    python make_templates.py <steel_mill_example.xlsx>

The solar profile is taken from the SupIm sheet of the given input workbook
(15-min, one year) and averaged to hourly values. Load, wind, prices and
grid outages are synthetic (fixed random seed) - replace them with your data.
"""
import sys
import numpy as np
import pandas as pd

H = 8760
rng = np.random.default_rng(42)
hours = np.arange(H)
hod = hours % 24
doy = hours // 24


def household_load(n_households):
    """Synthetic residential profile (kW), ~3.5 MWh/a per household."""
    daily = (0.25 + 0.35 * np.exp(-((hod - 7.5) / 1.5) ** 2)
             + 0.75 * np.exp(-((hod - 19.0) / 2.5) ** 2)
             + 0.15 * np.exp(-((hod - 13.0) / 2.0) ** 2))
    season = 1 + 0.25 * np.cos(2 * np.pi * (doy - 15) / 365)
    weekend = np.where((doy % 7) >= 5, 1.1, 1.0)
    noise = 1 + 0.25 / np.sqrt(n_households) * rng.standard_normal(H)
    load = daily * season * weekend * np.clip(noise, 0.4, 2.0)
    load = load / load.sum() * 3500 * n_households
    return np.round(load, 3)


def wind_profile():
    """AR(1) wind speed -> normalised power curve (kW/kW)."""
    v = np.zeros(H)
    mean = 6.0 + 1.5 * np.cos(2 * np.pi * (doy - 15) / 365)
    for t in range(1, H):
        v[t] = 0.95 * v[t - 1] + 0.05 * mean[t] + 0.6 * rng.standard_normal()
    v = np.clip(v, 0, None)
    p = np.clip((v - 3) / (12 - 3), 0, 1) ** 3
    p[v > 25] = 0
    return np.round(p, 4)


def outages(n, min_h, max_h):
    a = np.ones(H)
    for start in rng.choice(H - max_h, size=n, replace=False):
        a[start:start + rng.integers(min_h, max_h + 1)] = 0
    return a


def build(path, solar, spot, n_households, sizes, system_type, title):
    T = np.arange(1, H + 1)
    load = household_load(n_households)
    wind = wind_profile()
    sheets = {}
    sheets['Readme'] = pd.DataFrame({'EUnixOptima input': [
        title,
        'Hourly data for one year (timebase 3600 s). Solar from measured profile, '
        'load/wind/prices/outages synthetic.',
        'Change sheet "System" -> system-type to switch between standalone-household, '
        'grid-household, islanded-microgrid, grid-microgrid.',
        'All costs in EUR, powers in kW, energies in kWh.']})
    sheets['System'] = pd.DataFrame({
        'Parameter': ['system-type', 'grid-connected', 'grid-commodity', 'mode',
                      'project-lifetime', 'discount-rate', 'voll-default', 'terminal-soc'],
        'Value': [system_type, '', 'elec', 'planning', 20, 0.06, 10, 'cyclic'],
        'Comment': [
            'standalone-household | grid-household | islanded-microgrid | grid-microgrid | custom',
            'yes/no; empty = preset of system-type',
            'commodity (or comma list) that is cut when not grid connected',
            'planning (sizing + dispatch) | operation (dispatch, fixed capacities)',
            'years, used for net present cost',
            'used for net present cost',
            'EUR/kWh lost load if off-grid and no Reliability row',
            'cyclic | min | free | value (storage end-of-horizon condition)']})
    sheets['Time-Settings'] = pd.DataFrame({'Info': ['Time'], 'timebase': [3600],
                                            'start': [1], 'end': [H]})
    sheets['MIP-Equations'] = pd.DataFrame({
        'Equations': ['Storage In-Out', 'Partload', 'Min-Cap', 'Grid In-Out'],
        'Active': ['no', 'yes', 'no', 'no']})
    sheets['Ext-Commodities'] = pd.DataFrame({
        'Commodity': ['elec', 'diesel'], 'demand-rate': [0, 0],
        'time-interval-demand-rate': [3600, 3600], 'p-max-initial': [0, 0],
        'import-max': [sizes['grid'], np.inf], 'export-max': [sizes['grid'], 0],
        'operating-hours-min': [0, 0]})
    sheets['Ext-Import'] = pd.DataFrame({'Time': T, 'elec': np.round(spot + 0.20, 5),
                                         'diesel': 0.16})
    sheets['Ext-Export'] = pd.DataFrame({'Time': T, 'elec': 0.08})
    sheets['Demand-Rate-Factor'] = pd.DataFrame({'Time': T, 'elec': 1.0, 'diesel': 1.0})
    sheets['Process'] = pd.DataFrame({
        'Process': ['pv', 'wind', 'genset'], 'Num': [1, 1, 1],
        'class': ['PV', 'Wind', np.nan],
        'cost-inv': [900, 1600, 500], 'cost-fix': [15, 40, 10],
        'cost-var': [0, 0, 0.02], 'cap-installed': [0, 0, 0],
        'cap-new-min': [0, 0, 0], 'cap-new-max': [sizes['pv'], sizes['wind'], sizes['genset']],
        'partload-min': [0, 0, 0.3], 'start-up-energy': [0, 0, 0.05],
        'initial-power': [0, 0, 0], 'depreciation': [25, 20, 12], 'wacc': [0.06, 0.06, 0.06],
        'min-up-time': [0, 0, 2], 'min-down-time': [0, 0, 1]})
    sheets['Process-Commodity'] = pd.DataFrame({
        'Process': ['pv', 'pv', 'wind', 'wind', 'genset', 'genset'],
        'Commodity': ['solar', 'elec', 'windpower', 'elec', 'diesel', 'elec'],
        'Direction': ['In', 'Out', 'In', 'Out', 'In', 'Out'],
        'ratio': [1, 1, 1, 1, 3.0, 1], 'ratio-partload': [1, 1, 1, 1, 3.8, 1]})
    sheets['Process-Class'] = pd.DataFrame({
        'Class': ['PV'], 'Commodity': ['elec'], 'Direction': ['Out'],
        'fee': [0.0], 'cap-max': [np.inf], 'energy-max': [np.inf]})
    sheets['Storage'] = pd.DataFrame({
        'Storage': ['battery'], 'Commodity': ['elec'], 'Num': [1],
        'cost-inv-p': [150], 'cost-inv-e': [350], 'cost-fix-p': [0], 'cost-fix-e': [5],
        'cost-var': [0.01], 'cap-installed-p': [0], 'cap-new-min-p': [0],
        'cap-new-max-p': [sizes['bat_p']], 'cap-installed-e': [0], 'cap-new-min-e': [0],
        'cap-new-max-e': [sizes['bat_e']], 'max-p-e-ratio': [1.0], 'eff-in': [0.95],
        'eff-out': [0.95], 'self-discharge': [0.0001], 'cycles-max': [6000],
        'lifetime': [15], 'DOD': [0.9], 'initial-soc': [0.5], 'depreciation': [15],
        'wacc': [0.06]})
    sheets['Reliability'] = pd.DataFrame({
        'Commodity': ['elec'], 'voll': [10.0], 'max-unserved-fraction': [0.001],
        'dump-cost': [np.nan], 'reserve-load': [0.10], 'reserve-supim': [0.25]})
    sheets['Grid-Availability'] = pd.DataFrame({'Time': T, 'elec': outages(8, 2, 12)})
    sheets['Demand'] = pd.DataFrame({'Time': T, 'elec': load})
    sheets['SupIm'] = pd.DataFrame({'Time': T, 'solar': np.round(solar, 4), 'windpower': wind})
    with pd.ExcelWriter(path) as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name, index=False)
    print(f'wrote {path}: annual load {load.sum() / 1000:,.1f} MWh, peak {load.max():.1f} kW')


if __name__ == '__main__':
    src = sys.argv[1] if len(sys.argv) > 1 else 'steel_mill_example.xlsx'
    supim = pd.read_excel(src, sheet_name='SupIm').set_index('Time')['solar'].to_numpy()
    solar = supim[:4 * H].reshape(H, 4).mean(axis=1)
    price = pd.read_excel(src, sheet_name='Ext-Import').set_index('Time')['elec'].to_numpy()
    spot = price[:4 * H].reshape(H, 4).mean(axis=1)
    build('microgrid_template.xlsx', solar, spot, 60,
          dict(grid=150, pv=1000, wind=500, genset=300, bat_p=1000, bat_e=4000),
          'grid-microgrid', 'Microgrid template: 60 households, PV, wind, diesel genset, battery')
    build('household_template.xlsx', solar, spot, 1,
          dict(grid=15, pv=30, wind=0, genset=10, bat_p=30, bat_e=60),
          'grid-household', 'Household template: PV, battery, small backup genset')
