"""Run from the repository root with: python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import scipy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from station import Station

SAMPLE = ROOT / 'data' / 'SINAICA_estacion_148_2025.csv'


def make_station(csv_path):
    return Station(csv_path, station_number=148, lat=25.67, lon=-100.41, alt=636)


class StationTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(SAMPLE, parse_dates=['datetime'])
        cls.station = make_station(SAMPLE)

    # Builds a station from copies of the sample data moved to the given years
    def station_for_years(self, *years):
        copies = [
            self.raw.assign(datetime=self.raw['datetime'] + pd.DateOffset(years=year - 2025))
            for year in years
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.csv'
            pd.concat(copies).to_csv(path, index=False)
            return make_station(path)

    def test_single_year_is_complete(self):
        self.assertEqual(len(self.station.df), 8760)

    def test_every_year_is_kept(self):
        df = self.station_for_years(2023, 2025).df
        # 2024 is absent from the file, so it is filled with empty rows
        self.assertEqual(len(df), 8760 + 8784 + 8760)
        counts = df.groupby(df['datetime'].dt.year)['temperatura'].count()
        self.assertEqual(counts[2023], counts[2025])
        self.assertGreater(counts[2025], 0)
        self.assertEqual(counts[2024], 0)

    def test_clock_is_standard_time_in_every_year(self):
        # The sun is highest at the same hour in the summers with daylight saving time
        for year in [2018, 2025]:
            df = self.station_for_years(year).df
            self.assertEqual(len(df), 8760)
            june = df[df['month'] == 6]
            self.assertEqual(june.groupby(june['datetime'].dt.hour)['sun_elevation'].mean().idxmax(), 13)

    def test_cross_p_values_do_not_depend_on_column_order(self):
        rows = Station.POLLUTANT_COLUMNS
        cols = Station.LINEAR_METEOROLOGICAL_COLUMNS
        result = self.station.tier_1_correlation(rows, cols)
        reordered = self.station.tier_1_correlation(rows, cols[1:] + cols[:1])
        for key in ('Raw p-values', 'Adjusted p-values'):
            np.testing.assert_allclose(result[key], reordered[key][cols], rtol=1e-9)
        self.assertGreater(result['Raw p-values'].loc['particulas_PM10', 'temperatura'], 0.05)

    def test_self_correlation_p_values_are_zero(self):
        result = self.station.tier_1_correlation()
        for key in ('Raw p-values', 'Adjusted p-values'):
            np.testing.assert_array_equal(np.diag(result[key]), 0.0)


    def test_bootstrap_matches_resampling_by_hand(self):
        rng = np.random.default_rng(1)
        x = rng.integers(0, 20, 12 * 24).astype(float)  # includes ties
        y = x + rng.normal(0, 10, len(x))
        x[5] = np.nan
        drawn_days = rng.integers(0, 12, size=(5, 12))
        counts = np.array([np.bincount(days, minlength=12) for days in drawn_days])
        drawn = [(days[:, None] * 24 + np.arange(24)).ravel() for days in drawn_days]
        for method in ('spearman', 'pearson'):
            fast = Station._bootstrap_correlations(x, y, counts, method)
            by_hand = [pd.Series(x[d]).corr(pd.Series(y[d]), method=method) for d in drawn]
            np.testing.assert_allclose(fast, by_hand)

    def test_tier_2_matches_tier_1_layout(self):
        cols = ['temperatura', 'humedad_relativa', 'velocidad_viento']
        tier_1 = self.station.tier_1_correlation(cols, cols)
        tier_2 = self.station.tier_2_correlation(cols, cols, n_boot=50)
        for key in tier_1:
            self.assertEqual(tier_2[key].shape, tier_1[key].shape)
        np.testing.assert_allclose(tier_2['Correlations'], tier_1['Correlations'])
        for key, table in tier_2.items():
            if key == 'Any Shape':  # a can explain b more than b explains a
                continue
            np.testing.assert_array_equal(table, table.T, err_msg=key)
        self.assertTrue((tier_2['CI Lower'] <= tier_2['Correlations']).all(axis=None))
        self.assertTrue((tier_2['CI Upper'] >= tier_2['Correlations']).all(axis=None))

    def test_tier_2_is_reproducible(self):
        args = (['particulas_PM10'], ['temperatura'])
        first = self.station.tier_2_correlation(*args, n_boot=50, seed=3)
        second = self.station.tier_2_correlation(*args, n_boot=50, seed=3)
        pd.testing.assert_frame_equal(first['Raw p-values'], second['Raw p-values'])

    def test_tier_2_rejects_bad_arguments(self):
        for bad in ({'method': 'kendall'}, {'block_days': 0}, {'block_days': 365}, {'n_boot': 1}):
            with self.assertRaises(ValueError):
                self.station.tier_2_correlation(**bad)


    def test_anomalies_match_calculation_by_hand(self):
        df = self.station.df
        result = self.station.anomalies('ozono')['ozono']
        weekly = result.groupby([df['datetime'].dt.dayofweek, df['datetime'].dt.hour]).mean()
        np.testing.assert_allclose(weekly, 0, atol=1e-12)
        self.assertTrue(result.index.equals(df.index))
        when = pd.Timestamp('2025-07-15 15:00')
        days = [when + pd.Timedelta(days=d) for d in range(-15, 16) if abs(d) > 3]
        values = df.set_index('datetime')['ozono']
        expected = values[when] - values[days].mean()
        result = self.station.anomalies('ozono', remove_week=False)['ozono']
        self.assertAlmostEqual(result[df['datetime'] == when].item(), expected)

    def test_anomalies_need_enough_days(self):
        station = make_station(SAMPLE)
        station.df['ozono'] = np.nan
        station.df.loc[station.df['date'].astype(str) < '2025-01-11', 'ozono'] = 1.0
        # Ten days of data leave only nine others to compare each one with
        self.assertTrue(station.anomalies('ozono', min_days=10)['ozono'].isna().all())
        self.assertEqual(station.anomalies('ozono', min_days=9, leave_days=0)['ozono'].notna().sum(), 240)

    def test_anomalies_reject_bad_arguments(self):
        for bad in ({'columns': 'direccion_viento'}, {'window_days': 31}, {'min_days': 0}):
            with self.assertRaises(ValueError):
                self.station.anomalies(**bad)

    def test_correlations_accept_anomalies(self):
        data = self.station.anomalies()
        pair = (['ozono'], ['velocidad_viento'])
        expected = data['ozono'].corr(data['velocidad_viento'], method='spearman')
        for result in (self.station.tier_1_correlation(*pair, data=data),
                       self.station.tier_2_correlation(*pair, n_boot=20, data=data)):
            self.assertAlmostEqual(result['Correlations'].iloc[0, 0], expected)
        with self.assertRaises(ValueError):
            self.station.tier_1_correlation(*pair, data=data.iloc[1:])


    def test_pollution_rose_matches_calculation_by_hand(self):
        df = self.station.df
        result = self.station.pollution_rose('ozono', n_boot=20)
        south = df[(df['direccion_viento'] >= 157.5) & (df['direccion_viento'] < 202.5)]['ozono'].dropna()
        north = df[(df['direccion_viento'] >= 337.5) | (df['direccion_viento'] < 22.5)]['ozono'].dropna()
        threshold = np.percentile(df.loc[df['direccion_viento'].notna(), 'ozono'].dropna(), 90)
        for angle, values in ((180.0, south), (0.0, north)):
            self.assertEqual(result['Hours'].loc[angle, 'ozono'], len(values))
            self.assertAlmostEqual(result['Rose']['Mean'].loc[angle, 'ozono'], values.mean())
            self.assertAlmostEqual(result['CPF']['CPF'].loc[angle, 'ozono'], (values > threshold).mean())

    def test_pollution_rose_uses_the_wind_rose_sectors(self):
        data = self.station.df.assign(ozono=1.0)
        # wind_rose also needs a wind speed, so leave out the hours without one
        direction = data['direccion_viento'].where(data['velocidad_viento'].notna())
        hours = self.station.pollution_rose('ozono', sectors=16, n_boot=2, data=data, direction=direction)['Hours']['ozono']
        counts = self.station.wind_rose(sectors=16, speed_bands=None)['grid_counts']
        np.testing.assert_array_equal(hours, counts['counts'])
        np.testing.assert_array_equal(hours.index, counts['center_angle'])

    def test_pollution_rose_finds_a_planted_source_in_given_direction(self):
        rng = np.random.default_rng(0)
        df = self.station.df
        direction = pd.Series(rng.uniform(0, 360, len(df)), index=df.index)
        from_east = direction.between(67.5, 112.5)
        data = pd.DataFrame({'ozono': rng.normal(size=len(df)) + from_east})
        result = self.station.pollution_rose('ozono', n_boot=200, data=data, direction=direction)
        for statistic, table in (('Mean', result['Rose']), ('CPF', result['CPF'])):
            self.assertEqual(table[statistic]['ozono'].idxmax(), 90.0)
            self.assertTrue(table['Significance Mask'].loc[90.0, 'ozono'])

    def test_pollution_rose_leaves_small_sectors_blank(self):
        direction = pd.Series(90.0, index=self.station.df.index)
        direction.iloc[:50] = 270.0
        result = self.station.pollution_rose('ozono', n_boot=20, direction=direction)
        self.assertTrue(np.isnan(result['Rose']['Mean'].loc[270.0, 'ozono']))
        self.assertFalse(result['Rose']['Significance Mask'].loc[270.0, 'ozono'])

    def test_pollution_rose_removes_the_effect_of_the_hour(self):
        # The wind comes from the East at day and from the West at night, and ozone only depends on
        # the hour. The direction does not matter, but the mean of each sector is different
        rng = np.random.default_rng(0)
        hour = self.station.df['datetime'].dt.hour
        day = hour.between(8, 19) ^ (rng.random(len(hour)) < 0.2)
        direction = pd.Series(np.where(day, 90.0, 270.0), index=hour.index)
        data = pd.DataFrame({'ozono': hour.between(8, 19) * 1.0 + rng.normal(scale=0.1, size=len(hour))})
        rose = self.station.pollution_rose('ozono', n_boot=100, data=data, direction=direction)['Rose']
        self.assertGreater(rose['Mean'].loc[90.0, 'ozono'] - rose['Mean'].loc[270.0, 'ozono'], 0.5)
        self.assertAlmostEqual(rose['Difference'].loc[90.0, 'ozono'], 0, delta=0.01)
        self.assertFalse(rose['Significance Mask'].any(axis=None))

    def test_pollution_rose_with_only_some_wind_speeds(self):
        speed = self.station.df['velocidad_viento']
        hours = self.station.pollution_rose('ozono', n_boot=5, speed=(0, 2))['Hours']['ozono'].sum()
        usable = self.station.df[['ozono', 'direccion_viento']].notna().all(axis=1)
        self.assertEqual(hours, (usable & speed.between(0, 2)).sum())

    def test_block_length_grows_with_the_memory(self):
        rng = np.random.default_rng(0)
        noise = rng.normal(size=2000)
        memory = pd.Series(noise).ewm(alpha=0.05).mean().to_numpy()
        self.assertLess(Station._block_length(noise), 15)
        self.assertGreater(Station._block_length(memory), 25)

    def test_band_contains_the_whole_curve(self):
        replicates = np.random.default_rng(0).normal(size=(20000, 24))
        width = Station._band_width(replicates, 1.96, 0.05)
        self.assertAlmostEqual((np.abs(replicates) < width).all(axis=1).mean(), 0.95, delta=0.01)

    def test_any_shape_sees_a_curve(self):
        x = pd.Series(np.random.default_rng(0).uniform(-1, 1, 5000))
        self.assertLess(abs(x.corr(x ** 2, method='spearman')), 0.05)
        self.assertGreater(Station._any_shape(x, x ** 2), 0.95)
        self.assertLess(Station._any_shape(x, x.sample(frac=1, random_state=1)), 0.1)

    def test_runs_above_join_short_gaps(self):
        values = np.array([0, 2, 2, 0, 3, 0, 0, 0, 2, 2, np.nan, 5, 0, 2.0])
        first, last, peak = Station._runs_above(values, 1, 1, 3)
        self.assertEqual((first.tolist(), last.tolist(), peak.tolist()), ([1, 8], [4, 13], [3, 5]))

    def test_pollution_rose_rejects_bad_arguments(self):
        direction = self.station.df['direccion_viento']
        for bad in ({'direction': direction.iloc[1:]}, {'direction': direction + 360},
                    {'percentile': 100}, {'sectors': 1}):
            with self.assertRaises(ValueError):
                self.station.pollution_rose('ozono', **bad)


    # Builds a station whose direction has no jump, then turns it by each angle from each date on
    def station_with_turns(self, *turns, missing=None):
        raw = self.raw.copy()
        before = raw['datetime'] < '2025-09-24 12:00'
        raw.loc[before, 'direccion_viento'] = (raw['direccion_viento'] - 110) % 360
        for date, angle in turns:
            after = raw['datetime'] >= date
            raw.loc[after, 'direccion_viento'] = (raw['direccion_viento'] + angle) % 360
        if missing is not None:
            raw.loc[raw['datetime'].between(*missing), 'direccion_viento'] = np.nan
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.csv'
            raw.to_csv(path, index=False)
            return make_station(path)

    def test_wind_check_finds_the_2025_jump_without_changing_values(self):
        with self.assertWarns(UserWarning):
            station = make_station(SAMPLE)
        jumps = station.wind_direction_jumps
        self.assertEqual(list(jumps['datetime']), [pd.Timestamp('2025-09-24 12:00')])
        self.assertAlmostEqual(jumps['rotation'].item(), -110, delta=10)
        period = station.df.set_index('datetime')['wind_direction_period']
        self.assertEqual(period['2025-09-24 11:00:00'], 0)
        self.assertEqual(period['2025-09-24 12:00:00'], 1)
        merged = station.df.merge(self.raw, on='datetime', suffixes=('', '_raw')).dropna(subset=['direccion_viento'])
        np.testing.assert_array_equal(merged['direccion_viento'], merged['direccion_viento_raw'])

    def test_wind_check_accepts_natural_changes(self):
        station = self.station_with_turns()
        self.assertEqual(len(station.wind_direction_jumps), 0)
        self.assertEqual(station.wind_direction_jumps['datetime'].dtype, station.df['datetime'].dtype)
        self.assertTrue((station.df['wind_direction_period'] == 0).all())

    def test_wind_check_finds_several_jumps(self):
        station = self.station_with_turns(('2025-04-10 09:00', 90), ('2025-07-20 15:00', -120))
        jumps = station.wind_direction_jumps
        self.assertEqual(len(jumps), 2)
        np.testing.assert_allclose(jumps['rotation'], [90, -120], atol=20)
        self.assertEqual(sorted(station.df['wind_direction_period'].unique()), [0, 1, 2])

    def test_wind_check_finds_a_jump_after_missing_data(self):
        station = self.station_with_turns(('2025-06-15', 90), missing=('2025-06-01', '2025-06-15'))
        jumps = station.wind_direction_jumps
        self.assertEqual(len(jumps), 1)
        self.assertTrue(pd.Timestamp('2025-05-31') <= jumps['datetime'].item() <= pd.Timestamp('2025-06-16'))


    def test_profiles_cover_their_own_variables(self):
        df = self.station.df
        for profile, columns in ((self.station.weather_profile, Station.LINEAR_METEOROLOGICAL_COLUMNS),
                                 (self.station.pollutant_profile, Station.POLLUTANT_COLUMNS)):
            result = profile('Month')
            self.assertEqual(list(result.columns.get_level_values(0).unique()), columns)
            july = df.loc[df['month'] == 7, columns[0]]
            self.assertAlmostEqual(result.loc[7, (columns[0], 'mean')], july.mean())
            self.assertEqual(len(profile(['season', 'time'])), 4 * 24)


    def test_spike_check_flags_without_changing_values(self):
        spikes = self.station.spikes
        pm25 = spikes[spikes['variable'] == 'particulas_PM25']
        self.assertTrue({371.0, 643.0, 849.0, 223.0} <= set(pm25['value']))
        df = self.station.df.set_index('datetime')
        self.assertEqual(df.loc['2025-09-25 19:00:00', 'particulas_PM25'], 849.0)
        self.assertTrue(df.loc['2025-09-25 19:00:00', 'is_spike'])
        self.assertEqual(df['is_spike'].sum(), spikes['datetime'].nunique())

    def test_stuck_check_flags_without_changing_values(self):
        stuck = self.station.stuck_sensors
        self.assertEqual(list(stuck['variable']), ['particulas_PM25'])
        self.assertEqual(stuck['start'].item(), pd.Timestamp('2025-10-10 17:00'))
        self.assertEqual(stuck['hours'].item(), 17)
        self.assertEqual(self.station.df['is_stuck'].sum(), 17)
        self.assertTrue((self.station.df.loc[self.station.df['is_stuck'], 'particulas_PM25'] == 23).all())

    def test_checks_accept_an_empty_variable(self):
        raw = self.raw.assign(ozono=np.nan)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.csv'
            raw.to_csv(path, index=False)
            station = make_station(path)
        self.assertNotIn('ozono', set(station.spikes['variable']) | set(station.stuck_sensors['variable']))


    def test_particle_check_flags_without_changing_values(self):
        raw = self.raw.dropna(subset=['particulas_PM10', 'particulas_PM25'])
        raw = raw[(raw['particulas_PM10'] >= 0) & (raw['particulas_PM25'] >= 0)]
        expected = raw[raw['particulas_PM25'] > raw['particulas_PM10']]
        conflicts = self.station.particle_conflicts
        self.assertEqual(list(conflicts['datetime']), list(expected['datetime']))
        np.testing.assert_array_equal(conflicts['PM10'], expected['particulas_PM10'])
        np.testing.assert_array_equal(conflicts['PM2.5'], expected['particulas_PM25'])
        self.assertEqual(self.station.df['is_particle_conflict'].sum(), len(expected))

        # PM2.5 was 223 with normal hours around it, PM10 was 1 with about 26 around it
        suspect = conflicts.set_index('datetime')['suspect']
        self.assertEqual(suspect['2025-09-25 20:00:00'], 'PM2.5')
        self.assertEqual(suspect['2025-10-05 19:00:00'], 'PM10')


    def test_baseline_check_finds_the_august_change(self):
        jumps = self.station.baseline_jumps
        # The three sensors change within a day of each other
        august = jumps[jumps['date'].astype(str).isin(['2025-08-12', '2025-08-13'])]
        self.assertEqual(set(august['variable']), {'dioxido_azufre', 'oxido_nitrico', 'monoxido_carbono'})
        self.assertFalse({'particulas_PM10', 'particulas_PM25', 'ozono'} & set(jumps['variable']))

    def test_balanced_mean_corrects_uneven_missing_data(self):
        station = make_station(SAMPLE)
        # Temperature equal to the hour of the day, missing on most nights
        hour = station.df['datetime'].dt.hour
        station.df['temperatura'] = hour.astype(float)
        night = (hour >= 18) & (station.df['datetime'].dt.day % 10 != 0)
        station.df.loc[night, 'temperatura'] = np.nan
        result = station.balanced_mean(columns='temperatura')
        self.assertAlmostEqual(result['Balanced Mean'].loc['all', 'temperatura'], 11.5)
        self.assertLess(result['Mean'].loc['all', 'temperatura'], 10)
        self.assertAlmostEqual(result['Measured'].loc['all', 'temperatura'], 1 - night.mean())

        # A day without its nights has 18 of 24 hours, a day with fewer is left blank
        station.df.loc[(station.df['date'].astype(str) == '2025-05-05') & (hour < 2), 'temperatura'] = np.nan
        daily = station.balanced_mean('date', 'temperatura')['Balanced Mean']['temperatura']
        daily.index = daily.index.astype(str)
        self.assertAlmostEqual(daily['2025-05-06'], 8.5)
        self.assertTrue(np.isnan(daily['2025-05-05']))

    def test_fill_gaps_only_fills_short_and_trusted_gaps(self):
        station = make_station(SAMPLE)
        ozone = pd.Series(np.arange(len(station.df), dtype=float))
        ozone[[0, 100, 101, 102, 200, 201, 202, 203, 300]] = np.nan
        station.df['ozono'] = ozone
        station.spikes = pd.DataFrame({'datetime': [station.df['datetime'][301]], 'variable': ['ozono']})
        result = station.fill_gaps('ozono')
        filled = result['Filled']['ozono']
        self.assertEqual(list(filled[filled].index), [100, 101, 102])
        np.testing.assert_allclose(result['Data']['ozono'][[100, 101, 102]], [100, 101, 102])
        self.assertTrue(station.df['ozono'].isna()[100])

        wind = self.station.fill_gaps('velocidad_viento')['Filled']['velocidad_viento']
        self.assertFalse((wind & self.station.df['is_calm']).any())
        with self.assertRaises(ValueError):
            self.station.fill_gaps('direccion_viento')


    def test_radiation_at_night_is_removed(self):
        df = self.station.df.set_index('datetime')
        raw = self.raw.set_index('datetime')['radiacion_solar']
        self.assertEqual(raw['2025-12-17 00:00:00'], 79)
        self.assertTrue(np.isnan(df.loc['2025-12-17 00:00:00', 'radiacion_solar']))
        night = df['sun_elevation'] < -6
        self.assertLessEqual(df.loc[night, 'radiacion_solar'].max(), 5)
        # Normal night readings and daylight are kept
        self.assertGreater((df.loc[night, 'radiacion_solar'] == 0).sum(), 3000)
        kept = df.loc[df['sun_elevation'] > 10, 'radiacion_solar']
        measured = raw.reindex(kept.index)
        self.assertEqual(kept.notna().sum(), (measured > 0).sum())


    def test_ox_profile_parts_add_up(self):
        result = self.station.ox_profile('time', n_boot=20)
        parts, means = result['Parts'], result['Means']
        self.assertEqual(len(parts), 24)
        np.testing.assert_allclose(parts['From Ox'] + parts['From NO2'], parts['Ozone Difference'], atol=1e-12)
        df = self.station.df.dropna(subset=['ozono', 'dioxido_nitrogeno'])
        ox = (df['ozono'] + df['dioxido_nitrogeno']).groupby(df['time']).mean()
        np.testing.assert_allclose(means['Ox'], ox)
        for name in parts:
            self.assertTrue((result['CI Lower'][name] < parts[name]).all())
        self.assertEqual(len(self.station.ox_profile(['season', 'time'], n_boot=20)['Means']), 96)

    def test_stagnation_measures_a_planted_build_up(self):
        station = make_station(SAMPLE)
        df = station.df
        # Every day has 5 hours of light wind (one of them calm) where ozone grows 1 per hour,
        # and then it drops back at once. The record starts with wind
        hour = df['datetime'].dt.hour
        df['velocidad_viento'] = np.where(hour.between(3, 7), 1.0, 4.0)
        df['is_calm'] = hour == 5
        df.loc[df['is_calm'], 'velocidad_viento'] = np.nan
        df['ozono'] = np.where(hour.between(3, 7), hour - 2.0, 0.0)
        result = station.stagnation('ozono', n_boot=20)
        self.assertEqual(len(result['Events']), 365)
        self.assertTrue((result['Events']['hours'] == 5).all())
        np.testing.assert_allclose(result['Build-up']['Change']['ozono'][:5], [1, 2, 3, 4, 5])
        self.assertTrue(result['Build-up']['Change']['ozono'][5:].isna().all())
        np.testing.assert_allclose(result['Clearing']['Change']['ozono'], -5)

        # A missing wind speed ends the event
        df.loc[hour == 6, 'velocidad_viento'] = np.nan
        self.assertTrue((station.stagnation('ozono', n_boot=20)['Events']['hours'] == 3).all())


    def test_cycles_finds_planted_periods(self):
        rng = np.random.default_rng(0)
        hours = np.arange(len(self.station.df))
        values = np.sin(2 * np.pi * hours / 24) + 0.5 * np.sin(2 * np.pi * hours / 168) + rng.normal(size=len(hours))
        values[rng.random(len(hours)) < 0.2] = np.nan
        data = self.station.df.assign(ozono=values)
        result = self.station.cycles('ozono', data=data)
        found = result['Cycles']['period_hours'].to_numpy()
        self.assertEqual(len(found), 2)
        self.assertAlmostEqual(found[0], 24, delta=0.1)
        self.assertAlmostEqual(found[1], 168, delta=2)
        self.assertGreater(result['Autocorrelation'].loc[24, 'ozono'], result['Autocorrelation'].loc[12, 'ozono'])

    def test_time_lags_finds_a_planted_delay(self):
        rng = np.random.default_rng(0)
        # A wind with strong memory, and ozone that follows its changes 3 hours later
        wind = np.zeros(len(self.station.df))
        noise = rng.normal(size=(2, len(wind)))
        for i in range(1, len(wind)):
            wind[i] = 0.95 * wind[i - 1] + noise[0, i]
        ozone = -np.roll(wind, 3) + noise[1]
        ozone[:3] = np.nan
        data = self.station.df.assign(velocidad_viento=wind, ozono=ozone)
        result = self.station.time_lags(['velocidad_viento'], ['ozono'], max_lag=6, n_boot=100, data=data)
        strongest = result['Strongest Lag'].iloc[0]
        self.assertEqual(strongest['lag'], 3)
        self.assertLess(strongest['correlation'], 0)
        self.assertLess(result['Models']['Memory Left'].iloc[0], 0.1)
        # Before prewhitening every lag looks related, after it only the lags near the real one do
        self.assertTrue((result['Before Prewhitening'].abs() > 0.5).all(axis=None))
        self.assertLess(result['Correlations'].loc[-6:0].abs().max().item(), 0.1)


    def test_weather_model_finds_a_planted_source(self):
        station = make_station(SAMPLE)
        df = station.df
        rng = np.random.default_rng(0)
        # Ozone that depends on the wind 2 hours before, doubled during 4 days by a source
        wind = df['velocidad_viento'].mask(df['is_calm'], 0).shift(2).fillna(2)
        df['ozono'] = 0.05 * np.exp(-0.5 * wind + rng.normal(0, 0.2, len(df)))
        source = df['datetime'].between('2025-05-05', '2025-05-08 23:00')
        df.loc[source, 'ozono'] *= 2
        # A pollutant without any pattern
        df['dioxido_azufre'] = np.exp(rng.normal(size=len(df)))
        station.baseline_jumps = station.baseline_jumps.iloc[:0]

        result = station.weather_model(['ozono', 'dioxido_azufre'])
        ratio = result['Ratio']['ozono']
        self.assertAlmostEqual(ratio[source].median(), 2, delta=0.15)
        self.assertAlmostEqual(ratio[~source].median(), 1, delta=0.05)
        scores = result['Scores']
        self.assertGreater(scores.loc['ozono', 'Score'], 0.7)
        self.assertLess(scores.loc['ozono', 'Without Weather'], 0.5)
        self.assertLess(scores.loc['dioxido_azufre', 'Score'], 0.02)
        np.testing.assert_allclose(result['Leftover'], df[list(ratio.to_frame()) + ['dioxido_azufre']] - result['Expected'])

    def test_slow_changes_need_several_years(self):
        with self.assertRaisesRegex(ValueError, 'at least 3 years'):
            self.station.weather_model('ozono', slow_changes=True)

    def test_expected_pollution_has_the_same_mean(self):
        model = self.station.weather_model('ozono')
        self.assertAlmostEqual(model['Leftover']['ozono'].mean() / self.station.df['ozono'].mean(), 0, delta=0.02)

    def test_weather_model_ignores_baseline_jumps(self):
        station = make_station(SAMPLE)
        df = station.df
        after = df['datetime'] >= '2025-08-12'
        df['ozono'] = np.exp(np.random.default_rng(0).normal(0, 0.2, len(df))) * np.where(after, 3, 1)
        station.baseline_jumps = pd.DataFrame({'date': [pd.Timestamp('2025-08-12').date()], 'variable': ['ozono']})
        ratio = station.weather_model('ozono', season=False)['Ratio']['ozono']
        self.assertAlmostEqual(ratio[after].median(), 1, delta=0.05)
        self.assertAlmostEqual(ratio[~after].median(), 1, delta=0.05)


    def test_pmf_finds_planted_sources(self):
        station = make_station(SAMPLE)
        df = station.df
        rng = np.random.default_rng(0)
        columns = station.PMF_COLUMNS
        # Two sources with their own strength, and the fraction of each pollutant they emit
        strength = np.exp(rng.normal(0, 1, (len(df), 2)))
        strength /= strength.mean(axis=0)
        planted = np.array([[0.9, 0.8, 0.1, 0.4, 0.7], [0.1, 0.2, 0.9, 0.6, 0.3]])
        df[columns] = strength @ planted * np.exp(rng.normal(0, 0.1, (len(df), 5))) * 10
        df.loc[100:200, 'particulas_PM25'] = np.nan
        df.loc[300:310, columns[:3]] = np.nan
        df[['is_stuck', 'is_particle_conflict']] = False
        station.spikes, station.baseline_jumps = station.spikes.iloc[:0], station.baseline_jumps.iloc[:0]

        result = station.pmf(sources=2, n_boot=5)
        shares, contributions = result['Shares'], result['Contributions']
        np.testing.assert_allclose(shares.sum(), 1)
        np.testing.assert_allclose(shares, planted, atol=0.15)
        np.testing.assert_allclose(contributions.mean(), 1)
        self.assertGreater(np.corrcoef(contributions['source_1'].fillna(1), strength[:, 0])[0, 1], 0.9)
        # Profiles and contributions rebuild the data
        rebuilt = contributions.to_numpy() @ result['Profiles'].to_numpy()
        self.assertLess(np.nanmedian(np.abs(rebuilt / df[columns].to_numpy() - 1)), 0.15)
        # Hours with too few pollutants are blank, and the other analyses accept the contributions
        self.assertTrue(contributions.loc[300:310].isna().all(axis=None))
        self.assertTrue(contributions.loc[100:200].notna().all(axis=None))
        self.assertEqual(station.pollution_rose('source_1', data=contributions, n_boot=5)['Hours'].shape[1], 1)
        with self.assertRaises(ValueError):
            station.pollution_rose('source_1')

    # Saves the tables as yearly files and builds a station from their folder
    def station_from_folder(self, **files):
        with tempfile.TemporaryDirectory() as folder:
            for name, table in files.items():
                table.to_csv(Path(folder) / f'{name}.csv', index=False)
            return make_station(folder)

    def test_folder_with_yearly_files(self):
        last_year = self.raw.assign(datetime=self.raw['datetime'] - pd.DateOffset(years=1))
        # A row that SINAICA put in the file of the wrong year, and a file without some variables
        wrong = last_year.iloc[:1].assign(datetime=pd.Timestamp('2001-02-01'), ozono=9)
        last_year = pd.concat([wrong, last_year]).drop(columns=['temperatura', 'velocidad_viento'])
        station = self.station_from_folder(SINAICA_estacion_148_2024=last_year, SINAICA_estacion_148_2025=self.raw)
        df = station.df
        self.assertEqual(station.misdated_rows, 1)
        self.assertEqual(len(df), 8784 + 8760)
        self.assertLess(df['ozono'].max(), 9)
        self.assertEqual(df.loc[df['year'] == 2024, 'temperatura'].count(), 0)
        pd.testing.assert_series_equal(
            df.loc[df['year'] == 2025, 'velocidad_viento'].reset_index(drop=True),
            self.station.df['velocidad_viento'])
        with self.assertRaises(ValueError):
            self.station_from_folder(a=self.raw.assign(estacion=139))

    def test_new_station_starts_on_its_first_day(self):
        recent = self.raw[self.raw['datetime'].between('2025-10-20 05:00', '2025-12-18 20:00')]
        df = self.station_from_folder(data=recent).df
        self.assertEqual(df['datetime'].iloc[0], pd.Timestamp('2025-10-20'))
        self.assertEqual(df['datetime'].iloc[-1], pd.Timestamp('2025-12-18 23:00'))

    def test_wind_is_in_the_same_units(self):
        old = self.raw.assign(datetime=self.raw['datetime'] - pd.DateOffset(years=5))
        raw = old.set_index('datetime')['velocidad_viento']
        df = self.station_from_folder(data=old).df.set_index('datetime')['velocidad_viento']
        self.assertAlmostEqual(df['2020-06-02 18:00:00'], raw['2020-06-02 18:00:00'] / 3.6)
        self.assertAlmostEqual(df['2020-06-02 19:00:00'], raw['2020-06-02 19:00:00'])

    def test_calm_wind_uses_the_floor_of_each_year(self):
        last_year = self.raw.assign(datetime=self.raw['datetime'] - pd.DateOffset(years=1))
        last_year['velocidad_viento'] = last_year['velocidad_viento'].clip(lower=1)
        last_year.loc[5000, 'velocidad_viento'] = 0.2
        df = self.station_from_folder(a=last_year, b=self.raw).df
        calm = df.groupby('year')['is_calm'].sum()
        self.assertEqual(calm[2024], (last_year['velocidad_viento'] <= 1).sum())
        self.assertEqual(calm[2025], self.station.df['is_calm'].sum())


    def test_outages(self):
        variables = Station.MEASUREMENT_COLUMNS
        # A station without failures
        hours = pd.date_range('2025-03-01', '2025-12-31 23:00', freq='h', name='datetime')
        raw = self.raw.set_index('datetime').reindex(hours)
        raw[variables] = raw[variables].where(raw[variables] >= 0, 1)
        raw[['radiacion_solar', 'presion_barometrica']] = [1, 714]
        raw['estacion'] = 148
        # One outage where only ozone works, one at night with only radiation, and a dead sensor
        raw.loc['2025-04-01 10:00':'2025-04-01 14:00', [v for v in variables if v != 'ozono']] = np.nan
        raw.loc['2025-05-01 00:00':'2025-05-01 02:00', [v for v in variables if v != 'radiacion_solar']] = np.nan
        raw.loc['2025-05-01 00:00':'2025-05-01 02:00', 'radiacion_solar'] = 0
        raw.loc['2025-06-01':, 'particulas_PM25'] = np.nan
        raw.loc['2025-07-01 00:00':'2025-07-01 09:00', 'monoxido_carbono'] = np.nan
        station = self.station_from_folder(data=raw.reset_index())
        outages = station.outages
        self.assertEqual(outages['length'].tolist(), [5, 3])
        self.assertEqual(outages['reporting_all'].tolist(), [['ozono'], ['radiacion_solar']])
        self.assertAlmostEqual(outages['efficiency'][0], 1 / 15)
        self.assertEqual(outages['efficiency'][1], 0)
        types = station.sensor_types()
        self.assertEqual(types.loc['ozono', 'Type'], 'anomaly')
        self.assertEqual(types.loc['temperatura', 'Type'], 'baseline')
        self.assertEqual(types.loc['monoxido_carbono', 'Type'], 'flaky')
        self.assertEqual(types.loc['monoxido_carbono', 'Extra Hours'], 10)
        # A sensor that was removed is not failing
        self.assertEqual(types.loc['particulas_PM25', 'Extra Hours'], 0)

    def test_calm_wind_is_not_an_outage(self):
        calm = self.station.df['is_calm'] & self.station.df['temperatura'].notna()
        self.assertGreater(calm.sum(), 0)
        self.assertFalse(self.station.sensor_missing.loc[calm, 'velocidad_viento'].any())


    def test_particle_split(self):
        result = self.station.particle_split()
        hours = result['Hours'].dropna()
        df = self.station.df.loc[hours.index]
        np.testing.assert_allclose(hours['fine'] + hours['coarse'], df['particulas_PM10'].astype(float))
        self.assertTrue((hours.loc[hours['type'] == 'fine', 'fine_fraction'] > 0.5).all())
        self.assertTrue((hours.loc[hours['type'] == 'coarse', 'fine_fraction'] <= 0.25).all())
        self.assertFalse(df[['is_particle_conflict', 'is_spike', 'is_stuck']].any(axis=None))
        np.testing.assert_allclose(result['Summary'][['All Hours', 'Most Polluted']].sum(), 100)
        self.assertTrue(result['Summary']['Sure'].dropna().between(0, 100).all())

    def test_event_catalog_finds_planted_events(self):
        rng = np.random.default_rng(0)
        columns = Station.EVENT_COLUMNS
        index = self.station.df.index
        ratio = pd.DataFrame(np.exp(rng.normal(0, 0.1, (len(index), len(columns)))), index=index, columns=columns)
        ratio.loc[1000:1007, 'dioxido_azufre'] = 4
        ratio.loc[1003, 'dioxido_azufre'] = np.nan                   # a short gap does not split it
        ratio.loc[3000:3009, ['oxido_nitrico', 'monoxido_carbono']] = 3
        ratio.loc[5000:5009, 'ozono'] = 3
        ratio.loc[5009:5018, 'oxido_nitrico'] = 3                    # only share one hour
        ratio.loc[7000:7001, 'ozono'] = 5                            # too short
        ratio.loc[2000:2900, 'particulas_PM10'] *= 2                 # a slow change is not an event
        events = self.station.event_catalog(ratio=ratio)
        events = events[events['hours'] >= 8]
        self.assertEqual(events['hours'].tolist(), [8, 10, 10, 10])
        self.assertEqual(events['pollutants'].tolist(), [
            ['dioxido_azufre'], ['oxido_nitrico', 'monoxido_carbono'], ['ozono'], ['oxido_nitrico']])
        self.assertEqual(events['start'].iloc[0], self.station.df['datetime'][1000])
        self.assertAlmostEqual(events['times_expected'].iloc[0], 4, delta=0.2)

    def test_event_types(self):
        def event(pollutants, fine_fraction=np.nan, flagged_hours=0):
            return Station._event_type({'pollutants': pollutants, 'fine_fraction': fine_fraction,
                                        'flagged_hours': flagged_hours, 'hours': 10})
        self.assertEqual(event(['particulas_PM10'], 0.2), 'dust')
        self.assertEqual(event(['particulas_PM10'], 0.2, 5), 'check sensor')
        self.assertEqual(event(['particulas_PM25', 'monoxido_carbono'], 0.4), 'combustion')
        self.assertEqual(event(['oxido_nitrico', 'dioxido_nitrogeno']), 'traffic')
        self.assertEqual(event(['dioxido_azufre']), 'SO2 source')
        self.assertEqual(event(['ozono']), 'ozone')
        self.assertEqual(event(['particulas_PM10'], 0.4), 'unclear')

    # A station with only 10 days of data, and without some sensors
    def test_short_record(self):
        first = self.raw['datetime'].min().normalize()
        raw = self.raw[self.raw['datetime'] < first + pd.Timedelta(days=10)].drop(columns='monoxido_carbono')
        station = self.station_from_folder(data=raw)
        self.assertEqual(len(station.df), 240)
        station.tier_1_correlation()
        station.sensor_types()
        station.cycles()
        self.assertTrue(station.weather_model()['Expected'].isna().all(axis=None))
        self.assertTrue(station.event_catalog().empty)
        with self.assertRaisesRegex(ValueError, 'the record has 10 days'):
            station.tier_2_correlation()
        with self.assertRaisesRegex(ValueError, 'at least 30 days'):
            station.pmf()

    def test_periodogram_matches_lombscargle(self):
        values = self.station.df['ozono'].to_numpy(dtype=float)[:3000]
        valid = ~np.isnan(values)
        repetitions = np.arange(3, 700, 7)
        slow = sp.signal.lombscargle(np.flatnonzero(valid).astype(float), values[valid] - values[valid].mean(),
                                     2 * np.pi * repetitions / 3000, normalize=True)
        np.testing.assert_allclose(Station._periodogram(values, repetitions), slow, rtol=1e-6)

    def test_pmf_contributions_match_nnls(self):
        rng = np.random.default_rng(0)
        values, weights, profiles = rng.random((50, 5)), rng.random((50, 5)), rng.random((3, 5))
        contributions = Station._pmf_contributions(values, weights, profiles)
        for x, w, g in zip(values, weights, contributions):
            best, _ = sp.optimize.nnls((np.sqrt(w) * profiles).T, np.sqrt(w) * x)
            np.testing.assert_allclose(g, best, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
