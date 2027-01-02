import sys
import tempfile
import copy
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from city import City
from station import Station

NUMBERS = [1, 2, 3, 4, 5]


# Five stations made from two copies of the sample with some noise, and errors added to some
class CityTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        sample = pd.read_csv(ROOT / 'data' / 'SINAICA_estacion_148_2025.csv', parse_dates=['datetime'])
        copies = pd.concat([sample.assign(datetime=sample['datetime'] - pd.DateOffset(years=1)), sample])
        copies = copies.drop_duplicates('datetime').set_index('datetime').sort_index()
        # The sensor of the sample was turned during 2025, so it uses an invented wind
        hours = np.arange(len(copies))
        copies['direccion_viento'] = (90 + 60 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 20, len(hours))) % 360
        copies['velocidad_viento'] = 3 + np.sin(2 * np.pi * hours / 24) + rng.normal(0, 0.3, len(hours))

        raw = {}
        for number in NUMBERS:
            table = copies.copy()
            for column in Station.MEASUREMENT_COLUMNS:
                table[column] = table[column].astype(float)
                if column in Station.POLLUTANT_COLUMNS:
                    table[column] *= np.exp(rng.normal(0, 0.1, len(table)))
            table['temperatura'] += rng.normal(0, 0.3, len(table))
            table['presion_barometrica'] += rng.normal(0, 0.2, len(table))
            raw[number] = table

        good = copies[['temperatura', 'particulas_PM10', 'particulas_PM25']].notna().all(axis=1)
        def hour(text):
            return good[good].index[good[good].index.searchsorted(pd.Timestamp(text))]
        cls.hours = {name: hour(text) for name, text in {
            'spike': '2024-03-05 12:00', 'city': '2024-04-10 12:00', 'stuck': '2024-05-06 08:00',
            'particles': '2024-06-12 10:00'}.items()}

        raw[1].loc[cls.hours['spike'], 'temperatura'] += 20
        for number in NUMBERS:
            raw[number].loc[cls.hours['city'], 'particulas_PM10'] = 800
        raw[2].loc[cls.hours['stuck']:cls.hours['stuck'] + pd.Timedelta(hours=11), 'temperatura'] = 21.5
        raw[3].loc[cls.hours['particles'], 'particulas_PM25'] = 400
        raw[4].loc['2025-07-01':, 'direccion_viento'] = (raw[4].loc['2025-07-01':, 'direccion_viento'] + 90) % 360
        raw[5].loc['2025-02-01':'2025-03-31 23:00', 'humedad_relativa'] = 5
        raw[5].loc['2025-02-01':'2025-03-31 23:00', 'humedad_relativa'] += rng.integers(0, 9, len(
            raw[5].loc['2025-02-01':'2025-03-31 23:00']))

        raw[5]['dioxido_azufre'] += 0.02  # a source next to station 5

        cls.raw, stations = raw, []
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for number in NUMBERS:
                path = Path(folder) / 'data.csv'
                raw[number].assign(estacion=number).reset_index().to_csv(path, index=False)
                stations.append(Station(path, number, 25.6 + number / 100, -100.4, 500))
            cls.city = City(stations)

    def decision(self, check, station, hour, variable):
        table = self.city.decisions
        table = table[(table['check'] == check) & (table['station'] == station) & (table['variable'] == variable)
                      & (table['start'] <= hour) & (table['end'] >= hour)]
        self.assertEqual(len(table), 1, f'{check} {station} {hour}')
        return table.iloc[0]

    def value(self, station, hour, column, clean=True):
        return self.city.table(column, clean=clean).at[hour, station]

    def test_spike_of_one_station_is_an_error(self):
        hour = self.hours['spike']
        self.assertEqual(self.decision('spike', 1, hour, 'temperatura')['decision'], 'confirmed')
        self.assertTrue(np.isnan(self.value(1, hour, 'temperatura')))
        self.assertFalse(np.isnan(self.value(1, hour, 'temperatura', clean=False)))  # the original stays

    def test_spike_of_the_city_is_real(self):
        hour = self.hours['city']
        for number in NUMBERS:
            self.assertEqual(self.decision('spike', number, hour, 'particulas_PM10')['decision'], 'rejected')
            self.assertEqual(self.value(number, hour, 'particulas_PM10'), 800)
        clean = self.city.clean[1].spikes
        self.assertFalse(((clean['datetime'] == hour) & (clean['variable'] == 'particulas_PM10')).any())

    def test_stuck_sensor(self):
        hour = self.hours['stuck'] + pd.Timedelta(hours=3)
        self.assertEqual(self.decision('stuck', 2, hour, 'temperatura')['decision'], 'confirmed')
        self.assertTrue(np.isnan(self.value(2, hour, 'temperatura')))

    def test_particle_conflict_blames_the_wrong_value(self):
        hour = self.hours['particles']
        self.assertEqual(self.decision('particles', 3, hour, 'particulas_PM25')['decision'], 'confirmed')
        self.assertTrue(np.isnan(self.value(3, hour, 'particulas_PM25')))
        self.assertFalse(np.isnan(self.value(3, hour, 'particulas_PM10')))

    def test_wind_direction_is_turned_back(self):
        before = self.raw[4]['direccion_viento'].reindex(self.city.datetime)
        before['2025-07-01':] -= 90
        after = self.city.table('direccion_viento', clean=True)[4]
        difference = np.degrees(np.angle(np.exp(1j * np.radians(after - before)))) + 0
        self.assertLess(np.nanmax(np.abs(difference)), 8)
        self.assertEqual(len(self.city.stations[4].wind_direction_jumps), 1)
        self.assertEqual(len(self.city.clean[4].wind_direction_jumps), 0)
        self.assertEqual(list(self.city.wind_turns), [4])

    def test_wrong_level(self):
        decision = self.decision('level', 5, pd.Timestamp('2025-03-01'), 'humedad_relativa')
        self.assertEqual((decision['decision'], decision['action']), ('confirmed', 'blank'))
        self.assertEqual((decision['start'], decision['end']),
                         (pd.Timestamp('2025-02-01'), pd.Timestamp('2025-03-31 23:00')))

    def test_shared_outages_are_of_the_network(self):
        outages = self.city.decisions[self.city.decisions['check'] == 'outage']
        self.assertEqual(set(outages['reason']), {'the whole network'})

    def test_clean_stations_keep_their_analyses(self):
        raw = self.city.stations[1].weather_profile('season')
        clean = self.city.clean[1].weather_profile('season')
        self.assertEqual(raw.shape, clean.shape)
        self.assertFalse(raw.equals(clean))
        self.assertEqual(len(self.city.clean[1].df), len(self.city.stations[1].df))

    def test_hourly_percentile_matches_pandas(self):
        rng = np.random.default_rng(0)
        table = pd.DataFrame(rng.random((200, 7))).mask(rng.random((200, 7)) < 0.4)
        table.iloc[0] = np.nan
        for part in (0.25, 0.75):
            np.testing.assert_allclose(City._hourly_percentile(table, part), table.quantile(part, axis=1))

    def test_regional_local_finds_the_local_source(self):
        result = self.city.regional_local(['dioxido_azufre', 'particulas_PM10'], n_boot=100)
        local = result['Levels']['mean']['dioxido_azufre']
        self.assertAlmostEqual(local[5], 0.02, delta=0.001)
        for number in (1, 2, 3, 4):
            self.assertAlmostEqual(local[number], 0, delta=0.001)
            self.assertLess(result['Difference'].loc[number, 'dioxido_azufre'], 0)
        self.assertLess(result['Adjusted p-values'].loc[5, 'dioxido_azufre'], 0.001)
        # Both parts add up to the clean values, in the rows of each station
        values = self.city._clean_pollutant('particulas_PM10')[5]
        both = result['Regional']['particulas_PM10'].to_numpy() + result['Local'][5]['particulas_PM10'].to_numpy()
        np.testing.assert_allclose(both, values, atol=1e-9)
        # The stations are copies with a little noise, so almost everything is shared
        self.assertGreater(result['Shared Variation']['particulas_PM10'].min(), 0.9)

    def test_ozone_is_lower_near_the_sources(self):
        result = self.city.regional_local(['ozono'], n_boot=100)
        self.assertLess(result['Levels']['mean']['ozono'].drop('regional').mean(), 0)

    def test_clean_tables_keep_their_columns(self):
        for number in NUMBERS:
            for name in ('spikes', 'stuck_sensors', 'particle_conflicts', 'baseline_jumps', 'wind_direction_jumps'):
                self.assertEqual(list(getattr(self.city.clean[number], name).columns),
                                 list(getattr(self.city.stations[number], name).columns))

    def test_travel_follows_the_wind(self):
        city = copy.copy(self.city)
        city.clean = copy.deepcopy(self.city.clean)
        city._tables = {}
        wind = city._city_wind()
        from_north = np.where(np.real(np.nan_to_num(wind)) >= 0, 1, -1)
        rng = np.random.default_rng(0)
        source = pd.Series(rng.normal(size=len(wind) + 200)).ewm(alpha=0.3).mean().to_numpy()
        for number, station in city.clean.items():
            # The stations go from South to North, and the air takes one hour between them
            source_hours = np.arange(len(wind)) + 100 + from_north * number
            noise = rng.normal(scale=0.1, size=len(wind))
            station.df['dioxido_azufre'] = 0.02 + 0.005 * (source[source_hours] + noise)
            station.df['ozono'] = 0.02 + 0.005 * (source[100:100 + len(wind)] + noise)  # arrives at once
        result = city.travel(['dioxido_azufre', 'ozono'], n_boot=100)
        summary = result['Summary']
        self.assertGreater(summary.loc['dioxido_azufre', 'travels'], 0)
        self.assertGreater(summary.loc['dioxido_azufre', 'mean flip'], 0.1)
        self.assertEqual(summary.loc['ozono', 'travels'], 0)
        self.assertLess(abs(summary.loc['ozono', 'mean flip']), 0.05)

    def test_finds_a_level_jump_that_one_station_cannot_see(self):
        stations = copy.deepcopy(list(self.city.stations.values()))
        date = pd.Timestamp('2025-04-10')
        for station in stations:
            station.baseline_jumps = station.baseline_jumps.iloc[:1]  # also has a jump of its own
        later = stations[1].df['datetime'] >= date
        stations[1].df.loc[later, 'particulas_PM10'] *= 2
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            city = City(stations)
        jumps = city.clean[2].baseline_jumps
        near = (pd.to_datetime(jumps['date']) - date).abs() <= pd.Timedelta(days=3)
        found = jumps[near & (jumps['variable'] == 'particulas_PM10')]
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found['ratio'].item(), 2, delta=0.2)

    def test_fill_gaps_uses_the_other_stations(self):
        city = copy.copy(self.city)
        city.clean = copy.deepcopy(self.city.clean)
        city._tables = {}
        truth = city.clean[2].df['ozono'].copy()
        hidden = truth.index[truth.notna() & truth.index.isin(range(3000, 3006))]
        city.clean[2].df.loc[hidden, 'ozono'] = np.nan
        result = city.fill_gaps('ozono')[2]
        self.assertTrue(result['Filled']['ozono'].iloc[hidden].all())
        line = city.clean[2].df['ozono'].interpolate()
        def error(values):
            return np.abs(values.to_numpy()[hidden] - truth[hidden]).mean()
        self.assertLess(error(result['Data']['ozono']), error(line))

    def test_balanced_mean_when_the_sensor_fails_in_clean_air(self):
        city = copy.copy(self.city)
        city.clean = copy.deepcopy(self.city.clean)
        city._tables = {}
        values = city.clean[2].df['particulas_PM10']
        truth = values.mean()
        lost = (values < values.median()) & (np.random.default_rng(0).random(len(values)) < 0.6)
        city.clean[2].df.loc[lost, 'particulas_PM10'] = np.nan
        result = city.balanced_mean('particulas_PM10')
        self.assertGreater(result['Mean']['particulas_PM10'].loc['all', 2], 1.1 * truth)
        self.assertAlmostEqual(result['Balanced Mean']['particulas_PM10'].loc['all', 2] / truth, 1, delta=0.03)

    def test_few_stations(self):
        with self.assertRaisesRegex(ValueError, 'at least 4'):
            City([self.city.stations[number] for number in (1, 2, 3)])


if __name__ == '__main__':
    unittest.main()
