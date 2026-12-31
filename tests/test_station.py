"""Run from the repository root with: python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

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

    def test_daylight_saving_year_loads(self):
        df = self.station_for_years(2018).df
        self.assertEqual(len(df), 8760)
        self.assertTrue(df['sun_elevation'].notna().all())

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


if __name__ == '__main__':
    unittest.main()
