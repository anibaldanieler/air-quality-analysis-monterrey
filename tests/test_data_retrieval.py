import json
import os
import tempfile
import unittest
from datetime import date
from unittest import mock

import pandas as pd
import requests

import data_retrieval


# None of these tests use the internet, server() answers instead of SINAICA
class DataRetrievalTest(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.broken = set()  # days where the server fails
        self.value = 1
        days = {'NOMBRES_COLUMNAS': {'PM10': 'particulas_PM10', 'O3': 'ozono'}, 'CARPETA_BASE': folder.name,
                'ESPERA_ERROR': 0, 'ESPERA_DIA': 0}
        for name, value in days.items():
            patch = mock.patch.object(data_retrieval, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        today = mock.patch.object(data_retrieval, 'date', wraps=date)
        today.start().today.return_value = date(2025, 1, 4)
        self.addCleanup(today.stop)
        for patch in (mock.patch.object(requests, 'post', self.server), mock.patch('builtins.print')):
            patch.start()
            self.addCleanup(patch.stop)
        self.files = data_retrieval.rutas(148, 2025)

    def server(self, url, data, **_):
        day, variable = data['fechaIni'], data['param']
        response = mock.Mock()
        if (variable, day) in self.broken:
            response.text = 'error'
            return response
        rows = [{'fecha': day, 'hora': h, 'valor': self.value, 'bandO': '', 'val': 1} for h in range(2)]
        rows.append({'fecha': '2001-02-01', 'hora': 5, 'valor': 99, 'bandO': '', 'val': 1})
        if day == '2025-01-02':
            rows[0]['bandO'] = 'X'
        response.text = f'x; var dat = {json.dumps([] if day == "2025-01-03" else rows)}; y'
        return response

    def test_downloads_only_the_requested_days(self):
        data_retrieval.crear_año(148, 2025)
        table = pd.read_csv(self.files['datos'], parse_dates=['datetime'])
        self.assertEqual(list(table.columns), ['ID', 'datetime', 'estacion', 'particulas_PM10', 'ozono'])
        self.assertEqual(table['datetime'].dt.day.tolist(), [1, 1, 2, 2, 4, 4])
        self.assertEqual(table['ID'].iloc[1], '148_2025010101')
        self.assertFalse(os.path.exists(self.files['fallidos']))  # a day without data did not fail
        self.assertEqual(len(pd.read_csv(self.files['banderas'])), 2)

    def test_failed_days_are_saved_and_retried(self):
        self.broken = {('O3', '2025-01-02')}
        data_retrieval.crear_año(148, 2025)
        failed = pd.read_csv(self.files['fallidos'])
        self.assertEqual(failed.to_numpy().tolist(), [['O3', '2025-01-02']])
        self.assertEqual(pd.read_csv(self.files['datos'])['ozono'].isna().sum(), 2)
        self.broken, self.value = set(), 7
        data_retrieval.crear_año(148, 2025, reintentar=True)
        table = pd.read_csv(self.files['datos'])
        self.assertEqual(table['ozono'].tolist(), [1, 1, 7, 7, 1, 1])
        self.assertEqual(table['particulas_PM10'].tolist(), [1] * 6)
        self.assertFalse(os.path.exists(self.files['fallidos']))

    def test_existing_years_are_not_lost(self):
        data_retrieval.crear_año(148, 2025)
        self.value = 7
        data_retrieval.crear_año(148, 2025)
        self.assertEqual(pd.read_csv(self.files['datos'])['ozono'].tolist(), [1] * 6)
        self.broken = {('O3', '2025-01-01')}
        data_retrieval.crear_año(148, 2025, actualizar=True)
        self.assertEqual(pd.read_csv(self.files['datos'])['ozono'].tolist(), [1, 1, 7, 7, 7, 7])


if __name__ == '__main__':
    unittest.main()
