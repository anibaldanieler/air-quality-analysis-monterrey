import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import warnings
import itertools
import re
from pathlib import Path
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import HistGradientBoostingRegressor
from collections import namedtuple
import pvlib

class Station:

    METEOROLOGICAL_COLUMNS = ['temperatura', 'humedad_relativa', 'presion_barometrica',
                              'radiacion_solar', 'precipitacion_pluvial', 'velocidad_viento',
                              'direccion_viento']

    LINEAR_METEOROLOGICAL_COLUMNS = ['temperatura', 'humedad_relativa', 'presion_barometrica',
                              'radiacion_solar', 'precipitacion_pluvial', 'velocidad_viento']

    POLLUTANT_COLUMNS = ['particulas_PM10', 'particulas_PM25', 'ozono', 'oxido_nitrico', 'dioxido_nitrogeno',
                         'monoxido_carbono', 'dioxido_azufre', 'oxidos_nitrogeno']

    MEASUREMENT_COLUMNS = METEOROLOGICAL_COLUMNS + POLLUTANT_COLUMNS

    # Pollutants that are emitted and do not repeat each other, used to find sources. CO is left
    # out because its baseline jumps often and makes the sources change more between years
    PMF_COLUMNS = ['particulas_PM10', 'particulas_PM25', 'oxido_nitrico', 'dioxido_nitrogeno', 'dioxido_azufre']

    # NOx is left out, since it is the sum of NO and NO2
    EVENT_COLUMNS = ['particulas_PM10', 'particulas_PM25', 'ozono', 'oxido_nitrico', 'dioxido_nitrogeno',
                     'monoxido_carbono', 'dioxido_azufre']

    def __init__(self, csv_path, station_number, lat, lon, alt):

        # 1. Store identity/geography as attributes
        self.station_number = station_number
        self.lat = lat
        self.lon = lon
        self.alt = alt

        # 2. Load raw data, csv_path can be a file, a list of files, or the folder of the station
        raw = self._load_files(csv_path)

        # 3. Cleaning Pipeline
        self.df = self._datetime_cleaning(raw)
        self._in_range()
        self._wind_units()
        self._solar_processing()
        self._outage_check()
        self._wind_processing()
        self._wind_direction_check()
        self._spike_check()
        self._stuck_sensor_check()
        self._particle_check()
        self._baseline_check()

    # ————————————————————————— HELPER METHODS BEGIN HERE ——————————————————————————————————————————

    # Gets the astronomical seasons into the given dates
    @staticmethod
    def get_astronomical_season(date):
        month = date.month
        day = date.day

        if (month == 3 and day >= 20) or month in [4, 5] or (month == 6 and day <= 20):
            return 'Spring'
        elif (month == 6 and day >= 21) or month in [7, 8] or (month == 9 and day <= 22):
            return 'Summer'
        elif (month == 9 and day >= 23) or month in [10, 11] or (month == 12 and day <= 20):
            return 'Fall'
        else:
            return 'Winter'


    # Calculates the inter-quantile range
    @staticmethod
    def iqr(x):
        return x.quantile(0.75) - x.quantile(0.25)


    # Method makes sure that PM25 and PM10 are not lowercased
    # it also deals with PM2.5, PM 2.5, PM 25, and PM 10 entries
    @staticmethod
    def PM_check(entry):
        if (entry.endswith('PM2.5') or entry.endswith('PM25') or
                entry.endswith('PM 2.5') or entry.endswith('PM 25')):
            return 'particulas_PM25'
        elif entry.endswith('PM10') or entry.endswith('PM 10'):
            return 'particulas_PM10'
        else:
            entry = entry.lower()

        return entry


    # Method makes entries lowercase and makes sure they are columns in the database
    # If data is given, they can also be columns of that table (e.g. the contributions of pmf)
    def validate_lower(self, entries, data=None):
        # Make sure that all capital letters are taken care off before checking for validity
        if isinstance(entries, str):
            entries = [self.PM_check(entries)]
        else:
            entries = [self.PM_check(entry) for entry in entries]

        # Make sure that the groupby column name(s) is in the data frame
        known = self.df.columns if data is None else self.df.columns.union(data.columns)
        missing = [e for e in entries if e not in known]
        if missing:
            raise ValueError(f"Unknown grouping column(s): {missing}")

        return entries


    # Chooses the data for an analysis: the cleaned data or an aligned table like anomalies
    def _analysis_data(self, data):
        if data is None:
            return self.df
        if not data.index.equals(self.df.index):
            raise ValueError("data must have the same rows as the station's df")
        return data


    # ———————————————————————— HELPER METHODS FINISH HERE ——————————————————————————————————————————



    # ———————————————————————— CLEANING METHODS BEGIN HERE —————————————————————————————————————————

    # This method loads the files of a station into a single table
    # Important to note that SINAICA sometimes returns the wrong days (e.g. it gives rows of
    # 2001-02-01 when asked for 2020-10-20), so the files that have a year in their name
    # (..._2020.csv) only keep the rows of that year
    def _load_files(self, csv_path):
        # Get the list of files
        if isinstance(csv_path, (str, Path)):
            path = Path(csv_path)
            files = sorted(path.glob('*.csv')) if path.is_dir() else [path]
        else:
            files = [Path(file) for file in csv_path]
        if not files:
            raise ValueError(f"There are no csv files in {csv_path}")

        tables = []
        self.misdated_rows = 0
        for file in files:
            table = pd.read_csv(file)
            table['datetime'] = pd.to_datetime(table['datetime'])

            # Make sure that the files of other stations do not get mixed
            others = set(table['estacion'].dropna().unique()) - {self.station_number}
            if others:
                raise ValueError(f"{file.name} has data from other station(s): {others}")

            # Remove the rows with the wrong year
            year = re.search(r'_(\d{4})$', file.stem)
            if year:
                right_year = table['datetime'].dt.year == int(year.group(1))
                self.misdated_rows += (~right_year).sum()
                table = table[right_year]
            tables.append(table)

        # Join the files, keeping each hour once
        raw = pd.concat(tables, ignore_index=True).drop_duplicates('datetime')

        # Add the variables that the station does not measure as empty columns, so that the
        # analyses always find them
        for column in self.MEASUREMENT_COLUMNS:
            if column not in raw.columns:
                raw[column] = np.nan

        return raw


    # This method ensures correct format, sort, and number of rows in datetime column
    # Creates a time and date column to add to the dataframe
    # Creates a season column to add to the dataframe
    # The record goes from the first to the last day with data, since a station that is new or was
    # closed is not missing those hours. The days without data in between are kept as empty rows
    def _datetime_cleaning(self, raw):
        # Ensure that the datetime column has datetime format
        raw['datetime'] = pd.to_datetime(raw['datetime'])

        # Ensure that the dataframe is sorted by datetime
        raw = raw.sort_values('datetime')

        # Get the first and last days with data for this dataset
        with_data = raw.loc[raw[self.MEASUREMENT_COLUMNS].notna().any(axis=1), 'datetime']
        if with_data.empty:
            raise ValueError("The files do not have any measurement")
        first_day = with_data.iloc[0].normalize()
        last_day = with_data.iloc[-1].normalize()

        # Create a complete hourly range covering every day in the dataset
        full_hours = pd.date_range(
            start=first_day,
            end=last_day + pd.Timedelta(hours=23),
            freq='h'
        )

        # Reindex using datetime
        raw = (
            raw.set_index('datetime')
            .reindex(full_hours)
            .rename_axis('datetime')
            .reset_index()
        )

        # Restore station number
        raw['estacion'] = raw['estacion'].fillna(self.station_number)

        # Separate datetime into Data and Time columns and add them to df
        raw.insert(2, 'date', raw['datetime'].dt.date)
        raw.insert(3, 'time', raw['datetime'].dt.time)

        # Get teh days of the week from date 0 is Monday and 6 is Sunday
        raw.insert(4, "weekday", raw['datetime'].dt.weekday)

        # Add month to the data frame
        raw.insert(5, "month", raw['datetime'].dt.month)

        # Add seasons to the data frame
        raw.insert(6, 'season', raw['date'].apply(self.get_astronomical_season))

        # Add year to the data frame
        raw.insert(7, 'year', raw['datetime'].dt.year)

        return raw


    # This method ensures that the values of all columns are within a real range
    def _in_range(self):
        valid_ranges = {
            # magnitudes: >= 0, no upper bound
            'dioxido_azufre': (0, None),
            'dioxido_nitrogeno': (0, None),
            'ozono': (0, None),
            'particulas_PM10': (0, None),
            'particulas_PM25': (0, None),
            'monoxido_carbono': (0, None),
            'oxido_nitrico': (0, None),
            'oxidos_nitrogeno': (0, None),
            'radiacion_solar': (0, 1500),  # the sun gives about 1361 W/m2 above the atmosphere
            'velocidad_viento': (0, None),
            'precipitacion_pluvial': (0, None),
            'humedad_relativa': (0, 100),  # percentage
            'direccion_viento': (0, 360),  # angle
            'temperatura': (-20, 60),
            'presion_barometrica': (600, 1450),
        }

        for col, (lo, hi) in valid_ranges.items():
            if col not in self.df.columns:
                continue
            below = self.df[col] < lo
            above = self.df[col] > hi
            # mask() replaces values where the condition is True with NaN
            self.df[col] = self.df[col].mask(below | above)


    # This method puts all the wind speeds in m/s. SINAICA reported km/h until the units changed on
    # June 2, 2020 at 19:00, when the wind of the 7 stations drops 3.6 times at the same hour
    def _wind_units(self):
        UNITS_CHANGE = pd.Timestamp('2020-06-02 19:00:00')

        before = self.df['datetime'] < UNITS_CHANGE
        self.df.loc[before, 'velocidad_viento'] /= 3.6


    # This method grabs the sun elevation values from pvlib and adds them to the dataframe
    # It then uses the sun elevation values to find Sentinels values and clean these to NA
    # Important to note that pvlib assumes flat terrain
    def _solar_processing(self):

        # PART 1: Adding the sun elevation values

        # The clock of the stations is in standard time (UTC-6) all year, even when Mexico had
        # daylight saving time (until 2022): noon falls at the same hour in every year
        # Important to note that the sign of this name is reversed, GMT+6 means UTC-6
        times = pd.DatetimeIndex(self.df['datetime']).tz_localize('Etc/GMT+6')
        solpos = pvlib.solarposition.get_solarposition(
            times, latitude=self.lat, longitude=self.lon, altitude=self.alt,
        )
        # .values strips pvlib's own (tz-aware) index, so it aligns positionally with df
        self.df.insert(9, 'sun_elevation', solpos['apparent_elevation'].values)

        # PART 2: Cleaning the solar anomalies
        SUN_ELEV_THRESHOLD = 10  # degrees

        suspect = (self.df['radiacion_solar'] == 0) & (self.df['sun_elevation'] > SUN_ELEV_THRESHOLD)
        self.df.loc[suspect, 'radiacion_solar'] = pd.NA

        # PART 3: Cleaning the radiation reported at night
        NIGHT_ELEVATION = -6  # degrees, there is no useful sunlight below this
        NIGHT_RADIATION = 5   # small readings at night are normal sensor noise

        suspect = (self.df['radiacion_solar'] > NIGHT_RADIATION) & (self.df['sun_elevation'] < NIGHT_ELEVATION)
        self.df.loc[suspect, 'radiacion_solar'] = pd.NA


    # This method identifies station-wide failures (outages), where these are defined by 60% of the
    # installed sensors returning a null value in the same hour
    # It has to run before the calm wind is turned into NaNs, since that is not a failure
    # Important to note that a sensor without data for more than 30 days is not counted as
    # installed (e.g. there were no weather sensors before 2016). If no sensor is left, the whole
    # station is out
    def _outage_check(self):
        OUTAGE_LIMIT = 0.6     # fraction of the installed sensors without data
        MAX_SILENCE = 30 * 24  # hours
        NIGHT_THRESHOLD = 0    # sun at/below horizon = night

        # 1. Null Mask, and the sensors that were installed in each hour
        self.sensor_missing = self.df[self.MEASUREMENT_COLUMNS].isna()
        self.sensor_installed = pd.DataFrame(index=self.df.index)
        for col, missing in self.sensor_missing.items():
            run = (missing != missing.shift()).cumsum()
            silence = missing.groupby(run).transform('sum')
            self.sensor_installed[col] = silence <= MAX_SILENCE

        # 2. Detect station-wide outages
        working = self.sensor_installed & ~self.sensor_missing
        installed_count = self.sensor_installed.sum(axis=1)
        efficiency = (working.sum(axis=1) / installed_count).fillna(0)  # no sensor left is 0
        self.df['is_outage'] = 1 - efficiency >= OUTAGE_LIMIT

        # 3. Get the length, efficiency (fraction of the installed sensors that kept reporting),
        #    and the sensors that reported in every hour or in some hours of each outage
        outages = []
        run = (self.df['is_outage'] != self.df['is_outage'].shift()).cumsum()
        for _, rows in self.df.index[self.df['is_outage']].groupby(run[self.df['is_outage']]).items():
            reporting = working.loc[rows]
            reporting_all = list(reporting.columns[reporting.all()])
            reporting_any = list(reporting.columns[reporting.any() & ~reporting.all()])

            # 3.5 At night the radiation is 0 even if the sensor is out, so it does not count
            is_night = (self.df.loc[rows, 'sun_elevation'] <= NIGHT_THRESHOLD).all()
            only_radiation = reporting_all == ['radiacion_solar'] and not reporting_any
            outages.append({
                'start': self.df.loc[rows[0], 'datetime'],
                'end': self.df.loc[rows[-1], 'datetime'],
                'length': len(rows),
                'efficiency': 0.0 if only_radiation and is_night else efficiency[rows].mean(),
                'reporting_all': reporting_all,
                'reporting_any': reporting_any,
            })

        # Save the list of outages
        self.outages = pd.DataFrame(
            outages, columns=['start', 'end', 'length', 'efficiency', 'reporting_all', 'reporting_any']
        )


    # This method identifies the wind speed sensor floor and turns those values into NaNs
    # It then also turns the wind direction of the corresponding values to NaNs
    def _wind_processing(self):
        MIN_REPEATS = 5  # hours at the floor in a year, a single low value is not the floor

        # Identify the lowest wind speed value reported by instrument to identify the
        # sensor's floor. It is done for each year, since the sensor can be replaced
        def sensor_floor(speed):
            hours = speed.value_counts()
            repeated = hours[hours >= MIN_REPEATS]
            return repeated.index.min() if len(repeated) > 0 else speed.min()

        sentinel = self.df.groupby('year')['velocidad_viento'].transform(sensor_floor)

        # Identify the rows with calm winds (at or below the instrument floor)
        is_sentinel = (self.df['velocidad_viento'] <= sentinel)

        # Create an iscalm column to identify wind speeds below the instrument floor
        self.df['is_calm'] = is_sentinel

        # Turn the speed and direction to NaNs
        self.df.loc[is_sentinel, 'velocidad_viento'] = pd.NA
        self.df.loc[is_sentinel, 'direccion_viento'] = pd.NA


    # This method looks for dates when the wind direction sensor seems to have been turned or
    # reinstalled. Direction changes naturally with the hour and the season, so for each day it
    # compares the typical direction at each hour of the day over the window before with the
    # window after:
    #   - Rotation: the angle that best turns the pattern before into the pattern after
    #   - Coherence: how well that single angle explains the change at every hour of the day, from
    #     0 to 1. A turned sensor shifts every hour by the same angle, the weather rarely does
    #
    # It only flags, the measured values are not changed. It saves the jumps it finds in
    # wind_direction_jumps and adds a wind_direction_period column (0 before the first jump, 1
    # after it, and so on), then calls correct_wind_direction.
    #
    # The limits come from the 2025 data of station 148, where the direction drifts by up to 30
    # degrees between windows without a jump. They should be checked again with more stations.
    #
    # Pitfalls:
    #   - It cannot tell which period is correct, or notice a sensor that was always misaligned
    #   - Small turns (under min_rotation) and slow drifts are not detected
    #   - Jumps in the first or last window_days of the record are not detected
    #   - Two jumps less than window_days apart are reported as one, or missed if they cancel out
    #   - A lasting change in the weather could look like a jump, so confirm it with other stations
    def _wind_direction_check(self, window_days=30, min_rotation=45, min_coherence=0.8, min_days=10):

        # 1. Turn each direction into a unit vector (as a complex number, so that angles can be
        #    compared by multiplying) and arrange them as days (rows) by hour of the day (columns)
        direction = self.df['direccion_viento'].to_numpy(dtype=float)
        vectors = np.exp(1j * np.radians(direction)).reshape(-1, 24)
        valid = ~np.isnan(direction).reshape(-1, 24)
        vectors = np.where(valid, vectors, 0)
        n_days = len(vectors)

        # 2. Get the mean vector of each hour of the day over the windows before and after each
        #    candidate day, using running totals to avoid adding up every window again
        totals = np.vstack([np.zeros(24), vectors.cumsum(axis=0)])
        hours = np.vstack([np.zeros(24), valid.cumsum(axis=0)])
        days = np.arange(window_days, n_days - window_days + 1)
        hours_before = hours[days] - hours[days - window_days]
        hours_after = hours[days + window_days] - hours[days]
        before = (totals[days] - totals[days - window_days]) / np.maximum(hours_before, 1)
        after = (totals[days + window_days] - totals[days]) / np.maximum(hours_after, 1)

        # 3. Get the rotation and the coherence of each candidate day
        change = (before.conj() * after).sum(axis=1)
        size = np.sqrt((np.abs(before) ** 2).sum(axis=1) * (np.abs(after) ** 2).sum(axis=1))
        rotation = np.degrees(np.angle(change))
        coherence = np.abs(change) / np.maximum(size, 1e-12)

        # 4. Keep the days that pass both limits and have enough data on each side
        enough = np.minimum(hours_before.sum(axis=1), hours_after.sum(axis=1)) >= min_days * 24
        candidate = enough & (np.abs(rotation) >= min_rotation) & (coherence >= min_coherence)

        # 5. The days around a jump also pass, so take the one where the patterns match the least,
        #    discard its surroundings, and repeat until there are no candidates left
        match = np.where(candidate, coherence * np.cos(np.radians(rotation)), np.inf)
        jumps = []
        while np.isfinite(match).any():
            k = np.argmin(match)
            jumps.append({
                'datetime': self.df['datetime'].iloc[self._jump_hour(vectors, days[k], window_days)],
                'rotation': rotation[k],
                'coherence': coherence[k],
            })
            match[np.abs(days - days[k]) < window_days] = np.inf

        # 6. Save the jumps in order and number the periods between them
        jumps = pd.DataFrame(jumps, columns=['datetime', 'rotation', 'coherence'])
        jumps = jumps.astype({'datetime': self.df['datetime'].dtype, 'rotation': float, 'coherence': float})
        self.wind_direction_jumps = jumps.sort_values('datetime', ignore_index=True)
        self.df['wind_direction_period'] = np.searchsorted(
            self.wind_direction_jumps['datetime'].to_numpy(), self.df['datetime'].to_numpy(), side='right'
        )

        # 7. Warn the user and call the correction
        if len(self.wind_direction_jumps) > 0:
            dates = ', '.join(f"{jump.datetime:%Y-%m-%d %H:%M} ({jump.rotation:+.0f} degrees)"
                              for jump in self.wind_direction_jumps.itertuples())
            warnings.warn(f"Station {self.station_number}: the wind direction sensor may have been turned on "
                          f"{dates}. The values were not corrected, do not mix periods "
                          f"(see wind_direction_period)")
            self.correct_wind_direction()


    # This helper narrows a jump from the day to the hour. It scores how much better each hour
    # near the jump fits the pattern after it than the pattern before it, and returns the row
    # that best separates both (the first hour of the new period)
    @staticmethod
    def _jump_hour(vectors, day, window_days, margin=3):

        # 1. Get both patterns without the days next to the jump, which can belong to either
        before = vectors[day - window_days:day - margin].sum(axis=0)
        after = vectors[day + margin:day + window_days].sum(axis=0)
        pattern_change = after / max(np.abs(after).max(), 1e-12) - before / max(np.abs(before).max(), 1e-12)

        # 2. Score the hours around the jump: positive fits after, negative fits before
        scores = (vectors[day - margin:day + margin].conj() * pattern_change).real.reshape(-1)

        # 3. The best split has the lowest total before it
        split = np.argmin(np.concatenate([[0], scores.cumsum()]))
        return (day - margin) * 24 + split


    # PENDING: this method is called when _wind_direction_check finds a jump, but it does not
    # change anything yet. It will estimate how far each period is from the true direction and
    # correct it. A Station cannot see other stations, so the future City layer will call it
    # again with the information it needs:
    #   - neighbors: surrounding Station objects that cover the same dates
    #   - terrain: elevation model of the area (e.g. INEGI)
    #   - wind_model: function that returns the expected hourly direction at this station
    #
    # The sensor was turned by a fixed angle, so the goal is ONE angle per period, estimated from
    # many days. Replacing each hour with the model's direction would hide the real measurements.
    def correct_wind_direction(self, neighbors=None, terrain=None, wind_model=None):

        # ———————————————————————————— Evidence from Neighbors —————————————————————————————
        # TODO 1. Check each neighbor for jumps on the same date
        #       -> if several jump together, it may be the weather or a network-wide change, stop
        # TODO 2. For each neighbor without jumps, get the usual angle between it and this station
        #       by hour of the day, in each period
        #       -> do not expect equal directions, the mountains make them differ
        #       -> other years show which period has the usual relationship

        # ———————————————————————————— Evidence from Wind Model ————————————————————————————
        # TODO 3. Run the wind model over the terrain for many days of each period
        #       -> boundary condition: hourly regional winds from a reanalysis (e.g. ERA5) at the
        #          edges of the area, for the same hours being modeled
        #       -> the previous day is only the warm-up (initial condition), if the model needs
        #          one. As a boundary condition it would miss fronts and changes in the weather
        #       -> never feed this station's direction to the model, it is what is being tested
        #       -> start with a simple terrain model (e.g. WindNinja) before a full one (e.g. WRF)
        # TODO 4. Validate the model at the neighbors first
        #       -> if it cannot reproduce trusted stations, do not use it here

        # ———————————————————————————— Offset for Each Period ——————————————————————————————
        # TODO 5. For each period, get the circular mean of (measured - expected) direction
        #       -> use hours with steady, stronger wind, light winds are mostly local
        #       -> get its confidence interval with the block bootstrap (_draw_blocks)
        # TODO 6. Decide
        #       -> the offsets of two periods should differ by the rotation that was detected
        #       -> neighbors and model should agree within their confidence intervals
        #       -> otherwise leave the values as they are and report why

        # ———————————————————————————————————— Correct —————————————————————————————————————
        # TODO 7. Keep the measured values in a new column, subtract each period's offset from
        #       direccion_viento (modulo 360), and save the offsets and their uncertainty
        return


    # This method flags sudden spikes: values far outside the hours around them
    # Weather variables are checked for jumps up and down, pollutants only for jumps up
    # It does not change the values, since dust storms, fires, and plumes can also look like spikes
    # Solar radiation, precipitation, and wind direction are left out, they jump naturally
    def _spike_check(self):
        SPIKE_LIMIT = 3  # times the size of a large but normal peak
        both_ways = ['temperatura', 'humedad_relativa', 'presion_barometrica', 'velocidad_viento']

        spikes = []
        for col in both_ways + self.POLLUTANT_COLUMNS:
            values = self.df[col]

            # Get the hours from 3 to 6 hours away on each side. The closest 2 hours are left out
            # so that a spike of up to 3 hours is not compared with itself
            around = pd.concat([values.shift(k) for k in range(-6, 7) if abs(k) > 2], axis=1)
            enough = around.notna().sum(axis=1) >= 4

            # Measure how far each value is above the highest (or below the lowest) of those hours
            distances = [values - around.max(axis=1)]
            if col in both_ways:
                distances.append(around.min(axis=1) - values)

            for distance in distances:
                distance = distance.where(enough)

                # Use the variable's own peaks to decide what a large but normal peak is
                normal_peak = distance[distance > 0].quantile(0.95)
                severity = distance / normal_peak

                found = severity > SPIKE_LIMIT
                spikes.append(pd.DataFrame({
                    'datetime': self.df.loc[found, 'datetime'],
                    'variable': col,
                    'value': values[found],
                    'severity': severity[found],
                }))

        # Save the list of spikes and create an is_spike column for the hours with at least one
        self.spikes = pd.concat(spikes).sort_values(['datetime', 'variable'], ignore_index=True)
        self.df['is_spike'] = self.df['datetime'].isin(self.spikes['datetime'])


    # This method flags sensors that may be stuck: the same value repeated for too many hours
    # Each variable gets its own limit, since some repeat naturally (e.g. barometric pressure)
    # It does not change the values, but calls confirm_stuck_sensors if it finds something
    # Important to note that a wind speed sensor stuck at its floor looks like calm wind instead
    def _stuck_sensor_check(self):
        MIN_HOURS = 6        # shorter runs are never flagged
        MAX_EXPECTED = 0.001  # runs of this length expected by chance in the whole record

        # Values that can repeat for many hours without a problem (night, dry days, saturated air)
        natural_repeats = {'radiacion_solar': 0, 'precipitacion_pluvial': 0, 'humedad_relativa': 100}

        stuck = []
        self.df['is_stuck'] = False
        for col in self.MEASUREMENT_COLUMNS:
            values = self.df[col]
            if col in natural_repeats:
                values = values.mask(values == natural_repeats[col])

            # Number the runs of equal values, a missing hour ends the run
            repeated = values == values.shift()
            run = (~repeated).cumsum()
            hours = values.groupby(run).transform('count')

            # Find the run length that should almost never happen, from how often this variable
            # repeats its previous value
            n = values.notna().sum()
            if n == 0:
                continue
            p = np.clip(repeated.sum() / n, 0.001, 0.9)
            limit = 1 + np.log(MAX_EXPECTED / (n * (1 - p))) / np.log(p)
            limit = max(MIN_HOURS, int(np.ceil(limit)))

            found = hours >= limit
            self.df.loc[found, 'is_stuck'] = True
            for _, rows in self.df[found].groupby(run[found]):
                stuck.append({
                    'variable': col,
                    'start': rows['datetime'].iloc[0],
                    'end': rows['datetime'].iloc[-1],
                    'hours': len(rows),
                    'value': rows[col].iloc[0],
                    'limit': limit,
                })

        # Save the list of stuck sensors, warn the user, and ask the other stations to confirm
        self.stuck_sensors = pd.DataFrame(
            stuck, columns=['variable', 'start', 'end', 'hours', 'value', 'limit']
        )
        if len(stuck) > 0:
            warnings.warn(f"Station {self.station_number}: {len(stuck)} possible stuck sensor(s), "
                          f"see stuck_sensors. The values were not changed")
            self.confirm_stuck_sensors()


    # PENDING: this method is called when _stuck_sensor_check finds something, but it does not
    # change anything yet. The future City layer will call it again with the surrounding stations
    # (neighbors), since a single station cannot tell a stuck sensor from very steady air
    def confirm_stuck_sensors(self, neighbors=None):

        # TODO 1. For each run in stuck_sensors, get the same variable and hours from the neighbors
        #       -> skip neighbors with missing data or with their own stuck sensor in those hours
        # TODO 2. Compare how much each neighbor changed in those hours with how much it usually
        #         changes in the same number of hours
        #       -> neighbors changed as usual: the sensor was probably stuck
        #       -> neighbors were also steady: it was probably the weather, keep the values
        #       -> too few neighbors or they disagree: leave it as not confirmed
        # TODO 3. Save the decision in stuck_sensors, and turn only the confirmed values to NaNs
        return


    # This method flags the hours where PM2.5 is higher than PM10, which is impossible since PM10
    # includes all the PM2.5 particles. At least one of the two values is wrong
    # It does not change the values, since one hour alone does not prove which one is wrong
    # Instead it reports a suspect: the one furthest from its own typical value in those hours
    def _particle_check(self):
        pm10 = self.df['particulas_PM10']
        pm25 = self.df['particulas_PM25']

        # Create an is_particle_conflict column (missing values are never a conflict)
        conflict = pm25 > pm10
        self.df['is_particle_conflict'] = conflict

        # Get how many times above or below its typical value each one is. The typical value is
        # the median of the 6 hours before and after. The logarithm treats half and double as
        # equally far, and the 1 avoids dividing by zero
        distances = {}
        for name, values in [('PM10', pm10), ('PM2.5', pm25)]:
            typical = values.rolling(13, center=True, min_periods=4).median()
            distances[name] = np.log((values + 1) / (typical + 1)).abs()

        suspect = np.where(distances['PM10'] > distances['PM2.5'], 'PM10', 'PM2.5')
        unknown = (distances['PM10'] - distances['PM2.5']).abs().fillna(0) == 0
        suspect = pd.Series(suspect, index=self.df.index).mask(unknown, 'unknown')

        # Save the list of conflicts
        self.particle_conflicts = pd.DataFrame({
            'datetime': self.df['datetime'],
            'PM10': pm10,
            'PM2.5': pm25,
            'suspect': suspect,
        })[conflict].reset_index(drop=True)


    # This method flags sudden changes in the baseline of the pollutants, which can happen when a
    # sensor is recalibrated or replaced. The baseline is the low value of each day, since it
    # depends less on traffic and plumes than the mean
    # It does not change the values, since a change in the weather can also move the baseline
    # Weather variables are left out because their baseline jumps naturally (e.g. cold fronts)
    # Important to note that it does not see slow drifts, or jumps in the first or last 15 days
    def _baseline_check(self):
        WINDOW = 15         # days compared on each side
        MIN_DAYS = 8        # days with data needed on each side
        BASELINE_LIMIT = 4  # times the normal day-to-day change of the baseline

        jumps = []
        for col in self.POLLUTANT_COLUMNS:

            # Get the baseline of each day (10th percentile), if it has at least half of its hours
            by_day = self.df.groupby('date')[col]
            baseline = by_day.quantile(0.10).where(by_day.count() >= 12)
            values = baseline.to_numpy()

            # Compare the typical baseline before and after each day, relative to how much it
            # normally changes from day to day
            severity = np.zeros(len(values))
            for day in range(WINDOW, len(values) - WINDOW + 1):
                before, after = values[day - WINDOW:day], values[day:day + WINDOW]
                if min(np.sum(~np.isnan(before)), np.sum(~np.isnan(after))) < MIN_DAYS:
                    continue
                change = np.nanmedian(after) - np.nanmedian(before)
                normal_change = np.nanmedian(np.abs(np.concatenate([
                    before - np.nanmedian(before), after - np.nanmedian(after)
                ]))) * 1.4826  # turns the median distance into a standard deviation
                if normal_change > 0:
                    severity[day] = abs(change) / normal_change

            # The days around a jump also pass the limit, so take the strongest one, discard its
            # surroundings, and repeat until there are none left
            while severity.max() > BASELINE_LIMIT:
                day = severity.argmax()

                # Move to the day that best separates both levels
                start, end = day - WINDOW, day + WINDOW
                splits = range(max(start + MIN_DAYS, day - 3), min(end - MIN_DAYS, day + 3) + 1)
                errors = [
                    np.nansum(np.abs(part - np.nanmedian(part)))
                    for split in splits for part in (values[start:split], values[split:end])
                ]
                split = splits[np.argmin(np.add(errors[::2], errors[1::2]))]

                before, after = np.nanmedian(values[start:split]), np.nanmedian(values[split:end])
                jumps.append({
                    'date': baseline.index[split],
                    'variable': col,
                    'before': before,
                    'after': after,
                    'ratio': after / before if before > 0 else np.nan,
                    'severity': severity[day],
                })
                severity[start:end] = 0

        # Save the list of jumps and warn the user
        self.baseline_jumps = pd.DataFrame(
            jumps, columns=['date', 'variable', 'before', 'after', 'ratio', 'severity']
        ).sort_values(['date', 'variable'], ignore_index=True)
        if len(jumps) > 0:
            warnings.warn(f"Station {self.station_number}: the baseline of some pollutants changes suddenly "
                          f"({len(jumps)} jump(s)), see baseline_jumps. The values were not changed")


    # ———————————————————————— CLEANING METHODS FINISH HERE ————————————————————————————————————————



    # ————————————————————————— ANALYSIS METHODS BEGIN HERE —————————————————————————————————————————

    # This method classifies the sensors by how they behave during the outages:
    #   - baseline: only out during outages
    #   - flaky: out during outages and also at other times
    #   - anomaly: kept working during some outages
    #   - not installed: without data in the whole period
    # It also returns the fraction of the outage hours where each sensor was out (Coverage), the
    # hours it was out without an outage (Extra Hours), and the fraction of the hours it worked
    # since it was installed (Uptime). Use groupby (e.g. 'year') to see how they change
    # Important to note that rain or radiation can look flaky in the years where the station only
    # reported them when they were above 0
    def sensor_types(self, groupby=None):
        COVERAGE_TOL = 0.01  # Gives some margin to deal with rounding errors

        groupby = [] if groupby is None else self.validate_lower(groupby)
        groups = self.df.groupby(groupby).groups if groupby else {'all': self.df.index}

        rows = []
        for group, index in groups.items():
            outage = self.df.loc[index, 'is_outage']
            for col in self.MEASUREMENT_COLUMNS:
                # 1. Only use the hours where the sensor was installed
                installed = self.sensor_installed.loc[index, col]
                missing = self.sensor_missing.loc[index, col] & installed
                outage_hours = (outage & installed).sum()

                # 2. Score each sensor against the outages
                excess = (missing & ~outage).sum()  # Sensor specific failures
                coverage = (missing & outage).sum() / outage_hours if outage_hours > 0 else np.nan

                # 3. Classify
                if not installed.any():
                    sensor_type = 'not installed'
                elif coverage < 1 - COVERAGE_TOL:
                    sensor_type = 'anomaly'
                else:
                    sensor_type = 'flaky' if excess > 0 else 'baseline'

                rows.append({
                    'group': group,
                    'sensor': col,
                    'Type': sensor_type,
                    'Coverage': coverage,
                    'Extra Hours': excess,
                    'Uptime': 1 - missing.sum() / installed.sum() if installed.any() else np.nan,
                })

        table = pd.DataFrame(rows)
        return table.set_index(['group', 'sensor']) if groupby else table.drop(columns='group').set_index('sensor')


    # This method generates a profile of general statistics for the linear meteorological variables
    # including: count, mean, std, sem, median, iqr, min, and max, aggregated based on the groupby
    # value which allows values of time (hh:mm), date, weekday, month, and season
    def weather_profile(self, groupby):
        return self._profile(groupby, self.LINEAR_METEOROLOGICAL_COLUMNS)


    # This method generates the same profile as weather_profile for the pollutants
    def pollutant_profile(self, groupby):
        return self._profile(groupby, self.POLLUTANT_COLUMNS)


    # This helper generates the profile of the given measurement columns
    def _profile(self, groupby, measurement_columns):

        # 1. Validate/lowercase the column arguments
        groupby = self.validate_lower(groupby)

        # 2. Create a dataframe of the measurement columns and the grouby columns
        df = self.df[groupby + measurement_columns]

        # 3. Create the profile for the selected time column
        profile = df.groupby(groupby)[measurement_columns].agg(
            ['count', 'mean', 'std', 'sem', 'median', self.iqr, 'min', 'max']
        )

        # 4. Return the profile
        return profile


    # This method generate a profile of general circular statistics including: circular mean
    # and resultant length (the variablity)
    def circular_direction(self, groupby):

        # 0. Make sure that all capital letters are taken care of and grouby has column name(s)
        # matching those in the dataframe
        if isinstance(groupby, str):
            groupby = [groupby.lower()]
        else:
            groupby = [g.lower() for g in groupby]

        missing = [g for g in groupby if g not in self.df.columns]
        if missing:
            raise ValueError(f"Unknown grouping column(s): {missing}")

        # 1. Operate on rows with a valid direction
        d = self.df[['direccion_viento'] + groupby].dropna(subset=['direccion_viento']).copy()

        # 2. Convert degrees to radians and then to unit-vector components
        rad = np.radians(d['direccion_viento'])
        d['cos'] = np.cos(rad)
        d['sin'] = np.sin(rad)

        # 3. Average the components within each group
        grouped = d.groupby(groupby)[['cos', 'sin']].mean()

        # 4. Circular mean angle, back to degrees, normalized to [0, 360)
        mean_angle = np.degrees(np.arctan2(grouped['sin'], grouped['cos'])) % 360

        # 5. Get the resultant length (measure of variability: 1 no variability, 0 highly variable)
        r = np.sqrt(grouped['cos'] ** 2 + grouped['sin'] ** 2)

        # 6. Create the results Data Frame
        result = pd.DataFrame(index=grouped.index)
        result['mean_angle'] = mean_angle
        result['resultant_length'] = r

        return result


    # This method generates the data in order to create a wind rose visualization
    def wind_rose(self, sectors=16, speed_bands=4):

        sector_width = 360 / sectors

        # 1. Split hours into directional vs calm
        calm_count = self.df['is_calm'].sum()

        valid = self.df[
            self.df['direccion_viento'].notna()
            & self.df['velocidad_viento'].notna()
        ]
        dirs = valid['direccion_viento']
        spds = valid['velocidad_viento']

        # 2. The Wrap Trick: shift so that North is contiguous and assign each reading
        # to a sector index 0 to sectors - 1
        shifted = (dirs + sector_width / 2) % 360
        sector_idx = np.floor(shifted / sector_width).astype(int)

        # 3. Check weather we are looking at the 1D or 2D case
        # ———————————————————————————— 1D Case ————————————————————————————
        if speed_bands is None:

            # 4a. Get the counts of each sector
            counts = (pd.Series(sector_idx)
                    .value_counts(sort=False)
                    .reindex(range(sectors), fill_value=0)
                    )

            # 5a. Get the total number of counts of all sectors
            directional_total = counts.sum()

            # 6a. Create a Dataframe containing the center angle and the
            # counts in each sector
            table = pd.DataFrame(index=range(sectors))
            table['center_angle'] = table.index * sector_width
            table['counts'] = counts

            # 7a. Return the grid counts, calm_count, directional total,
            # all_total, secots, sector_width, and speed_bands value
            return {
                'grid_counts': table,
                'calm_count': calm_count,
                'directional_total': directional_total,
                'all_total': directional_total + calm_count,
                'sectors': sectors,
                'sector_width': sector_width,
                'speed_bands': None,
            }

        # ———————————————————————————— 2D Case ————————————————————————————
        else:

            # 4b. Get the quartile-style bands driven by the data
            quantiles = np.linspace(0, 1, speed_bands + 1)
            band_edges = spds.quantile(quantiles).values
            speed_idx = pd.cut(
                spds,
                bins=band_edges,
                labels=False,
                include_lowest=True,
                duplicates='drop'
            )

            # 5b. 2D Tally
            grid = pd.crosstab(sector_idx, speed_idx)
            grid = grid.reindex(
                index=range(sectors),
                columns=range(speed_bands),
                fill_value=0
            )

            # 6b. Get the directional total
            directional_total = grid.values.sum()

            # 7a. Return the grid counts, band_edges, calm_count,
            # directional total, all_total, secots, sector_width, and
            # speed_bands values
            return {
                'grid_counts': grid,
                'band_edges': band_edges,
                'calm_count': calm_count,
                'directional_total': directional_total,
                'all_total': directional_total + calm_count,
                'sectors': sectors,
                'sector_width': sector_width,
                'speed_bands': speed_bands,
            }


    # Takes in either meteorological variables, pollutants, or both and returns a
    # scatterplot matrix for visual analysis
    def scatterplot_matrix(self, vars1, vars2):

        # Making sure that the right parameters are chosen and change them for their
        # respective list of variables
        if vars1 == 'pollutant':
            vars1 = self.POLLUTANT_COLUMNS
        elif vars1 == 'meteorological':
            vars1 = self.LINEAR_METEOROLOGICAL_COLUMNS
        else:
            raise ValueError(f"Unknown parameter: {vars1},"
                             f"choose either 'pollutant' or 'meteorological'")

        if vars2 == 'pollutant':
            vars2 = self.POLLUTANT_COLUMNS
        elif vars2 == 'meteorological':
            vars2 = self.LINEAR_METEOROLOGICAL_COLUMNS
        else:
            raise ValueError(f"Unknown parameter: {vars2},"
                             f"choose either 'pollutant' or 'meteorological'")


        # Plot the scatterplots and arrange them in a matrix form
        fig, axes = plt.subplots(
            len(vars1),
            len(vars2),
            figsize=(20, 20)
        )

        for i, pollutant in enumerate(vars1):
            for j, met in enumerate(vars2):
                ax = axes[i, j]

                ax.scatter(
                    self.df[met],
                    self.df[pollutant],
                    s=5
                )

                if i == 0:
                    ax.set_title(met)

                if j == 0:
                    ax.set_ylabel(pollutant)

                if i == len(self.POLLUTANT_COLUMNS) - 1:
                    ax.set_xlabel(met)
        fig.tight_layout()
        fig.show()


    # This method calculates means that are not biased by when the data is missing. For example, if
    # a sensor fails mostly at night, a normal mean counts the day too much. Here each month and
    # hour of the day counts according to its real length, not to how many values it has
    # Use groupby to get one mean per group (e.g. 'season', 'weekday'), or leave it empty to get
    # one for the whole record. With 'date' it gives daily means of the days with enough hours
    #
    # Pitfalls:
    #   - It assumes that, within the same month and hour, the missing values are like the
    #     measured ones. It does not help if the sensor fails because pollution is high or low
    #   - In station 148 PM2.5 also fails more when the air is cleaner, so its mean stays too high
    #   - A month and hour with few values counts as much as a complete one, so check Measured
    def balanced_mean(self, groupby=None, columns=LINEAR_METEOROLOGICAL_COLUMNS + POLLUTANT_COLUMNS):
        MIN_COVERAGE = 0.75  # part of the group's time that needs to have data

        # 1. Validate/lowercase the column arguments
        columns = self.validate_lower(columns)
        groupby = [] if groupby is None else self.validate_lower(groupby)

        # 2. Divide the record into small blocks of the same group, month, and hour of the day
        group_keys = [self.df[g] for g in groupby] or [pd.Series('all', index=self.df.index, name='record')]
        block_keys = [self.df['datetime'].dt.to_period('M').rename('block_month'),
                      self.df['datetime'].dt.hour.rename('block_hour')]
        blocks = self.df[columns].groupby(group_keys + block_keys)
        means = blocks.mean()
        hours = blocks.size()

        # 3. Average the blocks, each one weighted by its real number of hours
        levels = list(range(len(group_keys)))
        covered_hours = means.notna().mul(hours, axis=0).groupby(level=levels).sum()
        balanced = means.mul(hours, axis=0).groupby(level=levels).sum() / covered_hours.where(covered_hours > 0)

        # 4. Get how much of the time was covered by blocks with data and how much was measured
        total_hours = hours.groupby(level=levels).sum()
        coverage = covered_hours.div(total_hours, axis=0)
        groups = self.df[columns].groupby(group_keys)

        # 5. Return the normal and balanced means, leaving blank the groups with too little data
        return {
            'Mean': groups.mean(),
            'Balanced Mean': balanced.where(coverage >= MIN_COVERAGE),
            'Coverage': coverage,
            'Measured': groups.count().div(total_hours, axis=0),
        }


    # This method fills the short gaps with a straight line between the values on each side. It
    # returns the filled data and a table that marks which values were filled. The station's df is
    # not changed
    #
    # Pitfalls:
    #   - Filled values are estimates, do not count them as measurements in significance tests
    #   - It makes the data look smoother, and it cannot recover a peak that happened in the gap
    #   - Precipitation and wind direction are left out, a straight line makes no sense for them
    def fill_gaps(self, columns=None, max_hours=3):

        # 1. Validate/lowercase the column arguments
        allowed = [c for c in self.LINEAR_METEOROLOGICAL_COLUMNS + self.POLLUTANT_COLUMNS
                   if c != 'precipitacion_pluvial']
        columns = allowed if columns is None else self.validate_lower(columns)
        not_allowed = [c for c in columns if c not in allowed]
        if not_allowed:
            raise ValueError(f"Gaps cannot be filled for: {not_allowed}")

        data = self.df[columns].copy()
        filled = pd.DataFrame(False, index=data.index, columns=columns)
        for col in columns:
            missing = data[col].isna()

            # 2. Number the gaps and get their length
            gap = (missing != missing.shift()).cumsum()
            short = missing & (missing.groupby(gap).transform('size') <= max_hours)

            # 3. Do not trust a gap that starts or ends in a flagged value
            flagged = self.df['datetime'].isin(self.spikes.loc[self.spikes['variable'] == col, 'datetime'])
            next_to_flag = flagged.shift(1, fill_value=False) | flagged.shift(-1, fill_value=False)

            # 4. Calm hours are missing wind speeds on purpose, they are not a gap to fill
            avoid = next_to_flag
            if col == 'velocidad_viento':
                avoid = avoid | self.df['is_calm']
            short = short & ~(avoid & missing).groupby(gap).transform('any')

            # 5. Fill only inside the record, not before the first value or after the last one
            line = data[col].interpolate(limit_area='inside')
            filled[col] = short & line.notna()
            data[col] = data[col].where(~filled[col], line)

        return {'Data': data, 'Filled': filled}


    # This method removes the usual daily and seasonal cycles from the linear variables. For each
    # hour it gets what is normal at that time of day and time of year (the mean of the same hour
    # over the surrounding days) and subtracts it. What is left is the anomaly: how far above or
    # below normal that hour was, in the original units. The result can be passed as the data
    # argument of tier_1_correlation and tier_2_correlation.
    #
    # Pitfalls:
    #   - Shared weather remains: a hot, stagnant week raises several variables at once
    #   - Sources that repeat daily (e.g. rush hour) are mostly removed, so compare with raw data
    #   - Episodes that last about as long as the window are partly absorbed into the normal
    #   - The weekday-weekend difference is NOT removed, which matters between two pollutants
    #   - Precipitation (mostly zeros) and solar radiation (zero at night) give weak anomalies
    #   - Normals near the start and end of the record come from one side only
    #   - Wind direction is an angle, so it has no anomaly and is left out
    def anomalies(self, columns=LINEAR_METEOROLOGICAL_COLUMNS + POLLUTANT_COLUMNS, window_days=30, min_days=10):

        # 0. Validate/lowercase the arguments
        columns = self.validate_lower(columns)
        not_linear = [c for c in columns if c not in self.LINEAR_METEOROLOGICAL_COLUMNS + self.POLLUTANT_COLUMNS]
        if not_linear:
            raise ValueError(f"Anomalies are not defined for: {not_linear}")
        if window_days < 2 or window_days % 2 != 0:
            raise ValueError("window_days must be an even number, half before and half after each day")
        if not 1 <= min_days <= window_days:
            raise ValueError("min_days must be between 1 and window_days")

        result = pd.DataFrame(index=self.df.index)
        for column in columns:

            # 1. Arrange the variable as a table of days (rows) by hour of the day (columns), this
            #    works because _datetime_cleaning leaves exactly 24 rows per day
            by_day = pd.DataFrame(self.df[column].to_numpy(dtype=float).reshape(-1, 24))

            # 2. Add up the same hour over the window, then take out the day itself so that an
            #    unusual hour does not pull its own normal towards it
            window = by_day.rolling(window_days + 1, center=True, min_periods=1)
            totals = window.sum() - by_day.fillna(0)
            n_days = window.count() - by_day.notna()

            # 3. Get the normal, leaving it blank if there are too few days to trust it
            normal = (totals / n_days).where(n_days >= min_days)

            # 4. Subtract the normal and go back to a single hourly column
            result[column] = (by_day - normal).to_numpy().reshape(-1)

        return result


    # This method computes the correlation coefficients and approximates their significance using
    # the lag-1 autocorrelation approximation to get the effective sampel size. It then returns
    # the correlation coefficients, raw-pvalues, adjusted p-values, and a significance Mask.
    # This is a Tier 1 approximation of the correlation coefficients.
    def tier_1_correlation(self, cols_a=LINEAR_METEOROLOGICAL_COLUMNS, cols_b=LINEAR_METEOROLOGICAL_COLUMNS, method='spearman', alpha=0.05, data=None):

        # 0. Validate/lowercase the column arguments like weather_profile does
        cols_a = self.validate_lower(cols_a)
        cols_b = self.validate_lower(cols_b)
        method = method.lower()

        # 0b. Use the cleaned data unless other data is given, like the output of anomalies
        df = self._analysis_data(data)

        # ———————————————————————————— Correlation Coefficients ————————————————————————————

        # 1. For each pair (a in cols_a, b in cols_b), compute the correlation
        #    coefficient using `method`, on pairwise-complete rows (both non-NaN)
        #    -> store in a coefficient matrix (cols_a x cols_b)
        corr_df = pd.DataFrame(
            [
                [df[a].corr(df[b], method=method) for b in cols_b]
                for a in cols_a
            ],
            index=cols_a,
            columns=cols_b
        )

        # ————————————————————————— Effective Sample Size per Pair —————————————————————————
        # 2. For each variable, compute its lag-1 autocorrelation (r1)
        #       -> note: use the SAME rows used for that pair (pairwise-complete),
        #          and be careful that NaN gaps don't corrupt the lag-1 shift
        autocorr_df_a = pd.DataFrame(
            [[df[a].autocorr(lag=1) for a in cols_a]],
            columns=cols_a
        )
        autocorr_df_b = pd.DataFrame(
                [[df[b].autocorr(lag=1) for b in cols_b]],
                columns=cols_b
        )

        # 3. For each pair, compute N_eff = N * (1 - r1a*r1b) / (1 + r1a*r1b)
        #       where N is that pair's number of complete observations
        #       -> guard: N_eff should not exceed N, and floor it at something small (>2)
        raw_p_value_df = pd.DataFrame(index=cols_a, columns=cols_b, dtype=float)

        for i, column_a in enumerate(cols_a):
            for j, column_b in enumerate(cols_b):

                # Skip if the matrix is symmetric
                if cols_a == cols_b and j <= i:
                    continue

                N = df[[column_a, column_b]].notna().all(axis=1).sum()

                N_eff = (N * (1 - autocorr_df_a[column_a].iloc[0] * autocorr_df_b[column_b].iloc[0]) /
                         (1 + autocorr_df_a[column_a].iloc[0] * autocorr_df_b[column_b].iloc[0]))

                if N_eff > N:
                    N_eff = N
                elif N_eff < 30:
                    N_eff = 30


        # ———————————————————————————————— p-Value per Pair ————————————————————————————————
        # 4. For each pair, compute the t-statistic:
        #       t = r * sqrt((N_eff - 2) / (1 - r^2))
        #       -> guard against r^2 == 1 (division by zero) and N_eff <= 2
                r = corr_df.loc[column_a, column_b]

                if np.isclose(abs(r), 1):
                    p = 0.0
                else:
                    t_score = r * np.sqrt((N_eff - 2) / (1 - r ** 2))

        # 5. Convert t to a two-sided p-value using t-distribution with (N_eff - 2) df
                    p = sp.stats.t.sf(np.abs(t_score), N_eff - 2) * 2
                raw_p_value_df.loc[column_a, column_b] = p
                if cols_a == cols_b:
                    raw_p_value_df.loc[column_b, column_a] = p

        # The diagonal only holds self-correlations when both variable lists are the same
        if cols_a == cols_b:
            np.fill_diagonal(raw_p_value_df.values, 0.0)

        # ————————————————————————— Multiple-Comparison Correction —————————————————————————
        # 6. Collect all p-values into a flat list (mind duplicates if the matrix
        #       is symmetric — only correct each UNIQUE pair once, not both triangles
        #       and not the diagonal)

        if cols_a == cols_b:
            mask = np.triu(np.ones(raw_p_value_df.shape, dtype=bool), k=1)
            p_series = raw_p_value_df.where(mask).stack()
        else:
            p_series = raw_p_value_df.stack()

        # 7. Apply Benjamini-Hochberg FDR correction across the unique p-values
        #       -> get adjusted p-values (and/or a boolean "significant at alpha" mask)
        adjusted_p_vals = sp.stats.false_discovery_control(ps=p_series.values, method='by')

        # 8. Map the corrected p-values back into matrix form aligned with coefficients
        # 8a. Create the dataframe for adjusted p-values
        adjusted_p_df = pd.DataFrame(
            np.nan,
            index=cols_a,
            columns=cols_b,
            dtype=float
        )

        # 8b. Add the adjusted p-values to the new data frame
        for (a, b), p_adj in zip(p_series.index, adjusted_p_vals):
            # Handle symmetric case
            if cols_a == cols_b:
                adjusted_p_df.loc[a, b] = p_adj
                adjusted_p_df.loc[b, a] = p_adj

                # 8c. Fill the diagonals with 0.0 p-values
                np.fill_diagonal(adjusted_p_df.values, 0.0)
            else:
                adjusted_p_df.loc[a, b] = p_adj

        # ————————————————————————————————————— Return —————————————————————————————————————
        # 9. Return coefficients, raw p-values, corrected p-values (and/or significance mask)
        #       -> a dict of aligned matrices, like the wind_rose bundle pattern

        # 9a. Create a significance mask
        significant = adjusted_p_df < alpha

        # 9b. Return

        return {
            "Correlations": corr_df,
            "Raw p-values": raw_p_value_df,
            "Adjusted p-values": adjusted_p_df,
            "Significance Mask": significant
            }


    # This helper draws the block bootstrap replicates. For each one it picks random starting days
    # and takes block_days consecutive days from each until the original length is reached. It
    # returns how many times each day was drawn (replicates x days)
    #   -> blocks start at midnight, so every hour of the day stays equally represented
    #   -> blocks that run past the last day wrap around to the first one
    #   -> stations covering the same dates get the same draws if they use the same seed, which
    #      keeps them aligned in time for multi-station analyses
    @staticmethod
    def _draw_blocks(n_days, block_days, n_boot, seed):
        if not 1 <= block_days <= n_days // 2:
            raise ValueError(f"block_days must be between 1 and {n_days // 2}, because the record has {n_days} days")
        if n_boot < 2:
            raise ValueError("n_boot must be at least 2")

        rng = np.random.default_rng(seed)
        n_blocks = int(np.ceil(n_days / block_days))
        starts = rng.integers(0, n_days, size=(n_boot, n_blocks))
        days = (starts[:, :, None] + np.arange(block_days)) % n_days
        days = days.reshape(n_boot, -1)[:, :n_days]
        return np.array([np.bincount(d, minlength=n_days) for d in days])


    # This helper computes the correlation between x and y once per bootstrap replicate. Each row
    # of day_counts says how many times every day was drawn in that replicate. Counting the draws
    # gives the same answer as building each resampled dataset, but it is much faster
    @staticmethod
    def _bootstrap_correlations(x, y, day_counts, method):

        # 1. Keep the pairwise-complete rows, and the day of each one
        valid = ~(np.isnan(x) | np.isnan(y))
        day = np.flatnonzero(valid) // 24
        x, y = x[valid], y[valid]

        # 2. Number the distinct values in increasing order (ties share the same number)
        x_values, x_codes = np.unique(x, return_inverse=True)
        y_values, y_codes = np.unique(y, return_inverse=True)

        results = np.full(len(day_counts), np.nan)
        for k, counts in enumerate(day_counts.astype(float)):
            # Give each day's count to its hours, then count how many times each value was drawn
            w = counts[day]
            n = w.sum()
            if n == 0:
                continue
            x_totals = np.bincount(x_codes, weights=w, minlength=len(x_values))
            y_totals = np.bincount(y_codes, weights=w, minlength=len(y_values))
            a, b = x_values, y_values

            # 3. Spearman is the correlation of the ranks, so rank again within each replicate
            #    (tied values get their average rank)
            if method == 'spearman':
                a = np.cumsum(x_totals) - x_totals / 2
                b = np.cumsum(y_totals) - y_totals / 2

            # 4. Correlation where each hour counts as many times as it was drawn
            a = a - (x_totals @ a) / n
            b = b - (y_totals @ b) / n
            spread = np.sqrt((x_totals @ a ** 2) * (y_totals @ b ** 2))

            # A replicate where a variable never changes has no correlation, leave it as NaN
            if spread > 0:
                results[k] = ((w * a[x_codes]) @ b[y_codes]) / spread

        return results


    # This method computes the correlation coefficients and measures their significance with a
    # block bootstrap: it redraws the record in blocks of consecutive days, many times over, and
    # looks at how much each correlation changes. Hours within a block stay together, so the
    # autocorrelation up to the block length is preserved instead of approximated by a formula.
    # It returns the same matrices as tier_1_correlation plus the standard errors and the
    # (1 - alpha) confidence intervals, which are per pair and not corrected for multiple
    # comparisons. This is a Tier 2 validation of the Tier 1 approximation.
    def tier_2_correlation(self, cols_a=LINEAR_METEOROLOGICAL_COLUMNS, cols_b=LINEAR_METEOROLOGICAL_COLUMNS,
                           method='spearman', alpha=0.05, block_days=14, n_boot=1000, seed=0, data=None):

        # 0. Validate/lowercase the arguments like tier_1_correlation does
        cols_a = self.validate_lower(cols_a)
        cols_b = self.validate_lower(cols_b)
        method = method.lower()
        if method not in ('spearman', 'pearson'):
            raise ValueError(f"Unknown method: {method}, choose either 'spearman' or 'pearson'")

        # 0b. Use the cleaned data unless other data is given, like the output of anomalies
        df = self._analysis_data(data)

        n_days = len(df) // 24

        # ———————————————————————————————— Block Resampling ————————————————————————————————
        # 1. Count how many times each day was drawn in each replicate (every variable shares the
        #    same draws, so pairs stay aligned in time)
        day_counts = self._draw_blocks(n_days, block_days, n_boot, seed)
        n_blocks = int(np.ceil(n_days / block_days))

        # ———————————————————————————— Statistics for Each Pair ————————————————————————————
        corr_df, se_df, lower_df, upper_df, raw_p_value_df, adjusted_p_df = [
            pd.DataFrame(np.nan, index=cols_a, columns=cols_b, dtype=float) for _ in range(6)
        ]
        # The blocks are the independent pieces of information, so use a t-distribution with
        # (n_blocks - 1) df to account for having only a few of them
        t_critical = sp.stats.t.ppf(1 - alpha / 2, n_blocks - 1)
        unique_pairs = []

        for i, a in enumerate(cols_a):
            for j, b in enumerate(cols_b):

                # Skip the repeated half if the matrix is symmetric
                if cols_a == cols_b and j < i:
                    continue

                r = df[a].corr(df[b], method=method)

                if a == b or np.isclose(abs(r), 1):
                    # A perfect correlation does not vary between replicates
                    se, lower, upper, p = 0.0, r, r, 0.0
                else:
                    # 2. Get the correlation in every replicate
                    replicates = self._bootstrap_correlations(
                        df[a].to_numpy(dtype=float), df[b].to_numpy(dtype=float),
                        day_counts, method
                    )
                    se = np.nanstd(replicates, ddof=1)

                    # 3. Use the Fisher transformation, z = arctanh(r), because z is close to
                    #    normally distributed and keeps the interval between -1 and 1
                    z = np.arctanh(r)
                    z_se = np.nanstd(np.arctanh(np.clip(replicates, -1 + 1e-12, 1 - 1e-12)), ddof=1)
                    lower = np.tanh(z - t_critical * z_se)
                    upper = np.tanh(z + t_critical * z_se)

                    # 5. Two-sided p-value: how many standard errors is z away from zero?
                    p = 2 * sp.stats.t.sf(abs(z) / z_se, n_blocks - 1)

                # 6. Store the results, in both halves if the matrix is symmetric
                cells = [(a, b), (b, a)] if cols_a == cols_b else [(a, b)]
                for cell in cells:
                    corr_df.loc[cell] = r
                    se_df.loc[cell] = se
                    lower_df.loc[cell] = lower
                    upper_df.loc[cell] = upper
                    raw_p_value_df.loc[cell] = p

                # A variable against itself is not a test, so it is left out of the correction
                if a == b:
                    adjusted_p_df.loc[a, b] = 0.0
                elif not np.isnan(p):
                    unique_pairs.append((cells, p))

        # ————————————————————————— Multiple-Comparison Correction —————————————————————————
        # 7. Apply the same Benjamini-Yekutieli correction as tier_1_correlation, counting each
        #    unique pair once
        if unique_pairs:
            adjusted = sp.stats.false_discovery_control([p for _, p in unique_pairs], method='by')
            for (cells, _), p_adj in zip(unique_pairs, adjusted):
                for cell in cells:
                    adjusted_p_df.loc[cell] = p_adj

        # ————————————————————————————————————— Return —————————————————————————————————————
        return {
            "Correlations": corr_df,
            "Standard Errors": se_df,
            "CI Lower": lower_df,
            "CI Upper": upper_df,
            "Raw p-values": raw_p_value_df,
            "Adjusted p-values": adjusted_p_df,
            "Significance Mask": adjusted_p_df < alpha
            }


    # This helper gets the mean of the values in each group (e.g. wind sectors, hours of the day)
    # and over all groups, once per row of day_counts (how many times each day is counted). Hours
    # without a value or a group are left out
    @staticmethod
    def _group_means(values, group_idx, groups, day_counts):

        # 1. Mark the group of each usable hour (hours x groups)
        valid = ~(np.isnan(values) | np.isnan(group_idx))
        in_group = (group_idx[:, None] == np.arange(groups)) & valid[:, None]

        # 2. Add up the values and the hours of each day, then of each replicate
        sums = np.where(in_group, values[:, None], 0.0).reshape(-1, 24, groups).sum(axis=1)
        hours = in_group.reshape(-1, 24, groups).sum(axis=1)
        sums, hours = day_counts @ sums, day_counts @ hours

        # 3. A group that was never drawn has no mean, leave it as NaN
        with np.errstate(invalid='ignore', divide='ignore'):
            return sums / hours, sums.sum(axis=1) / hours.sum(axis=1)


    # This method finds which wind directions bring unusually high pollution. It computes two
    # statistics for each sector and compares each one with its value over all directions:
    #   - Pollution rose: the mean concentration when the wind comes from that sector
    #   - CPF (conditional probability function): the fraction of the sector's hours that are
    #     episodes, meaning above the given percentile of that pollutant
    # Significance comes from the same block bootstrap as tier_2_correlation.
    #
    # The sectors start at North and go clockwise, like in wind_rose. Pass the output of anomalies
    # as data to remove the daily and seasonal cycles. Pass direction to replace the direction
    # measured at the station with a better estimate of where the air came from, like the output
    # of a wind model that includes the mountains. It must be in degrees, pointing to where the
    # air comes FROM, with the same rows as df and NaN where there is no usable direction.
    #
    # Every table has one row per sector (labeled by its center angle) and one column per
    # pollutant. The station's location is also returned, so the angles of several stations can be
    # projected on a map to look for the place where they cross.
    #
    # Pitfalls:
    #   - It gives a direction, not a distance or a specific source
    #   - A wind sensor that was turned or reinstalled mixes different directions in one sector, so
    #     check that the prevailing direction does not jump (see the README for the 2025 sample)
    #   - The measured direction is local, and the mountains can bend the wind before it arrives
    #   - Calm hours have no direction and are left out, even though pollution can build up then
    #   - A direction can stand for a type of weather (e.g. cold fronts) instead of a source
    #   - The mean is sensitive to extreme values, so compare it with the CPF
    #   - Sectors with few hours are unreliable, those under min_hours are left blank
    def pollution_rose(self, pollutants=POLLUTANT_COLUMNS, sectors=8, percentile=90, alpha=0.05, min_hours=100,
                       block_days=14, n_boot=1000, seed=0, data=None, direction=None):

        # 0. Validate/lowercase the arguments
        pollutants = self.validate_lower(pollutants, data)
        df = self._analysis_data(data)
        if sectors < 2:
            raise ValueError("sectors must be at least 2")
        if not 0 < percentile < 100:
            raise ValueError("percentile must be between 0 and 100")

        if direction is None:
            direction = self.df['direccion_viento']
        elif not direction.index.equals(self.df.index):
            raise ValueError("direction must have the same rows as the station's df")
        elif ((direction < 0) | (direction > 360)).any():
            raise ValueError("direction must be in degrees between 0 and 360")

        # 1. Assign each hour to a sector with the same wrap trick as wind_rose, hours without a
        #    direction stay as NaN
        sector_width = 360 / sectors
        sector_idx = np.floor(((direction + sector_width / 2) % 360) / sector_width).to_numpy(dtype=float)

        # 2. Draw the bootstrap replicates, and a single row that counts every day once to get the
        #    observed statistics with the same helper
        n_days = len(df) // 24
        day_counts = self._draw_blocks(n_days, block_days, n_boot, seed)
        n_blocks = int(np.ceil(n_days / block_days))
        observed = np.ones((1, n_days))
        t_critical = sp.stats.t.ppf(1 - alpha / 2, n_blocks - 1)

        # 3. Create the empty tables
        angles = pd.Index(np.arange(sectors) * sector_width, name='center_angle')
        hours_df = pd.DataFrame(0, index=angles, columns=pollutants)
        overall_df = pd.DataFrame(np.nan, index=['Mean', 'CPF', 'Episode Threshold'], columns=pollutants)
        tables = {
            statistic: {
                name: pd.DataFrame(np.nan, index=angles, columns=pollutants, dtype=float)
                for name in [statistic, 'CI Lower', 'CI Upper', 'Raw p-values', 'Adjusted p-values']
            }
            for statistic in ['Mean', 'CPF']
        }

        # ————————————————————————— Statistics for Each Pollutant ——————————————————————————
        for pollutant in pollutants:
            values = df[pollutant].to_numpy(dtype=float)
            usable = ~(np.isnan(values) | np.isnan(sector_idx))
            if not usable.any():
                continue

            # 4. Count the hours in each sector and find the ones with enough data
            hours = np.bincount(sector_idx[usable].astype(int), minlength=sectors)
            hours_df[pollutant] = hours
            enough = hours >= min_hours

            # 5. Mark the episodes: 1 above the threshold, 0 below it. The mean of these is the
            #    fraction of hours that are episodes, so both statistics are means
            threshold = np.percentile(values[usable], percentile)
            episodes = np.where(usable, values > threshold, np.nan)
            overall_df.loc['Episode Threshold', pollutant] = threshold

            for statistic, x in [('Mean', values), ('CPF', episodes)]:

                # 6. Get the observed statistics and their value in every replicate
                sector_means, overall = self._group_means(x, sector_idx, sectors, observed)
                sector_reps, overall_reps = self._group_means(x, sector_idx, sectors, day_counts)
                sector_means, overall = sector_means[0], overall[0]
                overall_df.loc[statistic, pollutant] = overall

                # 7. Confidence interval of each sector (a fraction cannot leave the 0 to 1 range)
                margin = t_critical * np.nanstd(sector_reps, axis=0, ddof=1)
                lower, upper = sector_means - margin, sector_means + margin
                if statistic == 'CPF':
                    lower, upper = np.clip(lower, 0, 1), np.clip(upper, 0, 1)

                # 8. Two-sided p-value: how many standard errors is the sector away from the
                #    value over all directions?
                difference = sector_means - overall
                se = np.nanstd(sector_reps - overall_reps[:, None], axis=0, ddof=1)
                with np.errstate(invalid='ignore', divide='ignore'):
                    p = 2 * sp.stats.t.sf(np.abs(difference) / se, n_blocks - 1)

                # 9. Store the results, leaving blank the sectors with too few hours
                results = {statistic: sector_means, 'CI Lower': lower, 'CI Upper': upper, 'Raw p-values': p}
                for name, result in results.items():
                    tables[statistic][name][pollutant] = np.where(enough, result, np.nan)

        # ————————————————————————— Multiple-Comparison Correction —————————————————————————
        # 10. Apply the Benjamini-Yekutieli correction over all sectors and pollutants, separately
        #     for each statistic
        for table in tables.values():
            p_series = table['Raw p-values'].stack()
            if len(p_series) > 0:
                adjusted = sp.stats.false_discovery_control(p_series.values, method='by')
                for cell, p_adj in zip(p_series.index, adjusted):
                    table['Adjusted p-values'].loc[cell] = p_adj
            table['Significance Mask'] = table['Adjusted p-values'] < alpha

        # ————————————————————————————————————— Return —————————————————————————————————————
        return {
            'Station': {'number': self.station_number, 'lat': self.lat, 'lon': self.lon, 'alt': self.alt},
            'Sector Width': sector_width,
            'Hours': hours_df,
            'Overall': overall_df,
            'Rose': tables['Mean'],
            'CPF': tables['CPF'],
            }


    # This method explains why ozone is higher or lower than usual in each group (e.g. hour of the
    # day, season). NO turns ozone into NO2 and sunlight turns it back, so ozone alone can drop
    # without disappearing. Their sum, Ox = ozone + NO2, does not change with this exchange
    # Since ozone = Ox - NO2, each difference from the mean splits exactly into two parts:
    #   - From Ox: ozone was produced, destroyed, or brought by other air
    #   - From NO2: ozone was only exchanged with NO2
    #
    # Pitfalls:
    #   - A higher Ox can be local production or ozone mixed down from above, it cannot tell which
    #   - NO2 emitted directly by vehicles and industry also counts as Ox
    #   - Many NO2 sensors also read other nitrogen compounds, which makes Ox too high
    #   - The confidence intervals are for each group, not corrected for multiple comparisons
    def ox_profile(self, groupby='time', alpha=0.05, block_days=14, n_boot=1000, seed=0):

        # 1. Validate/lowercase the column arguments
        groupby = self.validate_lower(groupby)

        # 2. Calculate Ox, using only the hours with both pollutants so that the parts add up
        both = self.df['ozono'].notna() & self.df['dioxido_nitrogeno'].notna()
        ozone = self.df['ozono'].where(both)
        no2 = self.df['dioxido_nitrogeno'].where(both)
        variables = {'Ozone': ozone, 'NO2': no2, 'Ox': ozone + no2}

        # 3. Number the groups and draw the bootstrap replicates
        groups = self.df.groupby(groupby)
        labels = groups.size().index
        group_idx = groups.ngroup().to_numpy(dtype=float)
        n_days = len(self.df) // 24
        day_counts = self._draw_blocks(n_days, block_days, n_boot, seed)
        t_critical = sp.stats.t.ppf(1 - alpha / 2, int(np.ceil(n_days / block_days)) - 1)

        # 4. Get the mean of each group, its difference from the mean of all the hours, and the
        #    margin of error of that difference
        means, differences, margins = [pd.DataFrame(index=labels) for _ in range(3)]
        for name, values in variables.items():
            values = values.to_numpy(dtype=float)
            group_means, overall = self._group_means(values, group_idx, len(labels), np.ones((1, n_days)))
            group_reps, overall_reps = self._group_means(values, group_idx, len(labels), day_counts)
            means[name] = group_means[0]
            differences[name] = group_means[0] - overall[0]
            margins[name] = t_critical * np.nanstd(group_reps - overall_reps[:, None], axis=0, ddof=1)

        # 5. Split the difference in ozone into its two parts. More NO2 means less ozone, so the
        #    sign of NO2 is reversed
        parts = pd.DataFrame({
            'Ozone Difference': differences['Ozone'],
            'From Ox': differences['Ox'],
            'From NO2': -differences['NO2'],
        })
        margins.columns = ['Ozone Difference', 'From NO2', 'From Ox']
        margins = margins[parts.columns]

        # 6. Return the means, the parts, and their confidence intervals
        return {
            'Means': means,
            'Parts': parts,
            'CI Lower': parts - margins,
            'CI Upper': parts + margins,
        }


    # This method measures how pollution builds up when the air is stagnant and how it clears when
    # the wind returns. A stagnation event is a run of hours with wind under speed_limit (m/s),
    # calm hours included. For each event it gets:
    #   - Build-up: change since the hour before the event began, for each hour of the event
    #   - Clearing: change since the last hour of the event, for each hour after it ended
    #
    # Most events happen at night, so pass the output of anomalies as data to avoid measuring the
    # normal change from day to night.
    #
    # Pitfalls:
    #   - Only the long events reach the last hours of the build-up, and they may be different
    #     from the short ones. Check how many events each hour has
    #   - The result depends on speed_limit, so check that it holds with other limits
    #   - One hour of stronger wind splits an event in two, and a missing hour ends it
    #   - Emissions can also change during an event, it is not only the effect of the wind
    #   - One spike can dominate the mean of a few events, so repeat it without the flagged values
    #   - The confidence intervals are for each hour, not corrected for multiple comparisons
    def stagnation(self, pollutants=POLLUTANT_COLUMNS, speed_limit=1.5, alpha=0.05, block_days=14,
                   n_boot=1000, seed=0, data=None):
        MIN_HOURS = 3        # shorter runs are not events
        BUILD_UP_HOURS = 12  # hours of each event to follow
        CLEARING_HOURS = 6   # hours after each event to follow
        MIN_EVENTS = 10      # events needed to report an hour

        # 1. Validate/lowercase the column arguments
        pollutants = self.validate_lower(pollutants, data)
        df = self._analysis_data(data)

        # 2. Find the stagnant hours. Calm hours have no wind speed, but they are stagnant too
        speed = self.df['velocidad_viento'].mask(self.df['is_calm'], 0)
        stagnant = speed < speed_limit
        run = (stagnant != stagnant.shift()).cumsum()

        # 3. Save the events that are long enough
        events = pd.DataFrame([
            {'start': rows[0], 'end': rows[-1], 'hours': len(rows)}
            for rows in self.df.index[stagnant].groupby(run[stagnant]).values() if len(rows) >= MIN_HOURS
        ], columns=['start', 'end', 'hours']).sort_values('start', ignore_index=True)

        # 4. Draw the bootstrap replicates. Each event counts as many times as the day it started,
        #    so events stay whole and events of nearby days stay together
        n_days = len(df) // 24
        day_counts = self._draw_blocks(n_days, block_days, n_boot, seed)
        event_counts = day_counts[:, events['start'].to_numpy(dtype=int) // 24]
        t_critical = sp.stats.t.ppf(1 - alpha / 2, int(np.ceil(n_days / block_days)) - 1)

        # 5. Get the rows to follow in each event (events x hours), -1 where there is nothing to
        #    follow: after the event ended, or after the wind stopped again
        in_event = np.full((len(events), BUILD_UP_HOURS), -1)
        after_event = np.full((len(events), CLEARING_HOURS), -1)
        windy = (speed >= speed_limit).to_numpy()
        for k, event in events.iterrows():
            rows = np.arange(event['start'], event['end'] + 1)[:BUILD_UP_HOURS]
            in_event[k, :len(rows)] = rows
            for hour in range(CLEARING_HOURS):
                row = event['end'] + 1 + hour
                if row >= len(df) or not windy[row]:
                    break
                after_event[k, hour] = row

        phases = {
            'Build-up': (events['start'].to_numpy(dtype=int) - 1, in_event),
            'Clearing': (events['end'].to_numpy(dtype=int), after_event),
        }

        results = {}
        for phase, (reference, rows) in phases.items():
            hours = pd.Index(np.arange(1, rows.shape[1] + 1), name='hour')
            tables = {name: pd.DataFrame(index=hours, columns=pollutants, dtype=float)
                      for name in ['Change', 'CI Lower', 'CI Upper', 'Events']}

            for pollutant in pollutants:
                # 6. Get the change of each event since its reference hour. The NaN at the end is
                #    what the rows marked with -1 read
                values = np.append(df[pollutant].to_numpy(dtype=float), np.nan)
                change = values[rows] - values[reference][:, None]
                valid = ~np.isnan(change)
                n_events = valid.sum(axis=0)

                # 7. Average the events, in the data and in every replicate
                total = np.where(valid, change, 0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    mean = total.sum(axis=0) / n_events
                    replicates = (event_counts @ total) / (event_counts @ valid)
                margin = t_critical * np.nanstd(replicates, axis=0, ddof=1)

                # 8. Store the results, leaving blank the hours with too few events
                enough = n_events >= MIN_EVENTS
                tables['Change'][pollutant] = np.where(enough, mean, np.nan)
                tables['CI Lower'][pollutant] = np.where(enough, mean - margin, np.nan)
                tables['CI Upper'][pollutant] = np.where(enough, mean + margin, np.nan)
                tables['Events'][pollutant] = n_events
            results[phase] = tables

        # 9. Return the events with their dates and the results of each phase
        for column in ['start', 'end']:
            events[column] = self.df['datetime'].to_numpy()[events[column].to_numpy(dtype=int)]
        return {'Events': events, **results}


    # This helper gets the Lomb-Scargle periodogram: the fraction of the variance explained by a wave
    # that repeats each number of times in the record. Since the hours are evenly spaced, the sums
    # it needs come from the fast Fourier transform, which takes seconds with many years of data
    @staticmethod
    def _periodogram(values, repetitions):
        valid = ~np.isnan(values)
        centered = np.where(valid, values - values[valid].mean(), 0)

        # 1. Get the sums of the values and of the hours with data, times the waves
        waves = np.fft.fft(centered)[repetitions]
        hours = np.fft.fft(valid.astype(float))[2 * repetitions % len(values)]

        # 2. Move each wave so that the missing hours do not mix its sine and cosine
        moved = waves * np.exp(-0.5j * np.angle(hours))
        cosine = moved.real ** 2 / ((valid.sum() + np.abs(hours)) / 2)
        sine = moved.imag ** 2 / np.maximum((valid.sum() - np.abs(hours)) / 2, 1e-12)
        return (cosine + sine) / (centered @ centered)


    # This method finds the cycles that repeat in each variable and how long it remembers its past:
    #   - Cycles: a Lomb-Scargle periodogram, which works with missing hours. Share is the fraction
    #     of the variance explained by a wave with that period, and Strength is how many times it
    #     is above the limit for random peaks
    #   - Autocorrelation: how similar the variable is to itself some hours before
    #   - Memory: hours until the autocorrelation drops below 1/e (about 0.37)
    # Use the cleaned data to find the cycles. Pass the output of anomalies as data to get the
    # memory without the daily cycle.
    #
    # Pitfalls:
    #   - A cycle that is not a smooth wave also gives peaks at its fractions. 12 and 8 hours
    #     usually describe the shape of the day, they are not separate cycles
    #   - Cycles need at least 3 repetitions, so one year of data cannot show the yearly cycle
    #   - It assumes that the cycles are the same during the whole record
    def cycles(self, columns=POLLUTANT_COLUMNS, alpha=0.05, max_lag=168, data=None):
        SHORTEST_PERIOD = 4  # hours
        REPETITIONS = 3      # times a cycle has to fit in the record

        # 1. Validate/lowercase the column arguments
        columns = self.validate_lower(columns, data)
        df = self._analysis_data(data)

        # 2. Choose the periods to test: the ones that fit a whole number of times in the record
        n_hours = len(df)
        repetitions = np.arange(REPETITIONS, n_hours // SHORTEST_PERIOD + 1)
        periods = n_hours / repetitions

        cycles = []
        autocorrelation = pd.DataFrame(index=pd.RangeIndex(1, max_lag + 1, name='lag'), columns=columns, dtype=float)
        for column in columns:
            values = df[column].to_numpy(dtype=float)
            valid = ~np.isnan(values)
            if valid.sum() < 2 or np.nanstd(values) == 0:
                continue

            # ————————————————————————————————— Cycles —————————————————————————————————
            # 3. Get the share of the variance explained by each period
            power = self._periodogram(values, repetitions)

            # 4. Get the limit for random peaks. A variable with memory has more power in the long
            #    periods, so each period is compared with the median of the periods around it. The
            #    power of random data follows an exponential distribution, which gives the limit
            first = np.searchsorted(repetitions, repetitions / 1.5)
            last = np.searchsorted(repetitions, repetitions * 1.5, side='right')
            background = np.array([np.median(power[i:j]) for i, j in zip(first, last)])
            limit = background / np.log(2) * np.log(len(periods) / alpha)
            strength = power / limit

            # 5. Keep the strongest peak, discard the periods next to it, and repeat
            remaining = np.where(strength > 1, power, 0)
            while remaining.max() > 0:
                k = remaining.argmax()
                cycles.append({
                    'variable': column,
                    'period_hours': periods[k],
                    'share': power[k],
                    'strength': strength[k],
                })
                remaining[np.abs(periods - periods[k]) < 0.05 * periods[k]] = 0

            # ————————————————————————————————— Memory —————————————————————————————————
            # 6. Get the autocorrelation, pandas leaves out the pairs with missing hours
            autocorrelation[column] = [df[column].autocorr(lag) for lag in autocorrelation.index]

        # 7. Get the first lag below 1/e, NaN if it never gets there
        below = autocorrelation < 1 / np.e
        memory = below.idxmax().where(below.any())

        return {
            'Cycles': pd.DataFrame(cycles, columns=['variable', 'period_hours', 'share', 'strength']),
            'Autocorrelation': autocorrelation,
            'Memory': memory,
        }


    # This helper gets the correlation between y and x some hours before, for every lag and every
    # row of day_counts (how many times each day is counted)
    @staticmethod
    def _lag_correlations(x, y, lags, day_counts):
        results = np.empty((len(day_counts), len(lags)))
        for j, lag in enumerate(lags):

            # 1. Move x so that each row has y and the value of x from lag hours before
            moved = pd.Series(x).shift(lag).to_numpy()
            valid = ~(np.isnan(moved) | np.isnan(y))
            a, b = np.where(valid, moved, 0), np.where(valid, y, 0)

            # 2. Add up each day, then each replicate
            parts = np.stack([valid, a, b, a * a, b * b, a * b]).astype(float)
            n, sa, sb, saa, sbb, sab = (day_counts @ parts.reshape(6, -1, 24).sum(axis=2).T).T

            # 3. Get the correlation from the sums
            with np.errstate(invalid='ignore', divide='ignore'):
                results[:, j] = (n * sab - sa * sb) / np.sqrt((n * saa - sa ** 2) * (n * sbb - sb ** 2))
        return results


    # This method finds how many hours a pollutant takes to respond to a driver (e.g. the wind). A
    # positive lag means that the driver changed first. Two variables with memory look related at
    # many lags only because each one resembles its own past, so the memory is removed first with
    # an ARIMA model (prewhitening):
    #   - The model learns the memory of the driver, and only its unexpected changes are kept
    #   - The same model is applied to the pollutant, which keeps the relationship between both
    # The correlations are between ranks (Spearman), and the significance comes from the same block
    # bootstrap as tier_2_correlation. It uses the anomalies unless other data is given.
    #
    # Pitfalls:
    #   - A lag gives the order of two changes, it does not prove cause. Something else (e.g. a
    #     cold front) can move one variable first and then the other
    #   - The correlations are small because most of each variable is its memory, so compare the
    #     lags with each other and not with the correlations of Tier 1 or Tier 2
    #   - The models do not use differences (d = 0), since anomalies do not have a trend. Data with
    #     a trend or a daily cycle should not be used here
    #   - Check Memory Left: if it is high, the model did not remove all the memory of the driver
    def time_lags(self, drivers=('temperatura', 'humedad_relativa', 'presion_barometrica', 'radiacion_solar',
                                 'velocidad_viento'),
                  responses=POLLUTANT_COLUMNS, max_lag=12, alpha=0.05, block_days=14, n_boot=1000, seed=0, data=None):
        ORDERS = [(1, 0, 0), (2, 0, 0), (3, 0, 0), (2, 0, 1)]  # ARIMA models to try (p, d, q)
        FIT_HOURS = 365 * 24  # one year is enough to learn the memory of a variable
        MIN_HOURS = 30 * 24   # hours with data needed, pairs with less are left blank

        # 1. Validate/lowercase the column arguments
        drivers = self.validate_lower(drivers)
        responses = self.validate_lower(responses)
        df = self.anomalies() if data is None else self._analysis_data(data)
        df = df[list(dict.fromkeys(drivers + responses))]  # each variable once

        # 2. Draw the bootstrap replicates, and a row that counts every day once for the observed
        #    correlations
        n_days = len(df) // 24
        day_counts = self._draw_blocks(n_days, block_days, n_boot, seed)
        t_df = int(np.ceil(n_days / block_days)) - 1
        t_critical = sp.stats.t.ppf(1 - alpha / 2, t_df)
        observed = np.ones((1, n_days))

        # 3. Create the empty tables (lags x pairs) and put every variable in the same scale
        lags = pd.RangeIndex(-max_lag, max_lag + 1, name='lag')
        pairs = pd.MultiIndex.from_product([drivers, responses], names=['driver', 'response'])
        tables = {name: pd.DataFrame(np.nan, index=lags, columns=pairs, dtype=float)
                  for name in ['Correlations', 'Before Prewhitening', 'CI Lower', 'CI Upper', 'Raw p-values']}
        scaled = (df - df.mean()) / df.std()
        ranks = df.rank()

        models = []
        for driver in drivers:
            x = scaled[driver].to_numpy(dtype=float)

            # ———————————————————————————————— Prewhitening ————————————————————————————————
            if np.sum(~np.isnan(x)) < MIN_HOURS:
                models.append({'driver': driver, 'order': None, 'Memory Left': np.nan})
                continue

            # 4. Fit the ARIMA models to the year of the driver with the most data, and keep the best
            #    one (lowest AIC) of those that converged. The warnings about the starting values
            #    are not a problem
            hours_in_year = pd.Series(~np.isnan(x)).rolling(FIT_HOURS, min_periods=1).sum()
            year_end = max(hours_in_year.idxmax() + 1, min(FIT_HOURS, len(x)))
            x_year = x[max(0, year_end - FIT_HOURS):year_end]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fits = [ARIMA(x_year, order=order, trend='c').fit() for order in ORDERS]
            fits = [fit for fit in fits if fit.mle_retvals['converged']] or fits
            model = min(fits, key=lambda fit: fit.aic)

            # 5. Get the unexpected changes of the driver, and check how much memory they have left
            driver_changes = pd.Series(np.where(np.isnan(x), np.nan, model.apply(x).resid))
            models.append({
                'driver': driver,
                'order': model.model.order,
                'Memory Left': max(abs(driver_changes.autocorr(lag)) for lag in range(1, 25)),
            })

            for response in responses:
                # 6. Apply the same model to the response
                y = scaled[response].to_numpy(dtype=float)
                if np.sum(~np.isnan(y)) < MIN_HOURS:
                    continue
                response_changes = pd.Series(np.where(np.isnan(y), np.nan, model.apply(y).resid))

                # ————————————————————————— Correlation at Each Lag ————————————————————————
                # 7. Correlate both at every lag, in the data and in every replicate
                a, b = driver_changes.rank().to_numpy(), response_changes.rank().to_numpy()
                r = self._lag_correlations(a, b, lags, observed)[0]
                replicates = self._lag_correlations(a, b, lags, day_counts)

                # 8. Get the confidence intervals and p-values like in tier_2_correlation
                limit = 1 - 1e-12
                z = np.arctanh(np.clip(r, -limit, limit))
                z_se = np.nanstd(np.arctanh(np.clip(replicates, -limit, limit)), axis=0, ddof=1)
                pair = (driver, response)
                tables['Correlations'][pair] = r
                tables['CI Lower'][pair] = np.tanh(z - t_critical * z_se)
                tables['CI Upper'][pair] = np.tanh(z + t_critical * z_se)
                tables['Raw p-values'][pair] = 2 * sp.stats.t.sf(np.abs(z) / z_se, t_df)
                tables['Before Prewhitening'][pair] = self._lag_correlations(
                    ranks[driver].to_numpy(), ranks[response].to_numpy(), lags, observed
                )[0]

        # ————————————————————————— Multiple-Comparison Correction —————————————————————————
        # 9. Apply the Benjamini-Yekutieli correction over all the lags and pairs
        p_values = tables['Raw p-values'].to_numpy()
        adjusted = np.full(p_values.shape, np.nan)
        tested = ~np.isnan(p_values)
        if tested.any():
            adjusted[tested] = sp.stats.false_discovery_control(p_values[tested], method='by')
        tables['Adjusted p-values'] = pd.DataFrame(adjusted, index=lags, columns=pairs)
        tables['Significance Mask'] = tables['Adjusted p-values'] < alpha

        # 10. Get the strongest significant lag of each pair, NaN if there is none
        significant = tables['Correlations'].where(tables['Significance Mask'])
        strongest = pd.DataFrame(index=pairs, columns=['lag', 'correlation'], dtype=float)
        for pair in pairs:
            if significant[pair].notna().any():
                lag = significant[pair].abs().idxmax()
                strongest.loc[pair, 'lag'] = lag
                strongest.loc[pair, 'correlation'] = significant.loc[lag, pair]

        return {'Strongest Lag': strongest, 'Models': pd.DataFrame(models).set_index('driver'), **tables}


    # This helper builds the table of what the weather model knows about each hour: the calendar and
    # the weather, now and in the hours before (the time lags showed that the effect takes hours)
    # It returns the calendar and the weather separately
    def _model_inputs(self, season):
        WEATHER = ['temperatura', 'humedad_relativa', 'presion_barometrica', 'radiacion_solar', 'velocidad_viento']

        # 1. Calendar. The day of the year is a circle, so that December is next to January
        dates = self.df['datetime'].dt
        calendar = pd.DataFrame({'hour': dates.hour, 'weekday': dates.dayofweek})
        if season:
            angle = 2 * np.pi * dates.dayofyear / 365.25
            calendar['year_sin'], calendar['year_cos'] = np.sin(angle), np.cos(angle)

        # 2. Weather. Calm hours have no wind speed, but they are useful: the wind was 0
        #    Wind direction is left out because its sensor may have been turned
        now = self.df[WEATHER].copy()
        now['velocidad_viento'] = now['velocidad_viento'].mask(self.df['is_calm'], 0)
        weather = now.copy()
        for column in WEATHER:
            for lag in [1, 2, 3]:
                weather[f'{column}_{lag}h_before'] = now[column].shift(lag)
            for hours in [6, 24]:
                weather[f'{column}_mean_{hours}h'] = now[column].rolling(hours, min_periods=hours // 2).mean()

        return calendar, weather


    # This method estimates how much pollution is expected from the weather and the usual routine
    # (hour, weekday, season), to see what they do not explain (weather normalization)
    #   - Expected: the typical pollution for an hour with that weather
    #   - Leftover: measured - expected, in the units of the pollutant
    #   - Ratio: measured / expected, e.g. 1.5 is 50% more than expected
    #   - Scores: fraction of the variance (of the logarithm) explained in weeks the model did not
    #     see. Without Weather is the same model using only the calendar
    # The model is a set of small decision trees where each one corrects the previous ones
    # (gradient boosting). It learns curves and combinations without choosing their shape.
    # Leftover and Ratio can be passed as data to the other analyses.
    #
    # Pitfalls:
    #   - A leftover is not always a source, it can be weather that is not measured here (e.g. the
    #     height of the mixing layer), a holiday, or a sensor problem. Check Scores first
    #   - Sources that change with the weather (e.g. heating) count as weather
    #   - It sees short events well, but not slow changes in the sources, since the model learns
    #     them from the weeks around. In a test, an increase of 50% in NO2 was seen complete when
    #     it lasted 3 days, as 26% when it lasted 14 (43% with season=False), and as 8% when it
    #     lasted 60 (24% with season=False). Seeing slow changes needs more years
    #   - Baseline jumps are treated as changes in the sensor. If one was a real change in the
    #     pollution, it will not show in the leftovers
    #   - Expected is the typical value and not the mean, so the mean of Leftover is above 0
    def weather_model(self, pollutants=POLLUTANT_COLUMNS, season=True):
        FOLDS = 5       # the weeks are divided in 5 parts, each one is predicted from the others
        GAP_HOURS = 24  # hours left out next to the predicted weeks, since they are too similar

        # 1. Validate/lowercase the column arguments
        pollutants = self.validate_lower(pollutants)

        # 2. Get what the model knows about each hour
        calendar, weather = self._model_inputs(season)
        has_weather = weather[['temperatura', 'velocidad_viento']].notna().any(axis=1).to_numpy()
        flagged = (self.df['is_spike'] | self.df['is_stuck']).to_numpy()

        # 3. Assign each week to a part, alternating them so that every part has all the seasons
        fold = np.arange(len(self.df)) // (24 * 7) % FOLDS

        expected = pd.DataFrame(index=self.df.index, columns=pollutants, dtype=float)
        scores = pd.DataFrame(index=pollutants, columns=['Score', 'Without Weather'], dtype=float)
        for pollutant in pollutants:
            values = self.df[pollutant].astype(float)
            if (values > 0).sum() < 24 * 7 * FOLDS:
                continue

            # 4. Use the logarithm, since pollution changes in proportions and has extreme values
            #    Zeros have no logarithm, so they are raised to the lowest normal value
            y = np.log(values.clip(lower=values[values > 0].quantile(0.01))).to_numpy()
            measured = ~np.isnan(y)

            # 5. Number the periods between baseline jumps, so the model learns the level of each one
            jumps = self.baseline_jumps.loc[self.baseline_jumps['variable'] == pollutant, 'date']
            level = np.searchsorted(pd.to_datetime(jumps).to_numpy(), self.df['datetime'].to_numpy(), side='right')

            # 6. Predict each part with a model that did not see it. The flagged values are not
            #    used to learn, but they do get an expected value
            for name, inputs in [('Without Weather', calendar), ('Score', calendar.join(weather))]:
                inputs = inputs.assign(level=level)
                predicted = np.full(len(y), np.nan)
                for part in range(FOLDS):
                    test = fold == part
                    near = sp.ndimage.binary_dilation(test, iterations=GAP_HOURS)
                    train = measured & ~near & ~flagged
                    model = HistGradientBoostingRegressor(
                        learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=40,
                        l2_regularization=1, early_stopping=False, random_state=0
                    ).fit(inputs[train], y[train])
                    predicted[test] = model.predict(inputs[test])

                # 7. Compare the error with the variance, using the same hours for both models
                used = measured & has_weather
                error = np.mean((y[used] - predicted[used]) ** 2)
                scores.loc[pollutant, name] = 1 - error / np.var(y[used])

            # 8. Return to the original units, leaving blank the hours without weather
            expected[pollutant] = np.where(has_weather, np.exp(predicted), np.nan)

        return {
            'Expected': expected,
            'Leftover': self.df[pollutants] - expected,
            'Ratio': self.df[pollutants] / expected,
            'Scores': scores,
        }


    # This method separates the particles by size, which helps to tell where they come from:
    #   - fine: PM2.5, mostly from combustion and from gases that turned into particles
    #   - coarse: PM10 - PM2.5, mostly dust (soil, quarries, roads)
    #   - fine_fraction: PM2.5 / PM10
    # Each hour is then classified as coarse, mixed, or fine with its fine_fraction
    # It returns the hours and the percentage of them in each type, for all the hours and for the
    # ones with the most PM10 (the top 5% of the record)
    #
    # Pitfalls:
    #   - Both sensors have errors, so the difference between them has more error than each one
    #   - The limits are typical values and not exact, a source can be on both sides
    #   - If one sensor loses calibration the fine_fraction changes as if the source had changed,
    #     so compare the years before trusting a trend
    #   - The particle conflicts, the spikes, and the stuck values are left out
    def particle_split(self, coarse_limit=0.25, fine_limit=0.5, top=0.05):
        MIN_PM10 = 10  # µg/m³, below this the fraction is mostly sensor error

        # 1. Leave out the hours that cannot be trusted
        pm10 = self.df['particulas_PM10'].astype(float)
        pm25 = self.df['particulas_PM25'].astype(float)
        unreliable = self.df[['is_particle_conflict', 'is_spike', 'is_stuck']].any(axis=1)
        usable = pm10.notna() & pm25.notna() & (pm25 <= pm10) & ~unreliable

        # 2. Split the particles
        hours = pd.DataFrame({'datetime': self.df['datetime']})
        hours['fine'] = pm25.where(usable)
        hours['coarse'] = (pm10 - pm25).where(usable)
        hours['fine_fraction'] = (pm25 / pm10).where(usable & (pm10 >= MIN_PM10))

        # 3. Classify each hour
        hours['type'] = pd.cut(
            hours['fine_fraction'], [0, coarse_limit, fine_limit, 1],
            labels=['coarse', 'mixed', 'fine'], include_lowest=True
        )

        # 4. Get the percentage of each type, in all the hours and in the ones with the most PM10
        most_polluted = pm10 >= pm10[~unreliable].quantile(1 - top)
        summary = pd.DataFrame({
            'All Hours': hours['type'].value_counts(normalize=True, sort=False) * 100,
            'Most Polluted': hours.loc[most_polluted, 'type'].value_counts(normalize=True, sort=False) * 100,
        })

        return {'Hours': hours, 'Summary': summary}


    # This method makes a list of the pollution events: the times with much more pollution than
    # expected from the weather and the routine. It uses the Ratio of weather_model, pass it as
    # ratio if it was already calculated, since it takes around a minute with many years
    # For each event it gets when it was, which pollutants went up and how much, the conditions
    # during it, and a possible type:
    #   - check sensor: most of its values are flagged (spike, stuck, or particle conflict)
    #   - dust: PM10 went up, and most of it is coarse
    #   - combustion: PM2.5 went up with a gas (CO, NO2, or SO2), or most of the PM10 is fine
    #   - traffic: NO went up with CO or NO2, without particles
    #   - SO2 source: only SO2 went up
    #   - ozone: only ozone went up
    #   - unclear: everything else
    #
    # Pitfalls:
    #   - The type is only a first guess from simple rules, it does not prove the source
    #   - Two pollutants can go up at the same time by chance. In 2025 the pollutants matched 80
    #     times, and around 24 would be expected by chance
    #   - The limits are relative to each pollutant, so there are always some events. Look first at
    #     the ones with the highest times_expected and the most hours
    #   - The dust events look reliable: the one of March 19, 2025 was found in five stations, each
    #     one analyzed alone. The other types have not been checked like this
    #   - Events of different pollutants can overlap if they only share a few hours
    #   - In a test with 30 events added to 2025, it found 5 of 10 when the pollution was 1.5 times
    #     the normal, 9 of 10 when it was 2 times, and 10 of 10 when it was 3 times
    #   - Some events are weather that the model did not learn, mainly in the pollutants with a low
    #     Score
    #   - The ratio is compared with the month around it, so drifts of the sensors do not create
    #     events, but an event of several weeks is not seen either
    #   - The wind direction of events in different wind_direction_periods cannot be compared
    def event_catalog(self, pollutants=EVENT_COLUMNS, ratio=None):
        WINDOW_DAYS = 30  # days around each hour used as its normal level
        SPREADS = 2       # times the normal spread of the ratio
        MIN_RATIO = 1.5   # times the expected pollution
        MIN_HOURS = 3     # shorter events are left out
        MAX_GAP = 2       # hours below the limit, or missing, that do not end an event
        MIN_SHARED = 0.5  # part of the longest one that two pollutants need to share to be one event

        # 1. Get how many times the expected pollution was measured
        if ratio is None:
            ratio = self.weather_model(pollutants)['Ratio']
        pollutants = self.validate_lower(pollutants, ratio)

        increases = []  # one row for each time that one pollutant went up
        times_expected = pd.DataFrame(index=self.df.index, columns=pollutants, dtype=float)
        for pollutant in pollutants:
            # 2. Compare the logarithm of the ratio with the month around it
            log_ratio = np.log(ratio[pollutant].where(ratio[pollutant] > 0).astype(float))
            normal = log_ratio.rolling(WINDOW_DAYS * 24, center=True, min_periods=WINDOW_DAYS * 8).median()
            difference = log_ratio - normal
            times_expected[pollutant] = np.exp(difference)

            # 3. Mark the hours far from the normal spread (from the median, so that the events do
            #    not increase it)
            spread = 1.4826 * difference.abs().median()
            high = difference > max(SPREADS * spread, np.log(MIN_RATIO))

            # 4. Join the hours separated by short gaps, and leave out the short runs
            run = (high != high.shift()).cumsum()
            length = run.map(run.value_counts())
            inside = (run > 1) & (run < run.iloc[-1])
            high = high | (~high & inside & (length <= MAX_GAP))
            run = (high != high.shift()).cumsum()
            for rows in self.df.index[high].groupby(run[high]).values():
                if len(rows) >= MIN_HOURS:
                    increases.append({'pollutant': pollutant, 'first': rows[0], 'last': rows[-1]})
        increases = pd.DataFrame(increases, columns=['pollutant', 'first', 'last'])
        increases = increases.sort_values('first', ignore_index=True)

        # 5. The pollutants that went up during mostly the same hours are one event. Each increase
        #    starts as its own event, and the events that share an increase are joined
        first, last = increases['first'].to_numpy(dtype=int), increases['last'].to_numpy(dtype=int)
        event_number = np.arange(len(increases))
        for k in range(len(increases)):
            shared = np.minimum(last, last[k]) - np.maximum(first, first[k]) + 1
            longest = np.maximum(last - first, last[k] - first[k]) + 1
            same = shared >= MIN_SHARED * longest
            event_number[np.isin(event_number, event_number[same])] = event_number[k]

        flags = self.df[['is_particle_conflict', 'is_spike', 'is_stuck']].any(axis=1)
        fine_fraction = self.particle_split()['Hours']['fine_fraction']
        speed = self.df['velocidad_viento'].mask(self.df['is_calm'], 0)

        events = []
        for _, group in increases.groupby(event_number):
            rows = self.df.loc[group['first'].min():group['last'].max()]
            index = rows.index
            involved = [p for p in pollutants if p in set(group['pollutant'])]
            increase = times_expected.loc[index, involved].max()

            # 6. Describe the conditions. The direction is averaged as vectors, and its steadiness
            #    goes from 0 (from everywhere) to 1 (always from the same direction)
            angle = np.deg2rad(rows['direccion_viento'].astype(float))
            x, y = np.cos(angle).mean(), np.sin(angle).mean()
            events.append({
                'start': rows['datetime'].iloc[0],
                'end': rows['datetime'].iloc[-1],
                'hours': len(rows),
                'pollutants': involved,
                'strongest': increase.idxmax(),
                'times_expected': increase.max(),
                'fine_fraction': fine_fraction[index].median(),
                'wind_speed': speed[index].mean(),
                'wind_direction': np.rad2deg(np.arctan2(y, x)) % 360,
                'direction_steadiness': np.hypot(x, y),
                'humidity': rows['humedad_relativa'].mean(),
                'rain': rows['precipitacion_pluvial'].sum(min_count=1),
                'flagged_hours': int(flags[index].sum()),
            })
            events[-1]['possible_type'] = self._event_type(events[-1])

        columns = ['start', 'end', 'hours', 'pollutants', 'strongest', 'times_expected', 'fine_fraction',
                   'wind_speed', 'wind_direction', 'direction_steadiness', 'humidity', 'rain',
                   'flagged_hours', 'possible_type']
        return pd.DataFrame(events, columns=columns).sort_values('start', ignore_index=True)


    # This helper guesses the type of an event from the pollutants that went up and the size of the
    # particles, see event_catalog
    @staticmethod
    def _event_type(event):
        COARSE_LIMIT, FINE_LIMIT = 0.25, 0.5  # same limits as particle_split
        up = set(event['pollutants'])
        particles = up & {'particulas_PM10', 'particulas_PM25'}
        gases = up & {'monoxido_carbono', 'dioxido_nitrogeno', 'dioxido_azufre'}

        if event['flagged_hours'] >= event['hours'] / 2:
            return 'check sensor'
        if 'particulas_PM10' in up and event['fine_fraction'] < COARSE_LIMIT:
            return 'dust'
        if ('particulas_PM25' in up and gases) or (particles and event['fine_fraction'] > FINE_LIMIT):
            return 'combustion'
        if 'oxido_nitrico' in up and up & {'monoxido_carbono', 'dioxido_nitrogeno'} and not particles:
            return 'traffic'
        if up == {'dioxido_azufre'}:
            return 'SO2 source'
        if up == {'ozono'}:
            return 'ozone'
        return 'unclear'


    # This helper prepares the data of PMF: the values (in times their mean), the weight of each
    # one (1 / uncertainty^2), and the means. Values that are missing or flagged have a weight of 0
    def _pmf_data(self, pollutants, error):
        MIN_HOURS = 30 * 24

        # 1. Put all the pollutants in the same scale. The baseline jumps are not corrected: with
        #    several years the corrections accumulate, and the sources change more between years
        values = self.df[pollutants].astype(float)
        means = values.mean()
        values = values / means

        # 2. Get the uncertainty: a part that grows with the value and a minimum for low values
        uncertainty = np.sqrt((error * values) ** 2 + (0.1 * values.median()) ** 2)

        # 3. Leave out the values with spikes, stuck sensors, or PM2.5 above PM10
        usable = values.notna()
        for _, spike in self.spikes[self.spikes['variable'].isin(pollutants)].iterrows():
            usable.loc[self.df['datetime'] == spike['datetime'], spike['variable']] = False
        usable[self.df['is_stuck']] = False
        particles = [p for p in pollutants if p.startswith('particulas')]
        usable.loc[self.df['is_particle_conflict'], particles] = False

        # 4. Use the hours with most of the pollutants, the others cannot be separated in sources
        usable[usable.sum(axis=1) <= len(pollutants) / 2] = False
        if usable.any(axis=1).sum() < MIN_HOURS:
            raise ValueError(f"PMF needs at least {MIN_HOURS // 24} days with most of these pollutants: {pollutants}")
        weights = (1 / uncertainty ** 2).where(usable, 0)
        return values.where(usable, 0).to_numpy(), weights.to_numpy(), means


    # This helper gets the contributions (hours x sources) that best rebuild the values with the given
    # profiles, without negatives. With few sources it is solved exactly: use all the sources,
    # and for the hours where one would be negative, try every smaller group of sources and keep
    # the one that explains the most
    @staticmethod
    def _pmf_contributions(values, weights, profiles):
        k = len(profiles)
        target = (weights * values) @ profiles.T
        overlap = (weights @ (profiles[:, None] * profiles[None]).reshape(k * k, -1).T).reshape(-1, k, k)
        # A tiny amount in the diagonal avoids dividing by 0 if a source is empty
        overlap = overlap + np.eye(k) * (1e-9 * overlap.max() + 1e-300)

        G = np.linalg.solve(overlap, target[:, :, None])[:, :, 0]
        pending = np.flatnonzero((G < 0).any(axis=1))
        G[pending] = 0
        explained = np.zeros(len(pending))
        for size in range(1, k):
            for group in itertools.combinations(range(k), size):
                group = list(group)
                group_target = target[np.ix_(pending, group)]
                group_overlap = overlap[pending][:, group][:, :, group]
                solution = np.linalg.solve(group_overlap, group_target[:, :, None])[:, :, 0]
                gain = (solution * group_target).sum(axis=1)
                better = (solution >= 0).all(axis=1) & (gain > explained)
                explained[better] = gain[better]
                rows = pending[better]
                G[rows] = 0
                G[np.ix_(rows, group)] = solution[better]
        return G


    # This helper finds the profiles (sources x pollutants) and contributions with the smallest
    # error. Each time it tries new profiles it gets their best contributions, so the only thing
    # left to search is the profiles, which are few numbers even with many years of data
    # counts is how many times each hour is counted, used by the bootstrap
    def _pmf_fit(self, values, weights, profiles, counts=None):
        shape = profiles.shape
        counts = np.ones(len(values)) if counts is None else counts

        # 1. Only use the hours with data that were drawn
        drawn = (counts > 0) & weights.any(axis=1)
        x, w, c = values[drawn], weights[drawn], counts[drawn][:, None]
        size = (c * w * x ** 2).sum()

        # 2. Error of some profiles, and the direction in which it grows
        def error_of(flat):
            F = flat.reshape(shape)
            G = self._pmf_contributions(x, w, F)
            difference = G @ F - x
            weighted = c * w * difference
            return (weighted * difference).sum() / size, (2 * G.T @ weighted / size).ravel()

        # 3. Search the profiles with the smallest error, all of them above 0
        best = sp.optimize.minimize(
            error_of, profiles.ravel(), jac=True, method='L-BFGS-B', bounds=[(0, None)] * profiles.size,
            options={'maxiter': 500, 'ftol': 1e-9, 'gtol': 1e-7}
        )
        F = best.x.reshape(shape)

        # 4. Keep the contributions with a mean of 1, the profiles carry the amounts
        G = self._pmf_contributions(values, weights, F)
        amount = np.maximum(np.average(G, axis=0, weights=counts * weights.any(axis=1)), 1e-12)
        return G / amount, F * amount[:, None], best.fun * size


    # This helper fits PMF from several random starts, keeps the best one, and repeats it with the
    # bootstrap replicates. It returns the best fit and the shares of every replicate (fraction of
    # each pollutant that comes from each source), with their sources in the same order
    def _pmf_solve(self, values, weights, sources, starts, block_days, n_boot, seed):
        rng = np.random.default_rng(seed)
        def random_profiles():
            return rng.random((sources, values.shape[1])) + 0.1
        def shares_of(F):
            return F / np.maximum(F.sum(axis=0), 1e-12)

        # 1. Fit it from random starts, since it can get stuck in a solution that is not the best
        fits = [self._pmf_fit(values, weights, random_profiles()) for _ in range(starts)]
        contributions, profiles, error = min(fits, key=lambda fit: fit[2])

        # 2. Order the sources from the largest to the smallest
        order = np.argsort(-shares_of(profiles).sum(axis=1))
        contributions, profiles = contributions[:, order], profiles[order]
        shares = shares_of(profiles)

        # 3. Repeat it in every replicate from a random start, and match its sources with the
        #    original ones (the order with the most similar shares)
        replicates = np.empty((n_boot, *shares.shape))
        orders = [list(order) for order in itertools.permutations(range(sources))]
        day_counts = self._draw_blocks(len(values) // 24, block_days, n_boot, seed)
        for b in range(n_boot):
            _, F, _ = self._pmf_fit(values, weights, random_profiles(), np.repeat(day_counts[b], 24).astype(float))
            replicate = shares_of(F)
            replicates[b] = replicate[min(orders, key=lambda order: np.abs(replicate[order] - shares).sum())]

        return contributions, profiles, shares, error, replicates


    # This helper fits PMF to each year alone, and gets how much the shares change between years
    def _pmf_year_spread(self, values, weights, shares, min_hours, seed):
        rng = np.random.default_rng(seed)
        orders = [list(order) for order in itertools.permutations(range(len(shares)))]
        by_year = []
        for year in self.df['year'].unique():
            rows = (self.df['year'] == year).to_numpy()
            if weights[rows].any(axis=1).sum() < min_hours or not weights[rows].any(axis=0).all():
                continue
            starts = [rng.random(shares.shape) + 0.1 for _ in range(3)]
            fits = [self._pmf_fit(values[rows], weights[rows], start) for start in starts]
            _, F, _ = min(fits, key=lambda fit: fit[2])
            F = F / np.maximum(F.sum(axis=0), 1e-12)
            by_year.append(F[min(orders, key=lambda order: np.abs(F[order] - shares).sum())])
        return np.std(by_year, axis=0).mean() if len(by_year) > 1 else np.nan


    # This method helps to choose how many sources to use in pmf. For each number it gets:
    #   - Error: squared error per value, relative to the uncertainty. About 1 is a good fit, it
    #     always goes down with more sources
    #   - Stability: fraction of the replicates where all the sources are found again
    #   - Year Spread: how much the shares change (std) if each year is used alone. Real sources
    #     should be similar every year, so this is the best check when there are several years
    #   - Lone Sources: sources that only explain one pollutant. These are not sources, they are a
    #     sign of using too many
    # Choose the most sources that are still stable and similar between years
    def pmf_choice(self, pollutants=PMF_COLUMNS, max_sources=3, error=0.15, block_days=14, n_boot=20, seed=0):
        MAX_CHANGE = 0.25  # a source is found again if its shares change less than this
        LONE_SHARE = 0.25  # a pollutant counts if the source explains at least this much of it
        MIN_YEAR = 180 * 24  # hours with data to use a year alone

        pollutants = self.validate_lower(pollutants)
        values, weights, _ = self._pmf_data(pollutants, error)
        rows = []
        for sources in range(2, max_sources + 1):
            _, _, shares, fit_error, replicates = self._pmf_solve(
                values, weights, sources, 3, block_days, n_boot, seed
            )
            rows.append({
                'sources': sources,
                'Error': fit_error / (weights > 0).sum(),
                'Stability': (np.abs(replicates - shares).max(axis=(1, 2)) < MAX_CHANGE).mean(),
                'Year Spread': self._pmf_year_spread(values, weights, shares, MIN_YEAR, seed),
                'Lone Sources': ((shares >= LONE_SHARE).sum(axis=1) <= 1).sum(),
            })
        return pd.DataFrame(rows).set_index('sources')


    # This method separates the pollution into sources (Positive Matrix Factorization, PMF). It
    # assumes that what is measured is a sum: each source emits the pollutants in fixed
    # proportions (its profile), and only its strength changes with the hour (its contribution)
    # No source can be negative, and uncertain values count less. It returns:
    #   - Shares: fraction of each pollutant that comes from each source, with confidence intervals
    #   - Profiles: amount of each pollutant in the mean hour, in the units of the pollutant
    #   - Contributions: strength of each source in each hour, 1 is its mean. Pass it as data to
    #     pollution_rose, cycles, or stagnation to know where and when each source appears
    #
    # Pitfalls:
    #   - The sources do not have names, they are pollutants that change together. Use their
    #     pollutants, hours, and directions to interpret them
    #   - The weather also makes pollutants change together, so a source can be a type of weather
    #   - Ozone is left out because it is not emitted and NO removes it, which is not a sum
    #   - NOx is left out because it is the sum of NO and NO2
    #   - It assumes that the proportions do not change in the air, but NO turns into NO2. This can
    #     separate fresh from old traffic emissions as if they were two sources
    #   - Few pollutants can only separate few sources, see pmf_choice. Separating industry,
    #     vehicles, or dust well needs the composition of the particles
    #   - The best number of sources depends on the station. With the data since 2021, 3 sources
    #     change less between years in San Pedro and Obispado, and 2 in the other five stations
    #   - Leave out the years with bad sensors. With the full record (since 2014) the sources were
    #     much less stable in most stations than with the data since 2021
    #   - The uncertainty of the sensors is unknown, error is an assumption (15% of the value)
    #     Repeat it with other values of error: the shares that change a lot are not reliable
    #   - The sudden changes of the sensors (see baseline_jumps) are not corrected, and can be
    #     confused with changes of the sources
    #   - The confidence intervals only cover the days sampled, not these assumptions
    def pmf(self, sources=2, pollutants=PMF_COLUMNS, error=0.15, alpha=0.05, block_days=14, n_boot=100, seed=0):

        # 1. Validate/lowercase the arguments
        pollutants = self.validate_lower(pollutants)
        if not 2 <= sources < len(pollutants):
            raise ValueError("sources must be at least 2 and less than the number of pollutants")

        # 2. Prepare the data and find the sources
        values, weights, means = self._pmf_data(pollutants, error)
        contributions, profiles, shares, fit_error, replicates = self._pmf_solve(
            values, weights, sources, 5, block_days, n_boot, seed
        )

        # 3. Name the sources by their size and leave blank the hours that were not used
        names = pd.Index([f'source_{j + 1}' for j in range(sources)], name='source')
        contributions = pd.DataFrame(contributions, index=self.df.index, columns=names)
        contributions[~weights.any(axis=1)] = np.nan
        mean_contribution = contributions.mean()
        contributions = contributions / mean_contribution
        profiles = pd.DataFrame(profiles, index=names, columns=pollutants).mul(mean_contribution, axis=0) * means

        # 4. Get the confidence intervals from the percentiles of the replicates, since the shares
        #    cannot go below 0 or above 1
        lower, upper = np.quantile(replicates, [alpha / 2, 1 - alpha / 2], axis=0)

        return {
            'Shares': pd.DataFrame(shares, index=names, columns=pollutants),
            'CI Lower': pd.DataFrame(lower, index=names, columns=pollutants),
            'CI Upper': pd.DataFrame(upper, index=names, columns=pollutants),
            'Profiles': profiles,
            'Contributions': contributions,
            'Error': fit_error / (weights > 0).sum(),
        }


    # ————————————————————————— ANALYSIS METHODS FINISH HERE ————————————————————————————————————————
