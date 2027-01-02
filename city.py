import copy
import itertools
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy as sp

from station import Station


# Name, latitude, longitude, and altitude (m) of each station, from its page in SINAICA
# (https://sinaica.inecc.gob.mx/estacion.php?estId=148)
# Important to note that the altitude of 426 looks wrong. An elevation model gives 563 m, and its
# barometer agrees with that. The others are within 21 m of the elevation model
STATIONS = {
    139: ('Santa Catarina', 25.675722, -100.458361, 694),
    140: ('San Bernabé', 25.762967, -100.369503, 571),
    141: ('Obispado', 25.675975, -100.338381, 560),
    143: ('ITNL', 25.665456, -100.243458, 492),
    148: ('San Pedro', 25.665278, -100.412778, 636),
    425: ('UANL', 25.730000, -100.309722, 517),
    426: ('Monterrey Sur', 25.617906, -100.275122, 617),
}


# This class holds several stations of the same city. Each Station raises its own flags (spikes,
# stuck sensors, jumps...), but one station alone cannot tell an error of its sensor from
# something that really happened. City compares each flag with the other stations and decides:
#   - confirmed: it was a problem of the sensor
#   - rejected: it really happened (pollution or weather), the values are good
#   - not sure: the other stations are not enough to decide
#
# Every decision is saved in decisions, with the reason and what was done (action):
#   - blank: the values are NaN in the clean station
#   - turn: the wind direction was corrected in the clean station
#   - none: nothing was changed
#
# The original stations stay untouched in stations. The cleaned copies are in clean, and they have
# all the analyses of Station, e.g. city.clean[148].weather_model()
class City:
    CHECK_COLUMNS = ['station', 'check', 'variable', 'start', 'end', 'decision', 'action', 'reason']

    # Variables that are similar in the whole city, so a station that is different is suspicious.
    # NO, CO, SO2, and the wind depend more on what is next to each station
    SHARED_COLUMNS = ['temperatura', 'humedad_relativa', 'presion_barometrica', 'radiacion_solar',
                      'particulas_PM10', 'particulas_PM25', 'ozono']

    MIN_NEIGHBORS = 3  # other stations with data needed to decide

    def __init__(self, stations):

        # 1. Store the stations by their number
        self.stations = {station.station_number: station for station in stations}
        if len(self.stations) < len(stations):
            raise ValueError("There are two stations with the same number")
        if len(stations) <= self.MIN_NEIGHBORS:
            raise ValueError(f"City needs at least {self.MIN_NEIGHBORS + 1} stations to compare them")

        # 2. Put all the stations on the same clock
        self.datetime = pd.date_range(
            min(station.df['datetime'].min() for station in stations),
            max(station.df['datetime'].max() for station in stations), freq='h', name='datetime'
        )
        self.distances = self._distances()
        self._tables = {}  # columns already put side by side, since every check uses them

        # 3. Check the flags of the stations
        self.found_jumps = {}  # jumps that are only visible with the other stations
        self.decisions = pd.DataFrame(columns=self.CHECK_COLUMNS)
        self._station_facts()
        self._level_check()
        self._rain_check()
        self._spike_check()
        self._stuck_check()
        self._particle_check()
        self._baseline_check()
        self._outage_check()
        self._wind_direction_check()
        self._drift_check()
        self.decisions = self.decisions.sort_values(['station', 'check', 'start'], ignore_index=True)

        # 4. Apply the decisions to a copy of each station
        self.clean = {number: self._clean_station(number) for number in self.stations}


    # This method loads every station of a folder made by data_retrieval.py, where each station has its
    # own folder with its number, e.g. San_Pedro_(148)
    # The years before 2021 have many sensors that were failing, so they are left out by default
    @classmethod
    def from_folder(cls, folder, first_year=2021, last_year=None):
        stations = []
        for path in sorted(Path(folder).iterdir()):
            number = re.search(r'\((\d+)\)$', path.name)
            if not path.is_dir() or not number or int(number.group(1)) not in STATIONS:
                continue
            files = [file for file in sorted(path.glob('*.csv'))
                     if first_year <= int(file.stem[-4:]) <= (last_year or 9999)]
            if files:
                number = int(number.group(1))
                stations.append(Station(files, number, *STATIONS[number][1:]))
        return cls(stations)


    # ————————————————————————————— HELPER METHODS —————————————————————————————————————————————————

    # This method puts a column of every station side by side (hours x stations)
    def table(self, column, clean=False):
        if (column, clean) not in self._tables:
            stations = self.clean if clean else self.stations
            self._tables[column, clean] = pd.DataFrame({
                number: station.df.set_index('datetime')[column].astype(float)
                for number, station in stations.items()
            }).reindex(self.datetime)
        return self._tables[column, clean].copy()


    # This method counts the decisions of each check
    def summary(self):
        return self.decisions.groupby(['check', 'decision']).size().unstack(fill_value=0)


    # This helper adds rows to decisions
    def _decide(self, rows):
        if len(rows) > 0:
            rows = pd.DataFrame(rows, columns=self.CHECK_COLUMNS)
            self.decisions = rows if self.decisions.empty else pd.concat([self.decisions, rows], ignore_index=True)


    # This helper gets the distance between the stations in km (haversine formula)
    def _distances(self):
        EARTH_RADIUS = 6371  # km
        lat = np.radians([station.lat for station in self.stations.values()])
        lon = np.radians([station.lon for station in self.stations.values()])
        half = (np.sin((lat[:, None] - lat) / 2) ** 2
                + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2)
        return pd.DataFrame(2 * EARTH_RADIUS * np.arcsin(np.sqrt(half)),
                            index=list(self.stations), columns=list(self.stations))


    # This helper compares each station with the median of the others in the same rows. The median
    # is not affected if one of the others is wrong
    # Temperature, humidity, pressure, and the baselines already in logarithms are compared with
    # a subtraction. With ratio=True it returns the logarithm of the division
    def _against_others(self, table, ratio=False):
        if ratio:
            table = np.log(table.where(table > 0))
        result = pd.DataFrame(index=table.index, columns=table.columns, dtype=float)
        for number in table:
            others = table.drop(columns=number)
            enough = others.notna().sum(axis=1) >= self.MIN_NEIGHBORS
            result[number] = table[number] - others.median(axis=1).where(enough)
        return result


    # This helper gets the percentile of the stations in each hour, without the missing ones. It gives
    # the same as quantile(axis=1) of pandas, which takes minutes with this many hours
    @staticmethod
    def _hourly_percentile(table, part):
        values = np.sort(table.to_numpy(dtype=float), axis=1)  # the missing values go last
        position = (table.notna().sum(axis=1).to_numpy() - 1).clip(0) * part
        below = np.floor(position).astype(int)
        above = np.ceil(position).astype(int)
        hours = np.arange(len(values))
        lower, upper = values[hours, below], values[hours, above]
        return pd.Series(lower + (upper - lower) * (position - below), index=table.index)


    # This helper gets the pollutants of the clean stations (stations x pollutants tables), and leaves
    # blank the values that are still flagged as not sure
    def _clean_pollutant(self, pollutant):
        values = self.table(pollutant, clean=True)
        for number, station in self.clean.items():
            spikes = station.spikes.loc[station.spikes['variable'] == pollutant, 'datetime']
            values.loc[spikes, number] = np.nan
            for stuck in station.stuck_sensors[station.stuck_sensors['variable'] == pollutant].itertuples():
                values.loc[stuck.start:stuck.end, number] = np.nan
        return values


    # ————————————————————————————— CLEANING METHODS ———————————————————————————————————————————————

    # This method checks the altitude of each station with its barometer: pressure drops around 1
    # mmHg for every 12 m. It compares each station with the median of all of them
    # Important to note that a difference can be a wrong altitude or a barometer that reads high or
    # low, so check it on a map (an elevation model) before changing the altitude
    def _station_facts(self):
        METERS_PER_MMHG = 12
        pressure = self.table('presion_barometrica')
        difference = pressure.sub(pressure.median(axis=1), axis=0).median()
        altitude = pd.Series({number: station.alt for number, station in self.stations.items()}, dtype=float)
        from_pressure = -difference * METERS_PER_MMHG
        shift = (altitude - from_pressure).median()  # puts both on the same zero

        self.facts = pd.DataFrame({
            'lat': [station.lat for station in self.stations.values()],
            'lon': [station.lon for station in self.stations.values()],
            'altitude': altitude,
            'altitude_from_pressure': from_pressure + shift,
            'nearest_station': self.distances.where(self.distances > 0).idxmin(),
            'nearest_km': self.distances.where(self.distances > 0).min(),
        }).rename_axis('station')


    # This method finds periods where a station measures at a different level than usual: wrong
    # units, a worn sensor, or a new calibration. It compares each station with the others in
    # each month, and then with its own usual difference, since each place is
    # different (e.g. San Pedro is higher than UANL, so it is always cooler)
    # Only the shared variables and the wind speed can be confirmed. For the other gases it can be
    # a real change of the sources around the station
    # The solar radiation is also used as a clock: the center of its day should always be at the
    # same hour
    def _level_check(self):
        MIN_HOURS = 15 * 24  # hours needed in a month
        LIMITS = {'temperatura': 2, 'humedad_relativa': 10, 'presion_barometrica': 2}  # °C, %, mmHg
        RATIO_LIMIT = 2      # times the usual level, for the rest
        # Limits where the values cannot be used, for the month that is furthest from the usual level
        ERRORS = {'temperatura': 5, 'humedad_relativa': 20, 'presion_barometrica': 30}
        ERROR_RATIO = 3      # times the usual level, for the rest
        CLOCK_LIMIT = 0.4    # hours

        rows = []
        month = self.datetime.to_period('M')
        columns = [c for c in Station.MEASUREMENT_COLUMNS if c not in ('precipitacion_pluvial', 'direccion_viento')]
        for column in columns + ['clock']:

            # 1. Get the level of each month. The mean is used for radiation and wind, since
            #    many of their hours are 0
            values = self.table('radiacion_solar' if column == 'clock' else column)
            if column == 'velocidad_viento':
                values = values.mask(self.table('is_calm') == 1, 0)
            enough = values.groupby(month).count() >= MIN_HOURS
            if column == 'clock':
                level = values.mul(self.datetime.hour, axis=0).groupby(month).sum() / values.groupby(month).sum()
            elif column in ('radiacion_solar', 'velocidad_viento'):
                level = values.groupby(month).mean()
            elif column in LIMITS:
                level = values.groupby(month).median()
            else:
                level = values.groupby(month).median()

            # 2. Compare it with the others, and with the usual difference of the station
            is_ratio = column not in LIMITS and column != 'clock'
            difference = self._against_others(level.where(enough), ratio=is_ratio)
            change = difference - difference.median()
            limit = CLOCK_LIMIT if column == 'clock' else LIMITS.get(column, np.log(RATIO_LIMIT))

            # 3. Save the months that are far from usual, joining the ones in a row
            for number in change:
                far = change[number].abs() > limit
                side = np.sign(change[number]).where(far, 0)  # above or below its usual level
                run = (side != side.shift()).cumsum()
                for _, months in change.loc[far, number].groupby(run[far]):
                    typical = months.median()
                    variable = 'radiacion_solar' if column == 'clock' else column
                    can_confirm = column in self.SHARED_COLUMNS + ['velocidad_viento']
                    furthest = months.iloc[months.abs().argmax()]
                    useless = column != 'clock' and abs(furthest) > ERRORS.get(column, np.log(ERROR_RATIO))
                    if column == 'clock':
                        size = f'the center of the day moved {typical:+.1f} hours'
                    elif is_ratio:
                        size = (f'{np.exp(typical):.2f} times its usual level compared with the others '
                                f'(up to {np.exp(furthest):.2f})')
                    else:
                        size = (f'{typical:+.1f} from its usual level compared with the others '
                                f'(up to {furthest:+.1f})')
                    rows.append([
                        number, 'level', variable, months.index[0].start_time,
                        months.index[-1].end_time.floor('h'),
                        'confirmed' if can_confirm else 'not sure',
                        'blank' if can_confirm and useless else 'none', size
                    ])
        self._decide(rows)


    # This method finds rain gauges that do not work: they report 0 for a whole quarter of the year
    # while it rained in the others
    # Important to note that the amounts of rain are not compared. They are very different between
    # the stations, so use rain only to know if it rained
    def _rain_check(self):
        MIN_WET_HOURS = 10  # hours with rain in the typical station
        rain = self.table('precipitacion_pluvial')
        quarter = self.datetime.to_period('Q')
        wet = (rain > 0).groupby(quarter).sum().where(rain.groupby(quarter).count() > 0)

        rows = []
        for number in wet:
            others = wet.drop(columns=number)
            rained = (others.median(axis=1) >= MIN_WET_HOURS) & (others.notna().sum(axis=1) >= self.MIN_NEIGHBORS)
            dry = (wet[number] == 0) & rained
            run = (dry != dry.shift()).cumsum()
            for _, quarters in others.median(axis=1)[dry].groupby(run[dry]):
                rows.append([
                    number, 'rain', 'precipitacion_pluvial', quarters.index[0].start_time,
                    quarters.index[-1].end_time.floor('h'), 'confirmed', 'blank',
                    f'always 0, but it rained {quarters.sum():.0f} hours in the typical station'
                ])
        self._decide(rows)


    # This method checks each spike with the same hour (and the ones next to it) of the others
    #   - If 2 or more stations also jumped in the same direction, it really happened
    #   - If none did, it depends on the variable: temperature, humidity, and pressure cannot
    #     jump in only one place, but a fire or a truck next to the station is real pollution
    # Important to note that wind speed stays as not sure, since gusts are local
    def _spike_check(self):
        NORMAL_PEAK = 1  # severity of a peak larger than 95% of the peaks of that station
        CITY_WIDE = ['temperatura', 'humedad_relativa', 'presion_barometrica']
        both_ways = CITY_WIDE + ['velocidad_viento']

        rows = []
        for column in both_ways + Station.POLLUTANT_COLUMNS:
            # 1. Get the largest jump of every station in each hour and the ones next to it
            values = self.table(column)
            severity = {number: Station._spike_severity(values[number], column in both_ways) for number in values}
            directions = [
                pd.DataFrame({number: severity[number][k] for number in values})
                for k in range(2 if column in both_ways else 1)
            ]
            near = [direction.rolling(3, center=True, min_periods=1).max() for direction in directions]

            # 2. Count the stations that jumped with each spike
            for number, station in self.stations.items():
                spikes = station.spikes[station.spikes['variable'] == column]
                for hour in spikes['datetime']:
                    size = [direction.at[hour, number] for direction in directions]
                    others = near[int(np.nanargmax(size))].loc[hour].drop(number).dropna()
                    jumped = (others > NORMAL_PEAK).sum()
                    if jumped >= 2:
                        decision = 'rejected'
                    elif jumped == 0 and len(others) >= self.MIN_NEIGHBORS and column in CITY_WIDE:
                        decision = 'confirmed'
                    else:
                        decision = 'not sure'
                    rows.append([number, 'spike', column, hour, hour, decision,
                                 'blank' if decision == 'confirmed' else 'none',
                                 f'{jumped} of {len(others)} stations also jumped'])
        self._decide(rows)


    # This method checks each stuck sensor with how much the other stations changed in those hours,
    # compared with how much they usually change in the same number of hours
    # The same value for a whole day is always wrong, unless the others did not change either
    def _stuck_check(self):
        USUAL = 0.2    # the others changed more than in 20% of the record: the air was not steady
        STEADY = 0.05  # the others changed less than in 95% of the record: the air was steady
        LONG = 24      # hours, the air is never so steady for a whole day

        rows = []
        for number, station in self.stations.items():
            for stuck in station.stuck_sensors.itertuples():
                values = self.table(stuck.variable).drop(columns=number)
                position = []
                for other in values:
                    window = values[other].rolling(stuck.hours, min_periods=int(np.ceil(stuck.hours * 0.75)))
                    spread = (window.max() - window.min())
                    if not np.isnan(spread[stuck.end]):
                        position.append((spread < spread[stuck.end]).sum() / spread.notna().sum())
                typical = np.median(position) if len(position) > 0 else np.nan
                is_long = stuck.hours >= LONG and len(position) > 0
                if is_long:
                    decision = 'confirmed' if typical > STEADY else 'not sure'
                elif len(position) < self.MIN_NEIGHBORS or STEADY < typical < USUAL:
                    decision = 'not sure'
                else:
                    decision = 'confirmed' if typical >= USUAL else 'rejected'
                reason = (f'the others changed more than in {typical * 100:.0f}% of the record'
                          if len(position) > 0 else 'no other station had data')
                rows.append([number, 'stuck', stuck.variable, stuck.start, stuck.end, decision,
                             'blank' if decision == 'confirmed' else 'none', reason])
        self._decide(rows)


    # This method decides which value is wrong when PM2.5 is higher than PM10. Each one is compared
    # with its usual value of the month, and that with what happened in the other stations. The
    # one that is furthest from them is wrong, if the difference is clear
    def _particle_check(self):
        CLEAR = np.log(1.5)  # one has to be at least 1.5 times further than the other

        # 1. Get how far each station is from its own month, and how far it is from the others
        distance = {}
        for column in ['particulas_PM10', 'particulas_PM25']:
            values = np.log(self.table(column) + 1)
            month = values.rolling(30 * 24, center=True, min_periods=5 * 24).median()
            distance[column] = self._against_others(values - month).abs()

        # 2. Compare both values in every conflict
        rows = []
        for number, station in self.stations.items():
            for hour in station.particle_conflicts['datetime']:
                pm10, pm25 = distance['particulas_PM10'].at[hour, number], distance['particulas_PM25'].at[hour, number]
                clear = abs(pm10 - pm25) > CLEAR  # False if one is missing
                rows.append([
                    number, 'particles',
                    ('particulas_PM10' if pm10 > pm25 else 'particulas_PM25') if clear else 'particulas',
                    hour, hour, 'confirmed' if clear else 'not sure', 'blank' if clear else 'none',
                    f'PM10 is {np.exp(pm10):.1f} times away from the others and PM2.5 {np.exp(pm25):.1f}'
                ])
        self._decide(rows)


    # This method checks each baseline jump with the change of the other stations in the same days
    #   - If the others changed at least half as much in the same direction, it was the city
    #   - If the others did not change and the jump stays after subtracting them, it was the sensor
    # It also looks for the jumps that a station cannot see alone, in the difference between its
    # daily median and the others. In a test where a sensor started to read double, it found 35 of
    # 36 (11 with the baseline of the station alone), and it has less false ones
    #   - If the low values of the day changed too, it was the sensor, since it multiplies all the hours
    #   - If only the high ones changed, it can be a new source, so it is not sure
    # Nothing is blanked, since the values are good except for their level. The weather model
    # already learns the level of each period, and the jumps of the city are not given to it
    # Important to note that a new source next to the station can look like a jump of the sensor
    def _baseline_check(self):
        WINDOW = 15        # days compared on each side, same as Station
        MIN_DAYS = 8       # days with data needed on each side
        SEVERITY = 4       # times the normal day-to-day change, same as Station
        CITY_PART = 0.5    # part of the change that the others need to have
        SENSOR_PART = 0.25
        LONG_WINDOW = 30   # days compared on each side with the others
        CLEAR = 2.5        # times the normal day-to-day change of the difference with the others
        MIN_CHANGE = np.log(1.25)  # smaller jumps are not important

        # This helper gets the change between both sides and its severity
        def jump(values):
            before, after = values.iloc[:WINDOW], values.iloc[WINDOW:]
            if min(before.count(), after.count()) < MIN_DAYS:
                return np.nan, np.nan
            change = after.median() - before.median()
            normal = 1.4826 * pd.concat([before - before.median(), after - after.median()]).abs().median()
            return change, abs(change) / normal if normal > 0 else np.nan

        rows = []
        for column in Station.POLLUTANT_COLUMNS:
            # 1. Get the baseline of each day (10th percentile) in logarithm, since each station
            #    has its own level. The small amount added keeps the values next to 0 from
            #    looking like large changes
            values = self.table(column)
            days = values.groupby(self.datetime.normalize())
            baseline = days.quantile(0.10).where(days.count() >= 12)
            baseline = np.log(baseline + 0.1 * values.median())
            difference = self._against_others(baseline)

            checked = {number: [] for number in self.stations}
            for number, station in self.stations.items():
                jumps = station.baseline_jumps
                for date in pd.to_datetime(jumps.loc[jumps['variable'] == column, 'date']):
                    days_around = pd.date_range(date - pd.Timedelta(days=WINDOW), periods=2 * WINDOW)
                    around = baseline.reindex(days_around)

                    # 2. Compare the change of the station with the typical change of the others
                    own, _ = jump(around[number])
                    checked[number].append(date)
                    others = pd.Series({other: jump(around[other])[0] for other in around if other != number}).dropna()
                    _, severity = jump(difference[number].reindex(days_around))
                    part = others.median() / own if own != 0 and len(others) > 0 else np.nan
                    if len(others) < self.MIN_NEIGHBORS or np.isnan(part):
                        decision = 'not sure'
                    elif part >= CITY_PART:
                        decision = 'rejected'
                    elif part < SENSOR_PART and severity > SEVERITY:
                        decision = 'confirmed'
                    else:
                        decision = 'not sure'
                    rows.append([number, 'baseline', column, date, date, decision, 'none',
                                 f'changed {np.exp(own):.2f} times, the others {np.exp(others.median()):.2f}'])

            # 3. Look for the jumps in the difference with the others
            middle = days.median().where(days.count() >= 12)
            middle = self._against_others(np.log(middle + 0.1 * values.median()))
            for number in self.stations:
                x = middle[number].to_numpy()
                severity, size = np.zeros(len(x)), np.zeros(len(x))
                if np.sum(~np.isnan(x)) >= LONG_WINDOW:
                    windows = np.lib.stride_tricks.sliding_window_view(x, 2 * LONG_WINDOW)
                    before, after = windows[:, :LONG_WINDOW], windows[:, LONG_WINDOW:]
                    enough = np.minimum((~np.isnan(before)).sum(axis=1), (~np.isnan(after)).sum(axis=1)) >= LONG_WINDOW / 2
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')  # windows without data
                        a, b = np.nanmedian(before, axis=1), np.nanmedian(after, axis=1)
                        normal = 1.4826 * np.nanmedian(
                            np.abs(np.hstack([before - a[:, None], after - b[:, None]])), axis=1)
                    change = np.where(enough & (normal > 0), b - a, 0)
                    size[LONG_WINDOW:LONG_WINDOW + len(a)] = change
                    severity[LONG_WINDOW:LONG_WINDOW + len(a)] = np.abs(change) / np.where(normal > 0, normal, 1)
                severity[np.abs(size) < MIN_CHANGE] = 0
                while severity.max() > CLEAR:
                    day = severity.argmax()
                    date = middle.index[day]
                    strength, severity[max(day - LONG_WINDOW, 0):day + LONG_WINDOW] = severity[day], 0
                    if any(abs(date - other) <= pd.Timedelta(days=LONG_WINDOW / 2) for other in checked[number]):
                        continue
                    low = difference[number].iloc[max(day - LONG_WINDOW, 0):day + LONG_WINDOW]
                    low = low[low.index >= date].median() - low[low.index < date].median()
                    decision = 'confirmed' if low / size[day] >= CITY_PART else 'not sure'
                    rows.append([number, 'baseline', column, date, date, decision, 'none',
                                 f'changed {np.exp(size[day]):.2f} times compared with the others'])
                    own = days.median()[number]
                    self.found_jumps.setdefault(number, []).append({
                        'date': date.date(), 'variable': column,  # same type as in Station
                        'before': own[own.index < date].tail(LONG_WINDOW).median(),
                        'after': own[own.index >= date].head(LONG_WINDOW).median(),
                        'ratio': np.exp(size[day]), 'severity': strength,
                    })
        self._decide(rows)


    # This method separates the outages of one station from the ones of the whole network (e.g. the
    # server that collects the data failed). There is nothing to correct, but if the network
    # fails, the other stations cannot fill the gap
    def _outage_check(self):
        out = self.table('is_outage')
        rows = []
        for number, station in self.stations.items():
            part = out.drop(columns=number).mean(axis=1)  # part of the others that is also out
            for outage in station.outages.itertuples():
                together = part[outage.start:outage.end].mean()
                rows.append([number, 'outage', 'all', outage.start, outage.end, 'confirmed', 'none',
                             'the whole network' if together >= 0.5 else 'only some stations'])
        self._decide(rows)


    # This method checks if the wind direction sensor was really turned, and corrects it
    # The stations that never jumped are the reference. The angle between two good sensors changes
    # with the season, but it is almost the same in the same month of every year. So for each
    # station:
    #   1. Get its angle with the references in each month
    #   2. Choose its reference year: the 12 months without jumps with a direction most similar to
    #      the references
    #   3. Compare each month with the same month of the reference year. If the difference lasts,
    #      the sensor was turned by that angle, and the direction is turned back
    # This also finds sensors that slip little by little, or turn without a clear jump
    #
    # Pitfalls:
    #   - Turns under MIN_TURN are left as they are, since good sensors also differ that much
    #   - If the sensor was always misaligned, the reference year is wrong too. To know the true
    #     direction it needs the terrain and a wind model, see correct_wind_direction in Station
    #   - A new building next to the sensor can also change the direction
    def _wind_direction_check(self):
        MIN_SPEED = 1.5      # m/s, light winds are mostly local
        MIN_HOURS = 60       # hours with wind needed in a month
        MIN_TURN = 25        # degrees, 99% of the changes between years of the good sensors in
                             # Monterrey are smaller than this
        MAX_ERROR = 30       # degrees, how much the references can disagree in a month
        MIN_MONTHS = 3       # months in a row needed to correct a turn without a jump

        # 1. Get the strong wind as unit vectors (complex numbers, so that multiplying one by the
        #    conjugate of the other gives the angle between them)
        direction = self.table('direccion_viento').where(self.table('velocidad_viento') > MIN_SPEED)
        vectors = np.exp(1j * np.radians(direction))
        references = [number for number, station in self.stations.items()
                      if len(station.wind_direction_jumps) == 0 and vectors[number].notna().any()]

        # This helper gets the typical angle of each row (one column per reference), and leaves
        # blank the rows with less than 2 references or where they disagree
        def typical(turns, max_error=MAX_ERROR):
            center = turns.mean(axis=1)
            error = np.degrees(np.sqrt((np.angle(turns.div(center, axis=0)) ** 2 * turns.notna()).sum(axis=1)
                                       / turns.notna().sum(axis=1)))
            angle = pd.Series(np.degrees(np.angle(center)), index=turns.index)
            return angle.where((turns.notna().sum(axis=1) >= 2) & (error <= max_error))

        rows = []
        self.wind_turns = {}
        month = self.datetime.to_period('M')
        for number, station in self.stations.items():
            # 2. Get the angle with each reference in each month. A month with a jump is divided in
            #    two, before and after it
            jumps = pd.DatetimeIndex(station.wind_direction_jumps['datetime'])
            period = np.searchsorted(jumps.to_numpy(), self.datetime.to_numpy(), side='right')
            angles = {}
            for other in references:
                if other != number:
                    pair = (vectors[number] * np.conj(vectors[other])).groupby([period, month])
                    mean = pair.mean().where(pair.count() >= MIN_HOURS)
                    angles[other] = mean / np.abs(mean)
            if len(angles) < 2:
                continue
            angles = pd.DataFrame(angles)
            angle = typical(angles, max_error=np.inf)  # the mountains make the references differ

            # 3. Choose the reference year
            best, reference = np.inf, None
            for p in range(period.max() + 1):
                months = angle[p]
                for first in range(len(months) - 11):
                    year = months.iloc[first:first + 12]
                    if year.count() >= 10 and year.abs().mean() < best:
                        best, reference = year.abs().mean(), angles.loc[p].iloc[first:first + 12]
            if reference is None:
                rows += [[number, 'wind direction', 'direccion_viento', hour, hour, 'not sure', 'none',
                          'no period has a whole year to compare the others'] for hour in jumps]
                continue
            reference.index = reference.index.month
            # A month without data uses the closest one. A reference without any data stays blank
            reference = pd.DataFrame({
                other: values.dropna().reindex(range(1, 13), method='nearest') if values.notna().any() else np.nan
                for other, values in reference.sort_index().items()
            }, index=range(1, 13))

            # 4. Compare each month with the same month of the reference year, and smooth it with the
            #    months next to it, without mixing the periods between jumps
            same_month = reference.loc[angles.index.get_level_values(1).month].to_numpy()
            turn = typical(angles / same_month)
            unit = np.exp(1j * np.radians(turn))
            smooth = []
            for p in range(period.max() + 1):
                part = unit[p]
                x = pd.Series(part.to_numpy().real).rolling(3, center=True, min_periods=1).mean()
                y = pd.Series(part.to_numpy().imag).rolling(3, center=True, min_periods=1).mean()
                smooth.append(pd.Series(np.degrees(np.arctan2(y, x))).ffill().bfill())
            smooth = pd.Series(np.concatenate(smooth), index=turn.index)

            # 5. Check each jump with the months before and after it
            for k, hour in enumerate(jumps):
                before, after = unit[k].dropna().tail(MIN_MONTHS), unit[k + 1].dropna().head(MIN_MONTHS)
                if min(len(before), len(after)) == 0:
                    decision, reason = 'not sure', 'not enough wind data around it'
                else:
                    change = np.degrees(np.angle(after.mean() / before.mean()))
                    decision = 'confirmed' if abs(change) >= MIN_TURN else 'rejected'
                    reason = f'turned {change:+.0f} degrees compared with the other stations'
                rows.append([number, 'wind direction', 'direccion_viento', hour, hour, decision, 'none', reason])

            # 6. Turn back the periods that are far from the reference year
            side = np.sign(smooth).where(smooth.abs() >= MIN_TURN, 0)
            run = (side != side.shift()).cumsum()
            correction = smooth.where((side != 0) & (run.map(run.value_counts()) >= MIN_MONTHS), 0)
            if (correction != 0).any():
                by_hour = correction.reindex(pd.MultiIndex.from_arrays([period, month])).to_numpy()
                self.wind_turns[number] = pd.Series(by_hour, index=self.datetime)
                turned = by_hour != 0
                hour_run = pd.Series(turned).ne(pd.Series(turned).shift()).cumsum().to_numpy()
                for k in np.unique(hour_run[turned]):
                    hours, values = self.datetime[hour_run == k], by_hour[hour_run == k]
                    rows.append([
                        number, 'wind turned', 'direccion_viento', hours[0], hours[-1], 'confirmed', 'turn',
                        f'between {values.min():+.0f} and {values.max():+.0f} degrees from its reference year'
                    ])
        self._decide(rows)


    # This method finds slow drifts: a station that moves away from the others little by little. It
    # compares each month with the same month of other years, so the seasons do not matter
    # (seasonal Theil-Sen slope, the median of all the changes per year)
    # Important to note that it can also be a real change around the station, so they are always
    # left as not sure
    def _drift_check(self):
        MIN_YEARS = 3     # years of data needed
        MIN_DAYS = 15     # days with data needed in a month
        RATIO_LIMIT = np.log(1.1)  # 10% per year
        LIMITS = {'temperatura': 0.5, 'humedad_relativa': 3, 'presion_barometrica': 0.5}  # per year
        AGREEMENT = 0.8   # part of the changes that need to have the same direction

        rows, slopes = [], []
        month = self.datetime.to_period('M')
        blank = self.decisions[(self.decisions['action'] == 'blank') | (self.decisions['check'] == 'level')]
        columns = [c for c in Station.LINEAR_METEOROLOGICAL_COLUMNS if c != 'precipitacion_pluvial']
        for column in columns + Station.POLLUTANT_COLUMNS:
            # 1. Get the level of each month, without the values that were already confirmed as wrong
            #    or the periods with a different level, since those are sudden changes
            values = self.table(column)
            for wrong in blank[blank['variable'] == column].itertuples():
                values.loc[wrong.start:wrong.end, wrong.station] = np.nan
            enough = values.groupby(month).count() >= MIN_DAYS * 24
            level = values.groupby(month).mean() if column == 'radiacion_solar' else values.groupby(month).median()
            difference = self._against_others(level.where(enough), ratio=column not in LIMITS)

            for number in difference:
                # 2. Get the change per year between every pair of the same month
                series = difference[number].dropna()
                changes = []
                for _, same_month in series.groupby(series.index.month):
                    for (a, x), (b, y) in itertools.combinations(same_month.items(), 2):
                        changes.append((y - x) / (b.year - a.year))
                if len(series) < MIN_YEARS * 12 or len(changes) == 0:
                    continue
                slope = np.median(changes)
                agreement = np.mean(np.sign(changes) == np.sign(slope))
                is_drift = abs(slope) > LIMITS.get(column, RATIO_LIMIT) and agreement >= AGREEMENT

                # 3. Save it
                slopes.append({
                    'station': number, 'variable': column,
                    'per_year': slope if column in LIMITS else (np.exp(slope) - 1) * 100,
                    'unit': {'temperatura': '°C', 'humedad_relativa': '%', 'presion_barometrica': 'mmHg'}.get(column, '% of its level'),
                    'agreement': agreement, 'is_drift': is_drift,
                })
                if is_drift:
                    rows.append([number, 'drift', column, series.index[0].start_time,
                                 series.index[-1].end_time.floor('h'), 'not sure', 'none',
                                 f"{slopes[-1]['per_year']:+.1f} {slopes[-1]['unit']} per year compared with the others"])
        self.drifts = pd.DataFrame(slopes)
        self._decide(rows)


    # This method makes a copy of a station with the decisions applied:
    #   - The confirmed errors are NaN, and the turned wind directions are corrected
    #   - The flags that were rejected are removed, so the analyses use those values
    #   - The ones that are not sure stay flagged
    def _clean_station(self, number):
        station = copy.copy(self.stations[number])
        station.df = station.df.copy()
        df = station.df
        decisions = self.decisions[self.decisions['station'] == number]

        # 1. Blank the confirmed errors
        for wrong in decisions[decisions['action'] == 'blank'].itertuples():
            df.loc[df['datetime'].between(wrong.start, wrong.end), wrong.variable] = np.nan

        # 2. Turn the wind direction back, and look for jumps again, so that the periods that are
        #    still different are not mixed
        if number in self.wind_turns:
            turn = self.wind_turns[number].reindex(df['datetime']).to_numpy()
            df['direccion_viento'] = (df['direccion_viento'] - turn) % 360
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                station._wind_direction_check()

        #    The jumps that were only weather do not separate periods
        weather = decisions[(decisions['check'] == 'wind direction') & (decisions['decision'] == 'rejected')]['start']
        jumps = station.wind_direction_jumps
        is_weather = [any(abs(hour - other) <= pd.Timedelta(days=3) for other in weather) for hour in jumps['datetime']]
        station.wind_direction_jumps = jumps[~np.array(is_weather, dtype=bool)].reset_index(drop=True)
        df['wind_direction_period'] = np.searchsorted(
            station.wind_direction_jumps['datetime'].to_numpy(), df['datetime'].to_numpy(), side='right'
        )
        df.loc[df['velocidad_viento'].isna() & ~self.stations[number].df['velocidad_viento'].isna(), 'is_calm'] = False

        # 3. Keep only the flags that are still in doubt
        def in_doubt(table, check, time):
            kept = decisions[(decisions['check'] == check) & (decisions['decision'] == 'not sure')]
            pairs = set(zip(kept['variable'], kept['start']))
            keep = [pair in pairs for pair in zip(table['variable'], pd.to_datetime(table[time]))]
            return table[np.array(keep, dtype=bool)].reset_index(drop=True)

        station.spikes = in_doubt(station.spikes, 'spike', 'datetime')
        df['is_spike'] = df['datetime'].isin(station.spikes['datetime'])
        station.stuck_sensors = in_doubt(station.stuck_sensors, 'stuck', 'start')
        df['is_stuck'] = False
        for stuck in station.stuck_sensors.itertuples():
            df.loc[df['datetime'].between(stuck.start, stuck.end), 'is_stuck'] = True
        df['is_particle_conflict'] = df['particulas_PM25'] > df['particulas_PM10']
        station.particle_conflicts = station.particle_conflicts[
            station.particle_conflicts['datetime'].isin(df.loc[df['is_particle_conflict'], 'datetime'])
        ].reset_index(drop=True)

        # 4. The jumps of the whole city are not a problem of the sensor
        rejected = decisions[(decisions['check'] == 'baseline') & (decisions['decision'] == 'rejected')]
        pairs = set(zip(rejected['variable'], rejected['start']))
        jumps = station.baseline_jumps
        keep = [pair not in pairs for pair in zip(jumps['variable'], pd.to_datetime(jumps['date']))]
        jumps = jumps[np.array(keep, dtype=bool)].reset_index(drop=True)

        # 5. Add the jumps that were only visible with the other stations
        found = pd.DataFrame(self.found_jumps.get(number, []), columns=jumps.columns)
        if len(found) > 0:
            jumps = found if jumps.empty else pd.concat([jumps, found], ignore_index=True)
            jumps = jumps.sort_values(['date', 'variable'], ignore_index=True)
        station.baseline_jumps = jumps
        return station


    # ————————————————————————————— ANALYSIS METHODS ———————————————————————————————————————————————

    # This method fills the gaps of each clean station with what the others measured in those hours: the
    # median of the others, moved to the level of the station before and after the gap. In a test
    # with hidden values, the error in gaps of 3 hours was around a third smaller than with a
    # straight line for ozone, and half for temperature. NO and NOx improve less, they are local
    # Gaps of up to 2 hours use the average with the straight line, which was the best there
    # It returns the filled data and which values were filled, for each station
    #
    # Pitfalls:
    #   - Filled values are estimates, do not count them as measurements in significance tests
    #   - They look like the others, so do not use them to compare the stations
    #   - Precipitation and wind direction are left out
    def fill_gaps(self, columns=None, max_hours=24):
        SHORT = 2  # hours

        first = next(iter(self.clean.values()))
        allowed = [c for c in first.LINEAR_METEOROLOGICAL_COLUMNS + first.POLLUTANT_COLUMNS
                   if c not in ('precipitacion_pluvial', 'velocidad_viento')]
        columns = allowed if columns is None else first.validate_lower(columns)
        not_allowed = [c for c in columns if c not in allowed]
        if not_allowed:
            raise ValueError(f"Gaps cannot be filled for: {not_allowed}")

        data = {number: pd.DataFrame(index=self.datetime, columns=columns, dtype=float) for number in self.clean}
        filled = {number: pd.DataFrame(False, index=self.datetime, columns=columns) for number in self.clean}
        for column in columns:
            values = self.table(column, clean=True)
            difference = self._against_others(values.where(values.notna()))
            for number in values:
                own = values[number]
                others = values.drop(columns=number)
                others = others.median(axis=1).where(others.notna().sum(axis=1) >= self.MIN_NEIGHBORS)

                # 1. Find the gaps that are short enough
                missing = own.isna()
                hours = missing.groupby((missing != missing.shift()).cumsum()).transform('size')

                # 2. Move the others to the level of the station, and use the line in very short gaps
                estimate = others + difference[number].interpolate(limit_area='inside')
                line = own.interpolate(limit_area='inside')
                estimate = estimate.where(hours > SHORT, (estimate + line) / 2).clip(lower=0 if own.min() >= 0 else None)
                found = missing & (hours <= max_hours) & estimate.notna()
                data[number][column] = own.where(~found, estimate)
                filled[number][column] = found
        return {number: {'Data': data[number], 'Filled': filled[number]} for number in self.clean}


    # This method calculates means that are not biased by when the data is missing, like
    # balanced_mean of Station, but it also corrects the sensors that fail more when the air is
    # clean or dirty. The other stations were measuring in those hours, so they tell how it was
    #   1. What is expected in each hour: the median of the others, times how much more or less the
    #      station usually measures in the month around
    #   2. The hours without data use what was expected, plus the usual error at that hour of the day
    # In a test where the sensors failed more with clean air, the error of the mean was 1 to 4%, and 5
    # to 10% with the one of Station
    # It returns the mean of what was measured, the balanced mean, and the part that was measured
    #
    # Pitfalls:
    #   - If all the stations fail together there is nothing to compare with, those hours are left out
    #   - If a station is different from its usual level exactly when it fails, it cannot know
    def balanced_mean(self, columns=Station.POLLUTANT_COLUMNS, groupby=None):
        MIN_COVERAGE = 0.75  # part of the time that needs a value or an estimate

        first = next(iter(self.clean.values()))
        columns = first.validate_lower(columns)
        not_allowed = [c for c in columns if c not in first.POLLUTANT_COLUMNS]
        if not_allowed:
            raise ValueError(f"It only works with pollutants, not with: {not_allowed}")
        keys = {'year': self.datetime.year, 'month': self.datetime.month, 'time': self.datetime.hour}
        if groupby is not None and groupby not in keys:
            raise ValueError(f"groupby must be one of {list(keys)}")
        group = keys[groupby] if groupby is not None else np.full(len(self.datetime), 'all')

        result = {name: {} for name in ['Mean', 'Balanced Mean', 'Measured']}
        for column in columns:
            values = self.table(column, clean=True)
            complete = pd.DataFrame(index=values.index, columns=values.columns, dtype=float)
            for number in values:
                own = values[number]
                others = values.drop(columns=number)
                others = others.median(axis=1).where(others.notna().sum(axis=1) >= self.MIN_NEIGHBORS)
                usual = (own / others.where(others > 0)).rolling(30 * 24, center=True, min_periods=5 * 24).median()
                usual = usual.interpolate(limit_direction='both')
                expected = others * usual
                error = (own - expected).groupby([self.datetime.to_period('M'), self.datetime.hour]).transform('mean')
                estimate = (expected + error.fillna((own - expected).mean())).clip(lower=0)
                complete[number] = own.where(own.notna(), estimate)
            groups = values.groupby(group)
            result['Mean'][column] = groups.mean()
            result['Measured'][column] = groups.count().div(groups.size(), axis=0)
            coverage = complete.groupby(group).count().div(groups.size(), axis=0)
            result['Balanced Mean'][column] = complete.groupby(group).mean().where(coverage >= MIN_COVERAGE)
        return {name: pd.concat(tables, axis=1) for name, tables in result.items()}


    # This method separates the pollution of each hour in two parts:
    #   - Regional: what all the stations have at the same time. It comes from the whole city, or
    #     from outside of it
    #   - Local: what each station has above the regional part. It comes from what is near it
    # The regional part is the 25th percentile of the stations in each hour (the level that almost
    # all of them reach). The lowest station is not used, since it can be low only because of the
    # error of its sensor.
    # Ozone works the other way around: fresh NO from the traffic destroys it, so the regional
    # part is the 75th percentile, and the local part is usually negative (ozone that was lost)
    #
    # It returns:
    #   - Levels: mean regional part, mean local part of each station, and its confidence interval
    #   - Regional Share: percentage of the mean of each station that is regional
    #   - Difference: local part of each station minus the average of all the stations, with its
    #     p-value corrected for the number of comparisons
    #   - By Year: local part of each year. A place that is really more polluted should be above the
    #     others every year, a sensor problem comes and goes
    #   - Shared Variation: how much of the ups and downs of each station (R squared) also happen in
    #     the median of the others. It is done with the values, and after removing the daily and
    #     seasonal cycles. It does not depend on the level of the sensors
    #   - The confidence intervals and p-values use the largest of two errors: the one of the days
    #     sampled (bootstrap), and how much it changes between years. The second one includes the
    #     changes in the level of the sensors, which the first one cannot see
    #   - Without One: mean regional part if each station is left out. It should not change much
    #   - Profile: both parts by hour of the day, or by any other groupby
    #   - Regional and Local: both parts in every hour. Local can be passed as data to the analyses
    #     of each clean station, e.g. to find from where the local pollution comes:
    #     city.clean[148].pollution_rose(data=result['Local'][148])
    #
    # Pitfalls:
    #   - All the stations are inside the city, so the regional part also has the pollution that
    #     the city makes and mixes. Separating it needs a station outside of the city
    #   - A plume that covers most of the stations counts as regional, and a source that is next to
    #     every station (e.g. traffic) has a part that counts as regional
    #   - An error in the level of a sensor looks like local pollution. Do not use the levels of CO,
    #     its sensors change their level every few months. Its Shared Variation is fine
    #   - The regional part is always near the lower stations, so the local part is almost always
    #     positive. Use Difference to compare the stations, not if Local is above 0
    def regional_local(self, pollutants=Station.POLLUTANT_COLUMNS, groupby='time', alpha=0.05,
                       block_days=None, n_boot=1000, seed=0):
        REGIONAL = 0.25      # percentile of the stations used as the regional part
        MIN_STATIONS = 5     # stations with data needed in an hour
        MIN_YEAR = 90 * 24   # hours with data to use a year alone
        DESTROYED = ['ozono']  # pollutants that are lower near their sources

        # 1. Validate/lowercase the arguments
        first = next(iter(self.clean.values()))
        pollutants = first.validate_lower(pollutants)
        groupby = first.validate_lower(groupby)
        numbers = list(self.clean)
        min_stations = min(MIN_STATIONS, len(numbers))

        n_days = len(self.datetime) // 24
        year = self.datetime.year

        # 2. This helper gets the mean of each column in the data (first row) and in every replicate. It
        #    draws the same days for all the stations. They share the weather, so they are not
        #    independent, and drawing each one alone would give a wrong error to their differences
        def means(table, day_counts):
            valid = table.notna().to_numpy()
            sums = np.where(valid, table.to_numpy(), 0).reshape(n_days, 24, -1).sum(axis=1)
            hours = valid.reshape(n_days, 24, -1).sum(axis=1)
            with np.errstate(invalid='ignore', divide='ignore'):
                return (day_counts @ sums) / (day_counts @ hours)

        # This helper gets the error between years (NaN with less than 3) and the years used
        def year_error(table):
            by_year = table.groupby(year).mean()[table.groupby(year).count().min(axis=1) >= MIN_YEAR]
            if len(by_year) < 3:
                return np.full(table.shape[1], np.nan), np.inf
            return (by_year.std() / np.sqrt(len(by_year))).to_numpy(), len(by_year)

        calendar = pd.DataFrame({'datetime': self.datetime}, index=self.datetime)
        calendar['time'], calendar['month'] = self.datetime.time, self.datetime.month
        calendar['year'] = self.datetime.year
        calendar['season'] = [Station.get_astronomical_season(day) for day in self.datetime]

        anomalies = {number: station.anomalies(pollutants).set_index(station.df['datetime'])
                     for number, station in self.clean.items()}

        levels, by_year, without_one, profiles, p_values = [], {}, {}, {}, {}
        share, difference, shared, shared_anomalies = [
            pd.DataFrame(index=pd.Index(numbers, name='station'), columns=pollutants, dtype=float) for _ in range(4)
        ]
        regional_hours = pd.DataFrame(index=self.datetime, columns=pollutants, dtype=float)
        local_hours = {number: pd.DataFrame(index=self.datetime, columns=pollutants, dtype=float) for number in numbers}
        for pollutant in pollutants:
            # 3. Separate both parts, only in the hours with enough stations
            values = self._clean_pollutant(pollutant)
            values = values[values.notna().sum(axis=1) >= min_stations].reindex(self.datetime)
            if values.notna().sum().min() == 0:
                continue
            part = 1 - REGIONAL if pollutant in DESTROYED else REGIONAL
            regional = self._hourly_percentile(values, part)
            local = values.sub(regional, axis=0)
            regional_hours[pollutant] = regional
            for number in numbers:
                local_hours[number][pollutant] = local[number]

            # 4. Get the means and their confidence intervals
            both = pd.concat([regional.rename('regional'), local], axis=1)
            by_day = (both - both.mean()).to_numpy().reshape(n_days, 24, -1)
            by_day = np.nansum(by_day, axis=1)[:, 1:]
            day_counts, t_critical, t_df, _ = first._replicates(by_day, block_days, n_boot, seed, alpha)
            replicates = means(both, np.vstack([np.ones(n_days), day_counts]))
            between, n_years = year_error(both)
            margin = np.fmax(t_critical * replicates[1:].std(axis=0, ddof=1),
                             sp.stats.t.ppf(1 - alpha / 2, max(min(n_years, 1e6) - 1, 1)) * between)
            for k, name in enumerate(both.columns):
                levels.append([pollutant, name, replicates[0, k], replicates[0, k] - margin[k], replicates[0, k] + margin[k]])
            share[pollutant] = [100 * (1 - local[number].mean() / values[number].mean()) for number in numbers]

            # 5. Compare each station with the average of all of them
            above = replicates[:, 1:] - replicates[:, 1:].mean(axis=1, keepdims=True)
            difference[pollutant] = above[0]
            p_days = 2 * sp.stats.t.sf(np.abs(above[0]) / above[1:].std(axis=0, ddof=1), t_df)
            between, n_years = year_error(local.sub(local.mean(axis=1), axis=0))
            p_years = 2 * sp.stats.t.sf(np.abs(above[0]) / between, max(min(n_years, 1e6) - 1, 1))
            p_values[pollutant] = np.fmax(p_days, p_years)
            by_year[pollutant] = local.groupby(self.datetime.year).mean()

            # 6. Get how much of the variation is shared with the median of the others
            cycles = pd.DataFrame({
                number: anomalies[number][pollutant] for number in numbers
            }).reindex(self.datetime).where(values.notna())
            for number in numbers:
                shared.loc[number, pollutant] = values[number].corr(values.drop(columns=number).median(axis=1)) ** 2
                shared_anomalies.loc[number, pollutant] = cycles[number].corr(cycles.drop(columns=number).median(axis=1)) ** 2

            # 7. Repeat the regional part without each station, in the same hours
            without_one[pollutant] = {
                number: self._hourly_percentile(values.drop(columns=number), part).mean() for number in numbers
            }
            profiles[pollutant] = both.groupby([calendar[column] for column in groupby]).mean()

        # 8. Correct the p-values for the number of comparisons (Benjamini-Yekutieli), like in the
        #    correlations. It is valid even if the tests are related, and these share stations
        p_values = pd.DataFrame(p_values, index=difference.index).reindex(columns=pollutants)
        tested = p_values.notna().to_numpy()
        adjusted = np.full(p_values.shape, np.nan)
        adjusted[tested] = sp.stats.false_discovery_control(p_values.to_numpy()[tested], method='by')

        # 9. Put the local part in the same rows as the df of each station
        local_hours = {
            number: table.reindex(self.clean[number].df['datetime']).set_index(self.clean[number].df.index)
            for number, table in local_hours.items()
        }

        return {
            'Levels': pd.DataFrame(levels, columns=['pollutant', 'part', 'mean', 'CI Lower', 'CI Upper'])
                        .set_index(['pollutant', 'part']),
            'Regional Share': share,
            'Difference': difference,
            'Adjusted p-values': pd.DataFrame(adjusted, index=difference.index, columns=pollutants),
            'By Year': pd.concat(by_year, axis=1),
            'Shared Variation': shared,
            'Shared Variation (anomalies)': shared_anomalies,
            'Without One': pd.DataFrame(without_one),
            'Profile': pd.concat(profiles, axis=1),
            'Regional': regional_hours,
            'Local': local_hours,
        }


    # This helper gets the wind of the whole city in each hour as a complex number (the real part
    # points to North and the imaginary part to East, in m/s). It is the mean of the stations, and
    # like the sensors it points to where the air comes FROM
    def _city_wind(self, min_stations=3):
        speed = self.table('velocidad_viento', clean=True)
        vectors = speed * np.exp(1j * np.radians(self.table('direccion_viento', clean=True)))
        return vectors.mean(axis=1).where(vectors.notna().sum(axis=1) >= min_stations).to_numpy()


    # This helper leaves only the unexpected changes of a pollutant in a station. It starts from the
    # anomalies, removes the memory (what the 3 previous hours already told), and then what the
    # weather of the same station explains in the same hour and the one before. The result is the
    # position of each change among those of the same hour of the day (-0.5 to 0.5)
    def _unexpected_changes(self, anomalies, pollutant, weather):
        MIN_HOURS = 30 * 24  # a variable with less data is not used
        MEMORY = 3           # hours

        def changes(column):
            values = anomalies[column].reindex(self.datetime)
            values = (values - values.mean()) / values.std()
            # One hour was not enough for ozone: half of its flip was memory that was left
            before = pd.concat([values.shift(lag) for lag in range(1, MEMORY + 1)], axis=1).assign(constant=1.0)
            usable = before.notna().all(axis=1) & values.notna()
            if usable.sum() < MIN_HOURS:
                return pd.Series(np.nan, index=self.datetime)
            weights = np.linalg.lstsq(before[usable], values[usable], rcond=None)[0]
            return (values - before.to_numpy() @ weights).where(usable)

        result = changes(pollutant)
        weather = [column for column in weather if anomalies[column].notna().sum() >= MIN_HOURS]
        if weather:
            drivers = pd.DataFrame({column: changes(column) for column in weather})
            drivers = pd.concat([drivers, drivers.shift(1).add_suffix(' before')], axis=1).assign(constant=1.0)
            usable = drivers.notna().all(axis=1) & result.notna()
            if usable.sum() < MIN_HOURS:
                return pd.Series(np.nan, index=self.datetime)
            weights = np.linalg.lstsq(drivers[usable], result[usable], rcond=None)[0]
            result = (result - drivers.to_numpy() @ weights).where(usable)
        return result.groupby(self.datetime.hour).rank(pct=True) - 0.5


    # This helper gets, for every row of day_counts, how much the changes in x come before the ones
    # in y: mean correlation with x some hours before, minus the one with x some hours after.
    # Each hour has a weight. It also returns the correlations of each lag
    @staticmethod
    def _who_is_first(x, y, weights, lags, day_counts):
        correlations = np.empty((len(day_counts), len(lags)))
        for j, lag in enumerate(lags):
            moved = pd.Series(x).shift(lag).to_numpy()
            valid = ~(np.isnan(moved) | np.isnan(y))
            a, b, w = np.where(valid, moved, 0), np.where(valid, y, 0), np.where(valid, weights, 0)
            parts = np.stack([w, w * a, w * b, w * a * a, w * b * b, w * a * b])
            n, sa, sb, saa, sbb, sab = (day_counts @ parts.reshape(6, -1, 24).sum(axis=2).T).T
            with np.errstate(invalid='ignore', divide='ignore'):
                correlations[:, j] = (n * sab - sa * sb) / np.sqrt((n * saa - sa ** 2) * (n * sbb - sb ** 2))
        before = np.array(lags) > 0
        return correlations[:, before].mean(axis=1) - correlations[:, ~before].mean(axis=1), correlations


    # This method finds if the pollution travels between two stations with the wind. If it does, the
    # station that gets the wind first should also change first, and the order should flip when
    # the wind blows the other way. That flip is what is tested, because something that is always
    # first (e.g. rush hour starting earlier in one place) does not flip.
    #
    # Steps for each pair of stations A and B:
    #   - Get the unexpected changes of each station (see _unexpected_changes)
    #   - Take the hours when the wind blows from A to B, and the ones from B to A
    #   - Give both groups the same hours of the day and seasons. Important to note that without
    #     this there is a false flip: in Monterrey the wind turns with the hour of the day, and
    #     so does the order in which the stations change
    #   - See who changes first in each group, and subtract them (flip)
    # The flip is also measured with the wind of other years, where nothing can travel. It should
    # be close to 0, and the real one should be much larger.
    #
    # It returns:
    #   - Pairs: for each pollutant and pair, the distance, the matched hours of each group, who is first
    #     with each wind (A to B should be positive, B to A also), the flip with its confidence
    #     interval and p-values (corrected for all the pairs and pollutants), and if it travels
    #   - Summary: pairs that travel and mean flip of each pollutant, next to the wrong years
    #   - Lags: mean correlation between the station that gets the wind first and the other one. A
    #     positive lag means that the one that gets the wind first changed before
    #
    # Pitfalls:
    #   - It tells that changes travel, not how much pollution arrives or where it started
    #   - With hourly data, stations that are less than an hour apart (about 6 km with the usual
    #     wind) change in the same hour, so it may not be noticed
    #   - The wind of the city is the mean of the stations, but the mountains can bend it in between
    #   - It removes the weather measured at the stations, but other things can travel with the
    #     air too (e.g. a change in the height where the pollution mixes)
    #   - Not finding it does not mean that nothing travels, some pairs have few hours with one of
    #     the winds
    def travel(self, pollutants=Station.POLLUTANT_COLUMNS, remove_weather=True, alpha=0.05,
               block_days=None, n_boot=500, seed=0):
        WEATHER = ['temperatura', 'humedad_relativa', 'radiacion_solar', 'velocidad_viento']
        LAGS = [-3, -2, -1, 1, 2, 3]  # hours
        WIDTH = 45          # degrees, how far the wind can be from the line between the stations
        MIN_SPEED = 0.8     # m/s, slower winds do not carry the air to the other station
        MIN_HOURS = 200     # matched hours needed in each group, pairs with less are left blank
        WRONG_YEARS = 2     # how many years the wind is moved to get the false flips

        # 1. Validate/lowercase the arguments
        pollutants = next(iter(self.clean.values())).validate_lower(pollutants)
        weather = WEATHER if remove_weather else []

        # 2. Get what each pair needs
        first_station = next(iter(self.clean.values()))
        n_days = len(self.datetime) // 24
        observed = np.ones((1, n_days))
        groups = self.datetime.hour.to_numpy() * 4 + self.datetime.month.to_numpy() % 12 // 3

        # 3. Get the weights of each pair for both winds. In each hour of the day and season, the
        #    group with more hours counts less, so that both add up to the same
        def pair_weights(wind, a, b):
            first, second = self.clean[a], self.clean[b]
            north = second.lat - first.lat
            east = (second.lon - first.lon) * np.cos(np.radians(first.lat))
            along = -np.real(wind * np.exp(-1j * np.angle(north + 1j * east)))  # positive from A to B
            limit = np.maximum(np.abs(wind) * np.cos(np.radians(WIDTH)), MIN_SPEED)
            masks = [along >= limit, -along >= limit]
            counts = [np.bincount(groups[mask], minlength=96) for mask in masks]
            matched = np.minimum(*counts)
            weights = [np.where(mask, (matched / np.maximum(count, 1))[groups], 0) for mask, count in zip(masks, counts)]
            return weights, matched.sum()

        wind = self._city_wind()
        years = [0] + [k for k in range(1, WRONG_YEARS + 1) if k * 365 < n_days]
        pairs = list(itertools.combinations(self.clean, 2))
        weights = {(year, pair): pair_weights(np.roll(wind, year * 365 * 24), *pair) for year in years for pair in pairs}

        anomalies = {number: station.anomalies(list(dict.fromkeys(pollutants + weather))).set_index(station.df['datetime'])
                     for number, station in self.clean.items()}

        rows, wrong, lags = [], [], {}
        for pollutant in pollutants:
            changes = {number: self._unexpected_changes(anomalies[number], pollutant, weather).to_numpy()
                       for number in self.clean}
            by_lag = []
            for a, b in pairs:
                # 4. See who is first with each wind, and how much it flips
                (toward, back), hours = weights[0, (a, b)]
                row = {'pollutant': pollutant, 'A': a, 'B': b, 'km': self.distances.loc[a, b], 'hours': hours}
                rows.append(row)
                if hours < MIN_HOURS or np.isnan(changes[a]).all() or np.isnan(changes[b]).all():
                    continue
                # How much each day pushes the flip, to choose the length of the blocks
                push = np.zeros(n_days)
                for x, y, weight in ((changes[a], changes[b], toward), (changes[b], changes[a], back)):
                    for lag in LAGS:
                        product = np.nan_to_num(pd.Series(x).shift(lag).to_numpy() * y * weight)
                        push += np.sign(lag) * product.reshape(-1, 24).sum(axis=1)
                day_counts, t_critical, t_df, _ = first_station._replicates(push, block_days, n_boot, seed, alpha)
                day_counts = np.vstack([observed, day_counts])
                with_wind, lags_toward = self._who_is_first(changes[a], changes[b], toward, LAGS, day_counts)
                against, lags_back = self._who_is_first(changes[b], changes[a], back, LAGS, day_counts)
                flip = with_wind + against
                margin = t_critical * np.nanstd(flip[1:], ddof=1)
                row.update({
                    'A to B': with_wind[0], 'B to A': against[0], 'flip': flip[0],
                    'CI Lower': flip[0] - margin, 'CI Upper': flip[0] + margin,
                    'p-value': 2 * sp.stats.t.sf(abs(flip[0]) / np.nanstd(flip[1:], ddof=1), t_df),
                })
                by_lag.append((lags_toward[0] + lags_back[0]) / 2)

                # 5. Repeat it with the wind of other years
                for year in years[1:]:
                    (toward, back), hours = weights[year, (a, b)]
                    if hours >= MIN_HOURS:
                        false_flip = (self._who_is_first(changes[a], changes[b], toward, LAGS, observed)[0]
                                      + self._who_is_first(changes[b], changes[a], back, LAGS, observed)[0])
                        wrong.append({'pollutant': pollutant, 'flip': false_flip[0]})
            if by_lag:
                lags[pollutant] = np.mean(by_lag, axis=0)

        # 6. Correct the p-values for the number of comparisons (Benjamini-Yekutieli). The pairs share
        #    stations, so their tests are related
        columns = ['pollutant', 'A', 'B', 'km', 'hours', 'A to B', 'B to A', 'flip', 'CI Lower', 'CI Upper', 'p-value']
        table = pd.DataFrame(rows, columns=columns)
        tested = table['p-value'].notna()
        table['Adjusted p-value'] = np.nan
        if tested.any():
            table.loc[tested, 'Adjusted p-value'] = sp.stats.false_discovery_control(
                table.loc[tested, 'p-value'], method='by')
        table['travels'] = (table['Adjusted p-value'] < alpha) & (table['flip'] > 0)

        # 7. Summarize each pollutant
        by_pollutant = table[tested].groupby('pollutant')
        wrong = pd.DataFrame(wrong, columns=['pollutant', 'flip'])
        summary = pd.DataFrame({
            'pairs': by_pollutant.size(),
            'travels': by_pollutant['travels'].sum(),
            'mean flip': by_pollutant['flip'].mean(),
            'mean flip (wrong years)': wrong.groupby('pollutant')['flip'].mean(),
        }).reindex(pollutants)

        return {
            'Pairs': table,
            'Summary': summary,
            'Lags': pd.DataFrame(lags, index=pd.Index(LAGS, name='lag')),
        }
