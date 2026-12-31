import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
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

    def __init__(self, csv_path, station_number, lat, lon, alt):

        # 1. Store identity/geography as attributes
        self.station_number = station_number
        self.lat = lat
        self.lon = lon
        self.alt = alt

        # 2. Load raw data
        raw = pd.read_csv(csv_path)

        # 3. Cleaning Pipeline
        self.df = self._datetime_cleaning(raw)
        self._in_range()
        self._solar_processing()
        self._wind_processing()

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
    def validate_lower(self, entries):
        # Make sure that all capital letters are taken care off before checking for validity
        if isinstance(entries, str):
            entries = [self.PM_check(entries)]
        else:
            entries = [self.PM_check(entry) for entry in entries]

        # Make sure that the groupby column name(s) is in the data frame
        missing = [e for e in entries if e not in self.df.columns]
        if missing:
            raise ValueError(f"Unknown grouping column(s): {missing}")

        return entries


    # ———————————————————————— HELPER METHODS FINISH HERE ——————————————————————————————————————————



    # ———————————————————————— CLEANING METHODS BEGIN HERE —————————————————————————————————————————

    # This method ensures correct format, sort, and number of rows in datetime column
    # Creates a time and date column to add to the dataframe
    # Creates a season column to add to the dataframe
    def _datetime_cleaning(self, raw):
        # Ensure that the datetime column has datetime format
        raw['datetime'] = pd.to_datetime(raw['datetime'])

        # Ensure that the dataframe is sorted by datetime
        raw = raw.sort_values('datetime')

        # Get the first and last years for this dataset
        first_year = raw['datetime'].dt.year.iloc[0]
        last_year = raw['datetime'].dt.year.iloc[-1]

        # Create a complete hourly range covering every year in the dataset
        full_hours = pd.date_range(
            start=f'{first_year}-01-01 00:00:00',
            end=f'{last_year}-12-31 23:00:00',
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
            'radiacion_solar': (0, None),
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


    # This method grabs the sun elevation values from pvlib and adds them to the dataframe
    # It then uses the sun elevation values to find Sentinels values and clean these to NA
    # Important to note that pvlib assumes flat terrain
    def _solar_processing(self):

        # PART 1: Adding the sun elevation values

        # Mexico observed daylight saving time until 2022, so in those years one hour is
        # skipped in spring (shifted forward here) and one is repeated in fall (taken here
        # as standard time)
        times = pd.DatetimeIndex(self.df['datetime']).tz_localize(
            'America/Monterrey',
            nonexistent='shift_forward',
            ambiguous=np.zeros(len(self.df), dtype=bool),
        )
        solpos = pvlib.solarposition.get_solarposition(
            times, latitude=self.lat, longitude=self.lon, altitude=self.alt,
        )
        # .values strips pvlib's own (tz-aware) index, so it aligns positionally with df
        self.df.insert(8, 'sun_elevation', solpos['apparent_elevation'].values)

        # PART 2: Cleaning the solar anomalies
        SUN_ELEV_THRESHOLD = 10  # degrees

        suspect = (self.df['radiacion_solar'] == 0) & (self.df['sun_elevation'] > SUN_ELEV_THRESHOLD)
        self.df.loc[suspect, 'radiacion_solar'] = pd.NA


    # This method identifies the wind speed sensor floor and turns those values into NaNs
    # It then also turns the wind direction of the corresponding values to NaNs
    def _wind_processing(self):
        # Identify the lowest wind speed value reported by instrument to identify the
        # sensor's floor
        sentinel = self.df['velocidad_viento'].min()

        # Identify the rows with calm winds (instrument floor)
        is_sentinel = (self.df['velocidad_viento'] == sentinel)

        # Create an iscalm column to identify wind speeds below the instrument floor
        self.df['is_calm'] = is_sentinel

        # Turn the speed and direction to NaNs
        self.df.loc[is_sentinel, 'velocidad_viento'] = pd.NA
        self.df.loc[is_sentinel, 'direccion_viento'] = pd.NA


    # ———————————————————————— CLEANING METHODS FINISH HERE ————————————————————————————————————————



    # ————————————————————————— ANALYSIS METHODS BEGIN HERE —————————————————————————————————————————

    # This method generates a profile of general statistics including: count, mean, std, sem,
    # median, iqr, min, and max, aggregated based on the groupby value which allows values of
    # time (hh:mm), date, week, month, and season
    def profile(self, groupby):

        # 1. Validate/lowercase the column arguments
        groupby = self.validate_lower(groupby)

        # 2. Create a dataframe of the measurement columns and the grouby columns
        measurement_columns = self.LINEAR_METEOROLOGICAL_COLUMNS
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


    # This method computes the correlation coefficients and approximates their significance using
    # the lag-1 autocorrelation approximation to get the effective sampel size. It then returns
    # the correlation coefficients, raw-pvalues, adjusted p-values, and a significance Mask.
    # This is a Tier 1 approximation of the correlation coefficients.
    def tier_1_correlation(self, cols_a=LINEAR_METEOROLOGICAL_COLUMNS, cols_b=LINEAR_METEOROLOGICAL_COLUMNS, method='spearman', alpha=0.05):

        # 0. Validate/lowercase the column arguments like profile does
        cols_a = self.validate_lower(cols_a)
        cols_b = self.validate_lower(cols_b)
        method = method.lower()

        # ———————————————————————————— Correlation Coefficients ————————————————————————————

        # 1. For each pair (a in cols_a, b in cols_b), compute the correlation
        #    coefficient using `method`, on pairwise-complete rows (both non-NaN)
        #    -> store in a coefficient matrix (cols_a x cols_b)
        corr_df = pd.DataFrame(
            [
                [self.df[a].corr(self.df[b], method=method) for b in cols_b]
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
            [[self.df[a].autocorr(lag=1) for a in cols_a]],
            columns=cols_a
        )
        autocorr_df_b = pd.DataFrame(
                [[self.df[b].autocorr(lag=1) for b in cols_b]],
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

                N = self.df[[column_a, column_b]].notna().all(axis=1).sum()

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


    # ————————————————————————— ANALYSIS METHODS FINISH HERE ————————————————————————————————————————
