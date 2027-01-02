# air-quality-analysis-monterrey
A Python pipeline and analysis toolkit for air-quality and meteorological data from Monterrey, Mexico's environmental monitoring network.

## Introduction
This project analyzes a decade of hourly meteorological and air-pollutant measurements from the metropolitan area of Monterrey, Mexico—where I live—sourced from the public SINAICA monitoring network. It provides a reproducible pipeline for cleaning real-world sensor data — handling missing records, sensor faults, unit inconsistencies, and physically implausible values — along with a growing suite of statistical analyses of daily, seasonal, and directional patterns in air quality. The long-term goal is a web application that surfaces pollutant trends and helps identify pollution sources across the region.

## Features
* Robust data-cleaning pipeline — ingests raw hourly sensor data and handles the failure modes of real-world public datasets: missing records, out-of-range and physically impossible values, sensor sentinel codes, and unit inconsistencies across the collection period.

* Solar-geometry-based anomaly detection — uses astronomical sun-position calculations (via pvlib) to identify and correct implausible daytime zero-readings in solar radiation, accounting for the station's mountainous surroundings.

* Wind sensor check — detects dates when the wind direction sensor seems to have been turned or reinstalled, by comparing the typical direction at each hour of the day before and after each date. It flags the jumps in `station.wind_direction_jumps` and the `wind_direction_period` column. Correcting them with neighboring stations, terrain, and a wind model is pending.

* Spike and stuck-sensor checks — flag values far outside the hours around them (`station.spikes`) and values repeated for too many hours (`station.stuck_sensors`). The values are kept, because real events such as dust storms can also look like spikes. Confirming stuck sensors with neighboring stations is pending.

* Baseline check — flags sudden changes in the low values of each pollutant, which can mean that a sensor was recalibrated or replaced (`station.baseline_jumps`). It reliably finds changes in SO₂, but misses many in PM and ozone because their baseline varies more.

* Uneven and missing data — `balanced_mean` corrects means for sensors that fail more at some hours or months, and `fill_gaps` fills gaps of up to 3 hours and marks them.

* Particle check — flags the hours where PM₂.₅ is higher than PM₁₀, which is physically impossible, and which of the two looks more suspect (`station.particle_conflicts`). Both values are kept.

* Automated data-quality auditing — classifies each variable's missingness (station-wide outages vs. sensor-specific faults), measures outage duration and severity, and reports data completeness so downstream analyses rest on a known foundation.

* Flexible statistical profiling — computes hourly, weekly, and seasonal statistical summaries (mean, median, spread, and distribution shape) through a single parameterized interface, with correct circular-statistics handling for wind direction.

* Wind rose analysis — bins wind observations by direction and speed to characterize prevailing wind patterns, laying groundwork for pollutant-source identification.

* Currently working on a correlation analysis with statistical rigor — quantifies relationships between pollutants and meteorological variables using rank-based correlation, with significance testing adjusted for the autocorrelation inherent in time-series data.

* Object-oriented, extensible design — encapsulates each monitoring station as a self-contained object, architected to scale toward multi-station spatial analysis.

## Roadmap
### In Progress
* Correlation analysis with autocorrelation-corrected significance testing (parametric effective-sample-size approach, validated with a block bootstrap)
* Migration of all analyses into the unified Station class interface

### Near-Term
* Exceedance analysis against Mexican air-quality standards (NOM) — frequency, timing, and duration of pollution episodes
* Time-series decomposition of seasonal and long-term trends across the full multi-year record

### Mid-Term
* Multi-station support: a City layer that holds multiple stations and reasons across them
* Spatial imputation of missing values using data from neighboring stations
* Pollutant forecasting (gradient-boosting and sequence models) for hourly concentration prediction

### Long-Term
* Source and sink mapping — triangulating pollutant origins using inter-station concentrations, wind fields, and terrain
* A web application delivering live, hourly-updating air-quality and pollutant insights for the Monterrey metropolitan area

## Data
This project uses hourly measurements from the Instituto Nacional de Ecología y Cambio Climático (INEEC) air-quality monitoring network in the metropolitan area of Monterrey, Nuevo León, Mexico. The dataset spans from 2014 up until the present; however, meteorological variables and several pollutant concentrations started to be reported in August 15, 2016, so the data starts then. Overall, the data includes meteorological variables (temperature, relative humidity, barometric pressure, solar radiation, precipitation, wind speed and direction) and pollutant concentrations (PM₁₀, PM₂.₅, O₃, NO, NO₂, NOₓ, CO, and SO₂).

The raw data is publicly available by the Instituto Nacional de Ecología y Cambio Climático (INECC) at https://sinaica.inecc.gob.mx/. Because of its size, raw data files are not included in this repository. To reproduce the analyses, download the data with `data_retrieval.py` as described below. The data from 2025 of a station is included as a sample, the file is included in data/sample/ for reference.

### Known issues of the data
* SINAICA sometimes returns rows from the wrong day or year. In files named `..._2020.csv` the rows from other years are removed when they are loaded (see `station.misdated_rows`)
* Wind speed is in km/h until June 2, 2020 at 18:00 and in m/s after that. All of it is converted to m/s
* The clock is standard time (UTC-6) all year, even when Monterrey used daylight saving time
* Meteorological variables start in late 2016, and each station has years with sensors that were failing or stuck at 0. Check `station.sensor_types("year")` before using the full record, mainly for `pmf()`

## Several stations
`City` compares the stations to decide which of their flags are sensor errors and which really happened. Each decision is *confirmed* (sensor error), *rejected* (it really happened), or *not sure*.
```python
from city import City

city = City.from_folder("SINAICA_Historico")  # from 2021, see first_year

city.summary()    # number of decisions of each check
city.decisions    # every decision, with its reason and what was done
city.facts        # location of the stations, and altitude according to their barometers
city.drifts       # stations that move away from the others little by little

# The original stations are not changed. The clean copies have the errors removed, and all the analyses
city.stations[148].df
city.clean[148].pollution_rose()
city.table("ozono", clean=True)  # one column per station

# Gaps and means that use the other stations
filled = city.fill_gaps()[148]["Data"]
city.balanced_mean(groupby="year")["Balanced Mean"]

# What all the stations share (regional) and what each one adds (local)
parts = city.regional_local()
parts["Difference"]  # how much each station adds compared with the average station
city.clean[139].pollution_rose(data=parts["Local"][139])  # from where the local part comes

# Which pollutants travel between the stations with the wind
trips = city.travel()
trips["Summary"]  # compare the flip with the one of the wrong years, which should be close to 0
```

## Project Structure
```
air-quality-analysis-monterrey/
├── data/
│   ├── ATTRIBUTION.md
│   └── SINAICA_estacion_148_2025.csv
├── tests/
│   ├── test_city.py
│   ├── test_data_retrieval.py
│   └── test_station.py
├── LICENSE
├── city.py
├── data_retrieval.py
├── README.md
├── requirements.txt
└── station.py
```
## Installation
git clone https://github.com/anibaldanieler/air-quality-analysis-monterrey.git
cd air-quality-analysis-monterrey
pip install -r requirements.txt

## Download the data
Each station is saved in its own folder, `SINAICA_Historico/San_Bernabe_(140)/`, with one file per year. The folder is ignored by git.
```bash
python data_retrieval.py 140 --inicio 2024 --fin 2025
```
The days that could not be downloaded are saved in `revisar/`, since they would look like a sensor failure. This asks for them again:
```bash
python data_retrieval.py 140 --reintentar
```

## Usage
```python
from station import Station

# Construct a station — cleaning runs automatically on load
station = Station(
    csv_path="data/SINAICA_estacion_148_2025.csv",
    station_number=148,
    lat=25.67,
    lon=-100.41,
    alt=636,
)

# csv_path can also be a folder (or a list) with the yearly files of one station. Files named
# ..._2020.csv only keep the rows of that year, since SINAICA sometimes returns the wrong days

# Station-wide failures, and how each sensor behaves during them
outages = station.outages
sensors = station.sensor_types("year")

# Hourly (diurnal) statistical profile of the weather variables and of the pollutants
diurnal_weather = station.weather_profile("time")
diurnal_pollutants = station.pollutant_profile("time")

# Seasonal profile, or a combined grouping
seasonal = station.weather_profile("season")
diurnal_by_season = station.pollutant_profile(["season", "time"])

# Wind rose (frequency by direction and speed)
rose = station.wind_rose(sectors=16, speed_bands=4)

# Circular statistics for wind direction
direction = station.circular_direction("time")

# Correlations: quick significance estimate (Tier 1) and block-bootstrap validation (Tier 2)
pairs = (station.POLLUTANT_COLUMNS, station.LINEAR_METEOROLOGICAL_COLUMNS)
quick = station.tier_1_correlation(*pairs)
validated = station.tier_2_correlation(*pairs)  # the length of the blocks is automatic

# Same correlations after removing the usual daily and seasonal cycles
anomalies = station.anomalies(window_days=30)
corrected = station.tier_2_correlation(*pairs, data=anomalies)

# Which wind directions bring unusually high pollution (pollution rose and CPF)
rose = station.pollution_rose(data=anomalies)

# Why ozone changes: produced or only exchanged with NO2 (Ox = ozone + NO2)
ox = station.ox_profile("time")

# How pollution builds up in light wind and clears when the wind returns
stagnation = station.stagnation(speed_limit=1.5, data=anomalies)

# Cycles that repeat in each pollutant, and how long it remembers its past
cycles = station.cycles()
memory = station.cycles(data=anomalies)["Memory"]

# Hours that pollutants take to respond to the weather, with ARIMA prewhitening
lags = station.time_lags()["Strongest Lag"]

# Pollution expected from the weather, and what the weather does not explain
model = station.weather_model()
leftover = model["Leftover"]
station.pollution_rose(data=leftover)

# Sources: pollutants that change together (PMF), and where each source comes from
station.pmf_choice()  # helps to choose the number of sources
pmf = station.pmf(sources=3)
station.pollution_rose(["source_1", "source_2", "source_3"], data=pmf["Contributions"])

# Fine (combustion) and coarse (dust) particles
particles = station.particle_split()

# List of pollution events that the weather does not explain, with a possible type
events = station.event_catalog(ratio=model["Ratio"])

# Pollution rose with another estimate of where the air came from, e.g. a wind model. Here it
# leaves out the hours after the wind sensor changed (see Known Data Issues)
before = station.df["direccion_viento"].where(station.df["wind_direction_period"] == 0)
rose_before = station.pollution_rose(data=anomalies, direction=before)
```

## Interpreting Anomalies
An anomaly is how far a measurement is from normal for its hour and time of year, where normal is the mean of the same hour over the 15 days before and the 15 days after, without the 3 days next to it, so that an episode does not count as normal. Correlating anomalies removes links that exist only because two variables follow the same clock or calendar. Some pitfalls to keep in mind:

* **Shared weather remains.** A hot, stagnant week raises several variables at once, so a correlation between anomalies is still not proof of cause.
* **Regular sources are mostly removed.** Rush-hour traffic is part of the normal day. Compare raw and anomaly results instead of replacing one with the other.
* **The window is a choice.** Long episodes are partly absorbed into the normal (83% of one of 10 days was kept in a test). Check that conclusions hold with other windows (e.g. 20 and 46 days).
* **The weekly routine is removed too.** In the 2025 sample NOₓ is about 17% lower on weekends, which can link two pollutants that share traffic as a source. Use `remove_week=False` to keep it.
* **Precipitation and solar radiation give weak anomalies,** because most hours are zero.
* **The edges of the record are less reliable,** because their normal comes from one side only.

## Known Data Issues
* **The wind direction of station 148 jumps on September 24, 2025,** between 11:00 and 12:00. The typical afternoon direction goes from about 196° to about 87° and stays there until the end of the year, at every hour of the day. Turning one period by about 110° makes it match the other, which suggests that the sensor was turned or reinstalled. The cleaning pipeline detects it and gives a warning. It is not known which period is correct, so the data is not corrected. Until this is resolved, do not combine both periods in any wind-direction analysis (`wind_rose`, `circular_direction`, `pollution_rose`), and do not read the angles as true compass directions.

* **The baselines of SO₂, CO, and NO jump on August 12-13, 2025.** SO₂ and NO drop by about half and CO triples within a day of each other, which suggests that the instruments were serviced. CO jumps again on September 10 and December 14. Do not read these changes as changes in the air.
* **PM₂.₅ is missing more often in the evening and when the air is cleaner,** so its mean is too high. `balanced_mean` corrects only part of this.
* **Units are not confirmed.** The [rsinaica](https://github.com/diegovalle/rsinaica) package labels SINAICA data as ppm (gases), µg/m³ (PM), °C, %, mmHg (pressure), mm (precipitation), m/s, and W/m². The precipitation of 2025 adds up to only 18.4, too low for Monterrey in mm, so it may be in inches.

## How the statistics were checked

Every method was tested against an alternative, with cases where the answer is known: hidden values, planted events, simulated data, or the wind of another year (where the direction cannot matter). The alternative was only used if it was better.

| Method | Problem | What it does now | Test (before → now) |
|---|---|---|---|
| Bootstrap | Blocks of 14 days are too short for pollution that lasts for weeks | Length chosen from the data (Politis and White) | 95% intervals that were right: 74% → 92% |
| Pollution rose | The wind and the pollution both change with the hour | Compares the directions at the same hours and season | False sectors with the wrong wind: 209 → 4 of 448 |
| Travel | Memory left in ozone, and related tests | 3 hours of memory, Benjamini-Yekutieli | Pairs that travel with the wrong wind: 0 of 168 |
| Regional and local | The error did not include the changes of the sensors | Uses the largest of two errors, between days and between years | |
| Level jumps | A station alone confuses them with the weather | Compares the daily median with the other stations | Sensors reading double: 11 → 35 of 36 found |
| Anomalies | An episode counts as part of its own normal | Leaves out the days next to it, and removes the weekly routine | Part of a 5-day episode that is kept: 87% → 98% |
| Stagnation | Short and long events are different | Adds up the change of each hour | Error after 12 hours: up to 39% → 12% |
| Ox and stagnation intervals | One interval per hour, so some are wrong by chance | A band for the whole curve | |
| Balanced mean | Sensors that fail more in clean air | `City.balanced_mean` uses the other stations | Error: 5 to 10% → 1 to 4% |
| Gaps | A straight line misses the curve of the day | `City.fill_gaps` uses the other stations | Error of ozone in 3 hours: 0.41 → 0.27 |
| Weather model | The mean of the leftovers was not 0, and it hides slow changes | Corrected mean, and `slow_changes=True` | Part of a 60-day change that is seen: 43-77% → 61-82% |
| Time lags | Another driver can explain the lag | Without Other Drivers, and an interval for the lag | |
| PMF | Two mixes of sources can fit equally well | Rotation range | |
| Events | Some are only noise | By Chance | |
| Correlations | They do not see curves | Any Shape | |

## Background
The Monterrey metropolitan area sits in a basin ringed by the Sierra Madre Oriental, a setting that traps pollutants under thermal inversions and gives its air quality a strong dependence on terrain and wind. This project began as a way to apply data science and machine learning to environmental monitoring in my hometown, turning a large, messy public dataset into reliable, interpretable insights about local air quality.

## License

### Code
The code in this repository is licensed under the MIT License. See [LICENSE](LICENSE) for details.

### Data
The air-quality and meteorological data is published by INECC/SINAICA
(Sistema Nacional de Información de la Calidad del Aire) under the
Creative Commons Attribution 4.0 International License (CC BY 4.0):
https://creativecommons.org/licenses/by/4.0/

The measurements originate from monitoring stations operated by SIMA
(Sistema Integral de Monitoreo Ambiental) of the Nuevo León state
government, aggregated and published nationally through SINAICA.

Source: INECC/SINAICA — https://sinaica.inecc.gob.mx

The data has been processed, cleaned, and reformatted for analysis in
this project. Raw data is not redistributed in this repository.

INECC/SINAICA and SIMA/Nuevo León are the original data producers and
bear no responsibility for the analysis or interpretation presented here.
