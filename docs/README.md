# How to run it
    .venv/bin/python src/get_data.py city
    .venv/bin/python src/get_data.py complaints
    .venv/bin/python src/get_data.py rain
    .venv/bin/python src/get_maps.py          # then unzip data/raw/flood_map.zip into data/clean/map
    .venv/bin/python src/build_table.py
    .venv/bin/python src/experiments.py       # the seven experiments
    .venv/bin/python src/attack.py            # tries to break the result
    .venv/bin/python src/get_radar.py         # about 27 minutes
    .venv/bin/python src/radar_test.py        # same tests with radar
    .venv/bin/python src/fair_test.py         # before the storm vs during it
    .venv/bin/python src/clog_test.py         # real blockages vs false alarms
    .venv/bin/python src/replay.py            # how early would a live map warn?
    .venv/bin/python src/get_forecast.py      # about 8 minutes
    for part in lots trees streets paving green litter breaks tide; do .venv/bin/python src/get_indirect.py $part; done
    .venv/bin/python src/build_more.py
    .venv/bin/python src/contest.py before-new 200     # also before-old and during-new, about 3 minutes each
    .venv/bin/python src/contest_report.py
    for part in newer older air; do .venv/bin/python src/get_early.py $part; done   # about 40 minutes
    # flood watches: Iowa Environmental Mesonet watchwarn.py, office OKX, types FF and FA, saved as data/raw/early/watch_*.csv
    # predicted tides: NOAA station 8518750, saved as data/raw/early/tide_plan_YEAR.csv
    .venv/bin/python src/early_test.py         # what is knowable 6 hours ahead
    .venv/bin/python src/history_test.py       # models with and without the flood record
    .venv/bin/python src/year_test.py          # the same test on 2025, plus both years together
    .venv/bin/python src/paper_checks.py       # extra checks for the paper
    .venv/bin/python src/audit.py              # rebuilds the main numbers from raw data with separate code
    .venv/bin/python src/tuning_test.py        # do better settings beat the list? about 30 seconds
    .venv/bin/python src/more_checks.py        # other years, luck, bad labels, nearby sensors
    .venv/bin/python src/paper_figures.py
    .venv/bin/python src/export_site.py       # data for the web page
    .venv/bin/python src/export_background.py

Literature search:

    .venv/bin/python src/lit_search.py

San Francisco:

    for part in calls habit city rain; do .venv/bin/python src/sf_get_data.py $part; done
    .venv/bin/python src/sf_build.py
    .venv/bin/python src/sf_test.py
    .venv/bin/python src/sf_attack.py

Tests:

    .venv/bin/pytest -q
