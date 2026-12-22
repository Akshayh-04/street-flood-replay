# Street Flood Replay

Can we tell a city which street corners will flood before the storm? This project tests that against real water measurements from New York street sensors.

**What we found**
- **It's a tie.** Checking the 20% of corners with the worst flood record found 48% of street floods in 2025 and 2026. The best model with the same record found 44%. Luck finds 20%.
- **The years disagree.** The list was ahead in 2026 (54% to 47%) and behind in 2025 (31% to 37%).
- **The record matters.** Without it, the best model found 34%.
- **The list has a blind spot.** In 2026 it caught none of the 79 floods at corners that had never flooded before.
- **The forecast is the weak link.** Given the exact rain, the best model found 63%.
- **Six hours ahead, a rain forecast helps pick the storm, not the corner.** Multiplying the flood record by forecast rain found 33% of floods in the riskiest 5% of cases, up from 22%.
- **Live radar is too late.** The typical flag came about 5 minutes after the water started rising.

## See the replay
**[Open the live page](https://akshayh-04.github.io/street-flood-replay/)**

To run it yourself:

    python3 -m http.server 8123 --directory site

Then go to http://localhost:8123. It replays three real storms with flagged and flooded corners side by side.

This is a research demo, not a safety tool. Do not use it to decide where to drive.

## Ask the data
After building the tables ([how to](docs/README.md)):

    .venv/bin/python src/look.py Hoyt          # one corner's floods
    .venv/bin/python src/look.py 2026-08-20    # what the list caught and missed in one storm

## Read more
- [Paper (PDF)](docs/paper/paper.pdf)
- [Results](docs/RESEARCH.md)
- [Literature review](docs/LIT_REVIEW.md)
- [How to rerun everything](docs/README.md)

## Data
FloodNet, 311 and other city data from NYC Open Data. Radar and forecasts from NOAA. Elevation from USGS. San Francisco data from DataSF. Hourly rain from Iowa State's Mesonet.

## Limits
Sensors were placed where flooding was expected. Only New York has measured floods here. The two test years cover 322 floods but only 28 storms, and a few storms caused most of the floods. An earlier version of the paper tested only 2026 and said the list won.

