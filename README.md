# Street Flood Replay

Can we tell a city which street corners will flood before the storm? This project tests that against real water measurements from New York street sensors.

**What we found**
- **History works.** Checking the 20% of corners with the worst flood record found 54% of 2026's street floods. Luck finds 20%.
- **Models did not beat it.** With no flood record, seven models found 23 to 34%. With the record, 37 to 46%.
- **The forecast is the weak link.** Given the exact rain, the same models found 61 to 69%.
- **Six hours ahead, a rain forecast helps pick the storm, not the corner.** Multiplying the flood record by forecast rain found 33% of floods in the riskiest 5% of cases, up from 22%.
- **Live radar is too late.** The typical flag came about 5 minutes after the water started rising.

## See the replay
**[Open the live page](https://akshayh-04.github.io/street-flood-replay/)**

To run it yourself:

    python3 -m http.server 8123 --directory site

Then go to http://localhost:8123. It replays three real storms with flagged and flooded corners side by side.

This is a research demo, not a safety tool. Do not use it to decide where to drive.

## Read more
- [Paper (PDF)](docs/paper/paper.pdf)
- [Results](docs/RESEARCH.md)
- [Literature review](docs/LIT_REVIEW.md)
- [How to rerun everything](docs/README.md)

## Data
FloodNet, 311 and other city data from NYC Open Data. Radar and forecasts from NOAA. Elevation from USGS. San Francisco data from DataSF. Hourly rain from Iowa State's Mesonet.

## Limits
Sensors were placed where flooding was expected. Only New York has measured floods here. The 2026 test covers 239 floods but only 18 storms.

