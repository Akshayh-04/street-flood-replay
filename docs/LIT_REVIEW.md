# Literature review: predicting street flooding

**Question:** can anyone tell which streets will flood, early enough to act, and what causes it?

## How this review was done
- 30 searches of OpenAlex, 2016 to 2026, across five themes: prediction, causes, data, users, and disagreement. Code: `src/lit_search.py`.
- 1,500 results, 1,221 after removing repeats, 777 after keyword rules (about flooding or testing methods, and about cities or streets; river-only and coastal-disaster papers dropped). List: `docs/lit_screened.csv`.
- About 50 were then reviewed closely. Extra web searches covered products and warning needs.
- **Limits:** one reader did the screening. English only.

## What the research agrees on
**Causes.** Street floods happen when rain arrives faster than drains can take it. Contributors:

| Cause | What studies say |
|---|---|
| Short, hard rain | City growth may be making short downpours stronger ([2024](https://doi.org/10.1029/2024gl108565)) |
| Paved ground | More paving means more runoff. Growing the drains along with the city can cancel that out ([2017](https://doi.org/10.5194/hess-21-4131-2017)) |
| Drain capacity | Leaving sewers out of a model changes flood size a lot ([2024](https://doi.org/10.1016/j.jhydrol.2024.131043)) |
| Low spots | Many, but not all, reported floods sit in deep dips ([New York and Baltimore, 2019](https://doi.org/10.1002/hyp.13628)) |
| Layout | Slope, open space and building pattern all affect depth ([2024](https://doi.org/10.1038/s41467-024-50347-4)) |
| Blocked inlets | Real, but the size is disputed. See below |

**Cars.** More than 60% of 1,075 US flash flood deaths from 1996 to 2014 involved vehicles ([2017](https://doi.org/10.1175/bams-d-15-00276.1)). Water depth lowers safe driving speed gradually, not all at once ([2017](https://doi.org/10.1016/j.trd.2017.06.020)).

**Prediction.** Machine learning can copy a slow physics model in seconds: random forests did it about 3,000 times faster in [Norfolk](https://doi.org/10.1029/2019wr027038). A later [Norfolk model](https://www.sciencedirect.com/science/article/pii/S0022169425000356) forecast 22 streets 4 and 8 hours ahead.

**The six hours before.** 
- Forecasters look for a few ingredients: moisture, lift, unstable air and slow or repeating storms ([1996](https://doi.org/10.1175/1520-0434(1996)011<0560:FFFAIB>2.0.CO;2)).
- Ongoing New York City work names low-level moisture as the common sign before flash floods ([code record](https://zenodo.org/records/25165604)).
- **On the other side:** for large storm clusters, weather patterns beforehand did not consistently separate the ones that flooded ([2026](https://doi.org/10.1029/2025gl119543)).
- Our data agree with both. The ingredients were there before bad storms, but added nothing beyond the rain forecast.
- No study was found that checks a forecast against street sensors six hours ahead.

## Where studies disagree
| Question | One side | Other side | My reading |
|---|---|---|---|
| Do clogs matter? | Failures grew the flooded area by 25% in small storms ([Austria, 2025](https://doi.org/10.1016/j.ejrh.2025.102592)). Clogging was the most sensitive setting in [another model](https://doi.org/10.5194/egusphere-egu21-1812) | Only a minor change in flooded area across a [Spanish town](https://doi.org/10.3390/hydrology12090231). In Austria it was under 5% in big storms | Both fit: clogs matter most in ordinary storms and at particular corners |
| Do models work? | Shenzhen reports 96.5% accuracy ([2020](https://doi.org/10.1016/j.advwatres.2020.103719)) | The same study still had a 25% false alert rate. Reviews warn that scores often measure agreement with a simulator, not real water | Accuracy means little when floods are rare. A model that always says "no flood" would be 99% accurate on our data |
| Do models transfer to new places? | [U-FLOOD](https://doi.org/10.1016/j.jhydrol.2021.126898) worked in unseen areas | It only matched simpler screening methods | Our results are similar: no complex model clearly beat a plain list of past floods over two years |
| Can 311 calls be trusted? | They contain a real signal and more than 75% come within two days of rain ([2026](https://doi.org/10.1016/j.cacint.2026.100511)) | Some neighborhoods report less, so quiet does not mean dry ([2024](https://doi.org/10.1609/aaai.v38i20.30190)) | Useful, but needs a correction |
| Can storms be forecast to the street? | Google launched [24-hour city flash flood forecasts](https://research.google/blog/protecting-cities-with-ai-driven-flash-flood-forecasting/) in March 2026 | Those use 20 km squares. A review says small storms have a scientific limit on predictability ([2021](https://doi.org/10.1002/wat2.1517)) | City level yes, corner level not yet |

## The strongest reasons this project could be wrong
1. **Warning time.** In a [UK study](https://onlinelibrary.wiley.com/doi/10.1111/jfr3.12691), local authorities wanted 6 to 36 hours of warning and emergency services 1 to 2 hours. Live radar cannot give that for street floods.
2. **Others are already here.** [FloodMapp](https://www.floodmapp.com/) sells street-level flood maps to agencies. New York's emergency managers already [see FloodNet live](https://engineering.nyu.edu/news/floodnet-nyc-reaches-400-sensors-providing-citywide-view-street-level-flooding). [BayFlood](https://doi.org/10.1038/s41467-026-75938-1) finds unreported floods from dashcams.
3. **Sensors sit where floods were expected,** so our rates do not describe a whole city.
4. **Missing causes.** Pipe size, pipe slope and drain condition are not public here. Rain and land may explain only part of the story.
5. **Rare events.** 380 floods is a small number for a neural network.

## The gap that is still open
I did not find a study that tests, against street sensors, whether a city's own flood map, its 311 calls or a model best picks the corners that flood, using only what was known beforehand. That is what this project does. My search could have missed one.
