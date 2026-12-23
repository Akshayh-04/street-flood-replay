# Can we tell a city which street corners will flood before the storm?

First pass, 2026-12-21. City: New York, because it publishes measured street flood depths.
"Found" means a source or our own data shows it. "Guess" means it still needs checking.

## Short answer
**Can we tell a city which corners will flood before the storm?** Partly.
- **Corners with a flood history: yes, usefully.** Checking the 20% of corners with the worst flood record found 48% of the floods in 2025 and 2026 (range 39 to 61%, from 28 storms). Luck finds 20%. The best model with the same record found 44%, a tie. See the eighth pass.
- **Corners with no history: not yet.** Seven models, including three neural networks, did no better than past 311 calls (about 30%).
- **Six hours ahead: a rain forecast tells you which storm, not which corner.** See the sixth pass.
- **A live radar map is too late.** Water usually starts rising before the model flags the corner.

So the useful product is not a smarter model. It is a good record of which corners flood, plus a way to fill in corners nobody measures.

**Correction, December 22, 2026:** flood sensor times are in GMT and were first read as New York time. Everything for New York was rerun. Almost no floods changed storms, so earlier results moved by 0 to 3 points. The warning-time test would have been badly wrong without the fix.

## The problem
- Found: stakeholders in all four metro areas studied by the National Academies said they lacked local flood data. https://www.nationalacademies.org/read/25381/chapter/5
- Found: national flood maps can mislead cities. Adding Los Angeles County's storm drain inlets cut the estimated exposed population by 32%. https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2024EF004549
- Found: New York had 964 priority catch basins out of 153,000, and inspected fewer than half before the September 2023 storm. 63% of its cleaning trucks were out of service. https://comptroller.nyc.gov/reports/is-new-york-city-ready-for-rain
- Found: that priority list uses basin type, past inspections and 311 complaints (from a summary of the same report).

## What already exists
| Who | What it does | What it leaves open |
|---|---|---|
| BayFlood (Cornell), https://arxiv.org/abs/2503.14754 | Finds flooded areas from 926,212 dashcam photos of one storm | Photos are not public. Describes a past storm. Does not rank drains |
| Agonafir et al. 2022, https://repository.library.noaa.gov/view/noaa/57721 | Explains 311 flood calls by zip code. Clogged-drain calls matter most (41%) | Predicts calls, not measured floods |
| floodnet-nowcast, https://github.com/nicky7767/floodnet-nowcast | Plan to predict floods 15 to 60 minutes ahead | No results posted |
| StormSensor, Hyfi | Sell sensors to cities such as Detroit, Boston and Chicago | Hardware must be installed first. Prices not public |
| Oakland's hotspot map | Models plus maintenance records since 2012 | One city, described as preliminary |

**The gap:** I found nobody who checks a city's flood map against measured floods, or ranks corners to visit before a storm and scores that ranking on measured floods. This was a short search, so check again before claiming it is new.

## The data
| Data | Size | Source |
|---|---|---|
| Measured street floods | 3,829 events, 496 sensors | FloodNet, NYC Open Data aq7i-eu5q and kb2e-tjy3 |
| Flood, clog and sewer calls since 2020 | about 151,600 | NYC 311, erm2-nwe9 |
| Catch basins | 154,212 | NYC DEP, 2w2g-fk3i |
| Hourly rain, 4 airports and parks | 2020 to 2026 | Iowa Environmental Mesonet |
| Radar rain, hourly and 15-minute | 5,074 storm hours | NOAA MRMS, https://registry.opendata.aws/noaa-mrms-pds/ |
| Land elevation, 10 m | whole city | USGS 3DEP |
| City stormwater flood map | 3 of 4 versions opened | NYC, 9i7c-xyvv |

Not used: public street cameras (would need image labeling and a privacy check), pipe sizes (no public file found), drain cleaning records (no public file found).

## First pass: seven experiments with four rain gauges
Inland sensors only: 429 corners, 347 storms, 379 floods of 4 inches or more. Tidal corners are left out because cleaning drains does not stop the tide. They made up 2,556 of the 3,829 events.
Every model score is for corners and storms the model never saw.

1. **Does 311 see the floods?** Mostly not. A flood call came from within 250 m for 32% of 4 to 12 inch floods and 55% of deeper ones.
2. **How much rain does it take?** Flood rate rises from 0.2% of light storms to about 10% once an hour brings 1 to 1.5 inches. About 96% of floods came with gauges at or under 1.5 inches an hour, though sewers are generally built for 1.5 to 1.75. Likely reasons (Guess): short bursts, rain the gauges missed, local bottlenecks.
3. **Is the city's map right?** Partly. In heavy rain, marked corners flooded 6.8% of the time and unmarked ones 4.1%. 27% of floods were at corners the moderate map does not mark. The map models one rain level, so it was not meant to catch every storm.
4. **Does land shape help?** Yes, some.
5. **Do drains and clog calls help?** Not clearly (see the third pass for a better test). At the same corner with similar rain, a clogged-drain call in the past 30 days did not raise flood odds (x0.86, range 0.65 to 1.14). Calls are not the same as real clogs, and the city may have cleaned the drain after the call.
6. **Which mix is best?** Rain + land shape + city map.
7. **Who should get a visit?** Share of floods found by checking 20% of corners:

| Method | Floods found | 95% range |
|---|---|---|
| Luck | 20% | |
| Deepest low spots | 25% | 19 to 30% |
| Clogged-drain calls | 29% | 21 to 36% |
| City flood map | 29% | 21 to 33% |
| Flood calls | 30% | 25 to 35% |
| **Our model** | **32%** | 27 to 40% |
| Past floods at that sensor | 52% | 43 to 62% |

## Trying to break it
- Fake land facts: 20 to 29%, a little below the real 32%.
- Eight other random splits: 30 to 36%.
- Trained before 2026, tested on 2026: 32% (25 to 41%).
- Lead over 311 calls or the city map: 3 to 4 points, and the range includes zero. **Not proven better.**
- 31% of floods came when gauges showed under 0.5 inches an hour. Four gauges miss local rain.
- Sensors were placed where flooding was expected, so rates do not describe the whole city.
- A broken sensor looks the same as no flood here.

## What fixes flooding
| Cause | Usual fix | Evidence |
|---|---|---|
| Blocked inlet | Clean it fully | Models disagree. A Canadian study found partial cleaning helps little and full cleaning helps a lot. A Spanish one found clogging had limited effect on overall hazard |
| Pipes too small | Bigger sewers, storage tanks | New York says major street flooding would take about 30 years to address at current funding |
| Too much pavement | Rain gardens, porous pavement | A report citing New York's own study says about $1.80 back per $1 spent |
| Tide | Tide gates, pumps, raised streets | General engineering knowledge, not researched here |

We cannot yet tell which cause applies at each corner. That needs cleaning records and pipe data.

## Who might want it
- City drainage crews deciding which drains to visit first (strongest fit).
- Emergency managers, transit agencies, insurers (Guess).
- Nobody has been interviewed yet.

## Second pass: radar rain
Four gauges were replaced with NOAA MRMS radar: hourly totals for 5,074 storm hours, plus 15-minute totals for the 1,578 heavier hours. Cells are about 1 km. The pass mark was set before seeing results: beat 311 flood calls with a 95% range above zero.

**Does radar match the gauges?** Yes. Correlation is 0.83 to 0.90 and totals are within 7%. NOAA's hourly product is partly corrected with gauges, so this mainly checks that our times and places line up.

**Short bursts matter.** 68% of floods had a 15-minute burst faster than 1.75 inches an hour, the top of what city sewers are generally built for. Only 6.3% of non-floods did.

**Floods found by checking 20% of corners** (average of 8 random splits, unseen corners and storms)

| Known when | Data | Floods found |
|---|---|---|
| Before the storm | Past 311 flood calls | 30% |
| Before the storm | Our model: land + city map | 30% |
| During the storm | Radar only | 40% |
| During the storm | Radar + 311 calls | 41% |
| During the storm | **Radar + land + city map** | **48%** |

- Radar + land + map beat 311 calls by 19 points (11 to 29), so it passed the mark set in advance.
- **That mark was not a fair test.** Radar sees rain after it falls, and 311 history is known beforehand. With radar given to both, our land and map data still wins by 7 points (3 to 10).
- Before the storm, our lead over 311 calls is 0.5 points (-6 to +5). That is a tie.
- With fake land facts the score falls from 48% to 38%, about the same as radar alone.
- Trained before 2026 and tested on 2026: 47%, against 34% for 311 calls.

**Not tested yet**
- How early the warning comes. Scores use the whole storm's rain, so they show we can locate floods, not that we can warn people in time.
- Real forecasts, which will be worse than radar.
- Any city besides New York.

## Third pass: clogs and materials
The focus here is rain flooding streets because drains are blocked, especially in El Nino winters.

**What clogs drains**
- Mostly leaves and dirt. One study put wet material at 52% leaves, 39% sediment and 9% trash. https://doee.dc.gov/sites/default/files/dc/sites/ddoe/publication/attachments/Attachment%206%20Standard%20Operating%20Procedures%20for%20Catch%20Basin%20Cleaning%20and%20Appendices.pdf
- A Maryland study, by dry weight: 67% sediment, 31% organic, 4% trash. It varies a lot by street.
- Those are shares of what collects inside. Trash may matter more than its weight suggests, since a flat bag can cover a grate (Guess).

**What the drain is made of**
- Shape matters most for clogging. Design guides assume a single street grate is 50% blocked, but a curb opening only 10%. https://rosap.ntl.bts.gov/view/dot/24517/dot_24517_DS1.pdf
- Pipe material affects flow. Corrugated pipe is about twice as rough as smooth concrete (0.024 against 0.013), so the same size pipe carries a little over half the water. The roughness figures came from a patent, so check them in a hydraulics manual.

**Do real clogs cause floods?** The earlier test used clog calls, which mix real clogs and false alarms. New York records what the crew found: 23,951 real blockages, 13,379 with nothing found.
- Corners with more confirmed blockages within 100 m in the past year flooded more in the same storm with similar rain: odds x1.40 (1.12 to 1.76) for each step up, about 0 to 2 blockages.
- False alarms showed a weaker link, x1.21 (0.91 to 1.61). The two ranges overlap, so real clogs are not clearly different from false alarms.
- The range is probably too narrow, because the same corners repeat across storms.
- Drains blocked at the moment a storm hit: only 3 floods, too few to answer.
- So this is a sign that chronic clog spots flood more. It is not proof that clogs cause it, since low spots collect both debris and water.
- Crews close a real blockage in about 1.7 days (median).

**El Nino**
- It shifts the odds. The flooding comes from particular storms, often atmospheric rivers. USGS says California's largest flood years were not El Nino years. https://www.usgs.gov/news/featured-story/usgs-science-el-nino-winter
- 2026-27 is forecast to be a strong El Nino with better odds of a wet California winter.

**California data**
| City | Has | Missing |
|---|---|---|
| Los Angeles | Storm pipes with material and size (5sak-hbiy), about 124,000 inlets (4iim-t2y2) | Pipe material unknown for 42,372, grate type blank |
| San Francisco | Drains by type (jtgq-b7c5), 311 calls | Drain material, measured flood depth |
| Berkeley | Storm drains by type (czgf-7scg) | Drain material, measured flood depth |
| Oakland | 16,285 drainage calls | Measured flood depth |

## Fourth pass: San Francisco
**Data:** 25,416 street flooding calls (July 2008 to December 2026), 23,902 drains, 138,988 street trees, sweeping routes, the city's 100-year flood zone, elevation, and hourly rain averaged from the SFO and OAK airports. The city was cut into 9,598 squares of 100 m that have both drains and people who call 311.

**Limit on everything here:** these are calls, not measured water. A block where nobody calls looks dry.

**Do calls track rain?** Yes. Average calls a day: 1.7 when dry, 27 at 0.5 to 1 inch, 212 above 2 inches.

**Where.** The worst 5% of blocks hold 45% of storm days (days with rain and at least one call). 62% of blocks have none. 254 blocks had calls on 10 or more rainy days. The top 100 are in data/clean/sf_top_blocks.csv, starting with Franklin and Golden Gate (60 days), Fell and Scott (49), Divisadero and O'Farrell (33). In 28 of the top 100, more than half the storm days come from one address or corner, which could be a true bad spot or one persistent caller.

**When**
- The same rain brings about twice as many calls from September to December: x2.07 (1.58 to 2.72). Dry-day calls barely change in fall: x1.07 (0.97 to 1.18).
- Each 5 inches already fallen that season cuts calls by about 26% (19% to 33%).
- This fits leaves and dirt building up and then washing out. It could also be people reporting more at the start of the season.

**El Nino.** Not proven. For the same rain, calls in El Nino winters were x1.26 (0.86 to 1.83), from only five finished El Nino winters. Those winters did not have more days above 1 inch (3.0 a year against 3.2).

**What repeat blocks share** (typical-low to typical-high block, allowing for how often people there call 311)

| Trait | Rainy days | Dry days (false-alarm check) | Reading |
|---|---|---|---|
| In the city flood zone | x1.62 (1.35 to 1.94) | x0.99 | Real signal |
| Lower than the land around it | x1.24 (1.07 to 1.45) | x1.00 | Real signal |
| Steep | x0.65 (0.51 to 0.83) | x1.38 | Flat blocks flood more |
| Larger share of leaf-dropping trees | x1.27 (1.11 to 1.44) | x1.08 | Possible |
| More trees | x2.62 | x2.38 | Not about rain |
| More drains | x1.43 | x1.31 | Mostly not about rain |

- **The leaf idea failed its key test.** If leaves were the cause, leafy blocks should get worse in fall than other blocks. They did not clearly: x1.07 (0.95 to 1.20).
- Drain type and material were not tested. Nearly all SF drains are one type, and material is not published.

**Prediction.** Using only calls before July 2019 to pick 5% of blocks, then counting storm days after:

| Method | Later storm days found |
|---|---|
| Luck | 5% |
| Blocks that complain most about other things | 11% |
| Land + trees + drains + complaint habit | 15% |
| **Simple list of past storm days** | **31%** |
| Model with everything | 30% |

A simple list ties the model. Calls predict later calls, so part of this is the same people calling.

## Fifth pass: warning time, forecasts and seven models
**1. Does a live map warn in time? No.** Every storm was replayed in 15-minute steps with only the radar available at that moment (plus 5 minutes for delivery). The heaviest 15-minute burst ends about 7 minutes after water starts rising (median), and floods peak about 19 minutes after they start.

| Wrong corners allowed per right one | Floods flagged at all | Before water rises | 15+ minutes before | Typical flag |
|---|---|---|---|---|
| 10 | 11% | 2% | 0% | 11 minutes late |
| 20 | 41% | 17% | 8% | 5 minutes late |

City staff in a UK study wanted 6 to 36 hours of warning and emergency services 1 to 2 hours. This meets the stop rule set earlier: most flags come after the flood starts.

**2. Does the weather forecast help before a storm?** NOAA's archived HRRR forecasts, made at least 2 hours before each storm, match radar only loosely at a corner (0.37 for the heaviest hour) and better for the whole city (0.61). They help pick which storm is dangerous, not which corner.

**3. Indirect data.** Stand-ins for data the city does not publish:

| Missing | Stand-in | Predicts alone (0.50 is a coin flip) |
|---|---|---|
| Pipe age | Age of nearby buildings | 0.52 |
| Bad pipes | Street cave-in calls | 0.52 |
| Paved ground | Building density, open space | 0.45, 0.47 |
| Litter | Dirty street and dumping calls | 0.43 |
| Leaves | Trees that drop many leaves | 0.47 |
| Blocked outfalls | Tide height at the Battery | 0.54 |
| Street design | Width, highway, paving rating, rain gardens | 0.45 to 0.50 |
| **Flood history** | Past floods at the corner | **0.73** |

**4. Seven models, same data, same tests.** Share of floods found by checking 20% of corners:

| Method | Before storm, new corner | Before storm, corner with history (2026) | During storm, new corner |
|---|---|---|---|
| Simple list: past floods | not possible | **54%** | not possible |
| Simple list: 311 flood calls | 29% | 34% | 29% |
| Rain x 311 calls | 31% | 35% | 38% |
| Random forest | 23% | 46% | **53%** |
| Boosted trees | 25% | 44% | 47% |
| Transformer  | 24% | 42% | 47% |
| Memory network (GRU) | 25% | 40% | 45% |
| Plain neural network | 23% | 40% | 46% |
| Logistic regression | 23% | 38% | 47% |
| Similar streets | 24% | 37% | 43% |
| Blend of three | 24% | 47% | 49% |

- Before a storm, no model beat 311 calls at new corners. All ranges include zero or worse.
- At corners with history, the simple list had the best score in 2026. It did not in 2025 (see the eighth pass). Its lead over the blend and boosted trees could be chance. Boosted trees were better at a different job: picking the worst 5% of all corner-and-storm pairs (29% against 21%).
- The random forest's 53% is the best of many tries, so expect a little less in real use.
- Neural networks need far more than 379 floods.

**Not tested:** real pipe size and slope, real drain cleaning records, street cameras (would need labeled images and a privacy check), and any other city with street sensors.

## Sixth pass: what is knowable 6 hours ahead
Two archived HRRR forecast runs per storm (issued at least 6 and at least 12 hours before the first rain), 16 measures of the air and ground, official flood watches, predicted tides and each corner's record. Five periods from January 2024, always trained on earlier storms. Code: `src/early_test.py`, `src/paper_checks.py`.

**Which storm?** 18 of 169 storms flooded 3 or more corners and held 315 of 338 floods.

| Known 6+ hours ahead | AUC |
|---|---|
| Heaviest hour of forecast rain, no model | 0.87 (0.78 to 0.94) |
| Model with rain, air, watches and tide | 0.86 |
| Only the run from 12+ hours ahead | 0.83 |
| Official flood watch | 0.63 (out for 6 of the 18) |

A forecast from 2+ hours ahead also scored 0.87, so waiting did not help.

**What changes in the air?** Before storms that flooded 3 or more corners: more water in the air (46 mm against 33), more storm energy (460 J/kg against 20) and slower steering winds (6.3 m/s against 8.7). Part of that is simply summer. It added nothing beyond the rain forecast.

**Which corner?** Weather did not help inside a storm (49% for the list with or without it). Across all storms, list x forecast rain found 33% of floods in the riskiest 5% of cases, against 22% for the list alone (gap 3 to 23 points). It was the best of 25 methods, so expect less in real use. With only the 12-hour run the gap could be chance (-3 to 16).

**As a plan:** acting on the 20% of storms with the biggest forecast and checking 20% of corners finds 34% of all floods, about 1 per 13 checks.

**Does the list hold up?** Mostly. It found 50 to 59% when any one of the five biggest 2026 storms was left out. Never updating it during 2026 cut it from 54% to 45%.

## Seventh pass: how accurate are the models without the flood record?
Trained before 2026, tested on 2026. Share of floods found by checking 20% of corners in each storm. Code: `src/history_test.py`.

| Model | No flood record | With the record | With the record and the exact rain |
|---|---|---|---|
| Boosted trees | 34% | 44% | 65% |
| Blend of three | 33% | 47% | 68% |
| GRU network | 30% | 40% | 63% |
| Transformer | 28% | 42% | 66% |
| Logistic regression | 27% | 38% | 64% |
| Plain neural network | 27% | 40% | 63% |
| Similar corners | 26% | 37% | 61% |
| Random forest | 23% | 46% | 69% |

The plain list of past floods found 54%, and list x exact rain found 63%. Nobody has the exact rain before a storm, so the last column is a ceiling. Plain accuracy is misleading: always answering "dry" is right 98.4% of the time.

## Eighth pass: does the 2026 result hold in 2025?
Not fully. The same models and settings, trained before 2025 and tested on 2025. Code: `src/year_test.py`, `src/more_checks.py`.

| Method | 2025 (83 floods) | 2026 (239 floods) | Both years |
|---|---|---|---|
| List of past floods | 31% | 54% | 48% (39 to 61%) |
| 311 flood calls | 24% | 34% | 32% (26 to 39%) |
| Best model, no flood record (boosted trees) | 34% | 34% | 34% (28 to 42%) |
| Blend of three, with record | 37% | 47% | 44% (38 to 52%) |
| Boosted trees, with record | 37% | 44% | 42% (35 to 52%) |
| Blend of three, with record and exact rain | 49% | 68% | 63% (55 to 77%) |

- **The list and the best models with the record are tied.** Over both years the gap between the list and the blend is -5 to 16 points.
- One storm caused 61 of the 83 floods in 2025, so neither year is strong evidence alone.
- **The forecast finding held.** With the exact rain, every model passed the list in both years.
- **Blind spot.** In 2026 the list caught 130 of 160 floods at corners that had flooded before, and 0 of 79 at corners that had not. In 2025, 57 of 83 floods were a corner's first.
- **Some concentration is luck.** The worst 20% of corners had 81% of all floods. If every corner were equally risky, it would still be about 56%.
- **A different score favors models.** Flagging the riskiest 5% of cases in a year, boosted trees with the record found 47% and 29%, against 11% and 21% for the list. The models see the forecast and the list does not.
- **Leak check.** Trained on shuffled answers, the models found 21 to 30%, near luck.
- **Small peeks.** Corners needed 0.2 inches of real rain to count (97% kept in 2026 flood storms). The main test adds up the forecast over the storm's true length, which helps the models.

## Ninth pass: a full audit
Code: `src/audit.py`, `src/tuning_test.py`.

- **Rebuilt from raw files with separate code.** Same 347 storms, 429 corners and 379 floods. Every flood label and flood history matched. 13 of about 34,000 pairs differed, at the edge of the 0.2 inch rule, and none held a flood.
- **Times line up.** Rain is heaviest in the same hour that floods start.
- **Tuning did not break the tie.** 51 setups, picked on the two years before each test year: 43% against 48% for the list.
- **The list's formula is not special.** Six versions found 49 to 52% over both years.
- **Ranges were too narrow.** Redrawing corners as well as storms, the list's lead over the best model with no record is -1 to 31 points. Likely, not proven. The exact-rain result still holds for the blend (4 to 29 points ahead of the list).
- **Fixed:** "clearly beat" is gone from the paper, and 36 checks per flood is now 37.

## Is a live map useful? The critical view
**For:** emergency managers do use live flood data. Drivers face real danger: over 60% of US flash flood deaths from 1996 to 2014 involved vehicles.

**Against:**
1. It is late, as shown above.
2. For every right corner it can flag 20 wrong ones. Crews would stop trusting it.
3. Where a sensor exists, the sensor is better than a guess. New York already has about 450.
4. FloodMapp sells street-level maps. Google gives city flood forecasts away free.
5. Nobody who would use it has been interviewed.

**Verdict: do not build a live-map company on this.** Keep the replay as a demo of what was learned.

## What is worth trying next
**A pre-storm trouble-corner list for cities with no sensors.** The best evidence here says a flood record is worth more than any other data we had. Most cities have no measured history, only 311 calls that miss about two thirds of ordinary floods. The open problem is building that history cheaply.

1. Talk to 5 drainage or emergency workers. Ask how they choose drains today.
2. Send the San Francisco cleaning-records request.
3. Stop if they already have a list they trust.
