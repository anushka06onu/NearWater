# NearWater

**Finding small ponds near homes in Bangladesh from free satellite images, to support child drowning prevention.**

NearWater is a student computer vision project. It detects small ponds in Sentinel-2 satellite images and shows which buildings stand within 20 metres of one.

[![Tests](https://github.com/anushka06onu/NearWater/actions/workflows/tests.yml/badge.svg)](https://github.com/anushka06onu/NearWater/actions/workflows/tests.yml)

In a final test on ten places it had never seen, NearWater found **55% of 5,734 mapped ponds**. A standard water index found 13%. It still makes many false alarms, and this page says where.

The full details are in the [technical report](docs/NearWater-report.pdf).

![Sample map of one test area in Banshkhali](sample_map.png)

*One test area in Banshkhali. Yellow: ponds in the open map. Cyan: water flagged by the model. Red: buildings within 20 m of a mapped pond.*

## Why this matters

In a [study of drowning in Bangladesh](https://eprints.whiterose.ac.uk/id/eprint/211047/1/Epidemiology%20of%20Drowning%20in%20Bangladesh%20An%20Update.pdf):

- children aged 1–4 had by far the highest drowning death rate, at 121.5 per 100,000 per year;
- 66% of drownings, fatal and non-fatal, happened in ponds;
- about 73% happened within 20 m of the victim's home.

Knowing where homes and small ponds sit close together could help prevention groups decide where to look first.

## The computer vision problem

A Sentinel-2 pixel covers 10 m x 10 m, so a 300 m² family pond is only about three pixels. Trees, shade and algae change its colour, and wet fields can look like water. Standard water indices work well on rivers and miss most of these ponds.

## How it works

1. **Images.** Download four clear Sentinel-2 images from one dry season, and check that each one covers the whole area.
2. **Labels.** Draw the pond outlines from the open map at 2 m, then work out how much of each 5 m square is water.
3. **Network.** Train a small U-Net (about 350,000 parameters) to map water on a 5 m grid, twice as fine as the images. It trains on an ordinary processor in about ten to twenty minutes.
4. **Homes.** Measure the distance from each building to the nearest mapped pond.
5. **Ranking.** List the 500 m squares with the most buildings within 20 m of a pond.

## Results

### Final test on ten new places

The network, its cut-off, the ten places and the scoring were [fixed and published](https://github.com/anushka06onu/NearWater/commit/b1cade5) before any result was seen. The test was then run once.

| Method | Mapped ponds found | 95% interval |
|---|---|---|
| **NearWater** | **55%** | 41–67% |
| Gradient-boosted trees | 34% | 15–54% |
| NDWI, flagging the same amount of ground as NearWater | 13% | 6–19% |

When NearWater flags the same amount of ground as the trees, it finds 50% of the ponds, a gain of 9 to 25 percentage points. The intervals come from drawing whole places again, because places differ a lot.

| Place | Mapped ponds | Found, NearWater | Found, trees | Found, NDWI | Flagged spots that are mapped water | AP, NearWater | AP, trees |
|---|---|---|---|---|---|---|---|
| 1 | 310 | 47% | 27% | 0% | 28% | 0.47 | 0.25 |
| 2 | 608 | 41% | 13% | 10% | 14% | 0.22 | 0.11 |
| 3 | 333 | 57% | 63% | 7% | 8% | 0.12 | 0.10 |
| 4 | 307 | 42% | 16% | 0% | 57% | 0.57 | 0.50 |
| 5 | 306 | 25% | 28% | 3% | 62% | 0.45 | 0.59 |
| 6 | 1,040 | 50% | 3% | 5% | 31% | 0.09 | 0.06 |
| 7 | 798 | 89% | 81% | 26% | 20% | 0.55 | 0.55 |
| 8 | 810 | 76% | 64% | 29% | 44% | 0.54 | 0.46 |
| 9 | 601 | 42% | 20% | 9% | 30% | 0.29 | 0.26 |
| 10 | 621 | 37% | 16% | 13% | 46% | 0.79 | 0.83 |

- **It works in new places, but unevenly.** It found between 25% and 89% of the mapped ponds.
- **There are many false alarms.** In most places, fewer than half of the flagged spots are mapped water. Place 3 is the worst, at 8%. Some of these spots may be ponds the map misses.
- **The trees are better in some places.** They find more ponds in places 3 and 5, and have the better average precision (AP) in places 5 and 10. AP measures how well a method separates water from land over all cut-offs.
- **The places are not a random sample of the country.** Each needed at least 300 mapped ponds, so that there was something to test against.

The places are listed in [`config.py`](config.py), and the results are in [`fresh_test.json`](fresh_test.json). These places will never be used for training or for choosing settings.

### Five test areas used during development

The network trains on 25 areas: 16 with many mapped ponds and nine of marsh, salt field and crop field, which look like water. Seven more areas are used to choose settings. It was tested after each version on five other areas, each about 5 km x 5 km.

NearWater is compared with NDWI, a standard water index that is allowed to flag the same amount of ground. A pond counts as found when at least half of it is flagged.

| Pond size | Mapped ponds | Found by NearWater | Found by NDWI |
|---|---|---|---|
| 100–300 m² | 2,117 | 16% | 2% |
| 300–600 m² | 2,040 | 40% | 5% |
| 600–1,200 m² | 1,718 | 60% | 11% |
| 1,200–20,000 m² | 2,265 | 62% | 36% |
| **All** | **8,140** | **44%** | **14%** |

| Test area | Ponds found, NearWater | Ponds found, NDWI | Flagged spots that are mapped water | AP, NearWater | AP, NDWI |
|---|---|---|---|---|---|
| Barishal | 39% | 10% | 53% | 0.59 | 0.36 |
| Patuakhali | 42% | 2% | 15% | 0.82 | 0.64 |
| Satkhira | 31% | 28% | 29% | 0.37 | 0.53 |
| Banshkhali | 43% | 4% | 52% | 0.67 | 0.17 |
| Pekua | 78% | 25% | 48% | 0.73 | 0.32 |

The network was trained three times from different random starts. It found 44%, 44% and 43% of the ponds, so the result does not depend on luck.

In these five areas, 20,447 of 62,802 buildings (33%) are within 20 m of a mapped pond. Full results are in [`results.json`](results.json).

### Stronger baselines

| Method | Ponds found | NearWater, flagging the same amount of ground |
|---|---|---|
| Gradient-boosted trees, trained on the same areas and labels | 38% | 41% |
| Water class of ESA WorldCover 2021, a published 10 m map | 10% | 11% |

These numbers are also for the five test areas, where NearWater is only a little better than the trees. In Satkhira the published map is better: at the same number of ponds found, more of its spots are right. Outside Satkhira it finds almost no small ponds. Details are in [`baselines.json`](baselines.json).

### Three versions

The first version trained only on areas with many ponds, and it often marked marshes, salt fields and wet crop fields as water. The second added nine areas of that kind, but then missed most shrimp ponds in Satkhira, which look much like salt fields. The third added four areas with shrimp ponds and kept the four image dates in order, so the network can use how the water changes through the season.

| | First | Second | Third, current |
|---|---|---|---|
| Mapped ponds found, all five test areas | 45% | 39% | 44% |
| Mapped ponds found, Satkhira | **43%** | 16% | 31% |
| Mapped ponds found, the other four areas | 46% | 48% | **49%** |
| Known dry ground flagged by mistake: marsh, salt and crop area kept back from training | 10%, 12%, 3% | 1%, 2%, 2% | **0.5%, 0.6%, 2%** |
| Flagged spots that are ponds, land like the training areas | 34% | **51%** | 43% |
| Flagged spots that are ponds, unfamiliar land | 8% | 20% | **24%** |

The last two rows come from the check described below. Their differences between the second and third versions are within the margin of error. The third version recovers about half of what was lost in Satkhira.

## Check against sharper images

The open map is incomplete, so a flagged spot that is not on it could be a real pond or a mistake. To find out more, samples of flagged spots were compared with openly licensed images about 30 times finer (0.3 m).

**How it was done**

1. The network was run on seven new areas that are never used for training or for choosing settings. Three were drawn at random between Dhaka and Cumilla, where the land is like the training areas. The other four are unfamiliar: three random places in the north and one coast covered by salt fields.
2. Flagged spots were drawn at random, mixed with the same kind of outlines moved to unflagged ground nearby, and shuffled.
3. Each picture was labelled as pond, other open water, wet land, not water, or unsure, without knowing whether the spot had been flagged.

The check was done once for each version, with a fresh random sample each time: 237, 222 and 232 pictures. The first check showed the problem with open land that the new training areas were added to fix. Before the first check, a set of pictures from the unfamiliar areas only was dropped before any labels were given, because its colours were wrong and it held no land like the training areas.

**Who labelled the pictures.** The labels were given by a general AI vision model that looked at every picture. They were not given by a person, no person has reviewed them yet, and nobody visited the places. Please read the numbers as a first estimate.

Results for the current network:

| What the picture shows | Flagged, familiar land | Flagged, unfamiliar land | Not flagged, all areas |
|---|---|---|---|
| **Pond** | **43 (43%)** | **18 (24%)** | **1 (2%)** |
| River, canal or other open water | 12 (12%) | 18 (24%) | 3 (5%) |
| Wet land, such as marsh, flooded fields and salt fields | 5 (5%) | 26 (35%) | 13 (22%) |
| Not water | 34 (34%) | 11 (15%) | 40 (69%) |
| Unsure | 6 (6%) | 1 (1%) | 1 (2%) |
| Pictures | 100 | 74 | 58 |

- **It finds ponds that the open map misses.** Of the 43 ponds seen on familiar land, 42 are not on the open map.
- **Fewer than half of the flagged spots are ponds on familiar land** (95% interval 34–53%). The most common mistake is dry or planted land.
- **It is still not reliable on unfamiliar land**, where about one flagged spot in four is a pond (95% interval 16–35%).
- **Most ponds were kept and most mistakes dropped.** Of the spots from the first check, the current network still flags 34 of 41 ponds, but only 39 of 111 spots on wet land or dry ground.

The sharp images are from 2022 or earlier in six areas and from March 2023 on the coast, while the satellite images are from 2025–2026. Some ponds will have been dug, filled or dried out in between.

The pictures, labels and scores are in [`check/`](check). Anyone can label the pictures again on the [review page](docs/review.html), without seeing the first labels, and compare the two sets.

## Limitations

- **Small ponds are still hard.** A pond under 300 m² covers three satellite pixels or fewer, and most of these are missed.
- **There are many false alarms.** In three of the five test areas, more than half of the flagged spots are not on the open map. The check above suggests that some are real ponds the map misses, and that many are mistakes.
- **Satkhira is weak.** The network finds 31% of mapped ponds there, and both NDWI and the published map separate water from land better. Its large, shallow farm ponds look like salt fields.
- **It should only be used on land like the training areas.** The five test areas were chosen because many ponds are already mapped there. Results in marshes, salt fields and areas of shrimp farms are much worse. Some training areas are in the same region as a test area.
- **The five test areas were not looked at only once.** Results on them were seen after each version, and the weak result in Satkhira is the reason shrimp pond areas were added. The final test on ten new places was run to correct for this.
- **It maps distance to water, not drowning risk.** Nothing has been checked on the ground.

## Website

The website is in [`docs/`](docs). It compares the satellite image with the marked map, lets you explore the five test areas, and lists where to look first, with a CSV download. It also runs the network live in your browser on the ten places of the final test. To see it on your computer, download this repository and open `docs/index.html`. No installation is needed.

## Run it yourself

Python 3.10 or newer is needed. No GPU, account or payment is required.

```bash
pip install -r requirements.txt
python -m pytest           # quick tests, no download needed (pip install pytest)
python run.py --download --reuse   # download the data and test the trained network in model/
python run.py              # train again, which replaces the trained network
python fresh_test.py --download    # the final test on ten new places
python homes_map.py        # count buildings near ponds and draw the sample map
python build_web_map.py    # rebuild the data for the website
python baselines.py         # compare with gradient-boosted trees and a published map
python sharp_check.py score check/third   # score the check against sharper images
python sharp_check.py agree check/third answers_person.csv   # compare with labels from the review page
```

| File | Purpose |
|---|---|
| `config.py` | Study areas and settings |
| `sentinel.py` | Downloads satellite images |
| `landcover.py` | Downloads the land cover map and mapped salt fields |
| `overture.py` | Downloads pond and building outlines |
| `features.py` | Builds the inputs and labels |
| `network.py` | The neural network and its training |
| `run.py` | Trains and tests the network |
| `baselines.py` | Compares the network with two stronger baselines |
| `fresh_test.py` | Runs the final test on ten new places |
| `stability.py` | Tests networks trained from different random starts |
| `homes_map.py` | Finds buildings near ponds and draws the sample map |
| `build_web_map.py` | Writes the data for the website |
| `build_demo.py` | Writes the data for the live demo and the review page |
| `sharp_check.py` | Prepares and scores the check against sharper images |
| `check/` | Pictures, labels and scores of that check |
| `model/` | The trained network |
| `tests/` | Automatic tests, run on every push |
| `report/` | Source of the technical report |
| `docs/` | The website and the report |

## Data and credits

| Data | Source | Terms |
|---|---|---|
| Satellite images | [Sentinel-2 on AWS](https://registry.opendata.aws/sentinel-2-l2a-cogs/) | Contains modified Copernicus Sentinel data 2025–2026 |
| Land cover, for training | [ESA WorldCover 2021](https://esa-worldcover.org). © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium | CC BY 4.0 |
| Pond and salt field outlines | [Overture Maps](https://overturemaps.org), from © OpenStreetMap contributors | ODbL |
| Building outlines | Overture Maps, from OpenStreetMap, Google and Microsoft | ODbL |
| Sharp images in `check/` | [Maxar Open Data Program](https://registry.opendata.aws/maxar-open-data), accessed on 27 December 2026. © Maxar Technologies | CC BY-NC 4.0 |
| Website font | [Anek](https://github.com/EkType/Anek) | SIL Open Font License |

## Licence

The code and the trained network are under the [MIT licence](LICENSE). It does not cover the data and pictures, which keep the terms in the table above. The pictures in `check/` and in the report's figure may not be used commercially.

## Author

Fateha Hossain Anushka ([@anushka06onu](https://github.com/anushka06onu))
