# NearWater

**Finding small ponds near homes in Bangladesh from free satellite images, to support child drowning prevention.**

NearWater is a student computer vision project. It detects small ponds in Sentinel-2 satellite images and shows which buildings stand within 20 metres of one.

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
3. **Network.** Train a small U-Net (about 350,000 parameters) to map water on a 5 m grid, twice as fine as the images. It trains on an ordinary processor in about ten minutes.
4. **Homes.** Measure the distance from each building to the nearest mapped pond.
5. **Ranking.** List the 500 m squares with the most buildings within 20 m of a pond.

## Results

The network trains on 12 areas with many mapped ponds and nine areas of marsh, salt field and crop field, which look like water. Seven more areas are used to choose settings. It is then tested on five areas it has never seen, each about 5 km x 5 km.

The baseline is NDWI, a standard water index. It is allowed to flag the same amount of ground as the network, so the comparison is fair. A pond counts as found when at least half of it is flagged.

| Pond size | Mapped ponds | Found by NearWater | Found by NDWI |
|---|---|---|---|
| 100–300 m² | 2,117 | 13% | 1% |
| 300–600 m² | 2,040 | 37% | 2% |
| 600–1,200 m² | 1,718 | 57% | 7% |
| 1,200–20,000 m² | 2,265 | 52% | 25% |
| **All** | **8,140** | **39%** | **9%** |

| Test area | Ponds found, NearWater | Ponds found, NDWI | Flagged spots that are mapped water | AP, NearWater | AP, NDWI |
|---|---|---|---|---|---|
| Barishal | 39% | 10% | 51% | 0.60 | 0.36 |
| Patuakhali | 37% | 1% | 19% | 0.81 | 0.64 |
| Satkhira | 16% | 9% | 32% | 0.37 | 0.53 |
| Banshkhali | 44% | 4% | 53% | 0.67 | 0.17 |
| Pekua | 77% | 25% | 49% | 0.73 | 0.32 |

Average precision (AP) measures how well each method separates water from land over all cut-offs. Higher is better.

In these five areas, 20,447 of 62,802 buildings (33%) are within 20 m of a mapped pond. Full results are in [`results.json`](results.json).

### What training on open land changed

An earlier version of the network trained only on the 12 pond areas. It often marked marshes, salt fields and wet crop fields as water, so nine areas of that kind were added to the training.

| | Before | After |
|---|---|---|
| Flagged spots that are ponds, land like the training areas | 34% | **51%** |
| Flagged spots that are ponds, unfamiliar land | 8% | **20%** |
| Known dry ground flagged by mistake: marsh, salt and crop area kept back from training | 10%, 12%, 3% | **1%, 2%, 2%** |
| Mapped ponds found, four test areas without Satkhira | 46% | 48% |
| Mapped ponds found, Satkhira | **43%** | 16% |

The first two rows come from the check described below. The cost is in Satkhira, where large, shallow shrimp and fish ponds look much like salt fields. The network now misses most of them. Three training settings were compared on the areas kept for choosing settings. They found ponds about equally well there, and the one with the fewest false alarms was kept.

## Check against sharper images

The open map is incomplete, so a flagged spot that is not on it could be a real pond or a mistake. To find out more, samples of flagged spots were compared with openly licensed images about 30 times finer (0.3 m).

**How it was done**

1. The network was run on seven new areas that are never used for training or for choosing settings. Three were drawn at random between Dhaka and Cumilla, where the land is like the training areas. The other four are unfamiliar: three random places in the north and one coast covered by salt fields.
2. Flagged spots were drawn at random, mixed with the same kind of outlines moved to unflagged ground nearby, and shuffled.
3. Each picture was labelled as pond, other open water, wet land, not water, or unsure, without knowing whether the spot had been flagged.

The check was done twice, with a fresh random sample each time: 237 pictures for the earlier network and 222 for the current one. The first check showed the problem with open land that the new training areas were added to fix. Before the first check, a set of pictures from the unfamiliar areas only was dropped before any labels were given, because its colours were wrong and it held no land like the training areas.

**Who labelled the pictures.** The labels were given by a general AI vision model that looked at every picture. They were not given by a person, no person has reviewed them yet, and nobody visited the places. Please read the numbers as a first estimate.

Results for the current network:

| What the picture shows | Flagged, familiar land | Flagged, unfamiliar land | Not flagged, all areas |
|---|---|---|---|
| **Pond** | **52 (51%)** | **13 (20%)** | **1 (2%)** |
| River, canal or other open water | 10 (10%) | 7 (11%) | 3 (6%) |
| Wet land, such as marsh, flooded fields and salt fields | 16 (16%) | 32 (48%) | 10 (19%) |
| Not water | 20 (20%) | 12 (18%) | 40 (74%) |
| Unsure | 4 (4%) | 2 (3%) | 0 |
| Pictures | 102 | 66 | 54 |

- **It finds ponds that the open map misses.** Of the 52 ponds seen on familiar land, 49 are not on the open map.
- **About half of the flagged spots are ponds on familiar land** (95% interval 41–60%).
- **It is still not reliable on unfamiliar land**, where one flagged spot in five is a pond (95% interval 12–31%).
- **The mistakes dropped, not the ponds.** Of the spots from the first check, the current network still flags 38 of 41 ponds, but only 35 of 111 spots on wet land or dry ground.

The sharp images are from 2022 or earlier in six areas and from March 2023 on the coast, while the satellite images are from 2025–2026. Some ponds will have been dug, filled or dried out in between.

The pictures, labels and scores are in [`check/`](check), so anyone can review them.

## Limitations

- **Small ponds are still hard.** A pond under 300 m² covers three satellite pixels or fewer, and most of these are missed.
- **There are many false alarms.** In every area except Barishal and Banshkhali, more than half of the flagged spots are not on the open map. The check above suggests that some are real ponds the map misses, and that many are mistakes.
- **Satkhira is weak.** The network finds only 16% of mapped ponds there, and NDWI separates water from land better. Its large, shallow farm ponds look like salt fields.
- **It should only be used on land like the training areas.** The five test areas were chosen because many ponds are already mapped there. Results in marshes, salt fields and areas of shrimp farms are much worse. Some training areas are in the same region as a test area.
- **It maps distance to water, not drowning risk.** Nothing has been checked on the ground.

## Website

The website is in [`docs/`](docs). It compares the satellite image with the marked map, lets you explore the five test areas, and lists where to look first, with a CSV download. To see it on your computer, download this repository and open `docs/index.html`. No installation is needed.

## Run it yourself

Python 3.10 or newer is needed. No GPU, account or payment is required.

```bash
pip install -r requirements.txt
python run.py --download   # download the data, train and test
python run.py --reuse      # test the saved network again
python homes_map.py        # count buildings near ponds and draw the sample map
python build_web_map.py    # rebuild the data for the website
python sharp_check.py score check/second  # score the check against sharper images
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
| `homes_map.py` | Finds buildings near ponds and draws the sample map |
| `build_web_map.py` | Writes the data for the website |
| `sharp_check.py` | Prepares and scores the check against sharper images |
| `check/` | Pictures, labels and scores of that check |
| `docs/` | The website |

## Data and credits

| Data | Source | Terms |
|---|---|---|
| Satellite images | [Sentinel-2 on AWS](https://registry.opendata.aws/sentinel-2-l2a-cogs/) | Contains modified Copernicus Sentinel data 2025–2026 |
| Land cover, for training | [ESA WorldCover 2021](https://esa-worldcover.org). © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium | CC BY 4.0 |
| Pond and salt field outlines | [Overture Maps](https://overturemaps.org), from © OpenStreetMap contributors | ODbL |
| Building outlines | Overture Maps, from OpenStreetMap, Google and Microsoft | ODbL |
| Sharp images in `check/` | [Maxar Open Data Program](https://registry.opendata.aws/maxar-open-data), accessed on 27 December 2026. © Maxar Technologies | CC BY-NC 4.0 |
| Website font | [Anek](https://github.com/EkType/Anek) | SIL Open Font License |

## Author

Fateha Hossain Anushka ([@anushka06onu](https://github.com/anushka06onu))
