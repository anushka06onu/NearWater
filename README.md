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

The network trains on 12 areas. Four more areas are used to choose the cut-off. It is then tested on five areas it has never seen, each about 5 km x 5 km.

The baseline is NDWI, a standard water index. It is allowed to flag the same amount of ground as the network, so the comparison is fair. A pond counts as found when at least half of it is flagged.

| Pond size | Mapped ponds | Found by NearWater | Found by NDWI |
|---|---|---|---|
| 100–300 m² | 2,117 | 16% | 3% |
| 300–600 m² | 2,040 | 40% | 6% |
| 600–1,200 m² | 1,718 | 60% | 14% |
| 1,200–20,000 m² | 2,265 | 66% | 42% |
| **All** | **8,140** | **45%** | **17%** |

| Test area | Ponds found, NearWater | Ponds found, NDWI | Flagged spots that are mapped water | AP, NearWater | AP, NDWI |
|---|---|---|---|---|---|
| Barishal | 38% | 10% | 52% | 0.60 | 0.36 |
| Patuakhali | 35% | 1% | 19% | 0.81 | 0.64 |
| Satkhira | 43% | 39% | 27% | 0.40 | 0.53 |
| Banshkhali | 43% | 4% | 49% | 0.66 | 0.17 |
| Pekua | 76% | 25% | 49% | 0.73 | 0.32 |

Average precision (AP) measures how well each method separates water from land over all cut-offs. Higher is better.

In these five areas, 20,447 of 62,802 buildings (33%) are within 20 m of a mapped pond. Full results are in [`results.json`](results.json).

## Limitations

- **Small ponds are still hard.** A pond under 300 m² covers three satellite pixels or fewer, and most of these are missed.
- **There are many false alarms.** In every area except Barishal, more than half of the flagged spots are not on the open map. Some may be real ponds that the map misses, but this has not been checked.
- **Satkhira remains weak.** NDWI separates water from land better there. A likely reason is its large, shallow farm ponds.
- **The areas are not random.** They were chosen because many ponds are already mapped there, so results elsewhere may be worse. Some training areas are in the same region as a test area.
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
```

| File | Purpose |
|---|---|
| `config.py` | Study areas and settings |
| `sentinel.py` | Downloads satellite images |
| `overture.py` | Downloads pond and building outlines |
| `features.py` | Builds the inputs and labels |
| `network.py` | The neural network and its training |
| `run.py` | Trains and tests the network |
| `homes_map.py` | Finds buildings near ponds and draws the sample map |
| `build_web_map.py` | Writes the data for the website |
| `docs/` | The website |

## Data and credits

| Data | Source | Terms |
|---|---|---|
| Satellite images | [Sentinel-2 on AWS](https://registry.opendata.aws/sentinel-2-l2a-cogs/) | Contains modified Copernicus Sentinel data 2025–2026 |
| Pond outlines | [Overture Maps](https://overturemaps.org), from © OpenStreetMap contributors | ODbL |
| Building outlines | Overture Maps, from OpenStreetMap, Google and Microsoft | ODbL |
| Website font | [Anek](https://github.com/EkType/Anek) | SIL Open Font License |

## Author

Fateha Hossain Anushka ([@anushka06onu](https://github.com/anushka06onu))
