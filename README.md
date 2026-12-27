# NearWater

**Finding small ponds near homes in Bangladesh from free satellite images, to support child drowning prevention.**

NearWater is a student computer vision project. It detects small ponds in Sentinel-2 satellite images and shows which buildings stand within 20 metres of one.

![Sample map of one test area in Banshkhali](sample_map.png)

*One test area in Banshkhali. Yellow: ponds in the open map. Cyan: pixels flagged by the model. Red: buildings within 20 m of a mapped pond.*

## Why this matters

In a [study of drowning in Bangladesh](https://eprints.whiterose.ac.uk/id/eprint/211047/1/Epidemiology%20of%20Drowning%20in%20Bangladesh%20An%20Update.pdf):

- children aged 1–4 had by far the highest drowning death rate, at 121.5 per 100,000 per year;
- 66% of drownings, fatal and non-fatal, happened in ponds;
- about 73% happened within 20 m of the victim's home.

Knowing where homes and small ponds sit close together could help prevention groups decide where to look first.

## The computer vision problem

A Sentinel-2 pixel covers 10 m x 10 m, so a 300 m² family pond is only about three pixels. Trees, shade and algae change its colour, and wet fields can look like water. Standard water indices work well on rivers and miss most of these ponds.

## How it works

1. **Images.** Download clear Sentinel-2 images from the dry season.
2. **Labels.** Draw the pond outlines from the open map at 2 m, then work out how much of each 10 m pixel is water.
3. **Features.** For each pixel, use its colour and infrared values, three spectral indices, and the averages around it.
4. **Model.** Train a gradient-boosted tree classifier. It runs on an ordinary laptop with no GPU.
5. **Homes.** Measure the distance from each building to the nearest mapped pond.

## Results

There are five test areas of about 5 km x 5 km. The model trains on four and is tested on the fifth, and this is repeated for each area. A pond counts as found when at least half of it is flagged.

The baseline is NDWI, a standard water index. It is allowed to flag the same number of pixels as the model, so the comparison is fair.

| Pond size | Mapped ponds | Found by NearWater | Found by NDWI |
|---|---|---|---|
| 100–300 m² | 2,117 | 21% | 8% |
| 300–600 m² | 2,039 | 38% | 11% |
| 600–1,200 m² | 1,718 | 42% | 16% |
| 1,200–20,000 m² | 2,266 | 47% | 26% |

In these five areas, 20,447 of 62,802 buildings (33%) are within 20 m of a mapped pond.

Results for each area are in [`results.json`](results.json).

## Limitations

- **Most ponds are still missed**, especially those under 300 m².
- **Results vary by place.** The model fails in Pekua, and in Satkhira it ranks pixels less well than NDWI.
- **There are many false alarms.** Some may be real ponds that the open map does not include, and wet fields are another likely cause.
- **The test areas are not random.** They were chosen because their maps are more complete, so results elsewhere may be worse.
- **It maps distance to water, not drowning risk.** Nothing has been checked on the ground.

## Run it yourself

Python 3.10 or newer is needed. No account or payment is required.

```bash
pip install -r requirements.txt
python run.py --download   # download the data, train and test
python run.py              # train and test again
python homes_map.py        # count buildings near ponds and draw the sample map
```

| File | Purpose |
|---|---|
| `config.py` | Study areas and settings |
| `sentinel.py` | Downloads satellite images |
| `overture.py` | Downloads pond and building outlines |
| `features.py` | Builds the model inputs and labels |
| `run.py` | Trains and tests the model |
| `homes_map.py` | Finds buildings near ponds and draws the map |

## Data and credits

| Data | Source | Terms |
|---|---|---|
| Satellite images | [Sentinel-2 on AWS](https://registry.opendata.aws/sentinel-2-l2a-cogs/) | Contains modified Copernicus Sentinel data 2025–2026 |
| Pond outlines | [Overture Maps](https://overturemaps.org), from © OpenStreetMap contributors | ODbL |
| Building outlines | Overture Maps, from OpenStreetMap, Google and Microsoft | ODbL |

## Author

Fateha Hossain Anushka ([@anushka06onu](https://github.com/anushka06onu))
