# Check against sharper images

`first/`, `second/` and `third/` hold the checks of the three versions of the network. The third is the current one. Each has its own random sample.

| File | Contents |
|---|---|
| `001.jpg` and so on | Pictures of 120 m x 120 m, centred on each spot |
| `answers.csv` | The label given to each picture |
| `key.csv` | Area, position and outline of each spot, whether NearWater flagged it, and whether the open map has water there |
| `areas.json` | Number of flagged spots and share of ground flagged in each area |
| `score.json` | The results, written by `python sharp_check.py score <folder>` |
| `recheck.json` | In `first/` and `second/`: how many of their spots the current network still flags |

## Rules for the labels

- **pond**: an enclosed body of water, including one partly covered by plants
- **open water**: a river, canal, lake or other water that continues past the picture
- **wet land**: marsh, flooded field, salt field or water covered by plants
- **not water**: anything else
- **unsure**: the picture does not settle it, for example a pale pit that may be dry

A spot counts as water when about half of its outline lies on it. A shift of about 10 m is allowed, because the two kinds of image do not line up exactly.

The labels were given by a general AI vision model, not by a person, and no person has reviewed them yet. To review them, run `python sharp_check.py sheets check/third <folder>`, look at the pages without opening `key.csv`, and write your own `answers.csv`.

## Picture credit

Pictures: Maxar Open Data Program, accessed on 27 December 2026 from https://registry.opendata.aws/maxar-open-data. © Maxar Technologies. Licence: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They were cropped, resampled and brightened. They may not be used commercially.
