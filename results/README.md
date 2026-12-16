# Published results

Copies of the final reports of the benchmark, with the settings and statistics behind them. The files are copied unchanged from the local `runs/<run_id>/` directories, which are not committed.

| Run | What it is | Report |
|---|---|---|
| `20261215T150512Z` | Main run, the only confirmatory one: rendered photos, full catalog | [report](20261215T150512Z/report/report.md) |
| `20261215T164356Z` | Exploratory: turntable photos | [report](20261215T164356Z/report/report.md) |
| `20261215T183524Z` | Exploratory: rendered photos, small catalog | [report](20261215T183524Z/report/report.md) |
| `20261215T195604Z` | Exploratory: larger caption model (Claude Opus 5.5) | [report](20261215T195604Z/report/report.md) |
| `20261216T071351Z` | Exploratory: open-weight image models (DINOv2, SigLIP 2) on a local GPU, small catalog | [report](20261216T071351Z/report/report.md) |
| `20261216T132709Z` | Exploratory: photos posted by customers, full catalog | [report](20261216T132709Z/report/report.md) |

Each directory holds `report/` (`report.md`, `examples.html`, example images and plots), `summary.json` (everything the report shows), `run_config_*.json` (settings, versions, index hashes), and the statistics: `analysis_*.json`, `metrics_*.csv`, `comparison_*.csv`, `latency_comparison_*.csv`. `examples.html` is viewed best after a download, because GitHub shows its source.

Not included, because of their size: per-query rankings, call logs and query vectors. `DESIGN.md` defines the method and the file formats.

## The customer photos

The photos of run `20261216T132709Z` were screened before any search: of 1,257 photos, 1,000 (79.6%) were kept and 257 (20.4%) rejected, most of them because the product cannot be recognised or only its contents are shown. One kept photo was the shop's own picture and was dropped, which leaves 999. Claude Fable 5.2 did the screening; no person checked the labels. The run is not a paired comparison with the main run, because most of its products are different ones.

## Credit and licence of the images and product data

Apart from the query photos of run `20261216T132709Z`, the example images (`report/assets/` and the thumbnails in `examples.html`) and the product data come from the [Amazon Berkeley Objects (ABO) dataset](https://amazon-berkeley-objects.s3.amazonaws.com/index.html).

- Data: Amazon.com.
- Dataset, archives and benchmark sets: Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora (Amazon.com), Jasmine Collins (UC Berkeley) and Jitendra Malik (UC Berkeley), as the dataset's README gives them.
- Licence: the dataset's files state [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The AWS Open Data registry lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This project uses the data non-commercially, so it satisfies both.
- Changes: some images were resized or re-encoded for the benchmark and for the thumbnails.

The eight query photos shown in the report of run `20261216T132709Z` were posted by customers with their Amazon reviews and come from the [Amazon Reviews 2023 dataset](https://amazon-reviews-2023.github.io/) (McAuley Lab, UC San Diego). The dataset states no licence; its maintainers made it available "primarily for research purposes". The rights stay with the people who took the photos. They were resized and re-encoded, and they are shown only to illustrate the research. The photo set itself is not published.

The Apache License 2.0 of this repository does not cover these images and product data. Nothing here suggests that Amazon, UC Berkeley or the authors endorse this benchmark.
