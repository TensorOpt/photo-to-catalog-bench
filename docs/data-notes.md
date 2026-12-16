# Data notes

Findings of the `DESIGN.md` section 2 data checks (items 1 to 6) and of probes. Every finding has a date, the object keys it rests on and how each number was computed. Items 7 to 10 (model and API checks) are not covered here; they need paid calls and are run later. Item 11 (search-engine deployment path) is a documentation lookup, not a data check, and sits in its own section.

All probes were run on **2026-12-12** against `https://amazon-berkeley-objects.s3.amazonaws.com` (anonymous HTTPS, no AWS tooling, no paid API) with Python 3.13 and Pillow 13.0.0. The scripts live in `scratch/abo_probe/` and the downloads in `scratch/abo/` and `scratch/abo_list/` (gitignored, not committed). Key counts and sizes come from a full `ListObjectsV2` listing of the bucket (1,391,751 keys, `?list-type=2` with continuation tokens, no delimiter, saved as `scratch/abo_list/all_keys.tsv`).

## Stop conditions (summary)

| Condition (`DESIGN.md` section 2) | Hit? | Numbers |
|---|---|---|
| Renders exist only inside the archive | **HIT** | MVR renders are not individual objects. The only individually listed renders are 273 keys of one demo model, `B075X4QMX3`, under `static_html/assets/` (website assets, group `G01C6`). All other renders are only in `archives/abo-benchmark-material.tar` (289,993,809,920 bytes). Item 3. Resolved 2026-12-13: the owner chose `Range` reads into the archive (`DESIGN.md` 3.1). |
| `abo-mvr.csv.xz` has no group IDs | no | Column `group_id`, 29,988 groups. Item 2. |
| Fewer than 300 usable groups | no | 1,205 usable groups (train 446, validation 451, test 308), of 1,334 groups with renders. Item 6. |
| More than a handful of `spin_id`s shared across different MVR groups | resolved | 13 `spin_id`s touched two MVR groups before the `two_mvr_groups` exclusion; after it exactly 1 remains (`f2e5e742`), handled by the §3.4 eligibility rule. Item 6. |

## 1. License

Checked 2026-12-12, keys `LICENSE-CC-BY-4.0.txt` (14,527 bytes), `README.md` (4,132), `listings/README.md`, `images/README.md`, `spins/README.md`, `3dmodels/README.md`, `index.html` (48,296).

- The bucket's license file is the **Creative Commons Attribution 4.0 International Public License** (CC BY 4.0); its first line reads "Creative Commons Attribution 4.0 International Public License". The root `README.md` and the four sub-READMEs say "This work is licensed under the Creative Commons Attribution 4.0 International Public License", and `index.html` says "CC BY 4.0-licensed dataset of Amazon products" and links the CC BY 4.0 badge.
- `grep -i "BY-NC\|NonCommercial\|Non-Commercial"` over the license file, every README and `index.html` finds nothing. The non-commercial (CC BY-NC 4.0) wording of the AWS Open Data registry does not appear anywhere in the bucket.
- Attribution required by the README: credit the data to "Amazon.com"; credit for building the dataset, archives and benchmark sets to Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora (Amazon.com), Jasmine Collins (UC Berkeley) and Jitendra Malik. The README also says "You may not apply legal terms ... that legally restrict others", which is the standard "no additional restrictions" term.
- Answer: **CC BY 4.0 applies in the bucket itself.** The AWS registry listing disagrees (CC BY-NC 4.0); this note cannot resolve that from inside the bucket, so the owner may keep treating the data as non-commercial until the registry entry is checked. Not confirmed: the registry page itself (not read).

## 2. `abo-mvr.csv.xz`

Key `benchmarks/abo-mvr.csv.xz`, 4,149,476 bytes, downloaded in full and decompressed locally (`xz -dc`, 31,339,439 bytes). Script: `scratch/abo_probe/` ad-hoc Python over `csv.DictReader`.

- **Columns:** `split_set, class_id, group_id, image_id, image_type, path, meta`. 352,716 data rows, one header line.
- **`split_set` values (exact labels):** `train`, `val-query`, `val-target`, `test-query`, `test-target`. `image_type` is `image` (catalog image, 196,932 rows) or `render` (155,784 rows).
- **Rows, groups and instances per split** (`class_id` is the instance):

| `split_set` | rows | `image_type` | groups | `class_id`s | render 3D models |
|---|---|---|---|---|---|
| `train` | 298,840 | 187,912 `image`, 110,928 `render` | 29,132 | 49,066 | 4,407 |
| `val-query` | 21,528 | `render` | 529 | 854 | 883 |
| `val-target` | 4,707 | `image` | 529 | 854 | 0 |
| `test-query` | 23,328 | `render` | 327 | 836 | 901 |
| `test-target` | 4,313 | `image` | 327 | 836 | 0 |

  The 836 test instances match the paper. Total groups: 29,988.
- **Group IDs are included** (`group_id`, for example `G000J`), so the relevance groups of 3.5 come straight from this file. A `class_id` belongs to exactly one group; a group can hold several `class_id`s (5,565 groups do).
- **Groups in more than one split: 0.** Every `group_id` appears under exactly one of train, val, test (29,132 + 529 + 327 = 29,988; `val-query` and `val-target` of one group are always both present). Because a group never spans splits, "any row in the validation split" (3.3) is the same as "`split_set` is `val-query` or `val-target`".
- **What the rows carry:**
  - `image` rows: `image_id` is a catalog image ID (an `images.csv.gz` key) and `path` its `images/small/` path; `meta` is `<item_id>[+<item_id>...]:<role>`, where `role` is `main` (46,470), `other` (150,411), `mixed` (12, several items) or the whole meta is `unlisted` (39). `val-target` and `test-target` rows are the catalog images of the evaluation groups (about 10.5 per group).
  - `render` rows: `image_id` is `<3dmodel_id>:env<e>-view<v>` (for example `B01N2PLWIL:env0-view10`), `path` is `<train|test>/<3dmodel_id>/render/<e>/render_<v>.jpg`, `meta` is `azimuth:<n>+elevation:<n>`. The path root `train/` or `test/` does not follow `split_set` (`test-query` rows mostly use `train/`; 2,400 `test-query` and 1,800 `val-query` rows use `test/`). Environment maps `env0`, `env1`, `env2` (52,008, 51,784, 51,992 rows); 5,519 of the 6,191 render models have exactly 24 views (3 environments x 8 views), 288 have 16, the rest more.
  - Candidate renders therefore **are named by `abo-mvr.csv.xz`** (the `render` rows), as 3.1 allows. The 3D model ID equals the listing's `item_id` (checked: `3dmodel_id == item_id` for all 7,960 listings that have a `3dmodel_id`).
- **Renders exist for all three splits:** 478 train groups (110,928 rows, 4,407 models), 529 validation groups (883 models), 327 test groups (901 models); 1,334 groups in total (the paper's 1,334).
- **Render models under two groups:** 12 render models have `render` rows under two different MVR groups with different `class_id`s (for example `B07DB92GM8` in `G0DI9` and `G0EZU`; `B07JKJSJB1` in `G0EEM` and `G0PC0`; `B0714MJKX2`), computed from the `render` rows (`image_id` model part against `group_id` and `class_id`; `scratch/abo_probe/final2.py`).
- **Query pool per group:** one group holds 1 to many render models (734 groups have 1, 287 have 2, 123 have 3, 83 have 4, 25 have 6, 23 have 5, a few more).

## 3. Rendered query images (BG renders)

**Result: the renders are NOT exposed as individual objects. Stop condition hit.**

Checked 2026-12-12 with a full bucket listing (1,391,751 keys), a complete listing of `3dmodels/`, tar header reads and HEAD requests.

- **Bucket layout** (keys, objects, bytes, from the full listing): `3dmodels/original/` 7,953 `.glb` files, 165,629,968,372 bytes (no render files); `images/small/` 398,212 objects, 2,941,213,940 bytes; `images/original/` 398,212 objects, 117,959,191,034 bytes; `spins/original/` 586,584 objects, 41,984,257,720 bytes; `listings/metadata/` 16 files, 87,437,341 bytes; `benchmarks/` 1 object (`benchmarks/abo-mvr.csv.xz`); `archives/` 7 objects, `static_html/` 754 objects.
- **Key search:** the 1,391,751 keys contain 275 keys with "render" in them. 273 are `static_html/assets/B075X4QMX3/render/<e>/render_<n>.jpg` (one demo model of the website, in group `G01C6`, validation) and 2 are website images (`render_collection_bright*.png/.jpg`). No `train/`, `test/` or `benchmarks/<model>/render/...` key exists. The MVR `path` values (for example `train/B01N2PLWIL/render/0/render_10.jpg`) match no key of the listing under any prefix.
- **Where the renders are:** `archives/abo-benchmark-material.tar`, 289,993,809,920 bytes (HEAD: `Content-Length: 289993809920`, `Accept-Ranges: bytes`). Its members are `abo-benchmark-material/<3dmodel_id>/<kind>/...` with kinds `base_color`, `depth`, `metallic_roughness`, `normal`, `render` (`render/<e>/render_<n>.jpg`), `segmentation` and `metadata.json`. Read by hopping 700 tar headers from offset 0 with 512-byte `Range` reads (model `B07QVRRMLK`: 277 header entries under `render/` (directories and files; the files about 60 KB each, for example 59,612 and 60,494 bytes, the first one, `render/1/render_51.jpg`, has its data at offset 6,199,296); its `base_color`, `depth`, `metallic_roughness`, `normal` and `segmentation` blocks sit around them).
- **Coverage of the MVR models, sampled:** 80 random 256 KiB `Range` reads (`scratch/abo_probe/tarsample.py`, seed 1, 20,971,520 bytes) found tar headers of 80 distinct models; 63 of them (79%) are MVR render models (44 train, 12 `val-query`, 7 `test-query`), so the archive holds renders for all three splits. A full member count was not taken (the tar has no index; counting would need millions of header reads), so exact coverage of the 6,191 render models in the tar is **could not confirm**; it is only sampled.
- **Consequence for `bench data fetch`:** selective fetch of individual renders as described in 3.1 is not possible. The only options are downloading the 290 GB archive or reading members with `Range` requests (the tar is uncompressed and the member layout is predictable per model only after reading its headers; a model's `render/` block starts at a header offset that is not listed anywhere). **Resolved 2026-12-13: the owner chose `Range` reads into the archive; `DESIGN.md` 3.1 ("Renders come out of the archive") specifies the mechanism.**
- **Other archives:** the other archives checked (`abo-listings.tar`, `abo-images-small.tar`, `abo-images-original.tar`, `abo-spins.tar`) all start with the layout of their individual objects (`listings/metadata/...`, `images/small/<xx>/...`, `images/original/<xx>/...`, `spins/original/<xx>/<spin_id>/...`) plus `LICENSE-CC-BY-4.0.txt`; the archives add nothing the individual objects lack.

### Render archive walk (2026-12-13)

Capped trial walk of the tar headers of `archives/abo-benchmark-material.tar` (object key `archives/abo-benchmark-material.tar`, 289,993,809,920 bytes) to measure whether reading only the needed members with `Range` is feasible. Script `scratch/abo_probe/tarwalk.py` (stdlib `http.client`, one persistent HTTPS connection through the session proxy, sequential, 512-byte `Range` read per header, hop `data_offset + ceil(size/512)*512`; handles ustar prefix, base-256 sizes, pax `x`/`g` and GNU `L`/`K` records). Outputs in `scratch/abo_walk/` (`members.tsv` with name, data offset, size, typeflag; `summary.json`), statistics script `scratch/abo_probe/walkstats.py`, sample fetch `scratch/abo_probe/tarsamples.py` (3 renders into `scratch/abo_walk_samples/`). Python 3.13, Pillow 13.0.0. Anonymous, free public reads.

- **Walk:** capped at 50,000 members or 30 minutes; the time cap hit first. 42,866 members (42,283 files, 583 directories) in 1,800.0 s = 42,866 requests, 23.8 requests/s (about 42 ms per header read; the first 300 ran at 26/s), 21,947,392 bytes transferred (512 per request), 1 reconnect (`RemoteDisconnected`, retried). Archive offset reached 2,228,096,000, which is 0.768% of the archive.
- **Estimate for the full walk** (assumption: the first 59 models are typical; members per byte and request rate stay constant): 42,866 / 2,228,096,000 x 289,993,809,920 = about 5.58 million members, so about 5.58 million requests (members include directory entries), about 65 hours at 23.8 requests/s (about 2.7 days), about 2.9 GB of header traffic. The walk would **not** finish within 2 hours (it would need about 30x the rate, or 30 parallel connections, which a sequential walk cannot do, because each header offset depends on the previous one). One model is about 37.7 MB of archive on average (2,228,096,000 / 59.1 models), which gives about 7,700 models; the `3dmodels/` listing has 7,953 `.glb`.
- **Layout per model** (58 complete models plus the 59th, cut by the cap; 54 have 729 files and 4 have 638, see below):
  - Path pattern `abo-benchmark-material/<3dmodel_id>/<kind>/[<e>/]<kind>_<n>.<ext>`. Kinds and file counts per complete model: `base_color` 91 `.jpg` (mean 18 KB), `depth` 91 `.exr` (mean 42 KB), `metallic_roughness` 91 `.jpg` (18 KB), `normal` 91 `.png` (182 KB), `segmentation` 91 `.jpg` (13 KB), `render` 273 `.jpg` (91 views x 3 environments, mean 47.7 KB, 15 to 102 KB, 512 x 512 RGB), and one `metadata.json` (about 55 KB), 729 files in all. The archive also starts with `LICENSE-CC-BY-4.0.txt` (offset 0) and a directory entry `abo-benchmark-material/`. The non-render kinds have no environment level: `<kind>/<kind>_<n>.<ext>`.
  - Typeflags seen: `0` (regular file) and `5` (directory) only. **No pax (`x`, `g`) and no GNU long-name (`L`, `K`) records occurred**; the longest name is 78 bytes, so names fit the 100-byte ustar field (no prefix was needed in the sample).
  - **Models are contiguous** (all members of a model are adjacent; no model re-appears later) and **not sorted by ID** (`B07QVRRMLK`, `B073P1CKFQ`, `B083YFP9DH`, `B07MBFCRD8`, ...). Inside a model the order is `base_color/`, `depth/`, `metallic_roughness/`, `metadata.json`, then `render/` (with `render/0/`, `render/1/`, `render/2/` as separate directory entries), `normal/`, `segmentation/`. Files inside a directory are in no sorted order (`render_51.jpg`, `render_64.jpg`, `render_81.jpg`, ...), so the offset of one render cannot be computed from its name.
  - Model 1 (`B07QVRRMLK`): block starts at 16,384, `render/` starts at 6,198,272 and `normal/` at 20,049,408; the render block is about 13.9 MB of a 35.4 MB model. Each model needs the header hops of all its roughly 730 members to find the next model, because member sizes vary.
  - 4 of the 58 complete models have 182 render files (two environments of 91 views, 3 render directory entries including `render/`) instead of 273; the other 54 have 273 (`render/0`, `render/1`, `render/2`). The MVR CSV has 24 views (3 x 8) per model for most models, so only a subset (views of the 91) is used by `abo-mvr.csv`.
- **Render path vs the CSV `path`:** the archive member is `abo-benchmark-material/<3dmodel_id>/render/<e>/render_<n>.jpg`, for example `abo-benchmark-material/B07QVRRMLK/render/1/render_51.jpg`. The CSV `path` is `<train|test>/<3dmodel_id>/render/<e>/render_<n>.jpg` (`train/B01N2PLWIL/render/0/render_10.jpg`). So the mapping is: drop the `train/` or `test/` root (it does not follow `split_set`, see 2) and prepend `abo-benchmark-material/`; everything after the model ID is identical (15,560 of 15,560 render members matched `^abo-benchmark-material/<id>/render/<e>/render_<n>.jpg$`). View numbers seen run 0 to 90, environments 0 to 2.
- **Three sample renders** fetched by `Range` over their data bytes only (126,503 bytes, 3 requests), all decode with `PIL.Image.load()`, magic `ff d8 ff`, JPEG, 512 x 512, RGB:
  - `abo-benchmark-material/B07QVRRMLK/render/1/render_51.jpg`, data offset 6,199,296, 59,612 bytes.
  - `abo-benchmark-material/B07CPH1V4Q/render/0/render_21.jpg`, data offset 1,052,659,200, 34,747 bytes.
  - `abo-benchmark-material/B072Q1BNDT/render/1/render_26.jpg`, data offset 2,228,063,744, 32,144 bytes.
- **Total transfer of this probe:** 21,947,392 (walk) + 126,503 (samples) = about 22.1 MB. Nothing written under `data/`.
- **Parallel resynchronised walk (fable, 2026-12-13):** a 1 MiB `Range` read at arbitrary offsets (10%, 33%, 50%, 77% and 95% of the archive) found a valid ustar header (magic and checksum) within about 0.2 s each, so a walker can start at any byte offset, resynchronise on the first valid header, and walk its own segment; this is what makes the parallel segmented walk of `DESIGN.md` 3.1 possible.
- **Consequence:** a header-by-header walk of the whole archive is not feasible sequentially (about 65 hours). A selective fetch of only the render blocks needs a way to skip the other four kinds of each model without reading every header; the sample shows the per-model structure (91 files per kind, fixed directory order) but not the sizes, so the next header of a model cannot be located without reading the previous ones. Decision: see the resolution under item 3 above and `DESIGN.md` 3.1.

## 4. Listings metadata

Keys `listings/metadata/listings_{0..9,a..f}.json.gz` (16 files, 87,437,341 bytes in total; the largest is 5,581,270 bytes), each line one JSON object, UTF-8. The same data is in `archives/abo-listings.tar` (87,480,320 bytes, which holds the same 16 files plus the README and license; first members read by `Range`), in `listings/listings.json.gz` (84,346,984 bytes) and in `listings/listings.json` (905,831,718 bytes); **individual files exist, so the tar is not needed**. 147,702 listings in total (matches the README). Script: `scratch/abo_probe/listings.py`.

- **Keys per listing and how many listings have them:** `item_id`, `item_name`, `product_type`, `country`, `marketplace`, `domain_name` (147,702 each); `brand` 147,643; `main_image_id` 147,127; `node` 140,749; `other_image_id` 137,976; `bullet_point` 131,570; `item_keywords` 126,776; `model_number` 124,091; `color` 116,180; `item_weight` 106,194; `model_name` 81,579; `material` 53,585; `item_dimensions` 43,338; `style` 43,188; `color_code` 18,243; `spin_id` 8,222; `fabric_type` 8,193; `3dmodel_id` 7,960; `model_year` 7,765; `item_shape` 5,066; `pattern` 4,590; `product_description` 4,240; `finish_type` 1,536. All DESIGN-expected fields exist. **The link to a 360° spin is `spin_id`** (string such as `07034c59`).
- **Identity:** a listing is identified by `(item_id, domain_name)`, not by `item_id` alone. 1,932 `item_id`s occur in more than one domain (for example `B084LLQH9N` in `amazon.ca` and `amazon.nl`); 0 duplicates of the pair. `abo-mvr.csv` refers to listings by `item_id` only (the `meta` column and the 3D model ID), and 6 `3dmodel_id`s occur on more than one listing. **Resolved in `DESIGN.md` v2.8.21 (3.2): `product_id` is `<item_id>@<domain_name>`, and a listing has renders when its `3dmodel_id` field names a model with renders.**
- **Fields that carry language tags** (value is a list of `{"language_tag", "value"}`): `brand`, `bullet_point`, `color` (also `standardized_values`), `item_name`, `model_name`, `material`, `style`, `item_keywords`, `fabric_type`, `finish_type`, `item_shape`, `pattern`, `product_description`. **No language tag:** `product_type` and `model_number` (both are lists of `{"value": ...}`; `product_type` always has exactly 1 element, `model_number` has 0 or 1; the listings README says `product_type` is a string, which is wrong for this file), and `node`, `item_weight`, `item_dimensions`, `color_code`, `model_year`.
- **Language tags:** 33 distinct tags in `item_name`. English ones: `en_AE`, `en_AU`, `en_CA`, `en_GB`, `en_IN`, `en_SG`, `en_US`. **A bare `en` tag occurs nowhere** (0 occurrences in any field); the "bare `en` after every `en_*`" branch of 3.2 is never used by this data. No tag differs only by case.
- **Several English tags on one field** (counts of listings that have more than one `en*` tag in the field): `item_name` 133, `brand` 133, `bullet_point` 117, `color` 101, `material` 63, `model_name` 13. The common pair is `en_CA` + `en_US` (93 of 133 for `item_name`). Winners of the 3.2 rule for `item_name`: `en_IN` 76,437; `en_US` 26,424; `en_GB` 8,112; `en_CA` 6,726; `en_AU` 2,142; `en_AE` 1,555; `en_SG` 1,338; **no English tag: 24,968 listings** (so 122,734 of 147,702 listings have an English `item_name`, 83.1%). Other fields without an English tag: `brand` 29,055 of 147,643; `bullet_point` 18,089 of 131,570; `color` 17,662 of 116,180; `material` 6,645 of 53,585; `model_name` 6,905 of 81,579.
- **Multi-valued under the winning tag:** `item_name` and `brand` and `model_name` never have more than one value per tag. `bullet_point`: 110,483 of the 113,481 listings with an English winner have several bullets, and 618 of them contain an exact duplicate (so the duplicate drop of 3.2 does something). `color` 14 listings, `material` 1,240 listings have several values under the winning tag. Empty values: 35 empty `bullet_point` values and 1 empty `color` value (the others are non-empty).
- **Image fields:** `main_image_id` missing for 575 listings, 166 listings have neither main nor other images. Every ID in `main_image_id` and `other_image_id` is a key of `images/metadata/images.csv.gz` (0 unresolved); 42 images in `images.csv.gz` are referenced by no listing.

## 5. Images

### Small images and `images/metadata`

Key `images/metadata/images.csv.gz` (6,430,535 bytes): columns `image_id, height, width, path`; 398,212 rows; `image_id` and `path` unique. `path` has the form `<xx>/<8 hex>.<ext>` (`jpg` 398,210 rows, `png` 2). **`height` and `width` are the original image's size, not the small one's** (the README says so; confirmed against sampled files below).

- **Coverage:** `images/small/<path>` exists as an individual object for every one of the 398,212 rows (0 missing, 0 extra), and so does `images/original/<path>`. `archives/abo-images-small.tar` (3,253,381,120 bytes) is therefore not needed; the sum of the individual small objects is 2,941,213,940 bytes (the tar adds directory entries, metadata and block padding). Largest small object 60,691 bytes; median 6,698; 12 objects under 500 bytes.
- **Resolution (small):** a seeded sample of 170 images of gallery listings (`random.Random(20261212).sample` over the sorted image IDs of listings with an English `item_name`, GET of `images/small/<path>`, 1,177,654 bytes) all have **long side exactly 256 px** (170 of 170); short side minimum 19, median 219, maximum 256. Images whose original is not larger than 256 px are kept at the original size and not upscaled (3 of the 17 such images fetched: 106x106, 111x111, 122x122; `images.csv.gz` lists exactly 17 images with long side <= 256 and the other 398,195 are larger). 1 of the 170 sampled small images has a short side under `min_image_side` = 32 (`61uOat3I-ML`, 19x256 from a 194x2560 original). From `images.csv.gz`, an image whose original has a short side under 32 px, or whose scaled short side `round(short x 256 / long)` is under 32, would fail the validity rule: 844 of the 398,212 images, 12 of them with an original short side under 32. These counts are predictions from `images.csv.gz`; only the one sampled case is verified by decoding.
- **Mode and format (small), sample of 170 JPEG plus the 2 PNGs:** JPEG 170/170, mode RGB 167, `L` (greyscale) 3, **progressive 0**, EXIF orientation tag absent in all, no ICC profile or transparency, all decode with `img.load()`. So CMYK, palette and alpha are not seen in the JPEG sample (rate is below about 2% at 95% confidence, rule of three). The two `.png` small images (`21LlmxUCtTS`, `A1t1gB+cySL`, keys `images/small/46/4689906d.png` and `images/small/dc/dc7e130d.png`) are 256x144 PNGs, modes `1` (1-bit) and `RGB`; both belong to a Japanese listing (`B01M8GDFH0`, `amazon.co.jp`) that is not in the gallery, so 3.6 would only meet them if the gallery rules change. **Prepare writes `catalog_small/<image_id>.jpg`, so a PNG would always be re-encoded.**
- **Greyscale rate:** 3 of 170 (1.8%).

### Originals

- `images/original/<path>` is an individual object for every image (398,212 objects, 117,959,191,034 bytes; largest 4,355,066 bytes). `archives/abo-images-original.tar` is 118,271,436,800 bytes. A sample of 15 originals (GET) were baseline RGB JPEGs, long side 500 to 2,560 px (median 2,200), no EXIF orientation.
- **Original bytes for the query groups:** the gallery listings (see item 6) of the 1,334 groups with renders are 7,116 listings with 37,091 distinct images, **21,696,872,373 bytes** (21.7 GB) as originals and 289,358,843 bytes as small images. The MVR csv's own `image` rows for those groups are 32,372 images (17,066,338,763 bytes as originals). The whole gallery (122,592 listings) has 331,084 distinct images, 99,619,136,777 bytes as originals and 2,458,216,763 bytes as small images.

### Spins

- **Metadata key:** `spins/metadata/spins.csv.gz` (7,737,458 bytes); columns `spin_id, azimuth, image_id, height, width, path`; 586,584 rows, 8,209 sequences. `abo-spins.tar` (42,446,704,640 bytes) is not needed.
- **Frames are individual objects:** `spins/original/<xx>/<spin_id>/<spin_id>_<azimuth:02d>.jpg`, 586,584 objects, 41,984,257,720 bytes; `path` equals that template for every row. 15 seeded random frames fetched (960,901 bytes): all baseline RGB JPEG, long side 912 to 1,302 px, short side 444 to 941, no EXIF orientation. Spin frame sizes in the metadata: height min 42, median 878, 99th percentile 1,041; width min 81, median 1,020, 99th percentile 1,344; longest side 3,000; shortest side 42 (none under 32); 1 sequence has frames of differing dimensions; 2 `image_id`s appear twice.
- **`spin_id` mapping:** `listings.spin_id` (8,222 listings) resolves to a `spin_id` in `spins.csv.gz` for every listing (0 missing), and every one of the 8,209 sequences is referenced by at least one listing. The 13 extra listings come from 12 `spin_id`s shared by several listings (11 by two listings, 1 by three).
- **Frames per sequence:** 8,116 sequences have 72 frames, 93 have 24 frames.
- **Azimuth unit and origin:** `azimuth` is an **integer index in steps of 5 degrees**, not degrees (README: "an integer between 0 and 71 ... in steps of 5"). Sequences with 72 frames use 0..71 contiguously; sequences with 24 frames use 0, 3, 6, ..., 69 (all 93 of them), so those frames are 15 degrees apart. **Frame 0 is azimuth 0 in all 8,209 sequences.** Hence `yaw_deg = 5 x azimuth` is exact for both lengths, and the fallback of 3.4 (`360 x index / n_frames`) gives the same value. Direction of rotation and the physical meaning of 0 are not documented: **could not confirm**.

## 6. Usable query groups and spin counts

Method (scripts `scratch/abo_probe/groups.py` and `final2.py`, output `scratch/abo_list/final2.out`; re-run 2026-12-13 under the rules of `DESIGN.md` v2.8.21 and v2.8.22; the first run of 2026-12-12 used the earlier rules and is superseded):

- **Listing to group** (3.5): a listing belongs to the MVR groups of its `main_image_id` and `other_image_id`, looked up among the `image` rows of `abo-mvr.csv` (`image_id` to `group_id`; each catalog image is in exactly one group, 196,932 images). Joining through the `item_id`s in `meta` instead assigns 607 listings to two groups because of the duplicated `item_id`s across domains (item 4), so the image join is used (it differs for 53 listings). A listing has renders when its `3dmodel_id` field names a model with `render` rows of that group (3.2, 3.3).
- **Gallery** (3.2) = listings with an English `item_name`, at least one image whose predicted small short side is >= 32 (existence in `images.csv.gz` and the bucket; **pixel decoding of all images was not run**, validity is predicted from `images.csv.gz`, see item 5), and not in two MVR groups. Of 147,702 listings: 24,968 have no English `item_name`, 142 have one but no valid image, leaving 122,592; **19 of those are excluded as `two_mvr_groups`** (3.2, 3.5) (29 listings overall have images in two groups). **Gallery: 122,573 listings.**
- **Usable group** (3.3) = group with renders that has at least one gallery listing with renders.

| split | groups with renders | **usable** |
|---|---|---|
| train | 478 | **446** |
| validation | 529 | **451** |
| test | 327 | **308** |
| total | 1,334 | **1,205** |

  **At least 300 usable groups exist (1,205 pooled, 308 in test alone); 451 usable validation groups exist, so the 40 reserved groups of 3.3 can be drawn.** (Before the `two_mvr_groups` exclusion the counts were 450, 452, 308 and 1,210.) Renders exist for train, validation and test instances (item 2).
- **Gallery listings with a `spin_id`:** 7,763 (of 8,222 listings with one). Of these, 6,280 are in an MVR group and **1,483 are outside every MVR group**.
- **Spin groups** (3.4, 3.5): the 1,483 outside listings have 1,477 distinct `spin_id`s. **3** join an MVR group (their `spin_id` is shared with gallery listings of exactly one MVR group); **1** (`f2e5e742`, listing `B017YEANB0@amazon.co.uk`) does not join, because its `spin_id` is shared with gallery listings of two different MVR groups, so it stays single; **6** `spin_id`s are shared by two outside listings each (12 listings) and form `turntable-<spin_id>` groups; **1,468** are single (including the `f2e5e742` one). MVR groups with a spin listing: 1,422 (train 700, validation 428, test 294). Spin groups: 1,422 + 6 + 1,468 = **2,896, of which 2,468 are outside the validation split**, enough for `dataset.spin.max_queries` = 1,000. (The first run of 2026-12-12 gave 2,900 and 2,471 because it let `f2e5e742` join and counted the 19 excluded listings.)
- **`spin_id` shared by gallery listings of two different MVR groups:** exactly **1** after the `two_mvr_groups` exclusion: `f2e5e742` (three listings of `B017YEANB0` in `amazon.co.uk` (no MVR group), `amazon.com` (group `G3D0X`) and `amazon.co.jp` (group `G3XI7`)). Before the exclusion there were 13: the other 12 were single listings sitting in two MVR groups (for example `0aa5db54`, `B07DB92HMS@amazon.com` in `G0EZU` and `G2NFM`), now excluded from the gallery. **Resolved in `DESIGN.md` v2.8.21 and v2.8.22 (3.4): listings of that `spin_id` are not eligible as spin query products.**
- **A listing can belong to two MVR groups:** 29 listings of the 54,428 in any group (19 in the gallery). **Resolved in `DESIGN.md` v2.8.21 (3.2, 3.5): excluded from the gallery, reason `two_mvr_groups`.**
- **Listings sharing a `main_image_id` (record only):** 21,431 gallery listings (before the exclusion) share their `main_image_id` with at least one other gallery listing (7,657 images); for 998 of those images the sharing listings belong to different sets of MVR groups. Over all 147,702 listings: 34,860 listings share a `main_image_id` (11,244 images).
- **Not checked:** whether the render of each usable group's listing is decodable.

## 11. Search-engine deployment path (looked up 2026-12-14)

Sources were read with curl from www.elastic.co (the Markdown form of each docs page, `<url>.md`) on 2026-12-14; the latest Elasticsearch release listed on https://github.com/elastic/elasticsearch/releases that day was 9.6.0.

1. **Which Elasticsearch version the target platform's customers can run: answered by the owner on 2026-12-14.** The target platform's customers run Elasticsearch 9.5.x or 8.19.x behind Liferay. Elasticsearch is used only as a storage engine; the benchmark does not rely on its built-in features (inference endpoints and the like), and a concrete search-engine implementation is out of scope (`DESIGN.md` section 2 item 11, v2.8.54). Items 2 and 3 are therefore background only.
2. **Multimodal `embedding` inference task: exists, experimental since 9.4.**
   - https://www.elastic.co/docs/api/elasticsearch/operation/operation-inference-embedding ("Perform dense embedding inference on the service"): "Availability: Experimental since 9.4"; path `POST /_inference/embedding/{inference_id}`; input items have `type` one of `text`, `image`, `audio`, `video`, `pdf`, given as a base64 data URI (for example `data:image/jpeg;base64,...`) or a URL.
   - https://www.elastic.co/docs/api/elasticsearch/operation/operation-inference-put (Create an inference endpoint): `task_type` values `sparse_embedding`, `text_embedding`, `rerank`, `completion`, `chat_completion`, `embedding`, `document_extraction`, `decision`. In its list of services and task types, only **JinaAI** lists `embedding` (`embedding`, `rerank`, `text_embedding`).
   - Release notes, https://www.elastic.co/docs/release-notes/elasticsearch, section 9.4.0: "Add embedding task support to `ElasticInferenceService`" (#141547), "[Inference API] Add support for embedding task to JinaAI service" (#140323). Section 9.5.0: "Add support for audio, video and pdf inputs for embedding task" (#147329), "Support multimodal (image) rerank for the Elastic Inference Service" (#152012), "Enable ES|QL EMBEDDING function for calculating dense vector embeddings on multimodal input" (#146801).
   - Availability on Elastic Cloud Serverless versus self-managed: not stated on the embedding API page; unconfirmed.
3. **Elastic's Cohere inference service: no image input.**
   - https://www.elastic.co/docs/api/elasticsearch/operation/operation-inference-put-cohere ("Create a Cohere inference endpoint"): `task_type` values `completion`, `rerank`, `text_embedding` only (no `embedding`); `input_type` for `text_embedding` is one of `classification`, `clustering`, `ingest`, `search` (no image type). The Create-endpoint page lists Cohere as (`completion`, `rerank`, `text_embedding`).
   - So, as of 9.6, system B and C's image embeddings with Cohere Embed cannot go through Elastic's `cohere` service; they need the image vectors computed outside Elasticsearch (and indexed as `dense_vector`), or a service that supports the `embedding` task (JinaAI; the Elastic Inference Service from 9.4 per the release notes, with which models not checked).

## Probes

### HTTP and TLS behaviour of the persistent-connection client

Copied from the docstring of `benchmark/providers/inference.py` (Python 3.13.18, OpenSSL 3.x, 2026-12-12; scripts `scratch/probe_sserver.py`, `scratch/probe_tls.py`):

- `SSLSocket.recv(1)` with timeout 0 on a healthy idle TLS connection raises `SSLWantReadError`, also after a TLS 1.3 key update (`openssl s_server`, command `k`) made the socket readable; after a server-side close it gives `b""` (close notification), `ConnectionResetError` or `SSLEOFError`.
- A read that exceeds the socket timeout raises `TimeoutError`, not an `ssl.SSLError`.
- `HTTPResponse.read(amt)` on a body cut short returns the short data and then `b""` without an exception, whereas `read()` raises `IncompleteRead`; so streams are checked by byte count.

### S3 listing and object behaviour (2026-12-12)

- `?list-type=2&prefix=...&delimiter=/` with `continuation-token` pages works anonymously; 1,000 keys per response (about 225 KB of XML, 225 bytes per key). `Content-Length`, `Accept-Ranges: bytes`, `ETag` and `Last-Modified` are returned for HEAD on a small object; `Range: bytes=a-b` returned the requested slice for the tar archives.
- A full-bucket listing (about 1,390 pages) hit one `http.client.IncompleteRead` (chunked response cut after 8,600 bytes) at about page 703; the listing request has to be retried like a download. The retry used `start-after=<last key>`, which also works.
- The root has no `benchmarks/` listing beyond `abo-mvr.csv.xz`; `GET <prefix>/` on a "directory" returns 404 (no index pages).

### Downloads of this probe (2026-12-12)

All free public reads. Downloaded files: 112,153,955 bytes (metadata and READMEs 106,134,062 bytes, the 200 sampled images 5,915,902 bytes, the 2 PNGs and 3 short-side images, `index.html` 48,296). Range reads of tar headers: about 21.7 MB (80 x 262,144 bytes for the sampling, plus 512-byte header hops). Bucket listing XML: about 315 MB (1,391,751 keys at about 225 bytes). Total about 450 MB. The largest single file downloaded was `spins/metadata/spins.csv.gz` (7,737,458 bytes); `listings/listings.json.gz`, `listings.json` and all archives were not downloaded. Image objects fetched: 205 (170 small sample, 2 small PNGs, 3 small short-side checks, 15 originals, 15 spin frames).

### pHash on synthetic patterns (2026-12-13)

`imagehash` 4.3.2, Pillow 13.0.0, `imagehash.phash(img, hash_size=8, highfreq_factor=4)` on RGB images (no network, no real data). Smooth random patterns (an 8 x 6 random colour grid upsampled bicubically, saved as JPEG): the same pattern at 64 x 48 and at 128 x 96 has a Hamming distance of 0 to 4 (5 seeds), two different patterns 26 to 42. The spin tests use this to build leaking and clean frames against the default threshold of 8 (`dataset.spin.phash_max_distance`); the real distribution of distances between spin frames and catalog images is not known until the data is fetched.

### Open-weight variants: processors, revision and loading (2026-12-14)

Scratch venv with `transformers==5.27.1`, `huggingface_hub 2.7.0`, `Pillow 13.0.0`, `numpy 2.5.5`, Python 3.13; **no `torch`**: the CPU wheels host (`download.pytorch.org`) is not reachable from the session, the PyPI wheel needs several GB of CUDA libraries, and Hugging Face hosts are blocked, so no weights could be loaded. Probe script: `scratch/probe_proc.py` (gitignored); library source read in the venv's `site-packages`.

- `BitImageProcessorPil` and `SiglipImageProcessorPil` import and construct without `torch`. `processor.resample` is Pillow's `Resampling` (an `IntEnum`), `int()` gives 3 for the class defaults; the checkpoints' processor configs set bicubic (3) for DINOv2 and bilinear (2) for SigLIP2 (`DESIGN.md` section 3.6), which `from_pretrained` loads, and the loader stores `int(processor.resample)`.
- Called as `processor(images=<224 x 224 or 384 x 384 RGB image>, do_resize=False, do_center_crop=False, return_tensors="np")` they return `pixel_values` of shape `(1, 3, 224, 224)` and `(1, 3, 384, 384)` (float32): no resize and no crop. `SiglipImageProcessorPil.do_center_crop` exists and is `None`; passing `do_center_crop=False` is accepted by both. With defaults a 4:1 image comes out 224 x 224, so the crop and resize really are in the default path.
- **`config._commit_hash` no longer exists in transformers 5.27.1** (`DESIGN.md` section 4.8 says to read the revision from `model.config._commit_hash`): `PreTrainedConfig.__init__` pops and ignores the key, `_commit_hash` is only listed among the keys removed on save, and `hasattr(Dinov2Config(), "_commit_hash")` is `False`. `from_pretrained` instead resolves the revision once with `huggingface_hub.HfApi.resolve_revision(repo_id, revision=...)` (a `ResolvedRevision`, a `str` whose `.resolved` is the commit SHA; `huggingface-hub>=2.4.0,<3` is a hard dependency of the pinned transformers) and fetches every file at that commit. `load_variant` does the same call itself, refuses a result that is not 40 hex characters, and passes the SHA as `revision` to the processor and the model.
- `from_pretrained(..., dtype=torch.float16)` is the 5.x spelling (`torch_dtype` is deprecated there, `modeling_utils.py`).
- `Dinov2Config` and `SiglipVisionConfig` take `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `image_size`, `patch_size` (plus `mlp_ratio` and `intermediate_size`); the tests build tiny random towers from them. **Not probed (no `torch`):** the forward passes themselves. `tests/unit/test_local_image.py::test_the_real_vision_towers_return_the_features_extract_features_expects` checks on tiny random models that DINOv2's CLS slice and SigLIP2's `pooler_output` are 2D float32 tensors; it is skipped here and runs wherever the open-weight group is installed. `nvidia-smi --query-gpu=driver_version --format=csv,noheader` for the driver version is likewise unprobed.

## Checklist for the first real fetch and prepare (2026-12-13)

The expected values below come from the data checks above and from the synthetic-fixture tests; no real data has been fetched or prepared yet. Compare each line with the real run, and record the actual value and any difference here with the date. A difference is a finding, not a failure, until it is explained.

### Fetch (`hatch run eval:data-fetch`, log `logs/data_fetch_{ts}.log`)

- Free disk before the run: at least 12 GB (small-image tar 3.25 GB plus about 3 GB extracted, member index and walk progress about 1.2 GB, spin frames about 3 GB).
- The render archive's header walk takes about 4 to 5 h; about 3 GB of request traffic in total.
- Check with `tar -tf` whether `abo-images-small.tar` or `abo-listings.tar` contain `images/metadata/*` or other standalone keys. Record the SHA-256 of `images/metadata/images.csv.gz` before and after extraction (fetch always downloads it on its own, so the extracted copy must not change it).
- Selection: renders about 1,500 to 2,000; spin groups exactly `ceil(fetch_oversample x max_queries)` (1,250 with the defaults); originals 0 by default.
- Member index: about 5.5 million file members, no `TarIndexError`; note any duplicate-member warnings.
- Absent objects, from the log line `fetch manifest: ... absent: render=N, spin_frame=N, original=N`: renders and spin frames about 0 (there is no failure threshold; any other value is a finding).
- A second fetch makes no requests and leaves `fetch_manifest.csv` byte-identical.

### Prepare (`hatch run eval:data-prepare`, log `logs/data_prepare_{ts}.log`)

- Gallery products about 122,573. Exclusions: `no_english_item_name` 24,968, `two_mvr_groups` 19, `no_valid_image` about 142.
- `with_renders_by_split`: train 478, val 529, test 327. Usable groups about 1,205, reserved 40, measured about 1,165.
- `listings_joined_mvr_by_spin` 3, `turntable_groups` 6, `spin_ids_shared_by_two_mvr_groups` 1 (`f2e5e742`).
- Spin queries 1,000 with `fetched_slice_exhausted` false.
- Inspect a sample of the `phash_match` rejections by eye: the threshold of 8 was only checked on synthetic patterns (see the pHash probe above).
- Open 20 random query JPEGs: each decodes as RGB; MVR long side 512 (the renders are 512 px and are not upscaled), spin long side 768; each file's SHA-512 matches `queries_*.csv`.
- `re_encoded_small_images` about 0.
- Query IDs are `mvr-<16 hex>` and `spin-<16 hex>`; none contains a group or product ID.
- A rerun of prepare in a fresh process with a different `PYTHONHASHSEED` gives an identical SHA-256 over all of `data/prepared/`; `data/raw/` is unchanged.
- Record peak memory and wall time.

### Results of the first real fetch and prepare (2026-12-13)

Fetch: three sessions (the worker restarted twice; each restart resumed from the walk's progress files), logs `logs/data_fetch_20261213T130911Z.log` and the run of 18:33 UTC. Prepare: `logs/data_prepare_20261213T194439Z.log`, Pillow 13.0.0, seed 20261212.

Fetch:
- Selection: 40,156 candidate listings, **5,727 renders** (expected about 1,500 to 2,000: the estimate was wrong, one render per candidate listing of every MVR group with renders), 1,250 spin groups (as expected), 93,104 spin frames, 0 originals. Identical in every session.
- Member index of `abo-benchmark-material.tar`: **5,563,416 members**, written 2026-12-13 19:35 UTC; no `TarIndexError`, no duplicate-member warning. Coverage check: sorted by `data_offset`, no gap larger than 2 KB between one member's data end and the next member, over the whole 289,993,809,920-byte archive.
- Manifest: 98,767 objects selected, **83 absent (all renders)**, 0 failed. Each absent render belongs to one of 83 MVR products that have no directory at all in the render archive (the archive holds 7,679 product directories), so the absences are a property of the dataset, not of the walk. Prepare treats them like invalid renders (3.3); 22 of them were a group's first-choice listing and fell back.
- Disk after fetch: `data/raw/` about 15 GB: archives 3.2 GB, extracted images 3.6 GB, listings 84 MB, renders 312 MB, member index and walk progress 1.3 GB, **spin frames 6.5 GB** (expected about 3 GB: frames average about 70 KB, not about 32 KB).
- Walk speed: about 285 to 425 members/s; about 4.5 h of walking in total, split across the sessions.
- `abo-images-small.tar` contains `images/metadata/images.csv.gz`, byte-identical to the standalone copy (SHA-256 `915263ef…`); extraction skips standalone keys (recorded earlier).

Prepare (wall time 502 s, peak RSS 1.84 GB):
- Gallery 122,573 of 147,702 listings (as expected). Exclusions: `no_english_item_name` 24,968, `two_mvr_groups` 19, `no_valid_image` 142 (all as expected); images `invalid` 756; groups `no_query_listing` 130; renders `absent` 22; spin frames `phash_match` 3.
- `with_renders_by_split`: train 478, val 529, test 327 (as expected). Usable groups **1,204** (expected about 1,205), reserved 40, measured **1,164**.
- `listings_joined_mvr_by_spin` 3, `turntable_groups` 6, `spin_ids_shared_by_two_mvr_groups` 1 (as expected).
- Spin queries 1,000 from 1,000 groups walked (slice of 1,250), `fetched_slice_exhausted` false, `yaw_method` metadata.
- `re_encoded_small_images` 0, `original_fallbacks` 0, `capped_documents` 39, `max_doc_text_bytes` 2,069, catalog images 583,194.
- Power check at N = 1,164: MDE 0.030 / 0.045 / 0.055 at discordance 0.1 / 0.2 / 0.3, all reachable.
- The 3 `phash_match` rejections (`B075YM2VGY` frame 9, distance 8; `B07661VJ65` frame 9, distance 6; `B077X8BY9D` frame 11, distance 4), inspected by eye: each is a slightly turned view of the same flat wall-art print as one of the product's catalog images, so all three are real leaks and the threshold of 8 is right on these.
- 20 random query JPEGs per set: all decode as RGB; file size and SHA-512 match `queries_*.csv`. MVR long side 512 for all 20. Spin long side 768, except **6 of 1,000 spin queries** whose source frames are smaller (646 × 441 three times, 645 × 440, 613 × 732, 157 × 546); they keep the source size, since frames are never upscaled.
- Query IDs: all `mvr-<16 hex>` and `spin-<16 hex>`; none contains its group or product ID. Roles in `queries_mvr.csv`: 1,164 measured, 20 warm-up, 20 smoke.
- Reproducibility: a second prepare in a fresh process with `PYTHONHASHSEED=12345` gave a byte-identical `data/prepared/` (SHA-256 of all 332,462 files) and left `data/raw/` unchanged (paths, sizes, mtimes).
- Second fetch (2026-12-14, 379 s, almost all of it the selection): exit 0, same selection and manifest counts, `fetch_manifest.csv` byte-identical (rewritten, so only its mtime changed); no other file in `data/raw/` changed (paths, sizes, mtimes). The fetch log does not record HTTP requests, so "no requests" is inferred from the unchanged files, not counted.

### Fetch worker count on the owner's machine (2026-12-14)

Measured from the owner's network (macOS, Python 3.13, home connection) against `archives/abo-benchmark-material.tar` on the public bucket.

- **Walk rate by `http.fetch_workers`, real fetch:** 16 workers 104 headers/s (about 15 h for the 5.56 M headers; the cloud session of 2026-12-13 made 285 to 425/s with 16); 64 workers 419/s; 512 workers 3,346/s in the first minute and about 3,790/s on average over the first 12.5 minutes (2.85 M headers).
- **Probe (the scratch script `scratch/probe_s3_concurrency.py`, the predecessor of `bench data fetch-probe`; 15 s per level, one persistent connection per thread, 512-byte `Range` reads at spread offsets, no retries; run while the 64-worker fetch was active, so absolute rates are low):**

  | Threads | Reads/s | Per thread | Failed |
  |---|---|---|---|
  | 64 | 250 | 3.9 | 0 |
  | 128 | 534 | 4.2 | 0 |
  | 256 | 1,140 | 4.5 | 0 |
  | 512 | 2,558 | 5.0 | 0 |
  | 1024 | 2,277 | 2.2 | 1 connection reset at connect, 17 `RemoteDisconnected` |

- **Conclusion:** throughput scales linearly up to 512 threads and falls at 1024, where the bucket drops connections. `http.fetch_workers` is 512 (`DESIGN.md` §3.1). The probe is now `bench data fetch-probe` (`hatch run eval:fetch-probe`); the committed command itself has only been run at levels 8 and 16 for 3 s each (52 and 98 reads/s, during the 512-worker fetch, `logs/fetch_probe_20261214T163758Z.log`).
- **Retries in the real walk at 512:** 93 `connection` retries in the first 2.85 M reads (89 recovered on the second attempt, 4 on the third; 81 of them within two minutes, 17:35 to 17:36 local time), no failed read. The 15 s probe saw none, so short connection drops appear only over minutes.
- **Local limits were not the bound:** `ulimit -n` 1,048,576, `kern.maxfilesperproc` 122,880; the fetch used 204 file handles and about 4% of one core at 64 workers, about 33% of one core and 1.6 GB RSS at 512.
- **Resynchronisation at 512 segments:** all 512 segment starts found a header inside the 1 MiB window; the largest member seen in the first 140,000 headers was 346,592 bytes.
- Progress files are named after the worker count, so each change of the count restarted the walk (16 → 64 → 512); the unused 16- and 64-worker progress files stay in `data/raw/s3_listings/`.

### Fetch and prepare on the owner's machine (2026-12-14)

Fetch (`logs/data_fetch_20261214T162029Z.log`, 512 workers, exit 0), the fourth start of the day (one session restart at 16 workers, then the changes to 64 and to 512 workers):
- Selection identical to 2026-12-13: 40,156 candidate listings, 5,727 renders, 1,250 spin groups, 93,104 spin frames, 0 originals.
- Member index: **5,563,416 members** (as on 2026-12-13), written 17:55 local time, about 30 minutes after the walk started; no `TarIndexError`.
- Manifest: 98,767 objects selected, **83 absent (all renders)**, 0 failed (as on 2026-12-13). The renders and the 93,104 spin frames downloaded in 85 s.
- 127 `connection` retries over the whole fetch, all recovered; no error line.
- `data/raw/` 15 GB: archives 3.1 GB, images 3.5 GB, spins 6.4 GB, renders 267 MB, listings 83 MB, `s3_listings/` 1.7 GB (member index plus the walk progress of the 16-, 64- and 512-worker walks).

Prepare (`logs/data_prepare_20261214T165705Z.log`, exit 0, about 11 minutes, Pillow 13.0.0): every count equals the results of 2026-12-13.
- Gallery 122,573 of 147,702 listings; exclusions: product 25,129, image 756, group 130, render 22, spin frame 3.
- `with_renders_by_split`: train 478, val 529, test 327. Usable groups 1,204, reserved 40, measured 1,164.
- Spin queries 1,000 from 1,000 groups walked (slice of 1,250), `fetched_slice_exhausted` false, `yaw_method` metadata.
- `capped_documents` 39, `max_doc_text_bytes` 2,069, catalog images 583,194, `re_encoded_small_images` 0, `original_fallbacks` 0, `listings_joined_mvr_by_spin` 3, `turntable_groups` 6, `spin_ids_shared_by_two_mvr_groups` 1.
- Power check at N = 1,164: MDE 0.030 / 0.045 / 0.055 at discordance 0.1 / 0.2 / 0.3, all reachable.
- `data/prepared/` 3.3 GB, 332,462 files (the file count of 2026-12-13). The file hashes of the cloud session were not kept, so byte identity across the two machines is not verified; `images.csv.gz` has the SHA-256 recorded on 2026-12-13 (`915263ef…`).

## Section 2 item 7: Cohere Embed, cross-modal check (2026-12-14)

`hatch run eval:verify-cross-modal` on the owner's machine, exit 0, output `verify/cross_modal_20261214T171458Z.json`, log `logs/verify_cross_modal_20261214T171458Z.log`. The command's summary:

- Checked at 2026-12-14T17:14:58Z, seed 20261212, model `embed-v5.0-pro`.
- Vector length 2048; output dimension sent: none (API default).
- Input types: query images `search_query`, documents `search_document`.
- **PASS**: 5 of 5 cases passed, 4 required.

| query | product | own similarity | max other similarity | others | passed |
|---|---|---:|---:|---:|---|
| mvr-09278c4597156342 | B014RWWURC@fresh.amazon.com | 0.4241 | 0.1453 | 20 | yes |
| mvr-390544831ebd9465 | B0857JWWVP@amazon.in | 0.4438 | 0.1529 | 20 | yes |
| mvr-6455818fa0107c74 | B07JQBDLBC@amazon.com | 0.4288 | 0.1976 | 20 | yes |
| mvr-c8c5d53d242d84a2 | B075Y184L3@amazon.com | 0.2727 | 0.1851 | 20 | yes |
| mvr-abeff9eb47bb664a | B085FJY5SW@amazon.com | 0.4069 | 0.2805 | 20 | yes |

Confirmed by this run: the model ID `embed-v5.0-pro` is accepted; base64 image input and text input are embedded into one space; the default output dimension is 2048. The run also settles the usage field for images: the connector reads `meta.billed_units.image_tokens` of every image response and fails with `invalid_response` when it is not a number (`benchmark/providers/inference.py`, `_billed`), and all 5 image requests succeeded, so Embed 5 reports numeric `image_tokens`. Not answered by this run: the supported output dimensions and the maximum image batch size (the command sends neither), and how many tokens an image costs (the count was read but neither printed nor logged, because `image_input` had no price yet).

## Section 2 item 8: Cohere Rerank, pointwise check (2026-12-14)

`hatch run eval:verify-rerank-pointwise --model rerank-v5.0-fast` on the owner's machine, exit 0, output `verify/rerank_pointwise_20261214T171725Z.json`, log `logs/verify_rerank_pointwise_20261214T171725Z.log`. The command's summary:

Checked at 2026-12-14T17:17:25Z, seed 20261212.

| model | queries | documents | noise floor | permutation | subset | tolerance | result |
|---|---:|---:|---:|---:|---:|---:|---|
| rerank-v5.0-pro | 20 | 100 | 1.4e-07 | 1.4e-07 | 3.3e-08 | 0.001 | PASS |
| rerank-v5.0-fast | 20 | 100 | 1.1e-08 | 1.3e-08 | 3e-08 | 0.001 | PASS |

Billed units of the last request, per model:

- `rerank-v5.0-pro`: {"input_tokens": 1468}
- `rerank-v5.0-fast`: {"input_tokens": 1688}

Confirmed by this run: both model IDs (`rerank-v5.0-pro`, `rerank-v5.0-fast`) are accepted; a document's score does not depend on the order or on the other documents of the request (differences of at most 1.4e-07, four orders of magnitude under the 1e-3 tolerance), so `pointwise_cache: true` holds for both; requests of 100 documents are accepted; the response reports usage as `input_tokens`, with no search units, so the billing unit is tokens.

## Section 2 items 7 and 8: Cohere documentation (read 2026-12-14)

Read on 2026-12-14 from `docs.cohere.com` (`/docs/models`, `/docs/embeddings`, `/docs/cohere-embed`, `/reference/embed` (first 40,000 of 144,000 characters), `/docs/rerank`, `/reference/rerank`, `/docs/rate-limits`, `/docs/deprecations`, `/docs/how-does-cohere-pricing-work`) and `cohere.com/pricing`. "Not found" means the pages read do not say.

`embed-v5.0-pro`:
- Output dimensions 256, 512, 768, 1024, 1536, 2048; default 2048 (`/docs/models`, `/docs/embeddings`). The verify run returned 2048 with none sent.
- Texts per call: at most 96 (`/reference/embed`). Images per call: the pages disagree: "up to 96 images" for `embed-v5.0-pro` (`/docs/embeddings`) against "no limit on the number of images per call" for Embed v4.0 and newer (`/reference/embed`); combined image size at most 20 MB per request.
- Image formats JPEG, PNG, WebP, GIF; images under 3,136 pixels are upsampled, over 2,458,624 downsampled. Greyscale JPEG: not found.
- Image billing formula: not found. The usage schema has `images`, `image_tokens`, `input_tokens` and `text_tokens`; which of them Embed 5 fills is not stated.
- `input_type` for images: the pages recommend `search_document` and also show `input_type="image"`; the verify run used `search_query` for query images and passed.
- Request shape: a top-level `images` list of data URIs, or `inputs` with content parts `{"type": "image_url", "image_url": {"url": <data URI>}}` (`/docs/embeddings`).
- Context length 128k tokens. Deprecation date: none announced.
- Prices: not found; `cohere.com/pricing` lists no Embed or Rerank rows.

`rerank-v5.0-pro`, `rerank-v5.0-fast`:
- Both IDs listed (`/docs/models`); context length 32,768 tokens, query and document combined (`/docs/rerank`).
- `max_tokens_per_doc` defaults to 4096, longer documents are truncated (`/reference/rerank`); maximum not found; whether it counts the query too is not stated. The longest prepared document is 2,069 bytes, so a document plus a caption of at most 150 tokens stays under 4,096 tokens either way.
- Documents per request: no hard limit found; more than 1,000 is advised against. The verify run sent 100.
- Billing: the pricing guide says rerank is priced by searches (one search unit is one query with up to 100 documents), while the API reference example and the verify run report `billed_units.input_tokens` and no search units. Prices: not found.
- Deprecation date: none announced.

Rate limits (`/docs/rate-limits`, not per model): Embed 2,000 inputs/min (trial and production); Embed (Images) 5 inputs/min on a trial key, 400 inputs/min on a production key; Rerank 10 requests/min trial, 1,000 requests/min production.

## Section 2 items 7 and 8: values set (2026-12-14)

Confirmed by the owner on 2026-12-14 and written to `config.yaml` and `prices.yaml`:

- `models.embed.output_dimension: 2048` (the API default), `models.embed.batch_size_image: 96`.
- `models.rerank.billing_unit: tokens`; `max_tokens_per_doc: 4096`, `query_budget_tokens: 0` and `pointwise_cache: true` unchanged; `variants.a+r-fast.rerank_model_id: rerank-v5.0-fast` confirmed.
- Prices, read from Cohere's pricing and given by the owner (no public page lists them): `embed-v5.0-pro` $0.12 per 1M text tokens and $0.40 per 1M image tokens; `rerank-v5.0-pro` $0.05 and `rerank-v5.0-fast` $0.02 per 1M input tokens, no output charge. Rerank 5 is billed by tokens, not by the search units of earlier Rerank versions.
- The owner's key is a production key: 400 image inputs/min, 2,000 text inputs/min, 1,000 rerank requests/min (the documented limits above).
- Item 10 (model proxy): not used; `proxy.layer` and `proxy.epoch` stay null.

Working image embedding request, as sent in the cross-modal check (`POST https://api.cohere.com/v2/embed`; `output_dimension` was null then, so the field was omitted):

```json
{
  "model": "embed-v5.0-pro",
  "images": ["data:image/jpeg;base64,<base64 of the JPEG>"],
  "input_type": "search_query",
  "embedding_types": ["float"],
  "truncate": "NONE"
}
```

With `output_dimension: 2048` now set, the connector adds `"output_dimension": 2048`; that explicit field is first sent by the index probe, so it is not yet confirmed by a run.

Still open after items 7 and 8, to be measured by the image index probe (`index build` without `--confirm-cost`): the number of tokens billed per catalog image and whether image tokens are also counted in `input_tokens`; the explicit `output_dimension` field; whether 1-channel greyscale JPEGs are accepted (the probe sample may not contain one).

## Section 2 item 9: the VLM pin, from documentation (2026-12-14)

The owner pinned Claude Sonnet 5.5 (`claude-sonnet-5-5`, Anthropic Messages API) on 2026-12-14: the benchmark has no target platform, and Sonnet is the middle of Anthropic's range. Settings written to `config.yaml -> models.vlm`: `provider: anthropic`, `base_url: https://api.anthropic.com`, `temperature: null`, `max_tokens: 150`, `extra_params: {thinking: {type: between_tools}}`. Price in `prices.yaml`: $2.00 input and $10.00 output per 1M tokens (`platform.claude.com/docs/en/about-claude/pricing`, read 2026-12-14; no long-context tier; no separate image rate listed).

From Anthropic's documentation, read 2026-12-14 (`/docs/en/build-with-claude/thinking`, `/docs/en/about-claude/models/overview`, `/docs/en/api/versioning`, `/docs/en/build-with-claude/vision`, `/docs/en/build-with-claude/handling-stop-reasons`, `/docs/en/api/messages`):

- **Reasoning:** Sonnet 5.5 thinks by default and rejects `thinking: {type: "disabled"}` with a 400. `thinking: {type: "between_tools"}` turns up-front thinking off; it "accepts no other field" and is accepted at effort `high` or below; the default effort of Sonnet 5.5 is `high`, so no effort setting is needed. "Without tools, the response contains only text." Thinking tokens count toward `max_tokens` and are billed as output tokens, so with thinking off the 150 tokens are the caption's.
- **Temperature:** under API version `2026-10-21` any `temperature` is a 400 on every model. The connector sends `anthropic-version: 2023-06-01`, for which no verbatim rule was found; omitting the field is valid under both, hence `null`. Captions are therefore not deterministic (the variability run measures it).
- **Input:** base64 `image/jpeg` blocks are supported; an image costs `ceil(width / 28) x ceil(height / 28)` visual tokens (a 512 x 512 query: 361).
- **Stops:** `stop_reason` `refusal` and `max_tokens`, as the connector maps them (`DESIGN.md` §5.6). The refusal fallback to another model is not enabled: a refusal stays `a_refused`.
- **Token limit field:** `max_tokens` (the connector always sends it for Anthropic; `max_tokens_field` applies to OpenAI-compatible providers only).

Not stated in the documentation, to be confirmed by the 20 smoke captions: that `anthropic-version: 2023-06-01` is still accepted for this model; that `usage.input_tokens` includes the image tokens; that the 20 captions are non-empty within 150 tokens.

## `small-mvr` indexes built (2026-12-14)

Built on the owner's machine with `embed-v5.0-pro`, `output_dimension: 2048`, under `http.index_rate_limit_per_min: {text: 1800, image: 360}` (`DESIGN.md` §5.5). Each build was preceded by its 100-item cost probe; both builds ended with exit 0, every call `ok` on the first attempt (no retry, no 429), and a rerun of each command reported the index complete and matching the settings (the integrity check of `DESIGN.md` §4.8).

| | text | image (`small`) |
|---|---:|---:|
| Directory | `text-small-mvr-embed-v5.0-pro-6e8c6956` | `image-small-mvr-small-embed-v5.0-pro-12239c08` |
| Rows | 7,075 | 45,596 |
| Distinct items embedded | 7,038 | 36,826 |
| Calls (probe included) | 76 | 386 |
| Tokens paid = from scratch | 1,025,002 | 2,190,484 |
| Cost at `prices.yaml` | $0.123 | $0.876 |
| Probe estimate | 1,009,740 tokens, $0.121 | 2,203,670 tokens, $0.881 |
| Wall time, probe and build | 238 s | 6,148 s |

- **Tokens per catalog image:** 59.5 on average (2,190,484 image tokens / 36,826 images of the `small` resolution, long side 256 px), reported in `meta.billed_units.image_tokens`. The Embed v4 assumption of about 334 tokens per image does not hold for Embed 5 Pro. For the about 330,000 distinct images of the `full` gallery this gives about 20M tokens, about $8; the `full` probe replaces this figure.
- **Tokens per document:** 145.6 on average (1,025,002 / 7,038).
- **Greyscale JPEGs are accepted:** 574 of the 36,826 distinct images embedded are mode `L` (counted with Pillow from the prepared files of the index map); none failed.
- **Explicit `output_dimension: 2048`** is accepted for text and image inputs.
- **A 96-image request** took 1.2 s at the median and 12.9 s at most, inside the 30 s timeout.
- **Pacing:** one request per 3.2 s (text) and per 16 s (image); no rate limit error from Cohere at these settings.

## `full` text index built (2026-12-14)

`text-full-embed-v5.0-pro-f42dda98`, same settings and rate limit as the `small-mvr` builds: exit 0, 122,573 rows, 121,334 distinct documents, 1,266 calls (probe included), every call `ok` on the first attempt, wall time 4,057 s. Paid 14,366,660 tokens ($1.72); the 7,038 documents of the `small-mvr` index came from the cache, so the from-scratch usage is 15,391,662 tokens ($1.85; probe estimate 15,470,800 tokens, $1.86). A rerun reported the index complete and matching the settings.

The `full` image probe (100 items) estimated 330,168 distinct images at about 18.0M tokens, $7.20 (`image-full-small-embed-v5.0-pro-bf1828c4`).

## `full` image index built (2026-12-15)

`image-full-small-embed-v5.0-pro-bf1828c4`, same settings and rate limit: exit 0, 583,194 rows, 330,168 distinct images, 3,442 paid calls (probe included), wall time 55,635 s (15.5 h, started 2026-12-14 23:56 CET). Paid 15,832,073 image tokens ($6.33); the 36,826 images of the `small-mvr` index came from the cache, so the from-scratch usage is 18,022,557 tokens ($7.21; probe estimate 18,008,500 tokens, $7.20), 54.6 tokens per image on average. A rerun reported the index complete and matching the settings.

- **Timeouts:** 25 of 3,465 logged requests ended with error code `timeout` and each succeeded on its second attempt. Only 3 were the client's 30 s read timeout (30.0, 31.1 and 33.3 s, "The read operation timed out"); the other 22 ended after about 18 s with `[Errno 60] Operation timed out`, the operating system's timeout on a connection, 8 to 70 minutes apart, mostly at 10-minute steps, which points to a connection dropped silently on the owner's network that the stale-connection check does not see. The same can happen in a smoke or measured run: each costs a retry. One successful call took 40.4 s: the client's timeout bounds each socket read, not the whole call. Beyond these: no other error, no 429, no rejected image. A timed-out request reports no usage, so `paid_usage` does not count it; whether Cohere billed any of them is not visible from the client (at most 25 batches, about 130,000 tokens, $0.05).
- **Effective pace:** about 320 images per minute against the limit of 360: the limiter spaces requests as if each held a full batch, the batches that shared images with the `small-mvr` cache were smaller, and each timeout cost its 18 to 33 s plus the retry.

### Indexing cost, all four indexes

| Index | Distinct items | Paid tokens | Paid | From-scratch tokens | From scratch |
|---|---:|---:|---:|---:|---:|
| text `small-mvr` | 7,038 | 1,025,002 | $0.12 | 1,025,002 | $0.12 |
| image `small-mvr` | 36,826 | 2,190,484 | $0.88 | 2,190,484 | $0.88 |
| text `full` | 121,334 | 14,366,660 | $1.72 | 15,391,662 | $1.85 |
| image `full` | 330,168 | 15,832,073 | $6.33 | 18,022,557 | $7.21 |
| total | | | $9.06 | | |

Text at $0.12 and image at $0.40 per 1M tokens (`prices.yaml`). The paid and from-scratch usage of each index is in its `index_meta.json`. The cache holds 330,168 image and 121,334 text embeddings (3.3 GB of stored values; `cache/cache.sqlite` is 3.97 GB).

- **Letter case:** Embed 5 Pro returned bit-identical vectors for documents that differ only in letter case (2 pairs in `small-mvr`, 61 in `full`), found while reviewing the indexes; pixel-identical JPEGs with different bytes also share a vector (1 and 2 pairs).

## Section 2 item 9: the 20 smoke captions (2026-12-15)

Two smoke runs on the 20 reserved smoke queries, `--gallery small` (`small-mvr`), Claude Sonnet 5.5 as pinned; both exit 0, 20 of 20 queries through A, A+R, B and C, no failure, refusal or retry, `estimate_eligible: true`, one fresh connection per host (`api.anthropic.com` 1 fresh and 19 reused).

| Run | `max_tokens` | Captions stopped at `max_tokens` | Output tokens | Words | Caption latency, median |
|---|---:|---:|---|---|---:|
| `20261215T143646Z` | 150 | 18 of 20 | 141 to 150 | 52 to 72, cut off | 2.14 s |
| `20261215T145328Z` | 300 | 0 of 20 | 145 to 195 | 64 to 77 | 2.45 s |

- **`max_tokens` is 300** (owner's decision of 2026-12-15, `DESIGN.md` §4.2 allows the change): at 150, Sonnet 5.5 was cut off in 18 of 20 captions although the prompt asks for at most 80 words; its 64 to 77 words take up to 195 tokens. The prompt is unchanged. No caption was empty in either run.
- **Request accepted as configured:** `anthropic-version: 2023-06-01`, no `temperature` field, `thinking: {type: between_tools}`; every call `ok` on the first attempt.
- **Token reporting:** `usage.input_tokens` was 466 for every query (512 x 512 JPEG plus the prompt), so it includes the image tokens (361 for the image plus about 105 for the prompt); `output_tokens_details.thinking_tokens` was 0 in all 40 calls, so `between_tools` turned thinking off; Anthropic reports no separate image token count (`a_vlm_image_tokens` is empty).
- **End to end:** `analyze` and `report` ran on both runs; the reports are headed "Smoke run: 20 queries, no conclusions". In the second run B and C have no latency figure because their query image embeddings came from the cache of the first run (cache hits are excluded from latency, `DESIGN.md` §5.2 and §5.6); the first run has them (B 0.29 s, C 0.26 s at the median).
- **Estimate for the measured run** from `20261215T145328Z`: $0.004033 per query x (1,164 queries + 20 warm-up) = $4.77.

## Measured run `20261215T150512Z` (2026-12-15)

The confirmatory run: MVR queries, `full` gallery, `small` catalog images, Claude Sonnet 5.5 (`max_tokens: 300`), `embed-v5.0-pro` at 2048 dimensions, `rerank-v5.0-pro`; started from the clean tree `69a8aa3`, cache `write_only`, 20 warm-up and 1,164 measured queries in one session of 72 minutes. `confirmatory: true`, pre-registration unchanged.

- **Failures:** 0 of 1,164 for every system; no refusal. Five retries over all calls (two `http_502` and three `timeout`, of which two on `api.cohere.com` and one on `api.anthropic.com`), so 3 queries are excluded for A and A+R, and the paired latency comparisons that involve either use 1,161 queries.
- **Connections:** 2 fresh of 1,184 to `api.anthropic.com`, 3 fresh of 3,552 to `api.cohere.com`.
- **Spend:** $4.66 by reported usage (measured $4.58, warm-up $0.08; estimate $4.77).
- **Main result** (95% bootstrap CI; the report is `runs/20261215T150512Z/report/report.md`):

| | A | A+R | B | C |
|---|---:|---:|---:|---:|
| Hit@1 | 18.0% | 17.7% | 36.8% | 13.2% |
| Hit@5 | 37.1% | 36.9% | 57.2% | 30.8% |
| MRR@100 | 0.271 | 0.271 | 0.458 | 0.218 |
| Median response time | 2.50 s | 2.97 s | 0.38 s | 0.29 s |
| Cost per 1,000 searches | $2.61 | $3.83 | $0.10 | $0.10 |

  Every comparison of both Holm families (B versus A and C versus A) is significant after adjustment: B finds the product first 18.7 points more often than A, C 4.8 points less often. Reranking (exploratory) does not change A's Hit@1 (difference -0.3 points, CI -2.4 to +1.8).

- **Effect of tied scores** (checked outside the pipeline, from `result_*.csv` and `groups.csv`): only B has ties that can change a hit, because products share catalog images (A, A+R and C have a tie across rank 1 or 5 in at most 4 queries each, none of which changes a hit) (the first two ranks tie in 144 of 1,164 queries). Nearly always every tied product, or none, is in the query's relevance group: B's Hit@1 is 36.8% with the ID tie-break, 36.7% expected under a random order of ties, 36.4% at worst and 37.0% at best; Hit@5 57.2% in every case to 0.1 points. The tie-break has no bearing on the result.
- **Independent recomputation** (the reviewer, without the pipeline's metric or statistics code): every metric, discordant count, latency median, cost and Holm decision matches; exact McNemar on Hit@1 gives p = 2.6e-30 (B versus A) and 1.9e-5 (C versus A).
- **Why reranking does not help A:** it does reorder (median Kendall tau 0.37 against A's order) and its scores belong to the right documents (4,000 pairs checked), but of the 829 queries whose relevant product is in A's top 100 it moved it up in 305, down in 344 and not at all in 180. A likely reason: the reranker sees only the caption, the same information A searched with.
- **B and C were not faster than A in every query:** in 2 of 1,161 the query image embedding took about 3.9 s.

## Spin run `20261215T164356Z` (2026-12-15)

Exploratory: 1,000 spin queries (real studio photos from a turntable), `full` gallery, with `a+r-fast`; other settings as in the measured run. Exit 0; spend $5.07 (estimate $4.71; the spin photos are up to 768 px on the long side and use 659 VLM input tokens on average, against 466 for the 512 x 512 smoke queries).

| | A | A+R | `a+r-fast` | B | C |
|---|---:|---:|---:|---:|---:|
| Hit@1 | 22.8% | 24.4% | 23.6% | 46.7% | 20.2% |
| Hit@5 | 47.8% | 49.3% | 46.2% | 75.7% | 43.9% |
| Median response time | 2.54 s | 3.01 s | 2.95 s | 0.43 s | 0.34 s |
| Cost per 1,000 searches | $3.04 | $4.27 | $3.59 | $0.16 | $0.16 |

- B minus A on Hit@1: +23.9 points (95% CI 20.4 to 27.4), so B's lead in the measured run is not only an effect of renders. Spin photos are still close in style to the catalog; on the customer photos B had no lead (run `20261216T132709Z`).
- **Network outage** on the owner's side from 18:29 to 18:55 CET (timeouts on both hosts and one call with two failed name lookups): 2 queries failed for A, B and C, 3 for A+R and 3 for `a+r-fast`. Only 4 queries finished in that window. Without them, or without the whole block of 25 queries around it (601 to 625), the medians of A, A+R, B and C change by at most 1.2 ms and that of `a+r-fast` by at most 6.1 ms.

## Caption variability run `20261215T182206Z` (2026-12-15)

100 queries of the measured run, each captioned 3 more times; $0.78. Temperature cannot be set for Claude Sonnet 5.5, so repeats differ.

- **Caption text** differs between repeats in 100% of the queries.
- **A's first product** differs between repeats in 60% (95% CI 51 to 70).
- **A's Hit@1** is not the same in every repeat in 7% (95% CI 2 to 12). Over these 100 queries A found the product first in 14, 16 and 19 cases in the three repeats, and in 18 in the measured run.

## Small gallery run `20261215T183524Z` (2026-12-15)

Exploratory: the 1,164 MVR queries of the measured run, searched in the `small-mvr` gallery (7,075 listings instead of 122,573), with `a+r-fast`. Exit 0, 0 failures, 1 retried timeout; spend $5.34 (estimate $5.47).

| | A | A+R | `a+r-fast` | B | C |
|---|---:|---:|---:|---:|---:|
| Hit@1 | 23.8% | 23.6% | 22.7% | 43.2% | 19.0% |
| Hit@5 | 44.5% | 42.2% | 41.5% | 61.6% | 37.0% |
| Median response time | 2.35 s | 2.82 s | 2.75 s | 0.28 s | 0.27 s |
| Cost per 1,000 searches | $2.61 | $3.85 | $3.17 | $0.10 | $0.10 |

- B minus A on Hit@1: +19.4 points (95% CI 16.3 to 22.5), against +18.7 on the `full` gallery. Every system finds more in the smaller gallery, and the gap between A and B stays about the same.

## Larger caption model run `20261215T195604Z` (2026-12-15)

Exploratory: the 1,164 MVR queries of the measured run, `full` gallery, with the `a-large` variant: Claude Opus 5.5 (`claude-opus-5-5`, effort `low`, `max_tokens` 2000, $4 / $20 per 1M tokens, set by the owner) writes the caption instead of Claude Sonnet 5.5, then the same text search as A. Opus 5.5 cannot turn thinking off, hence the effort setting and the larger limit. Exit 0, 0 failures, 2 retried timeouts (both on A's Sonnet calls); spend $12.16 (measured $11.95, warm-up $0.21; estimate $12.47, smoke run `20261215T195349Z`). The run is not confirmatory (`stats.confirmatory_run` names the first measured run), so there are no verdicts: the report is `runs/20261215T195604Z/report/report.md`.

| | A | A+R | B | C | `a-large` |
|---|---:|---:|---:|---:|---:|
| Hit@1 | 17.2% | 16.8% | 36.8% | 13.1% | 17.7% |
| Hit@5 | 37.5% | 35.9% | 57.2% | 30.8% | 38.1% |
| Median response time | 2.36 s | 2.84 s | 0.38 s | 0.30 s | 3.32 s |
| Cost per 1,000 searches | $2.60 | $3.83 | $0.10 | $0.10 | $6.33 |

- **`a-large` against A:** Hit@1 +0.5 points (95% CI -1.3 to +2.3), Hit@5 +0.5 points (CI -1.5 to +2.5), MRR@100 +0.008 (CI -0.005 to +0.021). A larger caption model made no measurable difference to accuracy. It is slower (median per-query difference +921 ms, CI +884 to +971) and costs 2.4 times as much per search ($6.33 against $2.60, +$3.73 per 1,000, CI 3.68 to 3.77).
- **Gap to B:** B finds the product first 19.1 points more often than `a-large` (36.8% against 17.7%). That is the plain difference of the two Hit@1 values; the run has no paired contrast with a CI for B against `a-large` (the automatic contrasts are `a-large` against A), so no interval is given. B minus A in this run is +19.6 points (CI +16.5 to +22.8), so the gap to B did not narrow.
- **Captions:** 0 truncated, 0 refused, 0 empty of 1,164. Mean usage per query: 468 input tokens and 222 output tokens, of which the thinking is billed as output (A: 466 and 166); 94 caption-embedding tokens as for A.
- **Repeats A, A+R, B and C as a side effect:** the run measures them again, and they land close to the measured run: A 17.2% Hit@1 against 18.0%, A+R 16.8% against 17.7%, B 36.8% in both, C 13.1% against 13.2%; the median response times are within 0.14 s (A 2.36 s against 2.50 s). The A difference is the caption variation of `docs/data-notes.md`, "Caption variability run". These second values are exploratory and replace nothing in the confirmatory run.
- **Reach of the result:** it holds for this effort level (`low`) and this prompt (`caption_v1`). A higher effort, or a prompt written for the larger model, was not tried, and prompts are not tuned on measured queries.

## Temperature as a setting (read 2026-12-15)

Asked after the caption variability run: could a VLM with `temperature: 0` give repeatable captions? Decision of the owner: no extra run, document the facts.

**What the providers accept**

| Provider | Current models | Still accepting a temperature |
|---|---|---|
| Anthropic | Non-default values are a 400 on Claude 4.7 and later (Opus 5.5, Sonnet 5.5, Haiku 5.5 included). From API version `2026-10-21` the parameters are a 400 on every model, even at the default value. | Claude 4.6 and Haiku 4.5, on API version `2023-06-01` |
| Google | Deprecated since 2026-07-21. From Gemini 3.6 Flash and 3.5 Flash-Lite on they are ignored, and future generations will return an error. | none confirmed |
| OpenAI | GPT-5.4 and GPT-5.2 accept them only with reasoning effort `none`; the older GPT-5 models never do. For GPT-6 only a third-party source (the AI SDK documentation) says they are unsupported; no OpenAI page confirming it was found. | GPT-5.4 and GPT-5.2 at effort `none` |

**Why, as far as the providers say**

- **Google** gives the only official reason found: "Gemini 3's reasoning capabilities are optimized for the default settings." It suggests explicit rules in the system instruction instead.
- **Anthropic** gives none in the pages read, and says "No other setting replaces it."
- **OpenAI** gives none in the page read; it points to reasoning effort, verbosity and output length as the controls to use.

**Interpretation, not stated by Anthropic or OpenAI:** the change came with reasoning models. They are trained and tuned to sample their reasoning at the default setting, and one temperature would apply to the hidden reasoning as well as to the answer, so lowering it can harm the reasoning. Control has moved to effort, verbosity and instructions.

**Temperature 0 was never a guarantee.** Thinking Machines Lab (2025-09-10) sampled 1,000 completions at temperature 0 from one open model on its own vLLM server and got 80 different texts. The cause it names is that a server's load changes the batch size, which changes the floating-point results; with batch-invariant kernels all 1,000 were identical. So `temperature: 0` would have reduced the variation measured here, by an unknown amount, not removed it.

**What it means for this benchmark:** the variation measured in run `20261215T182206Z` (first product differs in 60% of the photos, hit or miss in 7%) belongs to system A as it would be built today. B and C make no generative call.

Sources: `platform.claude.com/docs/en/about-claude/model-deprecations`, `platform.claude.com/docs/en/api/migration-2026-10-21`, `platform.claude.com/docs/en/models/sonnet-5-5/migration-guide`, `aistudio.google.com/docs/changelog`, `aistudio.google.com/docs/whats-new-gemini-3.6`, `aistudio.google.com/docs/whats-new-gemini-3.5`, `developers.openai.com/api/docs/guides/latest-model/gpt-5.4.md`, `ai-sdk.dev/providers/ai-sdk-providers/openai.md`, `thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/`.

## Real customer photos: licence of Amazon Reviews 2023 (read 2026-12-15)

- **No licence for the data.** The Hugging Face card has no licence field, and the dataset site, the GitHub README and the lab's dataset page state no terms. The MIT licence in the GitHub repository covers the code.
- **The only statement** is the maintainer's on Hugging Face (discussion 1, 2024-03-08): "we are not in a position to assign a license to this dataset or dictate the terms of its usage. We have made the dataset available primarily for research purposes."
- **Photos are not mentioned** in any of these places. They were posted by customers on Amazon.
- **Decision of the owner (2026-12-15):** the photos may be used as benchmark queries, which includes sending them to the Cohere and Anthropic APIs. The report may show a few of them as examples (decided later the same day, replacing "only numbers are published"); the photo set itself is not redistributed and no photo is committed. The owner judges the use to fit the maintainers' "primarily for research purposes"; there is still no licence that says so.

Sources: `github.com/hyp1231/AmazonReviews2023`, `huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023` (card and discussion 1), `amazon-reviews-2023.github.io`, `cseweb.ucsd.edu/~jmcauley/datasets.html`.

## Real customer photos: are there 1,000? (counted 2026-12-15)

**Yes.** Amazon Reviews 2023 has customer photos for 7,890 of our 121,848 product IDs, in 5,266 relevance groups. In a random sample about 45% of the photos were clearly usable, so about 2,370 groups would have a usable one even if only one random photo per group were looked at (95% CI 1,920 to 2,840).

**How it was counted.** The six matching review files (24.7 GB compressed, 208,402,723 reviews) were read as a stream to the end; only the product IDs and photo links of matching reviews were kept, no review text and no user ID. A product matches when its ABO item ID equals the review's ID.

| Matched on | Reviews with photos | Products | Relevance groups | Distinct photos |
|---|---:|---:|---:|---:|
| `asin` (the variant that was reviewed) | 38,858 | 7,890 | 5,266 | 64,041 |
| `parent_asin` (covers other colours and sizes) | 19,553 | 4,384 | 3,262 | 32,335 |

The review counts include 405 duplicate rows in the source, and 128 photo links belong to two products; products and groups are not affected. Only 222 products match on `parent_asin` alone. Use `asin`: it names the exact variant.

| Review file | Reviews | Our products with a review (`asin`) | Reviews with photos (either ID) |
|---|---:|---:|---:|
| Home_and_Kitchen | 67,409,944 | 4,846 | 24,754 |
| Clothing_Shoes_and_Jewelry | 66,033,346 | 3,728 | 4,458 |
| Tools_and_Home_Improvement | 26,982,256 | 2,037 | 4,641 |
| Cell_Phones_and_Accessories | 20,812,945 | 121 | 261 |
| Grocery_and_Gourmet_Food | 14,318,520 | 4,779 | 5,246 |
| Office_Products | 12,845,712 | 749 | 3,748 |

- **Product types:** 247 among the 5,266 groups. Largest: GROCERY 1,060, FINERING 180, HARDWARE_HANDLE 169, FINENECKLACEBRACELETANKLET 168, SHOES 156, FINEEARRING 152, HOME_BED_AND_BATH 150, CHAIR 144, HOME 139, OFFICE_PRODUCTS 110.
- **Overlap with the render queries:** 505 of the 1,204 MVR groups (measured, warm-up and smoke) have a customer photo, so renders and customer photos could be compared on the same products.

**Sample.** 120 groups drawn with seed 20261212, one random photo each, looked at next to the catalog image by `fable` in one pass. The intervals are Wilson intervals and cover the sampling only, not the judgement. All 120 links worked; the shorter side is 375 to 1,594 px.

| Verdict | Photos | Share (95% CI) |
|---|---:|---:|
| Clearly usable: the product is visible and recognisable | 54 | 45% (36 to 54%) |
| Borderline: very small, partly visible, back of the package, one item of a set | 30 | 25% |
| Not usable: cooked food, close-up of damage, manual, shipping box, another product, a recognisable person | 36 | 30% |

- **The IDs mean the same products** (checked for `asin`, from which the sample was drawn). In most photos the catalog product is plainly the same one. Three photos show another product (8, 38 and 42 in the sample), so a query set needs a check against the catalog image.
- **Second reader.** `opus` labelled the same sample without seeing the first labels: 55 usable, 47 borderline, 18 not usable, with the same label on 87 of 120. 48 photos are usable for both (40%), which still gives about 2,110 groups (95% CI 1,670 to 2,580). 1,000 groups need only 19%.
- **Two photos show a person** (12 a full face, 92 part of one); they were counted as not usable.

**What a query set would need** (written before the set was designed; what was built is in the next section):
- A written rule for "usable", applied before any search is run. Keeping only clear photos makes the set easier than what customers really send, so the report must say how many were rejected and why.
- Screening by a person, or by a model that is not one of the compared systems. About 2,200 photos would have to be looked at for 1,000 clearly usable ones. Trying a second photo of the same product uses up fewer groups, not fewer looks.
- Photo orientation: some photos are stored sideways (0 and 62 in the sample), and 119 of the 120 have no EXIF data, so there is no tag to correct them by. They stay sideways unless screening rotates or rejects them.
- A limit on groceries (20% of the groups), or a result per product type.

The working files (links, sample, labels, the 120 photos) are in the gitignored `scratch/to261/` on the owner's machine; nothing of them is committed.

## Customer photo query set (built 2026-12-16)

999 customer photos, one per relevance group, built as `DESIGN.md` section 3.8 describes. No search had been run on any of them when the labels were fixed.

- **Candidates:** 5,107 groups are left after removing reserved groups, ambiguous products and shared links. The first 2,600 of the walk were fetched in 1 min 43 s (438 MB); 18 photos were no longer online.
- **Screening:** it ended at the 1,000th usable photo, after 1,257.

| Label | Photos | Share |
|---|---:|---:|
| `usable` | 1,000 | 79.6% |
| `not_visible` | 115 | 9.1% |
| `contents_only` | 91 | 7.2% |
| `person` | 23 | 1.8% |
| `other_product` | 19 | 1.5% |
| `unreadable` | 9 | 0.7% |

- **Who looked:** Claude Fable 5.2, on contact sheets that show the photo next to the main catalog image and the product name; the original photo was opened when a cell was too small. Positions 0 to 23 were labelled in the main session and served as worked examples for four parallel readers of the same model (324 photos each, the last one cut at the stop). Their usable shares were 79% to 82%. No person checked the labels.
- **More usable photos than in the feasibility sample** (45% clearly usable, 25% borderline): the rule has no borderline label and keeps a photo in doubt.
- **Second reader:** `opus` labelled 100 of the 1,257 without seeing the first labels. 91 labels agree (Cohen's kappa for usable or not: 0.73). All 9 differences are about usable or not: 7 photos are usable only for the first reader, 2 only for the second. Most are close-ups. No label was changed.
- **Rotation:** 23 usable photos were set upright. **pHash:** 1 usable photo was the shop's own picture and was dropped, which leaves 999.
- **Mix:** 157 product types; the largest are GROCERY 183, FINERING 36, HARDWARE_HANDLE 35, FINEEARRING 35, SHOES 33. 779 queries have one right listing, 958 at most five. Only 92 groups are also in the render set.
- **Photos are larger than renders:** 417,000 pixels on average after the resize to 768 px, against 262,000 (512 x 512). Image tokens cost more, so an estimate from the MVR smoke run is a little low.

The photos, links and labels are in the gitignored `data/raw/customer_photos/` on the owner's machine.

## Customer photo run `20261216T132709Z` (2026-12-16)

Exploratory: A, A+R, B and C on the 999 customer photos, `full` gallery, 14:27 to 15:32 CET, commit `97a5937`, FAISS at 1 thread. Approved by the owner for about $4.70; the tool's estimate was $4.11 and the spend $4.52 (measured $4.44, warm-up $0.08). The cache was `write_only` with 0 hits.

| | A | A+R | B | C |
|---|---:|---:|---:|---:|
| Hit@1 | 28.4% | 31.2% | 28.3% | 20.5% |
| Hit@5 | 53.1% | 56.5% | 50.3% | 41.6% |
| Hit@10 | 60.8% | 65.0% | 58.5% | 51.5% |
| Hit@100 | 81.7% | 81.7% | 81.6% | 79.5% |
| Median response time | 2.61 s | 3.07 s | 0.38 s | 0.30 s |
| Cost per 1,000 searches | $3.12 | $4.29 | $0.16 | $0.16 |

- B minus A on Hit@1: -0.1 points (95% CI -3.4 to +3.2); C minus A: -7.9 (-10.6 to -5.2); A+R minus A: +2.8 (+0.3 to +5.2). In the main run B minus A was +18.7.
- **Failures:** one caption failed (`customer-ab208cf04e21ba2a`), a miss for A and A+R; no refusal; three timeouts were retried.
- **Not paired with the main run.** Only 92 relevance groups are in both. On those, with the customer photo and with the render: A 27.2% and 19.6%, A+R 31.5% and 16.3%, B 35.9% and 40.2%, C 17.4% and 16.3% Hit@1. B minus A is +8.7 points with the customer photos (95% CI about -2 to +20) and +20.7 with the renders (about +9 to +33); the drop is 12.0 (about -3 to +27). 92 queries are too few to tell whether the lead shrinks, vanishes or stays, so it is open whether the photos or the products cause the change in the whole set.
- **Groceries** (183 queries; printed names) favour A: Hit@1 A 38.8%, B 29.5%. Without them: A 26.1%, A+R 29.4%, B 28.1%, C 18.5% (816 queries), so they are not the reason why B's lead is gone.
- The figures of the last two points were computed separately from the result files (the CIs by the reviewer, 20,000 bootstrap resamples); they are not in the report.
- **Example photos:** all eight were looked at before publishing: no face, no personal details; a hand is visible in two, and what looks like a foot in a sock at the edge of one.

## Why B has no lead on the customer photos: checks after the run (2026-12-16)

Asked by the owner after the results were known, so everything here is exploratory. Computed from the recorded rankings of runs `20261216T132709Z` and `20261215T150512Z` with a local script (`scratch/customer_misses.py`, not committed; 10,000 bootstrap resamples, so a bound can differ from the report by 0.1). No label, score or report was changed. The figures were not recomputed independently.

**Twin listings.** For 467 of the 999 customer queries (46.7%), a picture of the right group is also, byte for byte, a picture of a listing in another relevance group: another size, or a re-listing. Among the 1,164 render queries it is 133 (11.4%). A twin that is ranked first counts as a miss, so Hit@1 is too low for every system. It does not explain why B has no lead:

| Hit@1, customer photos | Queries | A | A+R | B | B minus A (95% CI) |
|---|---:|---:|---:|---:|---:|
| As scored | 999 | 28.4% | 31.2% | 28.3% | -0.1 (-3.3 to +3.2) |
| A first result that shares a picture with the right group counts as right | 999 | 39.3% | 41.2% | 35.9% | -3.4 (-6.9 to 0.0) |
| Only queries without a twin | 532 | 30.8% | 33.6% | 31.4% | +0.6 (-4.1 to +5.3) |
| Only queries with a twin | 467 | 25.7% | 28.5% | 24.8% | -0.9 (-5.6 to +3.9) |

The second row is generous: a twin can be a different size, which a photo often does not show. On the renders the same rule gives A 18.7% and B 37.1%, +18.4 (+15.2 to +21.5), so the main result does not depend on it.

**Index.** Every right listing has at least one picture in the image index. 23 of B's misses have the same score as the first result.

**Brand in the caption.** For 217 customer queries A's caption contains a word of the product's brand other than "Amazon": A 48.4%, B 41.0%, B minus A -7.4 (-15.2 to +0.5). For 735 it does not: A 23.5%, B 24.1%, +0.5 (-3.1 to +4.2). The other 47 listings have no brand field. Among the renders only 15 captions name the brand.

**24 random misses of B** (twins left out), looked at by `fable`: no photo was clearly linked to the wrong product. Some photos show other things that B found instead (a sofa under the cushions, the bedspread under a pillow), and some show the product unlike any catalog picture (the back of a package, a close-up of a belt, a lamp far away in a dark room). These are likely reasons for the misses, not tested ones.

**Weak points of the screening.** The rule keeps a photo when the shape *or* the label can be made out, so photos of the back of a package are in the set, and those favour A. At least 2 of the 24 (a plate of cookies, spilled chocolate chunks) show only the contents and could have been rejected. Labels stay as they are: they were fixed before the search (`DESIGN.md` §3.8).

## Open-weight variants on the owner's Mac (measured 2026-12-16)

Apple M1 Pro (32 GB), macOS 15.4.1, torch 2.15.0, transformers 5.27.1, fp16 on MPS, through the benchmark's own `load_variant` and connector (commit `b92a4bb`). Revisions: `facebook/dinov2-large` at `47b73eefe95e8d44ec3623f8890bd894b6ea2d6c`, `google/siglip2-so400m-patch14-384` at `e8e487298228002f3d8a82e0cd5c8ea9c567f57f` (the head of `main` when downloaded; not pinned in `config.yaml`). No index was built and no API was called.

**Both load and run.** `torch.mps.synchronize()`, `torch.backends.mps.is_available()` and the fp16 copies work as the code expects; the GPU is recorded as `Apple M1 Pro`, driver `15.4.1`.

**Vectors**, 64 catalog images against the same model in float32 on the CPU:

| | `b-dinov2` | `b-siglip2` |
|---|---:|---:|
| Cosine to the CPU vector, lowest / median | 0.99911 / 0.999996 | 0.99997 / 0.999996 |
| Largest change of a similarity between two of the images | 0.0065 | 0.0017 |
| Nearest other image is the same | 64 of 64 | 63 of 64 |
| A repeat on MPS gives the same bytes | yes | yes |
| One image at a time against a batch of 64 | identical | similarities change by at most 0.0001 |

So MPS gives correct vectors; the small differences are why vectors of different devices are never mixed (`DESIGN.md` §4.8).

**Speed**, 1,280 catalog images in batches of 64 after a warm-up batch, and the 20 smoke queries one at a time; the first and the last batch took equally long, so heat caused no slowdown within the one to four minutes measured:

| | `b-dinov2` | `b-siglip2` |
|---|---:|---:|
| Whole time per image (GPU share) | 44.4 ms (42.6) | 188.0 ms (184.0) |
| Estimated build, `full` gallery (330,168 distinct images) | 4.1 h | 17.2 h |
| Estimated build, `small-mvr` gallery (36,826) | 0.5 h | 1.9 h |
| Embedding one query photo, median | 62 ms | 196 ms |

The estimates leave out reading, caching and indexing, and a build of many hours may slow down from heat.

## One OpenMP runtime in the `gpu` environment on macOS (measured 2026-12-16)

torch 2.15.0 and faiss-cpu 1.16.1 (macOS wheels, Python 3.13, Apple M1 Pro) each ship a `libomp.dylib`.

**Crash.** `hatch run gpu:index-build --index image --gallery small-mvr --variant b-dinov2` died with exit 245 (segmentation fault) while loading the model. The stack was in libomp (`__kmp_suspend_64`), under the worker threads of transformers' `_materialize_copy`. With torch imported before faiss the process stops with `OMP: Error #15` (two runtimes initialised). The timing probe of the section above did not hit this: it used torch and transformers but did not load faiss in the same process, so it did not exercise both libraries together as the index build does. That is the explanation that fits, not a separate test of it.

**Fix.** Replace `faiss/.dylibs/libomp.dylib` by a relative link to `../../torch/lib/libomp.dylib`. Every OpenMP symbol faiss needs is in torch's copy. With the link, 9 of 9 model loads passed in three import orders (none, faiss first, torch first). `KMP_DUPLICATE_LIB_OK` was not used: OpenMP documents that it can give wrong results silently. `scripts/link_openmp.py` does it, run by hatch as a post-install command of the `gpu` environment on macOS (hatch 1.14.1 runs post-install commands once, at creation, after the project and its `open-weight` feature are installed). After `hatch env remove gpu` and a fresh creation the link was there and `scratch/omp_probe.py none`, `faiss` and `torch` each exited 0 and printed `loaded` and `search [0 1 2]`. If faiss-cpu is reinstalled into an existing `gpu` environment, run `hatch run gpu:python -m scripts.link_openmp` again, or remove the environment.

**Results do not change, apart from the thread count.** 600 searches of 200 results over the two `small-mvr` Cohere indexes:

| Environment | Against `eval` |
|---|---|
| Shared copy, torch not imported | byte-identical |
| Shared copy, torch imported | scores differ by at most 1.2e-7; 723 of 120,000 ranked positions differ |
| `eval` with `OMP_NUM_THREADS=8` | byte-identical to the shared copy with torch imported |

The difference comes from torch lowering the OpenMP thread count of the process from 10 (faiss alone) to 8, not from the shared library. This measurement covers a process that sets no thread count. `run` and `replay` both set FAISS to `search.faiss_threads` (`DESIGN.md` §5.3, §5.9), so a replay needs no environment variable to match a run, and `OMP_NUM_THREADS` has no effect on them.

**Torch resets the FAISS count lazily (probed 2026-12-16, torch 2.15.0, faiss-cpu 1.16.1, shared `libomp`, Apple M1 Pro).** After `faiss.omp_set_num_threads(1)`, the first parallel torch CPU operation in that thread brings `faiss.omp_get_max_threads()` to 8. If `torch.set_num_threads(1)` was called first, or torch's lazy initialisation had already happened before the FAISS call, the count stays 1. So `load_variant` sets torch to `search.faiss_threads`, and the count is checked before every warm-up and measured query (`DESIGN.md` §5.3).

## Open-weight run `20261216T071351Z` (2026-12-16)

Exploratory: the 1,164 MVR queries in the `small-mvr` gallery, with `b-dinov2` and `b-siglip2` next to the four main systems, on the owner's Mac (Apple M1 Pro, MPS, fp16, FAISS at 1 thread). Revisions pinned in `config.yaml` (`DESIGN.md` §4.8).

**Index builds** (`small-mvr`, 45,596 rows, 36,826 distinct images, no API call):

| | `b-dinov2` | `b-siglip2` |
|---|---:|---:|
| Index | `image-small-mvr-small-facebook--dinov2-large-6e60fdee` | `image-small-mvr-small-google--siglip2-so400m-patch14-384-cf4d8dbf` |
| GPU seconds | 1,567 | 6,754 |
| Wall time | 28 min | 1 h 56 min |
| Cost at the reference GPU price | $0.68 | $2.93 |

**Smoke run** `20261216T071206Z`: exit 0, 0 failures of 20; the estimate for the measured run was $4.92.

**Measured run:** exit 0, 0 failures, 2 retried timeouts (both in A's chain, left out of the latency figures), 77 minutes. API spend $4.67; the 353 GPU seconds are not part of it.

| | A | A+R | B | C | `b-dinov2` | `b-siglip2` |
|---|---:|---:|---:|---:|---:|---:|
| Hit@1 | 24.1% | 24.6% | 43.2% | 19.0% | 35.4% | 32.6% |
| Hit@5 | 43.0% | 42.9% | 61.6% | 37.0% | 48.3% | 53.7% |
| Hit@100 | 77.7% | 77.7% | 82.7% | 75.2% | 73.5% | 81.4% |
| MRR@100 | 0.332 | 0.334 | 0.514 | 0.278 | 0.416 | 0.423 |
| Median response time | 2.48 s | 2.95 s | 0.29 s | 0.27 s | 0.09 s | 0.24 s |
| Cost per 1,000 searches | $2.60 | $3.84 | $0.10 | $0.10 | $0.035 to $37.44 | $0.095 to $37.44 |

- **Against B (Cohere Embed 5 Pro):** Hit@1 is 7.8 points lower for `b-dinov2` (95% CI 4.8 to 10.9) and 10.6 points lower for `b-siglip2` (7.6 to 13.6).
- **Against A:** Hit@1 is 11.3 points higher for `b-dinov2` (8.1 to 14.4) and 8.5 points higher for `b-siglip2` (5.5 to 11.5). So in this setting image search leads the caption route with all three image models, not only with Cohere's.
- **Between the two:** `b-dinov2` has more first places (it alone is right on 183 queries, `b-siglip2` alone on 151), `b-siglip2` more hits in the first five and the first hundred. The analysis has no contrast between them, so no interval is given. `b-siglip2` carries the handicap named under "Image size" below, so its result may be better with larger catalog images.
- **Cost:** the lower bound is a GPU that is always busy, the upper figure a GPU rented around the clock for 1,000 searches a day; at 10,000 a day it is $3.74. The price is AWS's for an M2 Pro Mac, a reference only, because the runs used the owner's own M1 Pro.
- **Response time** is for this laptop, with no network in the open-weight path. The Cohere systems include the network round trip.
- **Image size:** the models get 224 px (`b-dinov2`) and 384 px (`b-siglip2`) input. The catalog images of `b-siglip2` (at most 256 px) were upscaled to its 384 px, the handicap `DESIGN.md` §4.6 names, while the queries (512 px) were reduced to it. The catalog images of `b-dinov2` (at most 256 px) were resized to 224 px. So the result of `b-siglip2` may be better with `original` catalog images, which was not tested.
- **Repeatability:** B and C have the same Hit@1 result on every query as in the earlier small gallery run `20261215T183524Z`, and also the same Hit@5 and Hit@100. The first relevant rank differs on 3 queries (B) and 1 (C), further down the list, so the Cohere vectors are not bit-repeatable (compared from `metrics_*.csv` of both runs). A differs on 72 and A+R on 107 of 1,164, because the captions are written anew; A's rate moved from 23.8% to 24.1%.

## Replay of the main run, `20261215T233545Z` (2026-12-16)

`bench replay --run 20261215T150512Z`, its first use on a real run: exit 0, 1,164 queries searched again from the recorded captions and vectors in about 3 minutes, no model call, $0. `result_{ts}.csv` is byte-identical to the source's, and `analyze` gives the same numbers in every block; only the run ID, the replay fields, the manifest, the spend (0) and the variability block (not passed) differ. So the published accuracy results follow from the recorded vectors and indexes alone.

The first attempt was refused, because `variants.a-large` was set in `config.yaml` after the main run, although that run had no variant. It ran with a copy of the config in which `a-large` is null, as it was at the time.

## Hit@10 added after the runs (2026-12-16)

Hit@10 ("found it in the first ten", the first relevant product among the first 10) was added on the owner's request after all runs. It is computed from the recorded rankings, so no run was repeated and nothing was paid for: `bench analyze` and `bench report` ran again on the five published runs, whose reports and statistics are refreshed in `results/`. Hit@10 is exploratory everywhere, also on the confirmatory run, and in no family (`DESIGN.md` sections 6.1, 6.5).

Hit@10 per system, mean and 95% bootstrap CI:

| Run | A | A+R | B | C | Other |
|---|---|---|---|---|---|
| `20261215T150512Z` (main, MVR, full) | 46.5% (43.6-49.3) | 45.4% (42.4-48.2) | 62.5% (59.5-65.3) | 38.4% (35.6-41.2) | |
| `20261215T164356Z` (spin, full) | 58.2% (55.1-61.3) | 59.4% (56.3-62.6) | 81.1% (78.7-83.5) | 53.0% (49.9-56.1) | a+r-fast 55.5% (52.4-58.6) |
| `20261215T183524Z` (MVR, small gallery) | 51.6% (48.7-54.5) | 49.7% (46.7-52.6) | 67.5% (64.8-70.2) | 45.2% (42.3-48.0) | a+r-fast 48.0% (45.1-50.9) |
| `20261215T195604Z` (MVR, full, a-large) | 45.4% (42.5-48.3) | 45.1% (42.3-47.9) | 62.5% (59.5-65.3) | 38.4% (35.6-41.2) | a-large 45.7% (42.8-48.5) |
| `20261216T071351Z` (MVR, small gallery, open-weight) | 51.7% (48.9-54.6) | 49.3% (46.4-52.1) | 67.5% (64.8-70.2) | 45.2% (42.3-48.0) | b-dinov2 54.5% (51.5-57.4); b-siglip2 60.6% (57.7-63.4) |

B minus A on Hit@10, paired difference in points with its 95% CI (n = queries):

| Run | B minus A | n |
|---|---|---:|
| `20261215T150512Z` | +16.0 (13.0 to 19.0) | 1164 |
| `20261215T164356Z` | +22.9 (19.6 to 26.1) | 1000 |
| `20261215T183524Z` | +15.9 (12.9 to 18.8) | 1164 |
| `20261215T195604Z` | +17.1 (14.1 to 20.1) | 1164 |
| `20261216T071351Z` | +15.8 (12.8 to 18.8) | 1164 |

Everything else stayed identical: a script compared the old and the new `summary.json`, `analysis_*.json`, `metrics_*.csv`, `comparison_*.csv` and `latency_comparison_*.csv` of each run and found, apart from the added `hit@10` fields, columns and rows, no changed value, the two Holm families and their p-values included; the `report.md` files differ only in the Hit@10 row, column, rows and note, and `examples.html`, the latency and cost plots and the example images are byte-identical. Hit@10 was also recomputed for every system from `result_{ts}.csv` and `data/prepared/groups.csv` with a separate script and matches `summary.json` exactly.
