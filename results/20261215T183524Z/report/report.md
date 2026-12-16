# Report: run 20261215T183524Z

**Not confirmatory.** Only the one pre-registered run (the first measured MVR run on the full gallery at small resolution, and its direct replays) is confirmatory; here every difference is shown as an effect with its confidence interval and carries no verdict.

## What was compared

A customer sends a photo of a product and the shop must find that product in its catalog. This report compares four ways of doing it on 1164 test photos, computer renders of the catalog products, searched against a smaller part of the catalog: Describe the photo, then search the text (A), A plus reranking (A+R), Search the catalog photos (B), Match the photo to the catalog text (C). It measures how often each finds the right product, how fast it answers and what it costs.

## Results

|  | Describe the photo, then search the text (A) | A plus reranking (A+R) | Search the catalog photos (B) | Match the photo to the catalog text (C) |
|---|---|---|---|---|
| Found the right product first | 24% (21–26%) | 24% (21–26%) | 43% (40–46%) | 19% (17–21%) |
| Found it in the first five | 45% (42–47%) | 42% (39–45%) | 62% (59–64%) | 37% (34–40%) |
| Found it in the first ten | 52% (49–54%) | 50% (47–53%) | 68% (65–70%) | 45% (42–48%) |
| Typical response time | 2.35 s | 2.82 s | 0.28 s | 0.27 s |
| Slowest 5% of responses (approximate) | 3.12 s | 3.58 s | 0.52 s | 0.51 s |
| Cost per 1,000 searches | $2.61 ($2.60–$2.61) | $3.85 ($3.84–$3.85) | $0.10 ($0.10–$0.10) | $0.10 ($0.10–$0.10) |
| Extra index needed | No | No | Yes (catalog images) | No (reuses A's) |

Figures in brackets are 95% bootstrap confidence intervals; plots are in the technical appendix ([accuracy](plots/hit_at_k.png), [latency](plots/latency_ecdf.png), [cost](plots/cost_per_1000.png)).

## How the systems differ

This run is not confirmatory (it is exploratory by design): every difference is described by its effect and confidence interval only, without a verdict.

- Found the right product first: B 43.2% versus A 23.8%; difference (B minus A) +19.4 points (95% CI +16.3 to +22.5 points), over 1164 queries. In 303 queries only B was right, in 77 only A.
- Found the right product first: C 19.0% versus A 23.8%; difference (C minus A) -4.8 points (95% CI -7.0 to -2.6 points), over 1164 queries. In 56 queries only C was right, in 112 only A.
- Found it in the first five: B 61.6% versus A 44.5%; difference (B minus A) +17.1 points (95% CI +14.1 to +20.1 points), over 1164 queries. In 274 queries only B was right, in 75 only A.
- Mean reciprocal rank (MRR@100): B 0.514 versus A 0.332; difference (B minus A) +0.182 (95% CI +0.156 to +0.208), over 1164 queries.
- Total response time: per query, B was faster than A in 99.1% of queries; the median per-query difference (B minus A) was -2042 ms (95% CI -2064 to -2025 ms), over 1163 queries.
- Found it in the first five: C 37.0% versus A 44.5%; difference (C minus A) -7.5 points (95% CI -10.1 to -4.9 points), over 1164 queries. In 77 queries only C was right, in 164 only A.
- Mean reciprocal rank (MRR@100): C 0.278 versus A 0.332; difference (C minus A) -0.054 (95% CI -0.071 to -0.036), over 1164 queries.
- Total response time: per query, C was faster than A in 99.1% of queries; the median per-query difference (C minus A) was -2059 ms (95% CI -2080 to -2042 ms), over 1163 queries.
- Found the right product first: A+R 23.6% versus A 23.8%; difference (A+R minus A) -0.2 points (95% CI -2.1 to +1.8 points), over 1164 queries. In 67 queries only A+R was right, in 69 only A.
- Total response time: per query, A+R was faster than A in 0% of queries; the median per-query difference (A+R minus A) was +459 ms (95% CI +458 to +461 ms), over 1163 queries.
- Found the right product first: A+R 23.6% versus B 43.2%; difference (A+R minus B) -19.6 points (95% CI -22.8 to -16.5 points), over 1164 queries. In 79 queries only A+R was right, in 307 only B.
- Total response time: per query, A+R was faster than B in 0.4% of queries; the median per-query difference (A+R minus B) was +2509 ms (95% CI +2488 to +2528 ms), over 1163 queries.
- Found the right product first: A+R 23.6% versus C 19.0%; difference (A+R minus C) +4.6 points (95% CI +2.1 to +7.0 points), over 1164 queries. In 139 queries only A+R was right, in 85 only C.
- Total response time: per query, A+R was faster than C in 0.4% of queries; the median per-query difference (A+R minus C) was +2529 ms (95% CI +2505 to +2543 ms), over 1163 queries.

## Side-by-side examples

Queries with a transport failure are left out of every bucket (they are counted in the appendix). A refused caption stays eligible: refusing is real behaviour of A. "Right" means the right product was found first (Hit@1), "wrong" means it was not. Four buckets are filled in this order: B right and A wrong, A right and B wrong, C right and A wrong, A right and C wrong. Within a bucket the queries are shuffled with a fixed seed and taken in that order, skipping any query an earlier bucket already took, until the bucket's quota is filled or the bucket is exhausted. Quotas (B right, A wrong: up to 3; A right, B wrong: up to 1; C right, A wrong: up to 3; A right, C wrong: up to 1). Nothing is picked by hand.

| Bucket | Queries in the bucket | Shown |
|---|---|---|
| B right, A wrong | 303 | 3 |
| A right, B wrong | 77 | 1 |
| C right, A wrong | 56 | 3 |
| A right, C wrong | 112 | 1 |

#### Example 1: B right, A wrong (`mvr-21e8ce278ffd1f9f`)

Query photo: ![query photo](assets/8865646c9c07c2e4.jpg)

Caption by A: Brown rainwater downpipe offset (swan-neck) bend fitting, likely PVC or plastic guttering accessory. Matte dark chocolate-brown finish with a slightly textured surface. Rectangular box-section profile with stepped, angular S-shaped jog designed to shift a downspout around eaves or wall projections. Open rectangular ends for connecting straight pipe lengths; flat sides with a visible seam edge. No brand name, logo, or text visible. Suited to square-profile domestic guttering systems.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/b8c9b3718d6220d0.jpg)<br>AmazonBasics Outdoor Patio Garden 3-pc Wicker Rattan Sectional Sofa Lounge Set with Cushions and Ottoman (Brown) | ![](assets/3af70a9e078db9ed.jpg)<br>AmazonBasics Wicker Planter with Trellis - Brown, 27.5" x 8.67" x 31.5" | ![](assets/12f77463525239d2.jpg)<br>Strathwood Sectional Corner Lounge Chair Furniture Cover |
| B | ![](assets/08709eba2d7bf4f5.jpg)<br>Amazon Brand – Stone & Beam Contemporary United States Floating Wall Shelf - 28 x 18 x 4 Inch, Black Metal (correct) | ![](assets/e0bc4456a177341c.jpg)<br>Amazon Brand – Rivet Modern Coffee Table, 39.37"W, Pine Veneer and Natural Wood | ![](assets/2d80569974f6243b.jpg)<br>Amazon Brand – Rivet Boundary Mid-Century Modern Dining Kitchen Wood Bench, 18 Inch Height, Brown |
| C | ![](assets/2d80569974f6243b.jpg)<br>Amazon Brand – Rivet Boundary Mid-Century Modern Dining Kitchen Wood Bench, 18 Inch Height, Brown | ![](assets/073ad0577c0b4958.jpg)<br>Amazon Brand – Ravenna Home Radcliffe Upholstered Wood Storage Bench, 40"W, Dark Espresso | ![](assets/39d1c39619d4c530.jpg)<br>Amazon Brand - Alkove Hayes Classic Solid Wood Corner Dining Bench with under-seat storage, 173.7 x 133.7 x 90.2cm, Wild Oak |

Correct product (the listing the photo was made from): Amazon Brand – Stone & Beam Contemporary United States Floating Wall Shelf - 28 x 18 x 4 Inch, Black Metal (`B07B8K18WV@amazon.com`) ![](assets/08709eba2d7bf4f5.jpg).

#### Example 2: B right, A wrong (`mvr-6ef18f0b87732cee`)

Query photo: ![query photo](assets/37e69c1ca07a6d55.jpg)

Caption by A: Upholstered counter-height bar stool with a high, arched-top back, viewed from behind. Covered in textured woven fabric in warm charcoal-brown/taupe, with a padded seat and fully upholstered back panel. Dark espresso-finished wood legs are straight and slightly tapered, joined by an H-style stretcher frame with side and rear crossbars for stability. Transitional styling with clean lines and no visible nailhead trim, buttons, or tufting. No brand name, logo, or text visible.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/46c42ee28b0f8537.jpg)<br>Amazon Brand – Stone & Beam Wickstrom Upholstered Counter-Height Bar Stool with Arms, 37"H, Slate Grey | ![](assets/dd1c617a866acc54.jpg)<br>Amazon Brand – Rivet Eli Modern Curved-Back Counter-Height Barstool, 38.2"H, Graphite | ![](assets/f6676a804b2cdcdc.jpg)<br>Amazon Brand – Stone & Beam Wickstrom Upholstered Counter-Height Bar Stool with Arms, 37"H, Fawn |
| B | ![](assets/70f77f5565fd49b4.jpg)<br>Amazon Brand – Ravenna Home Modern Counter Stool with Back, 38 Inch Height, Grey, Set of 2 (correct) | ![](assets/6d1991e64a34d9e0.jpg)<br>Amazon Brand – Stone & Beam Elise Upholstered Barstool, 42.5"H, Slate Gray | ![](assets/d1d78e3ab8c872d8.jpg)<br>Amazon Brand – Ravenna Home Modern Bar Stool with Back, 44 Inch Height, Grey, Set of 2 (correct) |
| C | ![](assets/2f8ebe01783e9248.jpg)<br>Amazon Brand – Rivet Eli Modern Curved-Back Barstool, 42.1"H, Stucco | ![](assets/9bd4f3d85b8b0d42.jpg)<br>Amazon Brand – Rivet Eli Modern Curved-Back Barstool, 42.1"H, Graphite | ![](assets/13b158e886dad8b5.jpg)<br>Amazon Brand – Rivet Eli Modern Curved-Back Counter-Height Barstool, 38.2"H, Stucco |

Correct product (the listing the photo was made from): Amazon Brand – Ravenna Home Modern Counter Stool with Back, 38 Inch Height, Grey, Set of 2 (`B07MF1SRG4@amazon.com`) ![](assets/70f77f5565fd49b4.jpg). Its group has 2 other listing(s).

#### Example 3: B right, A wrong (`mvr-afd3e280d61df7a1`)

Query photo: ![query photo](assets/102dbc7f0e383385.jpg)

Caption by A: UMI. ergonomic gaming chair in black and blue. Features a high, racing-style bucket backrest with blue side bolsters and a chevron/arrow stitched centre panel, plus a matching blue lumbar cushion. Upholstered in faux leather (PU) with blue contrast piping and seat accents. Includes padded, fixed black armrests, a contoured wide seat, tilt mechanism lever, black five-star swivel base with blue-accented column, and casters. "UMI." logo printed on the headrest and lumbar pillow. Office/gaming use.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/1012a17ccefd61b8.jpg)<br>UMI. Essentials Gaming High Back Office Desk Racing Reclining Computer Swivel Chair (Blue) | ![](assets/492282d99d92123f.jpg)<br>UMI Gaming Chair Office Chair with Footrests Gamer Swivel Chair Height-Adjustable Gaming Chair PC Chair Ergonomic Executive Chair with Armrests (correct) | ![](assets/29c8befade26d053.jpg)<br>UMI. Essentials Gaming High Back Office Desk Racing Reclining Computer Swivel Chair (Red) |
| B | ![](assets/492282d99d92123f.jpg)<br>UMI Gaming Chair Office Chair with Footrests Gamer Swivel Chair Height-Adjustable Gaming Chair PC Chair Ergonomic Executive Chair with Armrests (correct) | ![](assets/b37440bd0b48eab4.jpg)<br>AmazonBasics Gaming Office Chair | ![](assets/2b14c9d4e9a82bb9.jpg)<br>UMI Gaming Chair Office Chair Desk Chair with Rocker Function Gamer Chair Fabric Height Adjustable Swivel Chair PC Chair Ergonomic Executive Chair |
| C | ![](assets/1012a17ccefd61b8.jpg)<br>UMI. Essentials Gaming High Back Office Desk Racing Reclining Computer Swivel Chair (Blue) | ![](assets/73721587b184cd67.jpg)<br>UMI Gaming Chair Office Chair with Footrests Gamer Swivel Chair Height-Adjustable Gaming Chair PC Chair Ergonomic Executive Chair with Armrests (correct) | ![](assets/492282d99d92123f.jpg)<br>UMI Gaming Chair Office Chair with Footrests Gamer Swivel Chair Height-Adjustable Gaming Chair PC Chair Ergonomic Executive Chair with Armrests (correct) |

Correct product (the listing the photo was made from): UMI Gaming Chair Office Chair with Footrests Gamer Swivel Chair Height-Adjustable Gaming Chair PC Chair Ergonomic Executive Chair with Armrests (`B07DC15YRP@amazon.de`) ![](assets/492282d99d92123f.jpg). Its group has 2 other listing(s).

#### Example 4: A right, B wrong (`mvr-3c914f3fca2e8e1c`)

Query photo: ![query photo](assets/a8a8eaf961f89601.jpg)

Caption by A: Framed vintage-style botanical wall art print, portrait orientation, rectangular. Features a warm orange-brown wooden frame with a wide white/off-white mat and a dark black background illustration. The scientific-style plant chart shows a leafy flowering plant with small white blossoms at center, surrounded by detailed diagrams: a red bud, a brown flower disc, a pink fringed petal, a pink open flower, a slender stalk with root, and a cross-section cut. No brand or text visible. Suited for classroom, study, or home décor.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/d1199211ee2e8984.jpg)<br>Amazon Brand – Rivet Green and Pink Botanical Anatomy Print in Gold Frame Wall Art, 13" x 15" (correct) | ![](assets/e88424e857bd0a35.jpg)<br>Amazon Brand – Rivet Green Botanical Anatomy Print in Gold Frame Wall Art, 13" x 15" | ![](assets/c9b9d2b43c270230.jpg)<br>Amazon Brand – Rivet Green and Pink Botanical Anatomy Print in Gold Frame Wall Art, 18" x 22" |
| B | ![](assets/c9b9d2b43c270230.jpg)<br>Amazon Brand – Rivet Green and Pink Botanical Anatomy Print in Gold Frame Wall Art, 18" x 22" | ![](assets/c9b9d2b43c270230.jpg)<br>Urban Living PTM Images 1-29673 Collection Framed and matted giclee Print on Paper Under Glass Wall Art | ![](assets/d1199211ee2e8984.jpg)<br>Amazon Brand – Rivet Green and Pink Botanical Anatomy Print in Gold Frame Wall Art, 13" x 15" (correct) |
| C | ![](assets/d1199211ee2e8984.jpg)<br>Amazon Brand – Rivet Green and Pink Botanical Anatomy Print in Gold Frame Wall Art, 13" x 15" (correct) | ![](assets/3a37b8e685fcce44.jpg)<br>Amazon Brand – Rivet Blue and Green Mid-Century Modern Botanical Anatomy in Gold Frame Print Wall Art, 13" x 15" | ![](assets/e88424e857bd0a35.jpg)<br>Amazon Brand – Rivet Green Botanical Anatomy Print in Gold Frame Wall Art, 13" x 15" |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Green and Pink Botanical Anatomy Print in Gold Frame Wall Art, 13" x 15" (`B073NZGLGM@amazon.com`) ![](assets/d1199211ee2e8984.jpg).

#### Example 5: C right, A wrong (`mvr-acdcdc29cb5cf45c`)

Query photo: ![query photo](assets/12769b84ab9e4bfc.jpg)

Caption by A: Upholstered sleigh bed in light cream/ivory fabric, shown with mattress and two matching pillows. Features a tall curved headboard with deep diamond button-tufting, scrolled rolled-over headboard and footboard panels, and silver nailhead trim along the curved edges. Padded, fully upholstered side rails and low platform-style base with short tapered legs. Footboard is lower with tufted scroll arm detail. Traditional, glamorous styling. No brand name or visible text. Shown with white bedding mattress, likely queen or king size.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/4e51e73d84070134.jpg)<br>Amazon Brand – Stone & Beam Tisbury Nailhead Trim King Bed, 84"W, Classic Cream | ![](assets/4e51e73d84070134.jpg)<br>Amazon Brand – Stone & Beam Tisbury Nailhead Trim Queen Bed, 66"W, Classic Cream | ![](assets/7061ed0bfcd49bf3.jpg)<br>Stone & Beam Chanton Tufted Upholstered Queen Sleigh Bed with Headboard, 95.5"L, Grey (correct) |
| B | ![](assets/7061ed0bfcd49bf3.jpg)<br>Stone & Beam Chanton Tufted Upholstered Queen Sleigh Bed with Headboard, 95.5"L, Grey (correct) | ![](assets/7061ed0bfcd49bf3.jpg)<br>Stone & Beam Chanton Upholstered Tufted King Sleigh Bed with Headboard, 95.5"L, Grey (correct) | ![](assets/b30d620fd0a4ef94.jpg)<br>Amazon Brand – Stone & Beam Prudence Tufted Queen Bed, 66"W, Classic Cream |
| C | ![](assets/7061ed0bfcd49bf3.jpg)<br>Stone & Beam Chanton Tufted Upholstered Queen Sleigh Bed with Headboard, 95.5"L, Grey (correct) | ![](assets/7061ed0bfcd49bf3.jpg)<br>Stone & Beam Chanton Upholstered Tufted King Sleigh Bed with Headboard, 95.5"L, Grey (correct) | ![](assets/c227ae4b3cd240df.jpg)<br>Stone & Beam Clifton Modern Upholstered Queen Bed with Storage Drawers, 69.5"W, Cream |

Correct product (the listing the photo was made from): Stone & Beam Chanton Upholstered Tufted King Sleigh Bed with Headboard, 95.5"L, Grey (`B075QFF9FY@amazon.com`) ![](assets/7061ed0bfcd49bf3.jpg). Its group has 3 other listing(s).

#### Example 6: C right, A wrong (`mvr-14b4fa888269eb07`)

Query photo: ![query photo](assets/d7c8de21b1c950ad.jpg)

Caption by A: Adjustable wall-mounted spotlight with a round, flat backplate and short pivoting arm featuring a silver metal joint. The bell-shaped, dome-style shade is finished in matte white textured metal, topped with a natural light wood (beech or pine-style) cap at the rear. The shade tilts and swivels to direct light. Scandinavian-inspired minimalist design, suited to hallways, bedrooms, or living spaces. No brand name or text visible. Bulb not shown; likely uses a standard E14 or E27 fitting.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/ef803294e0f68389.jpg)<br>Amazon Brand – Rivet Scandinavian Blonde-Wood Single-Light Adjustable Pendant, LED Bulb Included, 9"-71"H, White | ![](assets/74e0860d9ac4075e.jpg)<br>Amazon Brand – Rivet Scandinavian Single-Light Blonde-Wood Adjustable Pendant, LED Bulb Included, 7"–180"H, White | ![](assets/2643d67ac0e5393b.jpg)<br>Amazon Brand – Rivet Scandinavian Wall Sconce, 8"H, Matte White (correct) |
| B | ![](assets/2643d67ac0e5393b.jpg)<br>Amazon Brand – Rivet Scandinavian Wall Sconce, 8"H, Matte White (correct) | ![](assets/3a769e850f84c618.jpg)<br>Amazon Brand – Rivet Mid-Century Modern Oval Plug-In Light Wall Sconce - 8.5 x 4.25 x 13 Inches, Faux Wood and Nickel | ![](assets/ffbb6e32b9ddbc8c.jpg)<br>Amazon Brand – Rivet Scandinavian Wall Sconce, 8"H, Matte Black (correct) |
| C | ![](assets/2643d67ac0e5393b.jpg)<br>Amazon Brand – Rivet Scandinavian Wall Sconce, 8"H, Matte White (correct) | ![](assets/23835f798282602d.jpg)<br>Amazon Brand – Stone & Beam Contemporary 1-Light White Marble Wall Sconce with Linen Shade, LED Bulb Included, 13.5"H, Brushed Nickel | ![](assets/a558815cc059001c.jpg)<br>Amazon Brand - Ravenna Home Single-Light Plug-In Wall Sconce with White Linen Shade, LED Bulb Included, 12.6"H, Brushed Steel |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Scandinavian Wall Sconce, 8"H, Matte White (`B082XLN2ZK@amazon.com`) ![](assets/2643d67ac0e5393b.jpg). Its group has 3 other listing(s).

#### Example 7: C right, A wrong (`mvr-233f7fad29ada2f2`)

Query photo: ![query photo](assets/68303e3e18b638a7.jpg)

Caption by A: Backless counter-height wooden stool with a square woven rush seat. Medium-brown cherry-finish hardwood frame with four straight, slightly tapered legs, a wide apron beneath the seat, and H-style stretchers (side rails plus a center crossbar) for support. Natural tan twisted paper-rush or straw weave seat with a wood border frame and mitered corners. Traditional Shaker/country-style design. No visible brand name, logo, or text.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/131ab4133f927908.jpg)<br>Amazon Brand – Ravenna Home Rosalind Swivel Ladder Back Counter Stool, 39"H, Cherry | ![](assets/50c6bb901f9be21d.jpg)<br>Amazon Brand – Stone & Beam Wishbone Counter-Height Barstool, 35.5"H, Natural | ![](assets/824ef263a7539741.jpg)<br>Amazon Brand – Stone & Beam Seagrass-Woven Barstool, 30"H, Brown (correct) |
| B | ![](assets/824ef263a7539741.jpg)<br>Amazon Brand – Stone & Beam Seagrass-Woven Barstool, 30"H, Brown (correct) | ![](assets/d7d92b8a616dc6f3.jpg)<br>Amazon Brand – Stone & Beam Fremont Rustic Kitchen Counter Saddle Farmhouse Bar Stool, 25.5 Inch Height, Natural Wood | ![](assets/0faf5fc679578afd.jpg)<br>Amazon Brand - Alkove Hayes Two-Level Barstool, 40 x 35 x 81cm, Wild Oak |
| C | ![](assets/824ef263a7539741.jpg)<br>Amazon Brand – Stone & Beam Seagrass-Woven Barstool, 30"H, Brown (correct) | ![](assets/50c6bb901f9be21d.jpg)<br>Amazon Brand – Stone & Beam Wishbone Counter-Height Barstool, 35.5"H, Natural | ![](assets/5df8b7fb2d1c3e10.jpg)<br>Amazon Brand – Rivet Modern Wood Kitchen Counter Barstool, 29.5"H, Natural Finish |

Correct product (the listing the photo was made from): Amazon Brand – Stone & Beam Seagrass-Woven Barstool, 30"H, Brown (`B07QDNRBSX@amazon.com`) ![](assets/824ef263a7539741.jpg).

#### Example 8: A right, C wrong (`mvr-3861e896a43f322e`)

Query photo: ![query photo](assets/136177a4f61e95d2.jpg)

Caption by A: Rectangular coffee table with a light natural blonde wood top, likely mango or similar solid hardwood, showing visible grain variation and a slightly warm honey tone. The thick slab top has squared edges and a matte finish. Supported by slim black metal hairpin legs, splayed slightly outward, in a mid-century modern, minimalist style. Low-profile design suited to living rooms. No visible brand name, logo, or text.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/4645041109a84766.jpg)<br>Amazon Brand – Rivet Industrial Solid Wood Coffee Table with Hairpin Metal Legs, 53.15"W (correct) | ![](assets/39e53dd4e6de9b7f.jpg)<br>Amazon Brand – Stone & Beam Industrial Solid Mango Wood Coffee Table with Trestle-Style Base, 52"W, Honey Finish | ![](assets/967276dc01ef8167.jpg)<br>Amazon Brand – Rivet Hairpin Mid-Century Modern Wood and Metal Coffee Table, Walnut and Black |
| B | ![](assets/4645041109a84766.jpg)<br>Amazon Brand – Rivet Industrial Solid Wood Coffee Table with Hairpin Metal Legs, 53.15"W (correct) | ![](assets/e15c65e5577c5693.jpg)<br>Amazon Brand – Rivet Industrial Plank-Topped Console Table with Metal Hairpin Legs, 55.12"W | ![](assets/a33c41b4992d956c.jpg)<br>Amazon Brand – Rivet Industrial Solid Wood Lamp Table with Hairpin Metal Legs, 23.62"W |
| C | ![](assets/ab05353fcb8fcf46.jpg)<br>Amazon Brand – Rivet Modern Industrial Wood and Metal Pedestal Dining Room Table, 63"L, Walnut Finish | ![](assets/4645041109a84766.jpg)<br>Amazon Brand – Rivet Industrial Solid Wood Coffee Table with Hairpin Metal Legs, 53.15"W (correct) | ![](assets/f076b8a5188ba624.jpg)<br>Rivet Hendrix Rustic Wooden Table, 28" W, Natural |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Industrial Solid Wood Coffee Table with Hairpin Metal Legs, 53.15"W (`B07QF9X1KF@amazon.com`) ![](assets/4645041109a84766.jpg).

## How each system maps onto a typical stack

The search engine (Elasticsearch 9.5.x or 8.19.x behind Liferay) only stores vectors and runs the nearest-neighbour search; the application calls every model (VLM, embedding, rerank) itself.

- **A:** the application captions the photo with the VLM and embeds the caption; one vector field holds the product documents' text embeddings.
- **A+R:** as A, plus the application reranks A's top 100 with the reranker.
- **C:** the same text vector field as A; the application embeds the query photo with the multimodal model and searches the existing text vectors.
- **B:** as C, plus a second vector field holding the embedded catalog images.

## What this does not show

The test photos are computer renders of the catalog products' 3D models, not photos taken by customers. A render shows the product sharp and fully visible, with the shape, colours and textures of its 3D model, and seldom a readable label or brand name. This probably flatters searching the catalog photos (B) and handicaps describing the photo (A), so B's lead over A may be smaller with real customer photos. The spin set (real studio photos) is a partial check, in a run of its own.

The catalog is one public catalog of household products; its text is richer than many real parts catalogs; one embedding model serves all systems; and response times depend on the host, the region and the provider's load on the day. Small differences may be undetectable with this many queries. The full list is in the appendix.

# Technical appendix

Query set: mvr; gallery: small-mvr; 1164 queries.

## A1. Metrics per system

| System | Hit@1 | Hit@5 | Hit@10 | MRR@100 | Hit@100 |
|---|---|---|---|---|---|
| A | 23.8% (21.3–26.3%) | 44.5% (41.7–47.3%) | 51.6% (48.7–54.5%) | 0.332 (0.309–0.355) | 75.9% (73.5–78.4%) |
| A+R | 23.6% (21.2–26.1%) | 42.2% (39.3–45.0%) | 49.7% (46.7–52.6%) | 0.324 (0.301–0.347) | 75.9% (73.5–78.4%) |
| B | 43.2% (40.4–46.0%) | 61.6% (58.7–64.3%) | 67.5% (64.8–70.2%) | 0.514 (0.488–0.539) | 82.7% (80.5–84.9%) |
| C | 19.0% (16.8–21.2%) | 37.0% (34.2–39.8%) | 45.2% (42.3–48.0%) | 0.278 (0.256–0.299) | 75.2% (72.7–77.6%) |
| a+r-fast | 22.7% (20.3–25.1%) | 41.5% (38.7–44.3%) | 48.0% (45.1–50.9%) | 0.316 (0.293–0.339) | 75.9% (73.5–78.4%) |

Hit@10 was added after the runs and is exploratory: it belongs to no pre-registered family, so its contrasts show effects and confidence intervals only, on every run.

A's Hit@100 is the ceiling of reranking: A+R reorders A's 100 candidates and cannot find a product A's list lacks. A Hit@100 75.9% (73.5–78.4%); A+R Hit@1 23.6% (21.2–26.1%), Hit@5 42.2% (39.3–45.0%).

## A2. Paired differences

**Exploratory contrasts**

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 43.2% | 23.8% | +19.4 points (95% CI +16.3 to +22.5 points) | 1164 | 303 / 77 |
| B vs A | hit@5 | 61.6% | 44.5% | +17.1 points (95% CI +14.1 to +20.1 points) | 1164 | 274 / 75 |
| B vs A | hit@10 | 67.5% | 51.6% | +15.9 points (95% CI +12.9 to +18.8 points) | 1164 | 258 / 73 |
| B vs A | mrr@100 | 0.514 | 0.332 | +0.182 (95% CI +0.156 to +0.208) | 1164 | n/a |
| C vs A | hit@1 | 19.0% | 23.8% | -4.8 points (95% CI -7.0 to -2.6 points) | 1164 | 56 / 112 |
| C vs A | hit@5 | 37.0% | 44.5% | -7.5 points (95% CI -10.1 to -4.9 points) | 1164 | 77 / 164 |
| C vs A | hit@10 | 45.2% | 51.6% | -6.4 points (95% CI -9.0 to -3.8 points) | 1164 | 85 / 160 |
| C vs A | mrr@100 | 0.278 | 0.332 | -0.054 (95% CI -0.071 to -0.036) | 1164 | n/a |
| C vs B | hit@1 | 19.0% | 43.2% | -24.2 points (95% CI -27.1 to -21.3 points) | 1164 | 45 / 327 |
| C vs B | hit@5 | 37.0% | 61.6% | -24.6 points (95% CI -27.5 to -21.6 points) | 1164 | 40 / 326 |
| C vs B | hit@10 | 45.2% | 67.5% | -22.3 points (95% CI -25.3 to -19.3 points) | 1164 | 49 / 309 |
| C vs B | mrr@100 | 0.278 | 0.514 | -0.236 (95% CI -0.260 to -0.212) | 1164 | n/a |
| A+R vs A | hit@1 | 23.6% | 23.8% | -0.2 points (95% CI -2.1 to +1.8 points) | 1164 | 67 / 69 |
| A+R vs A | hit@5 | 42.2% | 44.5% | -2.3 points (95% CI -4.6 to -0.1 points) | 1164 | 69 / 96 |
| A+R vs A | hit@10 | 49.7% | 51.6% | -2.0 points (95% CI -4.0 to +0.0 points) | 1164 | 60 / 83 |
| A+R vs A | mrr@100 | 0.324 | 0.332 | -0.008 (95% CI -0.023 to +0.007) | 1164 | n/a |
| A+R vs B | hit@1 | 23.6% | 43.2% | -19.6 points (95% CI -22.8 to -16.5 points) | 1164 | 79 / 307 |
| A+R vs B | hit@5 | 42.2% | 61.6% | -19.4 points (95% CI -22.4 to -16.4 points) | 1164 | 63 / 289 |
| A+R vs B | hit@10 | 49.7% | 67.5% | -17.9 points (95% CI -20.8 to -14.9 points) | 1164 | 67 / 275 |
| A+R vs B | mrr@100 | 0.324 | 0.514 | -0.190 (95% CI -0.217 to -0.164) | 1164 | n/a |
| A+R vs C | hit@1 | 23.6% | 19.0% | +4.6 points (95% CI +2.1 to +7.0 points) | 1164 | 139 / 85 |
| A+R vs C | hit@5 | 42.2% | 37.0% | +5.2 points (95% CI +2.3 to +8.0 points) | 1164 | 172 / 112 |
| A+R vs C | hit@10 | 49.7% | 45.2% | +4.5 points (95% CI +1.6 to +7.3 points) | 1164 | 170 / 118 |
| A+R vs C | mrr@100 | 0.324 | 0.278 | +0.046 (95% CI +0.025 to +0.067) | 1164 | n/a |
| a+r-fast vs A+R | hit@1 | 22.7% | 23.6% | -0.9 points (95% CI -2.6 to +0.7 points) | 1164 | 42 / 53 |
| a+r-fast vs A+R | hit@5 | 41.5% | 42.2% | -0.7 points (95% CI -2.4 to +1.0 points) | 1164 | 48 / 56 |
| a+r-fast vs A+R | hit@10 | 48.0% | 49.7% | -1.6 points (95% CI -3.4 to +0.1 points) | 1164 | 46 / 65 |
| a+r-fast vs A+R | mrr@100 | 0.316 | 0.324 | -0.008 (95% CI -0.020 to +0.004) | 1164 | n/a |
| a+r-fast vs A | hit@1 | 22.7% | 23.8% | -1.1 points (95% CI -3.3 to +1.0 points) | 1164 | 73 / 86 |
| a+r-fast vs A | hit@5 | 41.5% | 44.5% | -3.0 points (95% CI -5.2 to -0.8 points) | 1164 | 71 / 106 |
| a+r-fast vs A | hit@10 | 48.0% | 51.6% | -3.6 points (95% CI -5.8 to -1.5 points) | 1164 | 66 / 108 |
| a+r-fast vs A | mrr@100 | 0.316 | 0.332 | -0.016 (95% CI -0.032 to +0.000) | 1164 | n/a |
| B vs A | total_ms | 284 ms | 2346 ms | -2042 ms (95% CI -2064 to -2025 ms) | 1163 | 99.1% B faster |
| C vs A | total_ms | 267 ms | 2346 ms | -2059 ms (95% CI -2080 to -2042 ms) | 1163 | 99.1% C faster |
| C vs B | search_ms | 3 ms | 21 ms | -18 ms (95% CI -18 to -18 ms) | 1164 | 100% C faster |
| A+R vs A | total_ms | 2816 ms | 2346 ms | +459 ms (95% CI +458 to +461 ms) | 1163 | 0% A+R faster |
| A+R vs B | total_ms | 2816 ms | 284 ms | +2509 ms (95% CI +2488 to +2528 ms) | 1163 | 0.4% A+R faster |
| A+R vs C | total_ms | 2816 ms | 267 ms | +2529 ms (95% CI +2505 to +2543 ms) | 1163 | 0.4% A+R faster |
| a+r-fast vs A+R | total_ms | 2745 ms | 2816 ms | -67 ms (95% CI -70 to -64 ms) | 1163 | 95.6% a+r-fast faster |
| a+r-fast vs A | total_ms | 2745 ms | 2346 ms | +398 ms (95% CI +396 to +400 ms) | 1163 | 0% a+r-fast faster |

The `search_ms` contrast (C vs B) compares local index scan time only; the shared query-image embedding is not involved.

## A3. Pre-registered tests

This run is not confirmatory, so it has no pre-registered tests and no p-value is shown.

## A4. Latency

| System | Stage | Latency-eligible queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|---|
| A | total | 1163 | 2346 ms (2326–2373) | 3117 ms (3055–3193) (approximate) |
| A | caption |  | 2141 ms (2123–2162) | 2804 ms (2729–2882) (approximate) |
| A | embed |  | 182 ms (181–182) | 430 ms (267–507) (approximate) |
| A | search |  | 4 ms (4–4) | 4 ms (4–4) (approximate) |
| A+R | total | 1163 | 2816 ms (2793–2840) | 3577 ms (3517–3670) (approximate) |
| A+R | caption |  | 2141 ms (2123–2162) | 2804 ms (2729–2882) (approximate) |
| A+R | embed |  | 182 ms (181–182) | 430 ms (267–507) (approximate) |
| A+R | search |  | 4 ms (4–4) | 4 ms (4–4) (approximate) |
| A+R | rerank |  | 459 ms (458–461) | 527 ms (518–532) (approximate) |
| B | total | 1164 | 284 ms (283–286) | 525 ms (466–629) (approximate) |
| B | embed |  | 264 ms (263–265) | 502 ms (444–607) (approximate) |
| B | search |  | 21 ms (21–22) | 25 ms (25–25) (approximate) |
| C | total | 1164 | 267 ms (266–269) | 506 ms (447–610) (approximate) |
| C | embed |  | 264 ms (263–265) | 502 ms (444–607) (approximate) |
| C | search |  | 3 ms (3–3) | 4 ms (4–4) (approximate) |
| a+r-fast | total | 1163 | 2745 ms (2729–2768) | 3509 ms (3437–3567) (approximate) |
| a+r-fast | caption |  | 2141 ms (2123–2162) | 2804 ms (2729–2882) (approximate) |
| a+r-fast | embed |  | 182 ms (181–182) | 430 ms (267–507) (approximate) |
| a+r-fast | search |  | 4 ms (4–4) | 4 ms (4–4) (approximate) |
| a+r-fast | rerank |  | 398 ms (396–400) | 453 ms (442–462) (approximate) |

An interval marked approximate is a percentile bootstrap interval for a tail quantile, which is unstable on skewed API latencies, so no conclusion rests on a p95 interval alone.

![Latency ECDF](plots/latency_ecdf.png) ([SVG](plots/latency_ecdf.svg))

**Connection reuse**

| System | Share of fresh connections | Stale reconnects |
|---|---|---|
| A | 0.1% | 0 |
| A+R | 0.1% | 0 |
| B | 0.0% | 0 |
| C | 0.0% | 0 |
| a+r-fast | 0.1% | 0 |

## A5. Cost

The breakdown prices each component (usage times the listed price) per 1,000 queries; the mean usage per completed query is in the second table.

| System | Cost per 1,000 queries (95% CI) | Breakdown | Completed queries |
|---|---|---|---|
| A | $2.605 ($2.599–$2.612) | embed $0.011, vlm_input $0.932, vlm_output $1.662 | 1164 |
| A+R | $3.846 ($3.837–$3.855) | embed $0.011, rerank $1.241, vlm_input $0.932, vlm_output $1.662 | 1164 |
| B | $0.103 ($0.103–$0.103) | embed $0.103 | 1164 |
| C | $0.103 ($0.103–$0.103) | embed $0.103 | 1164 |
| a+r-fast | $3.167 ($3.159–$3.174) | embed $0.011, rerank $0.561, vlm_input $0.932, vlm_output $1.662 | 1164 |

![Cost per 1,000](plots/cost_per_1000.png) ([SVG](plots/cost_per_1000.svg))

**Mean usage per completed query** (tokens and billed units, by `per_query` column)

| System | Column | Mean |
|---|---|---|
| A | a_embed_tokens | 93.8 |
| A | a_vlm_input_tokens | 466.0 |
| A | a_vlm_output_tokens | 166.2 |
| A+R | a_embed_tokens | 93.8 |
| A+R | a_vlm_input_tokens | 466.0 |
| A+R | a_vlm_output_tokens | 166.2 |
| A+R | r_billed | 24813.6 |

**Cost differences** (mean paired difference of per-query cost per 1,000; no test)

| Contrast | First system | Second system | Difference (95% CI) | Queries |
|---|---|---|---|---|
| B vs A | $0.103 | $2.605 | -2.502 USD (-2.508 to -2.496) | 1164 |
| C vs A | $0.103 | $2.605 | -2.502 USD (-2.508 to -2.496) | 1164 |
| C vs B | $0.103 | $0.103 | +0.000 USD (+0.000 to +0.000) | 1164 |
| A+R vs A | $3.846 | $2.605 | +1.241 USD (+1.235 to +1.246) | 1164 |
| A+R vs B | $3.846 | $0.103 | +3.743 USD (+3.734 to +3.751) | 1164 |
| A+R vs C | $3.846 | $0.103 | +3.743 USD (+3.734 to +3.751) | 1164 |
| a+r-fast vs A+R | $3.167 | $3.846 | -0.679 USD (-0.682 to -0.677) | 1164 |
| a+r-fast vs A | $3.167 | $2.605 | +0.561 USD (+0.559 to +0.564) | 1164 |

**Actual spend of this run:** $5.340 in total (measured $5.250, warmup $0.090); local GPU seconds 0.0.

**One-time indexing cost** (paid: what this build was billed; from scratch: what it would cost without any cache hit)

| Index | Paid tokens | Paid calls | Paid cost | From-scratch tokens | From-scratch cost | Wall seconds | Rows | Duplicate rows |
|---|---|---|---|---|---|---|---|---|
| image | 2190484 | 386 | $0.876 | 2190484 | $0.876 | 6147.7 | 45596 | 8770 |
| text | 1025002 | 76 | $0.123 | 1025002 | $0.123 | 237.6 | 7075 | 37 |

## A6. Results for variants

Variants run: a+r-fast. They appear in the tables above under their IDs; all their contrasts are exploratory.

Related runs, each with its own analysis and report; none of their figures are used here:

- [20261215T150512Z](../../20261215T150512Z/report/report.md)

## A7. Errors, retries and refusals

| System | Failures | Refusals | Retries | Excluded from latency: failure | refusal | cache hit | retry |
|---|---|---|---|---|---|---|---|
| A | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| A+R | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| B | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| a+r-fast | 0 | 0 | 1 | 0 | 0 | 0 | 1 |

**Excluded and refused queries** (the IDs behind the counts above)

| System | Reason | Query IDs |
|---|---|---|
| A | transport failure in the system's chain (scored as a miss) | none |
| A | caption refused (scored as a miss; stays in the examples) | none |
| A+R | transport failure in the system's chain (scored as a miss) | none |
| A+R | caption refused (scored as a miss; stays in the examples) | none |
| B | transport failure in the system's chain (scored as a miss) | none |
| C | transport failure in the system's chain (scored as a miss) | none |
| a+r-fast | transport failure in the system's chain (scored as a miss) | none |
| a+r-fast | caption refused (scored as a miss; stays in the examples) | none |

**Sensitivity: accuracy without the queries that had a transport failure** (1164 queries kept; refusals stay in). Effects and CIs only.

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 43.2% | 23.8% | +19.4 points (95% CI +16.3 to +22.5 points) | 1164 | n/a |
| B vs A | hit@5 | 61.6% | 44.5% | +17.1 points (95% CI +14.1 to +20.1 points) | 1164 | n/a |
| B vs A | hit@10 | 67.5% | 51.6% | +15.9 points (95% CI +12.9 to +18.8 points) | 1164 | n/a |
| B vs A | mrr@100 | 0.514 | 0.332 | +0.182 (95% CI +0.156 to +0.208) | 1164 | n/a |
| C vs A | hit@1 | 19.0% | 23.8% | -4.8 points (95% CI -7.0 to -2.6 points) | 1164 | n/a |
| C vs A | hit@5 | 37.0% | 44.5% | -7.5 points (95% CI -10.1 to -4.9 points) | 1164 | n/a |
| C vs A | hit@10 | 45.2% | 51.6% | -6.4 points (95% CI -9.0 to -3.8 points) | 1164 | n/a |
| C vs A | mrr@100 | 0.278 | 0.332 | -0.054 (95% CI -0.071 to -0.036) | 1164 | n/a |
| C vs B | hit@1 | 19.0% | 43.2% | -24.2 points (95% CI -27.1 to -21.3 points) | 1164 | n/a |
| C vs B | hit@5 | 37.0% | 61.6% | -24.6 points (95% CI -27.5 to -21.6 points) | 1164 | n/a |
| C vs B | hit@10 | 45.2% | 67.5% | -22.3 points (95% CI -25.3 to -19.3 points) | 1164 | n/a |
| C vs B | mrr@100 | 0.278 | 0.514 | -0.236 (95% CI -0.260 to -0.212) | 1164 | n/a |
| A+R vs A | hit@1 | 23.6% | 23.8% | -0.2 points (95% CI -2.1 to +1.8 points) | 1164 | n/a |
| A+R vs A | hit@5 | 42.2% | 44.5% | -2.3 points (95% CI -4.6 to -0.1 points) | 1164 | n/a |
| A+R vs A | hit@10 | 49.7% | 51.6% | -2.0 points (95% CI -4.0 to +0.0 points) | 1164 | n/a |
| A+R vs A | mrr@100 | 0.324 | 0.332 | -0.008 (95% CI -0.023 to +0.007) | 1164 | n/a |
| A+R vs B | hit@1 | 23.6% | 43.2% | -19.6 points (95% CI -22.8 to -16.5 points) | 1164 | n/a |
| A+R vs B | hit@5 | 42.2% | 61.6% | -19.4 points (95% CI -22.4 to -16.4 points) | 1164 | n/a |
| A+R vs B | hit@10 | 49.7% | 67.5% | -17.9 points (95% CI -20.8 to -14.9 points) | 1164 | n/a |
| A+R vs B | mrr@100 | 0.324 | 0.514 | -0.190 (95% CI -0.217 to -0.164) | 1164 | n/a |
| A+R vs C | hit@1 | 23.6% | 19.0% | +4.6 points (95% CI +2.1 to +7.0 points) | 1164 | n/a |
| A+R vs C | hit@5 | 42.2% | 37.0% | +5.2 points (95% CI +2.3 to +8.0 points) | 1164 | n/a |
| A+R vs C | hit@10 | 49.7% | 45.2% | +4.5 points (95% CI +1.6 to +7.3 points) | 1164 | n/a |
| A+R vs C | mrr@100 | 0.324 | 0.278 | +0.046 (95% CI +0.025 to +0.067) | 1164 | n/a |
| a+r-fast vs A+R | hit@1 | 22.7% | 23.6% | -0.9 points (95% CI -2.6 to +0.7 points) | 1164 | n/a |
| a+r-fast vs A+R | hit@5 | 41.5% | 42.2% | -0.7 points (95% CI -2.4 to +1.0 points) | 1164 | n/a |
| a+r-fast vs A+R | hit@10 | 48.0% | 49.7% | -1.6 points (95% CI -3.4 to +0.1 points) | 1164 | n/a |
| a+r-fast vs A+R | mrr@100 | 0.316 | 0.324 | -0.008 (95% CI -0.020 to +0.004) | 1164 | n/a |
| a+r-fast vs A | hit@1 | 22.7% | 23.8% | -1.1 points (95% CI -3.3 to +1.0 points) | 1164 | n/a |
| a+r-fast vs A | hit@5 | 41.5% | 44.5% | -3.0 points (95% CI -5.2 to -0.8 points) | 1164 | n/a |
| a+r-fast vs A | hit@10 | 48.0% | 51.6% | -3.6 points (95% CI -5.8 to -1.5 points) | 1164 | n/a |
| a+r-fast vs A | mrr@100 | 0.316 | 0.332 | -0.016 (95% CI -0.032 to +0.000) | 1164 | n/a |

**Sensitivity: latency with retried queries included.** Effects and CIs only.

| System | Queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|
| A | 1164 | 2346 ms (2326–2373) | 3118 ms (3058–3196) (approximate) |
| A+R | 1164 | 2816 ms (2793–2840) | 3586 ms (3519–3674) (approximate) |
| B | 1164 | 284 ms (283–286) | 525 ms (466–629) (approximate) |
| C | 1164 | 267 ms (266–269) | 506 ms (447–610) (approximate) |
| a+r-fast | 1164 | 2746 ms (2729–2768) | 3513 ms (3439–3570) (approximate) |

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | total_ms_incl_retries | 284 ms | 2346 ms | -2042 ms (95% CI -2064 to -2026 ms) | 1164 | 99.1% B faster |
| C vs A | total_ms_incl_retries | 267 ms | 2346 ms | -2059 ms (95% CI -2080 to -2043 ms) | 1164 | 99.1% C faster |
| A+R vs A | total_ms_incl_retries | 2816 ms | 2346 ms | +459 ms (95% CI +458 to +461 ms) | 1164 | 0% A+R faster |
| A+R vs B | total_ms_incl_retries | 2816 ms | 284 ms | +2509 ms (95% CI +2489 to +2528 ms) | 1164 | 0.4% A+R faster |
| A+R vs C | total_ms_incl_retries | 2816 ms | 267 ms | +2529 ms (95% CI +2505 to +2543 ms) | 1164 | 0.4% A+R faster |
| a+r-fast vs A+R | total_ms_incl_retries | 2746 ms | 2816 ms | -67 ms (95% CI -70 to -64 ms) | 1164 | 95.6% a+r-fast faster |
| a+r-fast vs A | total_ms_incl_retries | 2746 ms | 2346 ms | +398 ms (95% CI +396 to +400 ms) | 1164 | 0% a+r-fast faster |

## A8. Sample size

1164 usable query groups, alpha 0.025, 80% power. Minimum detectable Hit@1 difference by assumed discordance rate:

| Discordance rate | Minimum detectable difference |
|---|---|
| 10% | 3.0 points |
| 20% | 4.5 points |
| 30% | 5.5 points |

**Observed discordance** (Hit@1)

| Contrast | Discordance rate | Only first right | Only second right |
|---|---|---|---|
| B vs A | 32.6% | 303 | 77 |
| C vs A | 14.4% | 56 | 112 |

## A9. Hit@1 by product type

Hit@1 for the 10 most frequent product types among the run's queries; exploratory, CIs only.

| Product type | Queries | A | B | C |
|---|---|---|---|---|
| WALL\_ART | 142 | 27.5% (20.4–35.2%) | 28.9% (21.8–36.6%) | 26.1% (19.0–33.1%) |
| CHAIR | 118 | 17.8% (11.0–25.4%) | 47.5% (38.1–56.8%) | 14.4% (8.5–21.2%) |
| TABLE | 116 | 19.8% (12.9–27.6%) | 52.6% (44.0–61.2%) | 12.9% (6.9–19.0%) |
| SOFA | 87 | 11.5% (5.7–18.4%) | 21.8% (13.8–31.0%) | 6.9% (2.3–12.6%) |
| HOME\_FURNITURE\_AND\_DECOR | 80 | 18.8% (10.0–27.5%) | 36.2% (26.2–46.2%) | 11.2% (5.0–18.8%) |
| LAMP | 61 | 13.1% (4.9–23.0%) | 41.0% (29.5–54.1%) | 9.8% (3.3–18.0%) |
| RUG | 51 | 9.8% (2.0–17.7%) | 31.4% (19.6–45.1%) | 3.9% (0.0–9.8%) |
| PILLOW | 46 | 17.4% (6.5–28.3%) | 45.7% (30.4–60.9%) | 23.9% (13.0–37.0%) |
| LIGHT\_FIXTURE | 43 | 25.6% (14.0–39.5%) | 39.5% (25.6–53.5%) | 20.9% (9.3–32.6%) |
| STOOL\_SEATING | 42 | 16.7% (7.1–28.6%) | 71.4% (57.1–85.7%) | 11.9% (2.4–21.4%) |

## A10. Caption variability

No caption variability run was given.

## A11. Manifest

- **embedding\_dimension:** `2048`
- **faiss\_threads:** `1`
- **git\_commit:** `"39f7854631ba089b742eced9e6f81274d422da81"`
- **gpu:** `null`
- **host:** `{"cpu_count": 10, "machine": "arm64", "platform": "macOS-15.4.1-arm64-arm-64bit-Mach-O"}`
- **indexes:** `["text-small-mvr-embed-v5.0-pro-6e8c6956", "image-small-mvr-small-embed-v5.0-pro-12239c08"]`
- **library\_versions:** `{"faiss": "1.16.1", "numpy": "2.5.5", "python": "3.13.12"}`
- **models:** `{"a+r-fast": {"model_id": "rerank-v5.0-fast", "provider": "cohere"}, "embed": {"model_id": "embed-v5.0-pro", "provider": "cohere"}, "rerank": {"model_id": "rerank-v5.0-pro", "provider": "cohere"}, "vlm": {"extra_params": {"thinking": {"type": "between_tools"}}, "max_tokens": 300, "model_id": "claude-sonnet-5-5", "provider": "anthropic", "temperature": null}}`
- **prices:** `{"currency": "USD", "looked_up": {"claude-opus-5-5": "2026-12-15", "claude-sonnet-5-5": "2026-12-14", "embed-v5.0-pro": "2026-12-14", "rerank-v5.0-fast": "2026-12-14", "rerank-v5.0-pro": "2026-12-14"}}`
- **prompt:** `{"file": "prompts/caption_v1.txt", "sha256": "aa2c6a53ed0d1c5be820960cb50ac776cf1b1e32fa502730a7ad2bb3f663d26d"}`
- **rerank\_billing\_unit:** `"tokens"`
- **resolved\_models:** `{}`
- **run\_mode:** `"measured"`
- **seed:** `20261212`
- **sessions:** `[{"ended_at": "2026-12-15T19:51:09Z", "session": 0, "started_at": "2026-12-15T18:35:35Z"}]`
- **variants:** `["a+r-fast"]`

## A12. Limitations

- **Domain:** ABO is household products, not industrial parts. Real parts catalogs have more near-duplicates (sizes, thread pitches) that a caption cannot tell apart, so A's accuracy here is likely optimistic for parts.
- **Contamination:** Amazon listings are probably in VLM training data, which may favour A. Treat A's results as an upper bound.
- **Query photos:** The test photos are computer renders of the catalog products' 3D models, not photos taken by customers. A render shows the product sharp and fully visible, with the shape, colours and textures of its 3D model, and seldom a readable label or brand name. This probably flatters searching the catalog photos (B) and handicaps describing the photo (A), so B's lead over A may be smaller with real customer photos. The spin set (real studio photos) is a partial check, in a run of its own.
- **Captions are not repeatable.** Current vision-language models of the major providers no longer offer a temperature setting, so the same photo gets a differently worded caption on each call, and A and A+R can return a different first product. The caption variability section shows how much, when it was measured.
- **Re-listed copies count as wrong.** Another listing of the same product that is not in its relevance group (for example a "(Renewed)" listing) is scored as a miss for every system.
- **Catalog text is rich** (brand, model, bullet points). Many real catalogs have only part numbers and terse specs, which would hurt A, A+R and C.
- **One embedding model** for all main systems. Other models will give other numbers; the point of the benchmark is the method, not the leaderboard.
- **Latency depends on the host, region and provider load** on the day of the run.
- **Catalog images are small by default** (long side at most 256 px), which may limit B.
- **The systems index their catalog differently** (one vector per image with max-sim for B, one text vector per product for A, A+R and C), as each would in a typical implementation.
- **Query count is limited** by the number of ABO groups with 3D models. Small accuracy differences may be undetectable.
- **Open-weight variant costs are a range** and depend on traffic.

The data (Amazon Berkeley Objects) is treated as non-commercial, under CC BY-NC 4.0 terms: the bucket's files say CC BY 4.0, the AWS registry says CC BY-NC 4.0, and the owner decided to apply the stricter terms.
