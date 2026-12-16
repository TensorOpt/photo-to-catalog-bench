# Report: run 20261215T195604Z

**Not confirmatory.** Only the one pre-registered run (the first measured MVR run on the full gallery at small resolution, and its direct replays) is confirmatory; here every difference is shown as an effect with its confidence interval and carries no verdict.

## What was compared

A customer sends a photo of a product and the shop must find that product in its catalog. This report compares four ways of doing it on 1164 test photos, computer renders of the catalog products, searched against the whole catalog: Describe the photo, then search the text (A), A plus reranking (A+R), Search the catalog photos (B), Match the photo to the catalog text (C). It measures how often each finds the right product, how fast it answers and what it costs.

## Results

|  | Describe the photo, then search the text (A) | A plus reranking (A+R) | Search the catalog photos (B) | Match the photo to the catalog text (C) |
|---|---|---|---|---|
| Found the right product first | 17% (15–19%) | 17% (15–19%) | 37% (34–40%) | 13% (11–15%) |
| Found it in the first five | 38% (35–40%) | 36% (33–39%) | 57% (54–60%) | 31% (28–33%) |
| Found it in the first ten | 45% (43–48%) | 45% (42–48%) | 62% (60–65%) | 38% (36–41%) |
| Typical response time | 2.36 s | 2.84 s | 0.38 s | 0.30 s |
| Slowest 5% of responses (approximate) | 3.07 s | 3.67 s | 0.74 s | 0.67 s |
| Cost per 1,000 searches | $2.60 ($2.60–$2.61) | $3.83 ($3.82–$3.84) | $0.10 ($0.10–$0.10) | $0.10 ($0.10–$0.10) |
| Extra index needed | No | No | Yes (catalog images) | No (reuses A's) |

Figures in brackets are 95% bootstrap confidence intervals; plots are in the technical appendix ([accuracy](plots/hit_at_k.png), [latency](plots/latency_ecdf.png), [cost](plots/cost_per_1000.png)).

## How the systems differ

This run is not confirmatory (it is exploratory by design): every difference is described by its effect and confidence interval only, without a verdict.

- Found the right product first: B 36.8% versus A 17.2%; difference (B minus A) +19.6 points (95% CI +16.5 to +22.8 points), over 1164 queries. In 303 queries only B was right, in 75 only A.
- Found the right product first: C 13.1% versus A 17.2%; difference (C minus A) -4.0 points (95% CI -6.2 to -1.9 points), over 1164 queries. In 58 queries only C was right, in 105 only A.
- Found it in the first five: B 57.2% versus A 37.5%; difference (B minus A) +19.7 points (95% CI +16.6 to +22.8 points), over 1164 queries. In 298 queries only B was right, in 69 only A.
- Mean reciprocal rank (MRR@100): B 0.458 versus A 0.265; difference (B minus A) +0.193 (95% CI +0.166 to +0.219), over 1164 queries.
- Total response time: per query, B was faster than A in 98.3% of queries; the median per-query difference (B minus A) was -1944 ms (95% CI -1962 to -1921 ms), over 1162 queries.
- Found it in the first five: C 30.8% versus A 37.5%; difference (C minus A) -6.8 points (95% CI -9.3 to -4.2 points), over 1164 queries. In 72 queries only C was right, in 151 only A.
- Mean reciprocal rank (MRR@100): C 0.218 versus A 0.265; difference (C minus A) -0.048 (95% CI -0.065 to -0.030), over 1164 queries.
- Total response time: per query, C was faster than A in 98.5% of queries; the median per-query difference (C minus A) was -2026 ms (95% CI -2041 to -2003 ms), over 1162 queries.
- Found the right product first: A+R 16.8% versus A 17.2%; difference (A+R minus A) -0.4 points (95% CI -2.4 to +1.5 points), over 1164 queries. In 64 queries only A+R was right, in 69 only A.
- Total response time: per query, A+R was faster than A in 0% of queries; the median per-query difference (A+R minus A) was +459 ms (95% CI +456 to +461 ms), over 1162 queries.
- Found the right product first: A+R 16.8% versus B 36.8%; difference (A+R minus B) -20.0 points (95% CI -23.1 to -16.9 points), over 1164 queries. In 72 queries only A+R was right, in 305 only B.
- Total response time: per query, A+R was faster than B in 1.0% of queries; the median per-query difference (A+R minus B) was +2420 ms (95% CI +2403 to +2442 ms), over 1162 queries.
- Found the right product first: A+R 16.8% versus C 13.1%; difference (A+R minus C) +3.6 points (95% CI +1.2 to +6.0 points), over 1164 queries. In 123 queries only A+R was right, in 81 only C.
- Total response time: per query, A+R was faster than C in 0.9% of queries; the median per-query difference (A+R minus C) was +2505 ms (95% CI +2485 to +2523 ms), over 1162 queries.

## Side-by-side examples

Queries with a transport failure are left out of every bucket (they are counted in the appendix). A refused caption stays eligible: refusing is real behaviour of A. "Right" means the right product was found first (Hit@1), "wrong" means it was not. Four buckets are filled in this order: B right and A wrong, A right and B wrong, C right and A wrong, A right and C wrong. Within a bucket the queries are shuffled with a fixed seed and taken in that order, skipping any query an earlier bucket already took, until the bucket's quota is filled or the bucket is exhausted. Quotas (B right, A wrong: up to 3; A right, B wrong: up to 1; C right, A wrong: up to 3; A right, C wrong: up to 1). Nothing is picked by hand.

| Bucket | Queries in the bucket | Shown |
|---|---|---|
| B right, A wrong | 303 | 3 |
| A right, B wrong | 75 | 1 |
| C right, A wrong | 58 | 3 |
| A right, C wrong | 105 | 1 |

#### Example 1: B right, A wrong (`mvr-210a5d041cc115a4`)

Query photo: ![query photo](assets/4a23d25029598541.jpg)

Caption by A: Three-seater sofa, viewed from the rear/side, upholstered in dark charcoal-grey flecked tweed or boucle-style woven fabric. Rectangular, low-profile contemporary silhouette with straight track arms, a tall straight back with three attached back cushions, and a boxy base. Supported by slim, tapered dark-brown wooden legs set slightly inward. Clean tailored seams, no visible tufting, buttons, or trim. No brand name, logo, or text visible. Suitable for modern living rooms; seat cushions not visible from this angle.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/6cd02d7d46b3cc79.jpg)<br>Amazon Brand – Rivet Midtown Contemporary Upholstered Sofa Couch, 92.1"W, Charcoal | ![](assets/9716024844b912c0.jpg)<br>An Amazon Brand - Movian Ola - 3 Seater Sofa - 88L x 200W x 79H cm - Charcoal | ![](assets/ccf8c0401a7b7d6a.jpg)<br>Stone & Beam Dalton Sectional, 37.5"W, Charcoal |
| B | ![](assets/9d7f699b40bb6c1f.jpg)<br>Amazon Brand – Rivet Edgewest Low Back Modern Left U-Sectional, 117"W, Charcoal Grey (correct) | ![](assets/5e65901047c6de36.jpg)<br>Amazon Brand – Rivet Edgewest Low Back Modern Right U-Sectional, 117"W, Charcoal Grey (correct) | ![](assets/4ba3bba57f619b88.jpg)<br>Amazon Brand – Rivet Edgewest Low Back Modern Left U-Sectional, 117"W, Blue |
| C | ![](assets/59abf7af360c6407.jpg)<br>Amazon Brand – Rivet Edgewest Low Back Modern Right Chaise Sofa Sectional, 115"W, Charcoal Grey (correct) | ![](assets/9a034309ac636b49.jpg)<br>Amazon Brand – Rivet Edgewest Low Back Modern Left Sofa Chaise Sectional, 115"W, Charcoal Grey (correct) | ![](assets/f0da666a82bd9319.jpg)<br>Amazon Brand - Movian Djuran 3-Seater Upholstered L-Shaped Corner Sofa with Right Side Chaise, 230 x 158 x 86 cm, Stain-Resistant Polyester, Steel Grey |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Edgewest Low Back Modern Right Chaise Sofa Sectional, 115"W, Charcoal Grey (`B07B4D88DY@amazon.com`) ![](assets/59abf7af360c6407.jpg). Its group has 8 other listing(s).

#### Example 2: B right, A wrong (`mvr-71db4ef1268f0f90`)

Query photo: ![query photo](assets/80866254fb2a00cf.jpg)

Caption by A: Industrial-style bar stool with a slim black powder-coated steel wire frame and sled-style base featuring horizontal cross-bar stretchers. The seat is a round, saucer-shaped panel in warm natural wood with orange and yellow tones, possibly multicolored or patchwork veneer. A curved, open half-circle backrest formed by thin vertical steel slats wraps around the rear. Tall counter/bar height, minimalist and stackable-looking design. No brand name or text visible. Suitable for kitchens, cafés, and restaurants.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/64d3e9ed19242c24.jpg)<br>Amazon Brand – Ravenna Home Wood and Metal Detailed Swivel Kitchen Bar Stool, 44.5 Inch Height, Dark Espresso | ![](assets/f0c8793ca62743de.jpg)<br>Amazon Brand – Rivet Modern Industrial Wood and Metal Kitchen Counter Bar Stool, 25.6"H, Oak, Black | ![](assets/c0f1caba6f516359.jpg)<br>Amazon Brand – Ravenna Home Wood and Metal Detailed Swivel Kitchen Bar Stool, 44.5 Inch Height, Dark Espresso |
| B | ![](assets/afead25198187bce.jpg)<br>Amazon Brand – Rivet Modern Barstool 33.46"H, Set of 2, Black and Oak (correct) | ![](assets/8082316ecc858696.jpg)<br>Amazon Brand – Rivet Dayton Modern Metal Bar Stool, 35"H, Pack of 2, Black | ![](assets/959d36ea33c1ffde.jpg)<br>Amazon Brand – Rivet Decatur Modern Kitchen Counter-Height Stool, 37"H, Hemp |
| C | ![](assets/1a496274a59ef4da.jpg)<br>Amazon Brand – Ravenna Home Decorah Stackable Metal Kitchen Counter Bar Stools, 24"H, Yellow, Set of 4 | ![](assets/37e56ab4601be5d4.jpg)<br>Amazon Brand – Ravenna Home High Back Bistro Metal Bar Stool, 40.25 Inch Height, Black, Set of 4 | ![](assets/bc8d171c73c5fb00.jpg)<br>Amazon Brand – Rivet Decatur Modern Kitchen Bar Stool, 41"H, Chalk |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Modern Barstool 33.46"H, Set of 2, Black and Oak (`B07HSFJ2PF@amazon.com`) ![](assets/afead25198187bce.jpg).

#### Example 3: B right, A wrong (`mvr-afb4a7d513899e63`)

Query photo: ![query photo](assets/e3ba5213cf62df46.jpg)

Caption by A: Floor chair (legless lounge/gaming chair) with a curved, reclined backrest and a wide padded seat. Colour: heather grey. Material: woven textured fabric upholstery, likely polyester blend, with foam-padded cushioning. Distinctive features: visible topstitching along the backrest edges, horizontal stitched channel across the seat, rounded bolstered edges, and a compact low-profile design that appears to fold flat via an adjustable backrest. No brand name, logo, or text is visible in the photo.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/38ca87269434f60c.jpg)<br>Amazonbasics Swivel Foam Lounge Chair - with Headrest, Adjustable, Grey | ![](assets/724deb3c984b9141.jpg)<br>AmazonBasics Modern Curved Back Accent Chair with Ottoman, Grey | ![](assets/a45b94497307687a.jpg)<br>Strathwood Basics Anti-Gravity Adjustable Recliner Chair, Gray |
| B | ![](assets/8820276ee86a1fc5.jpg)<br>Amazonbasics Adjustable Foam Floor Sofa - Grey (correct) | ![](assets/895ed1f69e719ef5.jpg)<br>Ravenna Home Breckenridge Upholstered Rocking Recliner Chair with Swivel, 37"W, Beige | ![](assets/2f297287aafa8e5d.jpg)<br>Alkove Modular Sofa |
| C | ![](assets/a45b94497307687a.jpg)<br>Strathwood Basics Anti-Gravity Adjustable Recliner Chair, Gray | ![](assets/cc032723b1c7978c.jpg)<br>Amazon Brand – Ravenna Home Wingback Swivel Glider Recliner Chair, 33.5"W, Light Grey | ![](assets/448a9489ad85b25b.jpg)<br>Amazon Brand – Ravenna Home Wingback Swivel Glider Recliner Chair, 33.5"W, Grey |

Correct product (the listing the photo was made from): Amazonbasics Adjustable Foam Floor Sofa - Grey (`B07Q2PCN2H@amazon.com`) ![](assets/8820276ee86a1fc5.jpg). Its group has 1 other listing(s).

#### Example 4: A right, B wrong (`mvr-30f0fab5684ea0a5`)

Query photo: ![query photo](assets/7f63bbd09a421cec.jpg)

Caption by A: Wooden bat house, rectangular wall-mounted roosting box in natural light-toned cedar or pine with a clear finish. Features three horizontal front boards, two vertical side slats extending past the base, and an overhanging flat slanted roof panel. Visible knots and natural grain add rustic character. Narrow, tall profile designed for mounting on walls or poles. No brand name, logo, or text visible on the product itself. Unpainted, untreated appearance with smooth, sanded surfaces.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/5154921de0a99995.jpg)<br>AmazonBasics Bat Shelter (correct) | ![](assets/5ec2d5fb86950762.jpg)<br>Stone & Beam Vintage Wood Decorative Wine Bottle Riddling Wall Mounted Rack - 31 x 21 x 3 Inches, Light Brown (Renewed) | ![](assets/d62ba05a1755f841.jpg)<br>UMI. Essentials Two Storey Outdoor Cat House |
| B | ![](assets/0a1d952ab74b747b.jpg)<br>AmazonBasics Wooden Birdhouse | ![](assets/5154921de0a99995.jpg)<br>AmazonBasics Bat Shelter (correct) | ![](assets/d62ba05a1755f841.jpg)<br>UMI. Essentials Two Storey Outdoor Cat House |
| C | ![](assets/0a1d952ab74b747b.jpg)<br>AmazonBasics Wooden Birdhouse | ![](assets/5154921de0a99995.jpg)<br>AmazonBasics Bat Shelter (correct) | ![](assets/6be2aa1c9e5d0b63.jpg)<br>Amazon Brand – Stone & Beam Modern Rustic Farmhouse Wood Slat Storage Bins - Set of 3, Natural |

Correct product (the listing the photo was made from): AmazonBasics Bat Shelter (`B07HPQ358H@amazon.com`) ![](assets/5154921de0a99995.jpg).

#### Example 5: C right, A wrong (`mvr-e69c5632de1be774`)

Query photo: ![query photo](assets/295a4a164058e188.jpg)

Caption by A: Framed wall art print in a rectangular, portrait-orientation black frame with a matte, slightly textured finish and a wide, deep profile. The artwork sits behind glass with a white or off-white mat and shows a pale blue-grey abstract or botanical illustration featuring dark, radiating branch-like strokes. No brand name, logo, or text is visible. Suitable for living room, office, or waiting-area décor; wall-mountable, apparently contemporary minimalist styling with a monochrome, cool-toned palette.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/48714c77c336af1f.jpg)<br>Amazon Brand – Stone & Beam Framed Modern Blue Pine Forest Landscape Wall Art Decor - 2 x 25 x 37 Inch, Black Frame | ![](assets/a092d9da3fb3e1e9.jpg)<br>Amazon Brand – Rivet Modern Abstract Flower Print, Grey Frame, 42" x 46" | ![](assets/2bbe605392e50459.jpg)<br>Amazon Brand – Stone & Beam Modern Black and White Tropical Palm Branches Photo Wall Art Decor - 18 x 22 Inch Frame, Black |
| B | ![](assets/ecbc31a03f31d4d3.jpg)<br>Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 18" x 22" | ![](assets/ecbc31a03f31d4d3.jpg)<br>Urban Living PTM Images 1-29678 Collection Framed and matted giclee Print on Paper Under Glass Wall Art | ![](assets/1cbe2543e277e9e0.jpg)<br>Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 13" x 15" (correct) |
| C | ![](assets/1cbe2543e277e9e0.jpg)<br>Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 13" x 15" (correct) | ![](assets/ecbc31a03f31d4d3.jpg)<br>Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 18" x 22" | ![](assets/c692e059b6da0af0.jpg)<br>Amazon Basic Picture Frame, 13x18cm, Black, Set of 2 |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 13" x 15" (`B073NZWZ8V@amazon.com`) ![](assets/1cbe2543e277e9e0.jpg). Its group has 1 other listing(s).

#### Example 6: C right, A wrong (`mvr-14b4fa888269eb07`)

Query photo: ![query photo](assets/d7c8de21b1c950ad.jpg)

Caption by A: Adjustable wall-mounted spotlight in matte white with a natural wood accent. Features a round, flat wall plate and a short silver-grey metal swivel arm joint connecting to a bell-shaped, tapered shade with a slightly textured powder-coated finish. The top of the shade ends in a light wood (beech or pine-style) cylindrical cap. Minimalist Scandinavian design, single-light, directional head that tilts and rotates. No visible brand name, logo, or text.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/ef803294e0f68389.jpg)<br>Amazon Brand – Rivet Scandinavian Blonde-Wood Single-Light Adjustable Pendant, LED Bulb Included, 9"-71"H, White | ![](assets/74e0860d9ac4075e.jpg)<br>Amazon Brand – Rivet Scandinavian Single-Light Blonde-Wood Adjustable Pendant, LED Bulb Included, 7"–180"H, White | ![](assets/2643d67ac0e5393b.jpg)<br>Amazon Brand – Rivet Scandinavian Wall Sconce, 8"H, Matte White (correct) |
| B | ![](assets/2643d67ac0e5393b.jpg)<br>Amazon Brand – Rivet Scandinavian Wall Sconce, 8"H, Matte White (correct) | ![](assets/ca953031bef185f3.jpg)<br>AmazonBasics 60 Watt Equivalent, Non-Dimmable, A19 LED Light Bulb \| Yellow, 2-Pack | ![](assets/44be1fe0c315a58a.jpg)<br>Amazon Brand – Rivet Industrial Swiveling Wall Sconce with Bulb, 18.1"H, Matte White and Antique Brass |
| C | ![](assets/2643d67ac0e5393b.jpg)<br>Amazon Brand – Rivet Scandinavian Wall Sconce, 8"H, Matte White (correct) | ![](assets/23835f798282602d.jpg)<br>Amazon Brand – Stone & Beam Contemporary 1-Light White Marble Wall Sconce with Linen Shade, LED Bulb Included, 13.5"H, Brushed Nickel | ![](assets/a558815cc059001c.jpg)<br>Amazon Brand - Ravenna Home Single-Light Plug-In Wall Sconce with White Linen Shade, LED Bulb Included, 12.6"H, Brushed Steel |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Scandinavian Wall Sconce, 8"H, Matte White (`B082XLN2ZK@amazon.com`) ![](assets/2643d67ac0e5393b.jpg). Its group has 3 other listing(s).

#### Example 7: C right, A wrong (`mvr-2069ee6fcbd964ff`)

Query photo: ![query photo](assets/c2478c65bdb7ef82.jpg)

Caption by A: Mid-century modern upholstered armchair in deep forest green, finished in a fine textured woven fabric (likely wool-blend or polyester). Features a slightly reclined, angled high back, wide boxy padded track arms, and a low-profile seat with clean, tailored lines. Supported by short, tapered dark brown wooden legs with a slight splay. No visible brand, label, or text. Minimal, retro-inspired design suited to living rooms or reading nooks; single-seater lounge chair with a compact, structured silhouette.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/a61c3196a10f387a.jpg)<br>Amazon Brand – Rivet Frederick Mid-Century Modern Tufted Velvet Living Room Chair, 38"W, Forest Green | ![](assets/260caf411c45c541.jpg)<br>Amazon Brand – Rivet Sloane Mid-Century Modern Armchair with Tapered Legs, 32.7"W, Emerald Green (correct) | ![](assets/5216aae610558637.jpg)<br>Amazon Brand – Rivet Aiden Tufted Mid-Century Modern Velvet Accent Chair, 35.4"W, Hunter Green |
| B | ![](assets/6440f51083ab3245.jpg)<br>Amazon Brand – Rivet Revolve Modern Upholstered Armchair with Tapered Legs, 33"W, Heritage Green | ![](assets/260caf411c45c541.jpg)<br>Amazon Brand – Rivet Sloane Mid-Century Modern Armchair with Tapered Legs, 32.7"W, Emerald Green (correct) | ![](assets/250f9fc0212ccb28.jpg)<br>Amazon Brand – Rivet Revolve Modern Seating Collection |
| C | ![](assets/260caf411c45c541.jpg)<br>Amazon Brand – Rivet Sloane Mid-Century Modern Armchair with Tapered Legs, 32.7"W, Emerald Green (correct) | ![](assets/6440f51083ab3245.jpg)<br>Amazon Brand – Rivet Revolve Modern Upholstered Armchair with Tapered Legs, 33"W, Heritage Green | ![](assets/47ea2903ca30ce7d.jpg)<br>Amazon Brand – Rivet Ashworth Armless Velvet Accent Chair, 21.6"W, Smoky Teal |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Sloane Mid-Century Modern Armchair with Tapered Legs, 32.7"W, Emerald Green (`B07PBZ3VCM@amazon.com`) ![](assets/260caf411c45c541.jpg).

#### Example 8: A right, C wrong (`mvr-3ef4a45311609de5`)

Query photo: ![query photo](assets/7f0d2ad505d27fa0.jpg)

Caption by A: Three-drawer bedside chest / nightstand in a light grey-white painted finish, likely wood or MDF construction. Tall, narrow rectangular form with a slightly overhanging top featuring chamfered (angled) front corners, and a matching chamfered plinth base. Stacked drawer fronts with flat panels, each fitted with a single round metallic knob in brushed silver/grey. Thick square corner posts continue into short, straight square legs. No brand name or text visible. Traditional-meets-contemporary style, suitable for bedroom storage.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/eec75919a4fc7bae.jpg)<br>Amazon Brand – Ravenna Home Naomi 3-Drawer Storage End Table Nightstand, 17.7"W, Grey (correct) | ![](assets/feaf836301524018.jpg)<br>Amazon Brand – Ravenna Home Naomi 3-Drawer Storage Side End Table Nightstand, 17.7"W, Grey (correct) | ![](assets/558f1588349e3b0a.jpg)<br>Amazon Brand - Movian High Gloss 3 Drawer Bedside Cabinet, White and Walnut, 56 x 40 x 36 cm |
| B | ![](assets/eec75919a4fc7bae.jpg)<br>Amazon Brand – Ravenna Home Naomi 3-Drawer Storage End Table Nightstand, 17.7"W, Grey (correct) | ![](assets/eec75919a4fc7bae.jpg)<br>Ravenna Home Naomi 3-Drawer Storage Side End Table Nightstand, 17.7"W (correct) | ![](assets/b4411e1918cfaabd.jpg)<br>Amazon Brand - Movian Havel 2-Drawer Bedside Table, 35 x 43 x 45cm, Light Brown Oak-Effect/White |
| C | ![](assets/9098485a583628e3.jpg)<br>Amazon Brand - Movian High Gloss 3 Drawer Bedside Cabinet, White, 56 x 40 x 36 cm | ![](assets/558f1588349e3b0a.jpg)<br>Amazon Brand - Movian High Gloss 3 Drawer Bedside Cabinet, White and Walnut, 56 x 40 x 36 cm | ![](assets/eec75919a4fc7bae.jpg)<br>Amazon Brand – Ravenna Home Naomi 3-Drawer Storage End Table Nightstand, 17.7"W, Grey (correct) |

Correct product (the listing the photo was made from): Amazon Brand – Ravenna Home Naomi 3-Drawer Storage End Table Nightstand, 17.7"W, Grey (`B07DBDPMWN@amazon.com`) ![](assets/eec75919a4fc7bae.jpg). Its group has 331 other listing(s).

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

Query set: mvr; gallery: full; 1164 queries.

## A1. Metrics per system

| System | Hit@1 | Hit@5 | Hit@10 | MRR@100 | Hit@100 |
|---|---|---|---|---|---|
| A | 17.2% (15.0–19.3%) | 37.5% (34.8–40.3%) | 45.4% (42.5–48.3%) | 0.265 (0.245–0.286) | 71.4% (68.7–74.0%) |
| A+R | 16.8% (14.7–18.9%) | 35.9% (33.2–38.7%) | 45.1% (42.3–47.9%) | 0.259 (0.239–0.281) | 71.4% (68.7–74.0%) |
| B | 36.8% (33.9–39.5%) | 57.2% (54.3–60.1%) | 62.5% (59.5–65.3%) | 0.458 (0.432–0.483) | 79.6% (77.1–81.8%) |
| C | 13.1% (11.3–15.1%) | 30.8% (28.1–33.4%) | 38.4% (35.6–41.2%) | 0.218 (0.199–0.237) | 68.7% (66.1–71.4%) |
| a-large | 17.7% (15.5–19.9%) | 38.1% (35.3–40.8%) | 45.7% (42.8–48.5%) | 0.273 (0.252–0.295) | 72.4% (69.8–75.0%) |

Hit@10 was added after the runs and is exploratory: it belongs to no pre-registered family, so its contrasts show effects and confidence intervals only, on every run.

A's Hit@100 is the ceiling of reranking: A+R reorders A's 100 candidates and cannot find a product A's list lacks. A Hit@100 71.4% (68.7–74.0%); A+R Hit@1 16.8% (14.7–18.9%), Hit@5 35.9% (33.2–38.7%).

## A2. Paired differences

**Exploratory contrasts**

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 36.8% | 17.2% | +19.6 points (95% CI +16.5 to +22.8 points) | 1164 | 303 / 75 |
| B vs A | hit@5 | 57.2% | 37.5% | +19.7 points (95% CI +16.6 to +22.8 points) | 1164 | 298 / 69 |
| B vs A | hit@10 | 62.5% | 45.4% | +17.1 points (95% CI +14.1 to +20.1 points) | 1164 | 272 / 73 |
| B vs A | mrr@100 | 0.458 | 0.265 | +0.193 (95% CI +0.166 to +0.219) | 1164 | n/a |
| C vs A | hit@1 | 13.1% | 17.2% | -4.0 points (95% CI -6.2 to -1.9 points) | 1164 | 58 / 105 |
| C vs A | hit@5 | 30.8% | 37.5% | -6.8 points (95% CI -9.3 to -4.2 points) | 1164 | 72 / 151 |
| C vs A | hit@10 | 38.4% | 45.4% | -7.0 points (95% CI -9.5 to -4.3 points) | 1164 | 80 / 161 |
| C vs A | mrr@100 | 0.218 | 0.265 | -0.048 (95% CI -0.065 to -0.030) | 1164 | n/a |
| C vs B | hit@1 | 13.1% | 36.8% | -23.6 points (95% CI -26.5 to -20.7 points) | 1164 | 41 / 316 |
| C vs B | hit@5 | 30.8% | 57.2% | -26.5 points (95% CI -29.4 to -23.5 points) | 1164 | 36 / 344 |
| C vs B | hit@10 | 38.4% | 62.5% | -24.1 points (95% CI -27.1 to -21.1 points) | 1164 | 44 / 324 |
| C vs B | mrr@100 | 0.218 | 0.458 | -0.240 (95% CI -0.264 to -0.216) | 1164 | n/a |
| A+R vs A | hit@1 | 16.8% | 17.2% | -0.4 points (95% CI -2.4 to +1.5 points) | 1164 | 64 / 69 |
| A+R vs A | hit@5 | 35.9% | 37.5% | -1.6 points (95% CI -3.8 to +0.5 points) | 1164 | 75 / 94 |
| A+R vs A | hit@10 | 45.1% | 45.4% | -0.3 points (95% CI -2.3 to +1.9 points) | 1164 | 78 / 81 |
| A+R vs A | mrr@100 | 0.259 | 0.265 | -0.006 (95% CI -0.021 to +0.009) | 1164 | n/a |
| A+R vs B | hit@1 | 16.8% | 36.8% | -20.0 points (95% CI -23.1 to -16.9 points) | 1164 | 72 / 305 |
| A+R vs B | hit@5 | 35.9% | 57.2% | -21.3 points (95% CI -24.4 to -18.2 points) | 1164 | 67 / 315 |
| A+R vs B | hit@10 | 45.1% | 62.5% | -17.4 points (95% CI -20.4 to -14.3 points) | 1164 | 74 / 276 |
| A+R vs B | mrr@100 | 0.259 | 0.458 | -0.198 (95% CI -0.225 to -0.172) | 1164 | n/a |
| A+R vs C | hit@1 | 16.8% | 13.1% | +3.6 points (95% CI +1.2 to +6.0 points) | 1164 | 123 / 81 |
| A+R vs C | hit@5 | 35.9% | 30.8% | +5.2 points (95% CI +2.4 to +8.0 points) | 1164 | 166 / 106 |
| A+R vs C | hit@10 | 45.1% | 38.4% | +6.7 points (95% CI +3.9 to +9.5 points) | 1164 | 187 / 109 |
| A+R vs C | mrr@100 | 0.259 | 0.218 | +0.042 (95% CI +0.022 to +0.061) | 1164 | n/a |
| a-large vs A | hit@1 | 17.7% | 17.2% | +0.5 points (95% CI -1.3 to +2.3 points) | 1164 | 61 / 55 |
| a-large vs A | hit@5 | 38.1% | 37.5% | +0.5 points (95% CI -1.5 to +2.5 points) | 1164 | 72 / 66 |
| a-large vs A | hit@10 | 45.7% | 45.4% | +0.3 points (95% CI -1.6 to +2.3 points) | 1164 | 73 / 69 |
| a-large vs A | mrr@100 | 0.273 | 0.265 | +0.008 (95% CI -0.005 to +0.021) | 1164 | n/a |
| B vs A | total_ms | 379 ms | 2357 ms | -1944 ms (95% CI -1962 to -1921 ms) | 1162 | 98.3% B faster |
| C vs A | total_ms | 298 ms | 2357 ms | -2026 ms (95% CI -2041 to -2003 ms) | 1162 | 98.5% C faster |
| C vs B | search_ms | 23 ms | 109 ms | -82 ms (95% CI -88 to -78 ms) | 1164 | 100% C faster |
| A+R vs A | total_ms | 2838 ms | 2357 ms | +459 ms (95% CI +456 to +461 ms) | 1162 | 0% A+R faster |
| A+R vs B | total_ms | 2838 ms | 379 ms | +2420 ms (95% CI +2403 to +2442 ms) | 1162 | 1.0% A+R faster |
| A+R vs C | total_ms | 2838 ms | 298 ms | +2505 ms (95% CI +2485 to +2523 ms) | 1162 | 0.9% A+R faster |
| a-large vs A | total_ms | 3319 ms | 2357 ms | +921 ms (95% CI +884 to +971 ms) | 1162 | 4.7% a-large faster |

The `search_ms` contrast (C vs B) compares local index scan time only; the shared query-image embedding is not involved.

## A3. Pre-registered tests

This run is not confirmatory, so it has no pre-registered tests and no p-value is shown.

## A4. Latency

| System | Stage | Latency-eligible queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|---|
| A | total | 1162 | 2357 ms (2337–2383) | 3075 ms (2994–3144) (approximate) |
| A | caption |  | 2116 ms (2093–2136) | 2709 ms (2669–2754) (approximate) |
| A | embed |  | 183 ms (182–183) | 451 ms (290–612) (approximate) |
| A | search |  | 36 ms (36–37) | 42 ms (41–42) (approximate) |
| A+R | total | 1162 | 2838 ms (2818–2857) | 3669 ms (3582–3815) (approximate) |
| A+R | caption |  | 2116 ms (2093–2136) | 2709 ms (2669–2754) (approximate) |
| A+R | embed |  | 183 ms (182–183) | 451 ms (290–612) (approximate) |
| A+R | search |  | 36 ms (36–37) | 42 ms (41–42) (approximate) |
| A+R | rerank |  | 459 ms (456–461) | 607 ms (571–651) (approximate) |
| B | total | 1164 | 379 ms (377–382) | 736 ms (599–870) (approximate) |
| B | embed |  | 270 ms (268–273) | 629 ms (496–760) (approximate) |
| B | search |  | 109 ms (108–110) | 123 ms (123–124) (approximate) |
| C | total | 1164 | 299 ms (296–301) | 668 ms (523–784) (approximate) |
| C | embed |  | 270 ms (268–273) | 629 ms (496–760) (approximate) |
| C | search |  | 23 ms (23–26) | 40 ms (39–40) (approximate) |
| a-large | total | 1164 | 3319 ms (3287–3365) | 4412 ms (4285–4555) (approximate) |
| a-large | caption |  | 3077 ms (3041–3104) | 4059 ms (3967–4198) (approximate) |
| a-large | embed |  | 182 ms (182–183) | 326 ms (221–521) (approximate) |
| a-large | search |  | 36 ms (36–36) | 42 ms (41–42) (approximate) |

An interval marked approximate is a percentile bootstrap interval for a tail quantile, which is unstable on skewed API latencies, so no conclusion rests on a p95 interval alone.

![Latency ECDF](plots/latency_ecdf.png) ([SVG](plots/latency_ecdf.svg))

**Connection reuse**

| System | Share of fresh connections | Stale reconnects |
|---|---|---|
| A | 0.2% | 0 |
| A+R | 0.1% | 0 |
| B | 0.0% | 0 |
| C | 0.0% | 0 |
| a-large | 0.0% | 0 |

## A5. Cost

The breakdown prices each component (usage times the listed price) per 1,000 queries; the mean usage per completed query is in the second table.

| System | Cost per 1,000 queries (95% CI) | Breakdown | Completed queries |
|---|---|---|---|
| A | $2.605 ($2.598–$2.611) | embed $0.011, vlm_input $0.932, vlm_output $1.662 | 1164 |
| A+R | $3.833 ($3.824–$3.842) | embed $0.011, rerank $1.228, vlm_input $0.932, vlm_output $1.662 | 1164 |
| B | $0.103 ($0.103–$0.103) | embed $0.103 | 1164 |
| C | $0.103 ($0.103–$0.103) | embed $0.103 | 1164 |
| a-large | $6.330 ($6.287–$6.374) | embed $0.011, vlm_input $1.872, vlm_output $4.447 | 1164 |

![Cost per 1,000](plots/cost_per_1000.png) ([SVG](plots/cost_per_1000.svg))

**Mean usage per completed query** (tokens and billed units, by `per_query` column)

| System | Column | Mean |
|---|---|---|
| A | a_embed_tokens | 93.7 |
| A | a_vlm_input_tokens | 466.0 |
| A | a_vlm_output_tokens | 166.2 |
| A+R | a_embed_tokens | 93.7 |
| A+R | a_vlm_input_tokens | 466.0 |
| A+R | a_vlm_output_tokens | 166.2 |
| A+R | r_billed | 24558.3 |

**Cost differences** (mean paired difference of per-query cost per 1,000; no test)

| Contrast | First system | Second system | Difference (95% CI) | Queries |
|---|---|---|---|---|
| B vs A | $0.103 | $2.605 | -2.502 USD (-2.508 to -2.495) | 1164 |
| C vs A | $0.103 | $2.605 | -2.502 USD (-2.508 to -2.495) | 1164 |
| C vs B | $0.103 | $0.103 | +0.000 USD (+0.000 to +0.000) | 1164 |
| A+R vs A | $3.833 | $2.605 | +1.228 USD (+1.222 to +1.234) | 1164 |
| A+R vs B | $3.833 | $0.103 | +3.730 USD (+3.720 to +3.738) | 1164 |
| A+R vs C | $3.833 | $0.103 | +3.730 USD (+3.720 to +3.738) | 1164 |
| a-large vs A | $6.330 | $2.605 | +3.725 USD (+3.681 to +3.769) | 1164 |

**Actual spend of this run:** $12.157 in total (measured $11.950, warmup $0.207); local GPU seconds 0.0.

**One-time indexing cost** (paid: what this build was billed; from scratch: what it would cost without any cache hit)

| Index | Paid tokens | Paid calls | Paid cost | From-scratch tokens | From-scratch cost | Wall seconds | Rows | Duplicate rows |
|---|---|---|---|---|---|---|---|---|
| image | 15832073 | 3442 | $6.333 | 18022557 | $7.209 | 55635.3 | 583194 | 253026 |
| text | 14366660 | 1266 | $1.724 | 15391662 | $1.847 | 4057.2 | 122573 | 1239 |

The build of `image`, `text` had cache hits: its paid cost is lower than the from-scratch cost, which is what the build would cost without any cache hit.

## A6. Results for variants

Variants run: a-large. They appear in the tables above under their IDs; all their contrasts are exploratory.

Related runs, each with its own analysis and report; none of their figures are used here:

- [20261215T150512Z](../../20261215T150512Z/report/report.md)

## A7. Errors, retries and refusals

| System | Failures | Refusals | Retries | Excluded from latency: failure | refusal | cache hit | retry |
|---|---|---|---|---|---|---|---|
| A | 0 | 0 | 2 | 0 | 0 | 0 | 2 |
| A+R | 0 | 0 | 2 | 0 | 0 | 0 | 2 |
| B | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| a-large | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Excluded and refused queries** (the IDs behind the counts above)

| System | Reason | Query IDs |
|---|---|---|
| A | transport failure in the system's chain (scored as a miss) | none |
| A | caption refused (scored as a miss; stays in the examples) | none |
| A+R | transport failure in the system's chain (scored as a miss) | none |
| A+R | caption refused (scored as a miss; stays in the examples) | none |
| B | transport failure in the system's chain (scored as a miss) | none |
| C | transport failure in the system's chain (scored as a miss) | none |
| a-large | transport failure in the system's chain (scored as a miss) | none |
| a-large | caption refused (scored as a miss; stays in the examples) | none |

**Sensitivity: accuracy without the queries that had a transport failure** (1164 queries kept; refusals stay in). Effects and CIs only.

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 36.8% | 17.2% | +19.6 points (95% CI +16.5 to +22.8 points) | 1164 | n/a |
| B vs A | hit@5 | 57.2% | 37.5% | +19.7 points (95% CI +16.6 to +22.8 points) | 1164 | n/a |
| B vs A | hit@10 | 62.5% | 45.4% | +17.1 points (95% CI +14.1 to +20.1 points) | 1164 | n/a |
| B vs A | mrr@100 | 0.458 | 0.265 | +0.193 (95% CI +0.166 to +0.219) | 1164 | n/a |
| C vs A | hit@1 | 13.1% | 17.2% | -4.0 points (95% CI -6.2 to -1.9 points) | 1164 | n/a |
| C vs A | hit@5 | 30.8% | 37.5% | -6.8 points (95% CI -9.3 to -4.2 points) | 1164 | n/a |
| C vs A | hit@10 | 38.4% | 45.4% | -7.0 points (95% CI -9.5 to -4.3 points) | 1164 | n/a |
| C vs A | mrr@100 | 0.218 | 0.265 | -0.048 (95% CI -0.065 to -0.030) | 1164 | n/a |
| C vs B | hit@1 | 13.1% | 36.8% | -23.6 points (95% CI -26.5 to -20.7 points) | 1164 | n/a |
| C vs B | hit@5 | 30.8% | 57.2% | -26.5 points (95% CI -29.4 to -23.5 points) | 1164 | n/a |
| C vs B | hit@10 | 38.4% | 62.5% | -24.1 points (95% CI -27.1 to -21.1 points) | 1164 | n/a |
| C vs B | mrr@100 | 0.218 | 0.458 | -0.240 (95% CI -0.264 to -0.216) | 1164 | n/a |
| A+R vs A | hit@1 | 16.8% | 17.2% | -0.4 points (95% CI -2.4 to +1.5 points) | 1164 | n/a |
| A+R vs A | hit@5 | 35.9% | 37.5% | -1.6 points (95% CI -3.8 to +0.5 points) | 1164 | n/a |
| A+R vs A | hit@10 | 45.1% | 45.4% | -0.3 points (95% CI -2.3 to +1.9 points) | 1164 | n/a |
| A+R vs A | mrr@100 | 0.259 | 0.265 | -0.006 (95% CI -0.021 to +0.009) | 1164 | n/a |
| A+R vs B | hit@1 | 16.8% | 36.8% | -20.0 points (95% CI -23.1 to -16.9 points) | 1164 | n/a |
| A+R vs B | hit@5 | 35.9% | 57.2% | -21.3 points (95% CI -24.4 to -18.2 points) | 1164 | n/a |
| A+R vs B | hit@10 | 45.1% | 62.5% | -17.4 points (95% CI -20.4 to -14.3 points) | 1164 | n/a |
| A+R vs B | mrr@100 | 0.259 | 0.458 | -0.198 (95% CI -0.225 to -0.172) | 1164 | n/a |
| A+R vs C | hit@1 | 16.8% | 13.1% | +3.6 points (95% CI +1.2 to +6.0 points) | 1164 | n/a |
| A+R vs C | hit@5 | 35.9% | 30.8% | +5.2 points (95% CI +2.4 to +8.0 points) | 1164 | n/a |
| A+R vs C | hit@10 | 45.1% | 38.4% | +6.7 points (95% CI +3.9 to +9.5 points) | 1164 | n/a |
| A+R vs C | mrr@100 | 0.259 | 0.218 | +0.042 (95% CI +0.022 to +0.061) | 1164 | n/a |
| a-large vs A | hit@1 | 17.7% | 17.2% | +0.5 points (95% CI -1.3 to +2.3 points) | 1164 | n/a |
| a-large vs A | hit@5 | 38.1% | 37.5% | +0.5 points (95% CI -1.5 to +2.5 points) | 1164 | n/a |
| a-large vs A | hit@10 | 45.7% | 45.4% | +0.3 points (95% CI -1.6 to +2.3 points) | 1164 | n/a |
| a-large vs A | mrr@100 | 0.273 | 0.265 | +0.008 (95% CI -0.005 to +0.021) | 1164 | n/a |

**Sensitivity: latency with retried queries included.** Effects and CIs only.

| System | Queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|
| A | 1164 | 2357 ms (2337–2384) | 3092 ms (3008–3157) (approximate) |
| A+R | 1164 | 2839 ms (2818–2859) | 3679 ms (3586–3839) (approximate) |
| B | 1164 | 379 ms (377–382) | 736 ms (599–870) (approximate) |
| C | 1164 | 299 ms (296–301) | 668 ms (523–784) (approximate) |
| a-large | 1164 | 3319 ms (3287–3365) | 4412 ms (4285–4555) (approximate) |

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | total_ms_incl_retries | 379 ms | 2357 ms | -1945 ms (95% CI -1962 to -1921 ms) | 1164 | 98.3% B faster |
| C vs A | total_ms_incl_retries | 299 ms | 2357 ms | -2026 ms (95% CI -2041 to -2003 ms) | 1164 | 98.5% C faster |
| A+R vs A | total_ms_incl_retries | 2839 ms | 2357 ms | +459 ms (95% CI +456 to +461 ms) | 1164 | 0% A+R faster |
| A+R vs B | total_ms_incl_retries | 2839 ms | 379 ms | +2420 ms (95% CI +2403 to +2442 ms) | 1164 | 1.0% A+R faster |
| A+R vs C | total_ms_incl_retries | 2839 ms | 299 ms | +2505 ms (95% CI +2485 to +2524 ms) | 1164 | 0.9% A+R faster |
| a-large vs A | total_ms_incl_retries | 3319 ms | 2357 ms | +920 ms (95% CI +884 to +971 ms) | 1164 | 4.9% a-large faster |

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
| B vs A | 32.5% | 303 | 75 |
| C vs A | 14.0% | 58 | 105 |

## A9. Hit@1 by product type

Hit@1 for the 10 most frequent product types among the run's queries; exploratory, CIs only.

| Product type | Queries | A | B | C |
|---|---|---|---|---|
| WALL\_ART | 142 | 14.8% (9.2–21.1%) | 23.2% (16.9–30.3%) | 16.2% (10.6–22.5%) |
| CHAIR | 118 | 11.9% (6.8–17.8%) | 38.1% (29.7–47.5%) | 6.8% (2.5–11.9%) |
| TABLE | 116 | 16.4% (10.3–23.3%) | 49.1% (40.5–57.8%) | 12.1% (6.9–18.1%) |
| SOFA | 87 | 3.4% (0.0–8.0%) | 14.9% (8.0–23.0%) | 5.7% (1.1–11.5%) |
| HOME\_FURNITURE\_AND\_DECOR | 80 | 16.2% (8.8–25.0%) | 33.8% (23.8–43.8%) | 6.2% (1.2–12.5%) |
| LAMP | 61 | 18.0% (8.2–27.9%) | 41.0% (29.5–54.1%) | 9.8% (3.3–18.0%) |
| RUG | 51 | 5.9% (0.0–13.7%) | 23.5% (11.8–35.3%) | 3.9% (0.0–9.8%) |
| PILLOW | 46 | 13.0% (4.3–23.9%) | 41.3% (28.3–56.5%) | 15.2% (6.5–26.1%) |
| LIGHT\_FIXTURE | 43 | 18.6% (7.0–30.2%) | 30.2% (16.3–44.2%) | 16.3% (7.0–27.9%) |
| STOOL\_SEATING | 42 | 16.7% (7.1–28.6%) | 66.7% (52.4–81.0%) | 9.5% (2.4–19.0%) |

## A10. Caption variability

No caption variability run was given.

## A11. Manifest

- **embedding\_dimension:** `2048`
- **faiss\_threads:** `1`
- **git\_commit:** `"a3ba790064cc42aa58b3a68e57054a764ee0bd34"`
- **gpu:** `null`
- **host:** `{"cpu_count": 10, "machine": "arm64", "platform": "macOS-15.4.1-arm64-arm-64bit-Mach-O"}`
- **indexes:** `["text-full-embed-v5.0-pro-f42dda98", "image-full-small-embed-v5.0-pro-bf1828c4"]`
- **library\_versions:** `{"faiss": "1.16.1", "numpy": "2.5.5", "python": "3.13.12"}`
- **models:** `{"a-large": {"extra_params": {"output_config": {"effort": "low"}}, "max_tokens": 2000, "model_id": "claude-opus-5-5", "provider": "anthropic", "temperature": null}, "embed": {"model_id": "embed-v5.0-pro", "provider": "cohere"}, "rerank": {"model_id": "rerank-v5.0-pro", "provider": "cohere"}, "vlm": {"extra_params": {"thinking": {"type": "between_tools"}}, "max_tokens": 300, "model_id": "claude-sonnet-5-5", "provider": "anthropic", "temperature": null}}`
- **prices:** `{"currency": "USD", "looked_up": {"claude-opus-5-5": "2026-12-15", "claude-sonnet-5-5": "2026-12-14", "embed-v5.0-pro": "2026-12-14", "rerank-v5.0-fast": "2026-12-14", "rerank-v5.0-pro": "2026-12-14"}}`
- **prompt:** `{"file": "prompts/caption_v1.txt", "sha256": "aa2c6a53ed0d1c5be820960cb50ac776cf1b1e32fa502730a7ad2bb3f663d26d"}`
- **rerank\_billing\_unit:** `"tokens"`
- **resolved\_models:** `{}`
- **run\_mode:** `"measured"`
- **seed:** `20261212`
- **sessions:** `[{"ended_at": "2026-12-15T22:15:30Z", "session": 0, "started_at": "2026-12-15T19:56:29Z"}]`
- **variants:** `["a-large"]`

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
