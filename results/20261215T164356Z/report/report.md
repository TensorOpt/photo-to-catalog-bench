# Report: run 20261215T164356Z

**Not confirmatory.** Only the one pre-registered run (the first measured MVR run on the full gallery at small resolution, and its direct replays) is confirmatory; here every difference is shown as an effect with its confidence interval and carries no verdict.

## What was compared

A customer sends a photo of a product and the shop must find that product in its catalog. This report compares four ways of doing it on 1000 test photos, studio photos of the catalog products, searched against the whole catalog: Describe the photo, then search the text (A), A plus reranking (A+R), Search the catalog photos (B), Match the photo to the catalog text (C). It measures how often each finds the right product, how fast it answers and what it costs.

## Results

|  | Describe the photo, then search the text (A) | A plus reranking (A+R) | Search the catalog photos (B) | Match the photo to the catalog text (C) |
|---|---|---|---|---|
| Found the right product first | 23% (20–25%) | 24% (22–27%) | 47% (44–50%) | 20% (18–23%) |
| Found it in the first five | 48% (45–51%) | 49% (46–52%) | 76% (73–78%) | 44% (41–47%) |
| Found it in the first ten | 58% (55–61%) | 59% (56–63%) | 81% (79–84%) | 53% (50–56%) |
| Typical response time | 2.54 s | 3.01 s | 0.43 s | 0.34 s |
| Slowest 5% of responses (approximate) | 3.25 s | 3.71 s | 0.57 s | 0.48 s |
| Cost per 1,000 searches | $3.04 ($3.02–$3.05) | $4.27 ($4.26–$4.29) | $0.16 ($0.16–$0.16) | $0.16 ($0.16–$0.16) |
| Extra index needed | No | No | Yes (catalog images) | No (reuses A's) |

Figures in brackets are 95% bootstrap confidence intervals; plots are in the technical appendix ([accuracy](plots/hit_at_k.png), [latency](plots/latency_ecdf.png), [cost](plots/cost_per_1000.png)).

## How the systems differ

This run is not confirmatory (it is exploratory by design): every difference is described by its effect and confidence interval only, without a verdict.

- Found the right product first: B 46.7% versus A 22.8%; difference (B minus A) +23.9 points (95% CI +20.4 to +27.4 points), over 1000 queries. In 311 queries only B was right, in 72 only A.
- Found the right product first: C 20.2% versus A 22.8%; difference (C minus A) -2.6 points (95% CI -5.3 to +0.0 points), over 1000 queries. In 78 queries only C was right, in 104 only A.
- Found it in the first five: B 75.7% versus A 47.8%; difference (B minus A) +27.9 points (95% CI +24.6 to +31.2 points), over 1000 queries. In 325 queries only B was right, in 46 only A.
- Mean reciprocal rank (MRR@100): B 0.593 versus A 0.345; difference (B minus A) +0.248 (95% CI +0.219 to +0.276), over 1000 queries.
- Total response time: per query, B was faster than A in 99.7% of queries; the median per-query difference (B minus A) was -2100 ms (95% CI -2125 to -2076 ms), over 996 queries.
- Found it in the first five: C 43.9% versus A 47.8%; difference (C minus A) -3.9 points (95% CI -6.7 to -1.1 points), over 1000 queries. In 83 queries only C was right, in 122 only A.
- Mean reciprocal rank (MRR@100): C 0.309 versus A 0.345; difference (C minus A) -0.036 (95% CI -0.057 to -0.016), over 1000 queries.
- Total response time: per query, C was faster than A in 99.7% of queries; the median per-query difference (C minus A) was -2181 ms (95% CI -2216 to -2158 ms), over 996 queries.
- Found the right product first: A+R 24.4% versus A 22.8%; difference (A+R minus A) +1.6 points (95% CI -0.8 to +4.1 points), over 1000 queries. In 88 queries only A+R was right, in 72 only A.
- Total response time: per query, A+R was faster than A in 0% of queries; the median per-query difference (A+R minus A) was +463 ms (95% CI +460 to +466 ms), over 994 queries.
- Found the right product first: A+R 24.4% versus B 46.7%; difference (A+R minus B) -22.3 points (95% CI -25.7 to -18.9 points), over 1000 queries. In 68 queries only A+R was right, in 291 only B.
- Total response time: per query, A+R was faster than B in 0.1% of queries; the median per-query difference (A+R minus B) was +2572 ms (95% CI +2549 to +2608 ms), over 994 queries.
- Found the right product first: A+R 24.4% versus C 20.2%; difference (A+R minus C) +4.2 points (95% CI +1.3 to +7.2 points), over 1000 queries. In 134 queries only A+R was right, in 92 only C.
- Total response time: per query, A+R was faster than C in 0.1% of queries; the median per-query difference (A+R minus C) was +2665 ms (95% CI +2628 to +2690 ms), over 994 queries.

## Side-by-side examples

Queries with a transport failure are left out of every bucket (they are counted in the appendix). A refused caption stays eligible: refusing is real behaviour of A. "Right" means the right product was found first (Hit@1), "wrong" means it was not. Four buckets are filled in this order: B right and A wrong, A right and B wrong, C right and A wrong, A right and C wrong. Within a bucket the queries are shuffled with a fixed seed and taken in that order, skipping any query an earlier bucket already took, until the bucket's quota is filled or the bucket is exhausted. Quotas (B right, A wrong: up to 3; A right, B wrong: up to 1; C right, A wrong: up to 3; A right, C wrong: up to 1). Nothing is picked by hand.

| Bucket | Queries in the bucket | Shown |
|---|---|---|
| B right, A wrong | 311 | 3 |
| A right, B wrong | 72 | 1 |
| C right, A wrong | 78 | 3 |
| A right, C wrong | 104 | 1 |

#### Example 1: B right, A wrong (`spin-379a5344165cd004`)

Query photo: ![query photo](assets/4c9b3960643479fb.jpg)

Caption by A: Upholstered storage bench / ottoman in a warm beige-taupe (oatmeal) textured fabric, likely linen-look or soft velvet-like polyester. Long rectangular, low-profile shape with a padded, slightly rounded-edge top that appears to be a hinged lid, and a fully wrapped box body. Distinctive feature: a single row of antique brass/bronze nailhead trim running along the top edge. Cutout arched notches at the base form short block feet. No brand name or visible text.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/2d316eab4ee0a96a.jpg)<br>First Hill Genova Fabric-Upholstery Pillow-Top Storage Ottoman Bench, Breezy Beige | ![](assets/23164637308633e7.jpg)<br>Ravenna Home Barrow Nailhead Storage Ottoman Bench, 35.5"W, Beige | ![](assets/a8d5e2a34181d713.jpg)<br>Amazon Brand – Rivet Modern Nailhead Upholstered Storage Bench, 58 Inch L, Natural (correct) |
| B | ![](assets/a8d5e2a34181d713.jpg)<br>Amazon Brand – Rivet Modern Nailhead Upholstered Storage Bench, 58 Inch L, Natural (correct) | ![](assets/6b0f163aaa1c098e.jpg)<br>Amazon Brand – Ravenna Home Tolt Upholstered Storage Ottoman Bench, 48"W, Flax | ![](assets/90923b42050f683f.jpg)<br>AmazonBasics 35.5"L Storage Bench Ottoman, Beige |
| C | ![](assets/2d316eab4ee0a96a.jpg)<br>First Hill Genova Fabric-Upholstery Pillow-Top Storage Ottoman Bench, Breezy Beige | ![](assets/23164637308633e7.jpg)<br>Ravenna Home Barrow Nailhead Storage Ottoman Bench, 35.5"W, Beige | ![](assets/90923b42050f683f.jpg)<br>AmazonBasics 35.5"L Storage Bench Ottoman, Beige |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Modern Nailhead Upholstered Storage Bench, 58 Inch L, Natural (`B075QFCZ1Z@amazon.com`) ![](assets/a8d5e2a34181d713.jpg).

#### Example 2: B right, A wrong (`spin-95b4a6d1e344d1a0`)

Query photo: ![query photo](assets/ca8a94f835b934de.jpg)

Caption by A: Mid-century modern three-seater sofa shown in side profile, upholstered in heathered taupe-grey woven textured fabric. Features a clean, boxy silhouette with square track arms, a low-profile frame, loose seat cushions, and two plump, softly angled back cushions. Supported by tapered, round dark walnut-finish wooden legs with slight splay. The arm sits slightly forward of the seat cushion edge. No brand name, logo, or visible text present. Minimalist, contemporary design suited to living rooms.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/80c995c960c726e5.jpg)<br>Amazon Brand – Rivet Cove Mid-Century Modern Tufted Sofa with Tapered Legs, 72"W, Light Grey | ![](assets/5dabbe856621ffcb.jpg)<br>Amazon Brand – Stone & Beam St. Cloud ModernArmless Straight Back Settee, 49"W, Tan | ![](assets/44a364c053d8ddab.jpg)<br>Amazon Brand – Stone & Beam St. Cloud Modern Armless Straight Back Settee, 49"W, Pebble |
| B | ![](assets/7221e8df5e61d7c7.jpg)<br>Amazon Brand – Rivet Canton Deep Mid-Century Modern Loveseat Sofa Couch, 76.7"W, Dark Grey (correct) | ![](assets/d02b741fa4dd3f51.jpg)<br>Amazon Brand – Rivet Canton Deep Mid-Century Modern Sofa Couch, 88.6"W, Dark Grey (correct) | ![](assets/0cbae09d8e58cf24.jpg)<br>Amazon Brand – Rivet Lawson Mid-Century Modern Angled Leather Loveseat Sofa Couch, 78"W, Charcoal |
| C | ![](assets/88b6c1fe99e2fb2d.jpg)<br>Amazon Brand – Rivet Rockwood Modern Sofa, Fabric, 93.3"W, Dark Gray | ![](assets/1588db2d0272551a.jpg)<br>Amazon Brand – Rivet Thomas Modern Upholstered Sofa Couch, 81.5"W, Grey | ![](assets/efc024f725d5947a.jpg)<br>Amazon Brand – Rivet Bayard Contemporary Upholstered Couch with Curved Back and Armrests, 76"W, Dark Grey |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Canton Deep Mid-Century Modern Loveseat Sofa Couch, 76.7"W, Dark Grey (`B082TC37LY@amazon.com`) ![](assets/7221e8df5e61d7c7.jpg). Its group has 3 other listing(s).

#### Example 3: B right, A wrong (`spin-c91575bb623e4717`)

Query photo: ![query photo](assets/c8dad0034bf3d2d0.jpg)

Caption by A: Modern geometric runner rug in a narrow rectangular shape, featuring a hand-tufted look with raised charcoal-black linear stripes set against a light beige and oatmeal textured ground. The stripes shift direction across angular, faceted panels that meet at diagonal seams, creating an abstract, architectural pattern with tonal depth. Appears to be made of wool or a wool blend with a dense, slightly looped pile. Suited to hallways and entryways. No brand name or text visible.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/84715d12452f609b.jpg)<br>Rivet Wool Rug, 2'6" x 8', Gray, Charcoal | ![](assets/bacedcb0460f7695.jpg)<br>Amazon Brand – Rivet Contemporary Geometric Wool Runner Hallway Rug, 2' 6" x 8', Grey, Ivory | ![](assets/e0e33c833b708464.jpg)<br>Amazon Brand – Rivet Wool Runner Rug, 2' 6" x 8', Black, White |
| B | ![](assets/c06692e938997cfc.jpg)<br>Rivet Wool Rug, 2'6" x 8', Gray, Charcoal (correct) | ![](assets/edc16f5a319c8a43.jpg)<br>Amazon Brand – Rivet Contemporary Runner Rug, 2' 10" x 7' 10", Taupe and Grey | ![](assets/6d2835eaaac8b3f9.jpg)<br>Amazon Brand – Rivet Contemporary Diamond Patterned Area Rug, 5'9" x 3'9", Grey Ivory |
| C | ![](assets/edc16f5a319c8a43.jpg)<br>Amazon Brand – Rivet Contemporary Runner Rug, 2' 10" x 7' 10", Taupe and Grey | ![](assets/750772ba9e7dc5e9.jpg)<br>Amazon Brand – Rivet Polyester Runner Rug, 2' 10" x 7' 10", Silver, Grey, White | ![](assets/bacedcb0460f7695.jpg)<br>Amazon Brand – Rivet Contemporary Geometric Wool Runner Hallway Rug, 2' 6" x 8', Grey, Ivory |

Correct product (the listing the photo was made from): Rivet Wool Rug, 2'6" x 8', Gray, Charcoal (`B07HSLFSX7@amazon.com`) ![](assets/c06692e938997cfc.jpg).

#### Example 4: A right, B wrong (`spin-35ad4a25b6b8549b`)

Query photo: ![query photo](assets/ccff4ad48ed5986d.jpg)

Caption by A: Rectangular area rug in teal-blue and ivory/cream, featuring an allover geometric medallion pattern of large dahlia-style floral blooms alternating with smaller ornate star-shaped florals in a tiled, repeating grid. Cream foliate border frames the field with a solid teal edge. Appears to be a low-pile, flat-weave style, likely machine-made synthetic (polypropylene) construction, suitable for indoor or outdoor use. Traditional-meets-contemporary design. No brand name, logo, or visible text shown.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/2fe5f46ad05d9406.jpg)<br>Ravenna Home Floral Medallion Tiled Rug, 4' x 6', Cerulean Blue with Ivory (correct) | ![](assets/b85f05cd0a47ea1d.jpg)<br>Ravenna Home Floral Medallion Tiled Rug, 2' x 4', Cerulean Blue with Ivory | ![](assets/ff7d8e866a57b468.jpg)<br>Ravenna Home Floral Medallion Tiled Rug, 2'3" x 7'3", Cerulean Blue with Ivory |
| B | ![](assets/ea748c9dc870bf9f.jpg)<br>Ravenna Home Floral Medallion Tiled Rug, 7'10" x 9'10", Cerulean Blue with Ivory | ![](assets/96e4a880174c323a.jpg)<br>Ravenna Home Floral Medallion Tiled Rug, 6' x 9', Cerulean Blue with Ivory | ![](assets/2fe5f46ad05d9406.jpg)<br>Ravenna Home Floral Medallion Tiled Rug, 4' x 6', Cerulean Blue with Ivory (correct) |
| C | ![](assets/2fe5f46ad05d9406.jpg)<br>Ravenna Home Floral Medallion Tiled Rug, 4' x 6', Cerulean Blue with Ivory (correct) | ![](assets/b85f05cd0a47ea1d.jpg)<br>Ravenna Home Floral Medallion Tiled Rug, 2' x 4', Cerulean Blue with Ivory | ![](assets/ff7d8e866a57b468.jpg)<br>Ravenna Home Floral Medallion Tiled Rug, 2'3" x 7'3", Cerulean Blue with Ivory |

Correct product (the listing the photo was made from): Ravenna Home Floral Medallion Tiled Rug, 4' x 6', Cerulean Blue with Ivory (`B07QHL4LQ2@amazon.com`) ![](assets/2fe5f46ad05d9406.jpg).

#### Example 5: C right, A wrong (`spin-57643f6fadb8018d`)

Query photo: ![query photo](assets/06e6d4838d8147fb.jpg)

Caption by A: Round wall mirror shown from the back, with a thick, deep-profile circular frame in antique gold or brass leaf finish. The metal frame has a brushed, mottled, slightly distressed texture and a rolled edge. The rear panel is flat with two small metal hanging cleats at the top for wall mounting and a small bracket near the bottom edge. No brand name, logo, or text is visible. Suited to contemporary or Art Deco-style decor as an entryway, bathroom, or living room accent mirror.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/6ce787fb863e17a4.jpg)<br>Amazon Brand – Stone & Beam Round Distressed Metal Mirror, 36"H, Tin and Gold Finish | ![](assets/99b4b089f533834b.jpg)<br>Amazon Brand - Rivet Modern Round Hanging Mirror with Shelf, 18" Diameter, Gold (correct) | ![](assets/024f22f787b6ace1.jpg)<br>Amazon Brand - Rivet Modern Round Cutout Hanging Mirror, 22.25" Diameter, Gold |
| B | ![](assets/99b4b089f533834b.jpg)<br>Amazon Brand - Rivet Modern Round Hanging Mirror with Shelf, 18" Diameter, Gold (correct) | ![](assets/bfcb925dff926980.jpg)<br>Amazon Brand – Rivet Modern Geometric Framed Hanging Mirror, 23.75"H, Brass | ![](assets/024f22f787b6ace1.jpg)<br>Amazon Brand - Rivet Modern Round Cutout Hanging Mirror, 22.25" Diameter, Gold |
| C | ![](assets/99b4b089f533834b.jpg)<br>Amazon Brand - Rivet Modern Round Hanging Mirror with Shelf, 18" Diameter, Gold (correct) | ![](assets/024f22f787b6ace1.jpg)<br>Amazon Brand - Rivet Modern Round Cutout Hanging Mirror, 22.25" Diameter, Gold | ![](assets/54cb78a1b4d012e5.jpg)<br>Amazon Brand – Rivet Modern Round Iron Circle Metal Hanging Wall Mirror, 27.75" Diameter, Gold Finish |

Correct product (the listing the photo was made from): Amazon Brand - Rivet Modern Round Hanging Mirror with Shelf, 18" Diameter, Gold (`B084HTZ2C6@amazon.com`) ![](assets/99b4b089f533834b.jpg).

#### Example 6: C right, A wrong (`spin-04c431cfda96bd14`)

Query photo: ![query photo](assets/80c54d2aef491a14.jpg)

Caption by A: Outdoor chaise lounge cushion with a reclined, angled profile, featuring a long seat section, a mid-back panel, and a separate headrest section. Black-and-white (charcoal and white) pattern with intricate mandala or medallion motifs, plus a floral-lace style design on the top surface and bolder circular medallion trim on the boxed side edges. Likely weather-resistant polyester or acrylic fabric with foam fill. Features sewn fabric ties at the back corners for securing to the frame. No brand or text visible.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/68e46bdffd8d8ec8.jpg)<br>Strathwood Falkner Chaise Lounge Chair | ![](assets/321864afae031c7f.jpg)<br>Strathwood St. Thomas Cast Aluminum Chaise Lounge Cushion, Solid Black | ![](assets/e34de6b25bd8d770.jpg)<br>Amazon Basics Outdoor Lounger Patio Cushion - Black Floral (correct) |
| B | ![](assets/ceb18c3959878aab.jpg)<br>Strathwood St. Croix Chaise Lounge Cushion, Sebastian Domino | ![](assets/e34de6b25bd8d770.jpg)<br>Amazon Basics Outdoor Lounger Patio Cushion - Black Floral (correct) | ![](assets/95361d3be69e9992.jpg)<br>Amazon Basics Tufted Outdoor Lounger Patio Cushion - Black Floral |
| C | ![](assets/e34de6b25bd8d770.jpg)<br>Amazon Basics Outdoor Lounger Patio Cushion - Black Floral (correct) | ![](assets/8f2b6085cb5ee44d.jpg)<br>Amazon Basics Outdoor Lounger Patio Cushion - Black Geo | ![](assets/321864afae031c7f.jpg)<br>Strathwood St. Thomas Cast Aluminum Chaise Lounge Cushion, Solid Black |

Correct product (the listing the photo was made from): Amazon Basics Outdoor Lounger Patio Cushion - Black Floral (`B07JQX8SD3@amazon.com`) ![](assets/e34de6b25bd8d770.jpg).

#### Example 7: C right, A wrong (`spin-45e740487564c0a7`)

Query photo: ![query photo](assets/d66ec1d394033e81.jpg)

Caption by A: Gallery-wrapped canvas wall art featuring a single ranunculus or peony bloom on a solid matte black background. The flower is rendered in silvery white and gray tones with metallic gold-leaf accents on the lower petals, center, and stem, creating a textured, weathered look. Rectangular portrait orientation with black-painted stretched edges, approximately 1.5 inches deep, ready to hang. Modern glam, botanical style. No visible brand, signature, or text.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/1cbe2543e277e9e0.jpg)<br>Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 13" x 15" | ![](assets/ecbc31a03f31d4d3.jpg)<br>Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 18" x 22" | ![](assets/cca92f7cb55c4e5a.jpg)<br>Amazon Brand – Rivet Side View Black, White and Gold Floral Canvas Print Wall Art Decor, 16" x 16" (correct) |
| B | ![](assets/cca92f7cb55c4e5a.jpg)<br>Amazon Brand – Rivet Side View Black, White and Gold Floral Canvas Print Wall Art Decor, 24" x 24" (correct) | ![](assets/cca92f7cb55c4e5a.jpg)<br>Amazon Brand – Rivet Side View Black, White and Gold Floral Canvas Print Wall Art Decor, 16" x 16" (correct) | ![](assets/cca92f7cb55c4e5a.jpg)<br>Side View Black, White and Gold Floral Canvas Print, 16" x 16" (correct) |
| C | ![](assets/cca92f7cb55c4e5a.jpg)<br>Amazon Brand – Rivet Side View Black, White and Gold Floral Canvas Print Wall Art Decor, 16" x 16" (correct) | ![](assets/cca92f7cb55c4e5a.jpg)<br>Amazon Brand – Rivet Side View Black, White and Gold Floral Canvas Print Wall Art Decor, 24" x 24" (correct) | ![](assets/24e0e4e545745bea.jpg)<br>Amazon Brand – Rivet Aerial View Black, White and Gold Floral Canvas Print Wall Art, 16" x 16" |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Side View Black, White and Gold Floral Canvas Print Wall Art Decor, 24" x 24" (`B073P1BVBS@amazon.com`) ![](assets/cca92f7cb55c4e5a.jpg). Its group has 2 other listing(s).

#### Example 8: A right, C wrong (`spin-5f6b50b9ec0c5f14`)

Query photo: ![query photo](assets/780e1978c1ae7d0c.jpg)

Caption by A: Armless slipper accent chair with a chevron zigzag pattern in dark espresso brown and white. Upholstered in a woven fabric, likely cotton or linen-blend, covering a wide, cushioned seat and a gently curved, low-profile back with slightly flared edges. Supported by four tapered, splayed wooden legs in a black/dark espresso finish. Contemporary mid-century modern styling, suitable for living rooms, bedrooms, or entryways. No brand name, logo, or visible text is shown.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/eb6cc241501b9b18.jpg)<br>Red Hook Martina Contemporary Upholstered Armless Accent Chair - Grey Chevron (correct) | ![](assets/44f12bff7c7df82f.jpg)<br>Pinzon Flared Arm and Back Accent Chair, Toffee Microfiber | ![](assets/aedba0fa2a2a29f0.jpg)<br>Pinzon Flared Arm and Back Accent Chair, Camel Microfiber |
| B | ![](assets/eb6cc241501b9b18.jpg)<br>Red Hook Martina Contemporary Upholstered Armless Accent Chair - Grey Chevron (correct) | ![](assets/c06954c6aaa844ed.jpg)<br>Amazon Brand – Ravenna Home Kaiden Patterned Accent Chair, 33"W, Herringbone | ![](assets/5eb48eca9ef7472d.jpg)<br>Amazon Brand – Ravenna Home Kaiden Patterned Accent Chair, 33"W |
| C | ![](assets/d377b3124a4dfb7a.jpg)<br>Amazon Brand – Rivet Edgemont Contemporary Office Desk Swivel Chair, 24"H, Zebra Chevron | ![](assets/eb6cc241501b9b18.jpg)<br>Red Hook Martina Contemporary Upholstered Armless Accent Chair - Grey Chevron (correct) | ![](assets/c06954c6aaa844ed.jpg)<br>Amazon Brand – Ravenna Home Kaiden Patterned Accent Chair, 33"W, Herringbone |

Correct product (the listing the photo was made from): Red Hook Martina Contemporary Upholstered Armless Accent Chair - Grey Chevron (`B07D4F6ZKH@amazon.com`) ![](assets/eb6cc241501b9b18.jpg).

## How each system maps onto a typical stack

The search engine (Elasticsearch 9.5.x or 8.19.x behind Liferay) only stores vectors and runs the nearest-neighbour search; the application calls every model (VLM, embedding, rerank) itself.

- **A:** the application captions the photo with the VLM and embeds the caption; one vector field holds the product documents' text embeddings.
- **A+R:** as A, plus the application reranks A's top 100 with the reranker.
- **C:** the same text vector field as A; the application embeds the query photo with the multimodal model and searches the existing text vectors.
- **B:** as C, plus a second vector field holding the embedded catalog images.

## What this does not show

The test photos are studio photos of the products on a turntable, not photos taken by customers: evenly lit, sharp, without clutter, and close in style to the catalog images, but taken from a side angle (45 to 135 degrees from the start of the turntable sequence); which side of the product that shows is not documented. The similar style probably flatters searching the catalog photos (B), the unusual angle may work against it.

The catalog is one public catalog of household products; its text is richer than many real parts catalogs; one embedding model serves all systems; and response times depend on the host, the region and the provider's load on the day. Small differences may be undetectable with this many queries. The full list is in the appendix.

# Technical appendix

Query set: spin; gallery: full; 1000 queries.

## A1. Metrics per system

| System | Hit@1 | Hit@5 | Hit@10 | MRR@100 | Hit@100 |
|---|---|---|---|---|---|
| A | 22.8% (20.2–25.4%) | 47.8% (44.6–50.9%) | 58.2% (55.1–61.3%) | 0.345 (0.321–0.369) | 81.9% (79.5–84.3%) |
| A+R | 24.4% (21.7–27.1%) | 49.3% (46.2–52.4%) | 59.4% (56.3–62.6%) | 0.360 (0.335–0.385) | 81.8% (79.4–84.2%) |
| B | 46.7% (43.6–49.7%) | 75.7% (73.0–78.3%) | 81.1% (78.7–83.5%) | 0.593 (0.568–0.618) | 90.3% (88.4–92.1%) |
| C | 20.2% (17.7–22.7%) | 43.9% (40.8–47.0%) | 53.0% (49.9–56.1%) | 0.309 (0.286–0.332) | 80.3% (77.8–82.7%) |
| a+r-fast | 23.6% (20.9–26.3%) | 46.2% (43.1–49.3%) | 55.5% (52.4–58.6%) | 0.344 (0.319–0.369) | 81.8% (79.4–84.2%) |

Hit@10 was added after the runs and is exploratory: it belongs to no pre-registered family, so its contrasts show effects and confidence intervals only, on every run.

A's Hit@100 is the ceiling of reranking: A+R reorders A's 100 candidates and cannot find a product A's list lacks. A Hit@100 81.9% (79.5–84.3%); A+R Hit@1 24.4% (21.7–27.1%), Hit@5 49.3% (46.2–52.4%).

## A2. Paired differences

**Exploratory contrasts**

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 46.7% | 22.8% | +23.9 points (95% CI +20.4 to +27.4 points) | 1000 | 311 / 72 |
| B vs A | hit@5 | 75.7% | 47.8% | +27.9 points (95% CI +24.6 to +31.2 points) | 1000 | 325 / 46 |
| B vs A | hit@10 | 81.1% | 58.2% | +22.9 points (95% CI +19.6 to +26.1 points) | 1000 | 278 / 49 |
| B vs A | mrr@100 | 0.593 | 0.345 | +0.248 (95% CI +0.219 to +0.276) | 1000 | n/a |
| C vs A | hit@1 | 20.2% | 22.8% | -2.6 points (95% CI -5.3 to +0.0 points) | 1000 | 78 / 104 |
| C vs A | hit@5 | 43.9% | 47.8% | -3.9 points (95% CI -6.7 to -1.1 points) | 1000 | 83 / 122 |
| C vs A | hit@10 | 53.0% | 58.2% | -5.2 points (95% CI -7.8 to -2.6 points) | 1000 | 65 / 117 |
| C vs A | mrr@100 | 0.309 | 0.345 | -0.036 (95% CI -0.057 to -0.016) | 1000 | n/a |
| C vs B | hit@1 | 20.2% | 46.7% | -26.5 points (95% CI -29.9 to -23.1 points) | 1000 | 58 / 323 |
| C vs B | hit@5 | 43.9% | 75.7% | -31.8 points (95% CI -35.1 to -28.5 points) | 1000 | 37 / 355 |
| C vs B | hit@10 | 53.0% | 81.1% | -28.1 points (95% CI -31.2 to -24.9 points) | 1000 | 30 / 311 |
| C vs B | mrr@100 | 0.309 | 0.593 | -0.284 (95% CI -0.311 to -0.257) | 1000 | n/a |
| A+R vs A | hit@1 | 24.4% | 22.8% | +1.6 points (95% CI -0.8 to +4.1 points) | 1000 | 88 / 72 |
| A+R vs A | hit@5 | 49.3% | 47.8% | +1.5 points (95% CI -1.0 to +4.0 points) | 1000 | 89 / 74 |
| A+R vs A | hit@10 | 59.4% | 58.2% | +1.2 points (95% CI -1.2 to +3.6 points) | 1000 | 81 / 69 |
| A+R vs A | mrr@100 | 0.360 | 0.345 | +0.015 (95% CI -0.003 to +0.033) | 1000 | n/a |
| A+R vs B | hit@1 | 24.4% | 46.7% | -22.3 points (95% CI -25.7 to -18.9 points) | 1000 | 68 / 291 |
| A+R vs B | hit@5 | 49.3% | 75.7% | -26.4 points (95% CI -30.0 to -23.0 points) | 1000 | 60 / 324 |
| A+R vs B | hit@10 | 59.4% | 81.1% | -21.7 points (95% CI -24.9 to -18.5 points) | 1000 | 49 / 266 |
| A+R vs B | mrr@100 | 0.360 | 0.593 | -0.233 (95% CI -0.261 to -0.205) | 1000 | n/a |
| A+R vs C | hit@1 | 24.4% | 20.2% | +4.2 points (95% CI +1.3 to +7.2 points) | 1000 | 134 / 92 |
| A+R vs C | hit@5 | 49.3% | 43.9% | +5.4 points (95% CI +2.2 to +8.6 points) | 1000 | 166 / 112 |
| A+R vs C | hit@10 | 59.4% | 53.0% | +6.4 points (95% CI +3.3 to +9.6 points) | 1000 | 162 / 98 |
| A+R vs C | mrr@100 | 0.360 | 0.309 | +0.051 (95% CI +0.027 to +0.075) | 1000 | n/a |
| a+r-fast vs A+R | hit@1 | 23.6% | 24.4% | -0.8 points (95% CI -3.0 to +1.4 points) | 1000 | 59 / 67 |
| a+r-fast vs A+R | hit@5 | 46.2% | 49.3% | -3.1 points (95% CI -5.0 to -1.1 points) | 1000 | 34 / 65 |
| a+r-fast vs A+R | hit@10 | 55.5% | 59.4% | -3.9 points (95% CI -5.7 to -2.1 points) | 1000 | 25 / 64 |
| a+r-fast vs A+R | mrr@100 | 0.344 | 0.360 | -0.016 (95% CI -0.031 to -0.001) | 1000 | n/a |
| a+r-fast vs A | hit@1 | 23.6% | 22.8% | +0.8 points (95% CI -1.7 to +3.3 points) | 1000 | 85 / 77 |
| a+r-fast vs A | hit@5 | 46.2% | 47.8% | -1.6 points (95% CI -4.1 to +0.9 points) | 1000 | 75 / 91 |
| a+r-fast vs A | hit@10 | 55.5% | 58.2% | -2.7 points (95% CI -5.2 to -0.2 points) | 1000 | 73 / 100 |
| a+r-fast vs A | mrr@100 | 0.344 | 0.345 | -0.001 (95% CI -0.019 to +0.018) | 1000 | n/a |
| B vs A | total_ms | 425 ms | 2535 ms | -2100 ms (95% CI -2125 to -2076 ms) | 996 | 99.7% B faster |
| C vs A | total_ms | 342 ms | 2535 ms | -2181 ms (95% CI -2216 to -2158 ms) | 996 | 99.7% C faster |
| C vs B | search_ms | 25 ms | 110 ms | -80 ms (95% CI -88 to -76 ms) | 998 | 100% C faster |
| A+R vs A | total_ms | 3007 ms | 2535 ms | +463 ms (95% CI +460 to +466 ms) | 994 | 0% A+R faster |
| A+R vs B | total_ms | 3007 ms | 425 ms | +2572 ms (95% CI +2549 to +2608 ms) | 994 | 0.1% A+R faster |
| A+R vs C | total_ms | 3007 ms | 342 ms | +2665 ms (95% CI +2628 to +2690 ms) | 994 | 0.1% A+R faster |
| a+r-fast vs A+R | total_ms | 2945 ms | 3005 ms | -66 ms (95% CI -72 to -63 ms) | 993 | 88.8% a+r-fast faster |
| a+r-fast vs A | total_ms | 2950 ms | 2534 ms | +400 ms (95% CI +397 to +403 ms) | 995 | 0% a+r-fast faster |

The `search_ms` contrast (C vs B) compares local index scan time only; the shared query-image embedding is not involved.

## A3. Pre-registered tests

This run is not confirmatory, so it has no pre-registered tests and no p-value is shown.

## A4. Latency

| System | Stage | Latency-eligible queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|---|
| A | total | 996 | 2535 ms (2512–2564) | 3254 ms (3150–3346) (approximate) |
| A | caption |  | 2306 ms (2278–2329) | 2999 ms (2906–3098) (approximate) |
| A | embed |  | 183 ms (183–184) | 212 ms (210–214) (approximate) |
| A | search |  | 43 ms (41–46) | 61 ms (60–61) (approximate) |
| A+R | total | 994 | 3007 ms (2985–3044) | 3714 ms (3636–3822) (approximate) |
| A+R | caption |  | 2307 ms (2278–2330) | 3000 ms (2906–3098) (approximate) |
| A+R | embed |  | 183 ms (183–184) | 212 ms (210–214) (approximate) |
| A+R | search |  | 43 ms (41–46) | 61 ms (60–61) (approximate) |
| A+R | rerank |  | 463 ms (460–466) | 566 ms (560–571) (approximate) |
| B | total | 998 | 425 ms (421–429) | 569 ms (546–589) (approximate) |
| B | embed |  | 311 ms (306–313) | 442 ms (430–468) (approximate) |
| B | search |  | 110 ms (109–111) | 142 ms (140–142) (approximate) |
| C | total | 998 | 342 ms (338–347) | 481 ms (466–497) (approximate) |
| C | embed |  | 311 ms (306–313) | 442 ms (430–468) (approximate) |
| C | search |  | 25 ms (23–29) | 57 ms (56–57) (approximate) |
| a+r-fast | total | 995 | 2950 ms (2917–2979) | 3681 ms (3588–3770) (approximate) |
| a+r-fast | caption |  | 2305 ms (2278–2329) | 2999 ms (2906–3098) (approximate) |
| a+r-fast | embed |  | 183 ms (183–184) | 212 ms (210–214) (approximate) |
| a+r-fast | search |  | 43 ms (41–46) | 61 ms (60–61) (approximate) |
| a+r-fast | rerank |  | 400 ms (397–403) | 499 ms (489–520) (approximate) |

An interval marked approximate is a percentile bootstrap interval for a tail quantile, which is unstable on skewed API latencies, so no conclusion rests on a p95 interval alone.

![Latency ECDF](plots/latency_ecdf.png) ([SVG](plots/latency_ecdf.svg))

**Connection reuse**

| System | Share of fresh connections | Stale reconnects |
|---|---|---|
| A | 0.2% | 0 |
| A+R | 0.2% | 0 |
| B | 0.0% | 0 |
| C | 0.0% | 0 |
| a+r-fast | 0.1% | 0 |

## A5. Cost

The breakdown prices each component (usage times the listed price) per 1,000 queries; the mean usage per completed query is in the second table.

| System | Cost per 1,000 queries (95% CI) | Breakdown | Completed queries |
|---|---|---|---|
| A | $3.038 ($3.020–$3.054) | embed $0.012, vlm_input $1.318, vlm_output $1.708 | 998 |
| A+R | $4.275 ($4.257–$4.293) | embed $0.012, rerank $1.237, vlm_input $1.318, vlm_output $1.708 | 997 |
| B | $0.163 ($0.160–$0.165) | embed $0.163 | 998 |
| C | $0.163 ($0.160–$0.165) | embed $0.163 | 998 |
| a+r-fast | $3.594 ($3.576–$3.611) | embed $0.012, rerank $0.556, vlm_input $1.318, vlm_output $1.708 | 997 |

![Cost per 1,000](plots/cost_per_1000.png) ([SVG](plots/cost_per_1000.svg))

**Mean usage per completed query** (tokens and billed units, by `per_query` column)

| System | Column | Mean |
|---|---|---|
| A | a_embed_tokens | 96.5 |
| A | a_vlm_input_tokens | 658.8 |
| A | a_vlm_output_tokens | 170.8 |
| A+R | a_embed_tokens | 96.5 |
| A+R | a_vlm_input_tokens | 658.9 |
| A+R | a_vlm_output_tokens | 170.8 |
| A+R | r_billed | 24738.7 |

**Cost differences** (mean paired difference of per-query cost per 1,000; no test)

| Contrast | First system | Second system | Difference (95% CI) | Queries |
|---|---|---|---|---|
| B vs A | $0.163 | $3.038 | -2.875 USD (-2.890 to -2.860) | 998 |
| C vs A | $0.163 | $3.038 | -2.875 USD (-2.890 to -2.860) | 998 |
| C vs B | $0.163 | $0.163 | +0.000 USD (+0.000 to +0.000) | 998 |
| A+R vs A | $4.275 | $3.038 | +1.237 USD (+1.231 to +1.243) | 997 |
| A+R vs B | $4.275 | $0.163 | +4.112 USD (+4.096 to +4.128) | 997 |
| A+R vs C | $4.275 | $0.163 | +4.112 USD (+4.096 to +4.128) | 997 |
| a+r-fast vs A+R | $3.594 | $4.275 | -0.681 USD (-0.684 to -0.678) | 997 |
| a+r-fast vs A | $3.594 | $3.038 | +0.556 USD (+0.553 to +0.559) | 997 |

**Actual spend of this run:** $5.071 in total (measured $4.981, warmup $0.090); local GPU seconds 0.0.

**One-time indexing cost** (paid: what this build was billed; from scratch: what it would cost without any cache hit)

| Index | Paid tokens | Paid calls | Paid cost | From-scratch tokens | From-scratch cost | Wall seconds | Rows | Duplicate rows |
|---|---|---|---|---|---|---|---|---|
| image | 15832073 | 3442 | $6.333 | 18022557 | $7.209 | 55635.3 | 583194 | 253026 |
| text | 14366660 | 1266 | $1.724 | 15391662 | $1.847 | 4057.2 | 122573 | 1239 |

The build of `image`, `text` had cache hits: its paid cost is lower than the from-scratch cost, which is what the build would cost without any cache hit.

## A6. Results for variants

Variants run: a+r-fast. They appear in the tables above under their IDs; all their contrasts are exploratory.

Related runs, each with its own analysis and report; none of their figures are used here:

- [20261215T150512Z](../../20261215T150512Z/report/report.md)

## A7. Errors, retries and refusals

| System | Failures | Refusals | Retries | Excluded from latency: failure | refusal | cache hit | retry |
|---|---|---|---|---|---|---|---|
| A | 2 | 0 | 9 | 2 | 0 | 0 | 2 |
| A+R | 3 | 0 | 14 | 3 | 0 | 0 | 3 |
| B | 2 | 0 | 6 | 2 | 0 | 0 | 0 |
| C | 2 | 0 | 6 | 2 | 0 | 0 | 0 |
| a+r-fast | 3 | 0 | 13 | 3 | 0 | 0 | 2 |

**Excluded and refused queries** (the IDs behind the counts above)

| System | Reason | Query IDs |
|---|---|---|
| A | transport failure in the system's chain (scored as a miss) | `spin-7aec474ebe5f8818`, `spin-f65803c30573cb41` |
| A | caption refused (scored as a miss; stays in the examples) | none |
| A+R | transport failure in the system's chain (scored as a miss) | `spin-7aec474ebe5f8818`, `spin-9c6a333f8bd144fb`, `spin-f65803c30573cb41` |
| A+R | caption refused (scored as a miss; stays in the examples) | none |
| B | transport failure in the system's chain (scored as a miss) | `spin-7aec474ebe5f8818`, `spin-f65803c30573cb41` |
| C | transport failure in the system's chain (scored as a miss) | `spin-7aec474ebe5f8818`, `spin-f65803c30573cb41` |
| a+r-fast | transport failure in the system's chain (scored as a miss) | `spin-7aec474ebe5f8818`, `spin-9c6a333f8bd144fb`, `spin-f65803c30573cb41` |
| a+r-fast | caption refused (scored as a miss; stays in the examples) | none |

**Sensitivity: accuracy without the queries that had a transport failure** (997 queries kept; refusals stay in). Effects and CIs only.

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 46.7% | 22.8% | +24.0 points (95% CI +20.5 to +27.6 points) | 997 | n/a |
| B vs A | hit@5 | 75.8% | 47.8% | +28.0 points (95% CI +24.7 to +31.4 points) | 997 | n/a |
| B vs A | hit@10 | 81.2% | 58.3% | +23.0 points (95% CI +19.8 to +26.2 points) | 997 | n/a |
| B vs A | mrr@100 | 0.594 | 0.345 | +0.249 (95% CI +0.220 to +0.277) | 997 | n/a |
| C vs A | hit@1 | 20.2% | 22.8% | -2.6 points (95% CI -5.3 to +0.0 points) | 997 | n/a |
| C vs A | hit@5 | 43.9% | 47.8% | -3.9 points (95% CI -6.7 to -1.1 points) | 997 | n/a |
| C vs A | hit@10 | 53.1% | 58.3% | -5.2 points (95% CI -7.9 to -2.5 points) | 997 | n/a |
| C vs A | mrr@100 | 0.309 | 0.345 | -0.036 (95% CI -0.057 to -0.015) | 997 | n/a |
| C vs B | hit@1 | 20.2% | 46.7% | -26.6 points (95% CI -30.1 to -23.2 points) | 997 | n/a |
| C vs B | hit@5 | 43.9% | 75.8% | -31.9 points (95% CI -35.3 to -28.5 points) | 997 | n/a |
| C vs B | hit@10 | 53.1% | 81.2% | -28.2 points (95% CI -31.4 to -25.0 points) | 997 | n/a |
| C vs B | mrr@100 | 0.309 | 0.594 | -0.285 (95% CI -0.312 to -0.257) | 997 | n/a |
| A+R vs A | hit@1 | 24.5% | 22.8% | +1.7 points (95% CI -0.7 to +4.2 points) | 997 | n/a |
| A+R vs A | hit@5 | 49.4% | 47.8% | +1.6 points (95% CI -0.8 to +4.1 points) | 997 | n/a |
| A+R vs A | hit@10 | 59.6% | 58.3% | +1.3 points (95% CI -1.1 to +3.7 points) | 997 | n/a |
| A+R vs A | mrr@100 | 0.361 | 0.345 | +0.016 (95% CI -0.002 to +0.034) | 997 | n/a |
| A+R vs B | hit@1 | 24.5% | 46.7% | -22.3 points (95% CI -25.7 to -18.8 points) | 997 | n/a |
| A+R vs B | hit@5 | 49.4% | 75.8% | -26.4 points (95% CI -29.8 to -22.9 points) | 997 | n/a |
| A+R vs B | hit@10 | 59.6% | 81.2% | -21.7 points (95% CI -25.0 to -18.5 points) | 997 | n/a |
| A+R vs B | mrr@100 | 0.361 | 0.594 | -0.233 (95% CI -0.261 to -0.204) | 997 | n/a |
| A+R vs C | hit@1 | 24.5% | 20.2% | +4.3 points (95% CI +1.4 to +7.2 points) | 997 | n/a |
| A+R vs C | hit@5 | 49.4% | 43.9% | +5.5 points (95% CI +2.3 to +8.7 points) | 997 | n/a |
| A+R vs C | hit@10 | 59.6% | 53.1% | +6.5 points (95% CI +3.3 to +9.7 points) | 997 | n/a |
| A+R vs C | mrr@100 | 0.361 | 0.309 | +0.052 (95% CI +0.028 to +0.077) | 997 | n/a |
| a+r-fast vs A+R | hit@1 | 23.7% | 24.5% | -0.8 points (95% CI -3.1 to +1.4 points) | 997 | n/a |
| a+r-fast vs A+R | hit@5 | 46.3% | 49.4% | -3.1 points (95% CI -5.0 to -1.2 points) | 997 | n/a |
| a+r-fast vs A+R | hit@10 | 55.7% | 59.6% | -3.9 points (95% CI -5.7 to -2.1 points) | 997 | n/a |
| a+r-fast vs A+R | mrr@100 | 0.345 | 0.361 | -0.016 (95% CI -0.031 to -0.001) | 997 | n/a |
| a+r-fast vs A | hit@1 | 23.7% | 22.8% | +0.9 points (95% CI -1.6 to +3.4 points) | 997 | n/a |
| a+r-fast vs A | hit@5 | 46.3% | 47.8% | -1.5 points (95% CI -4.0 to +1.1 points) | 997 | n/a |
| a+r-fast vs A | hit@10 | 55.7% | 58.3% | -2.6 points (95% CI -5.1 to +0.0 points) | 997 | n/a |
| a+r-fast vs A | mrr@100 | 0.345 | 0.345 | +0.000 (95% CI -0.018 to +0.019) | 997 | n/a |

**Sensitivity: latency with retried queries included.** Effects and CIs only.

| System | Queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|
| A | 998 | 2537 ms (2513–2566) | 3258 ms (3151–3366) (approximate) |
| A+R | 997 | 3009 ms (2986–3046) | 3737 ms (3651–3844) (approximate) |
| B | 998 | 425 ms (421–429) | 569 ms (546–589) (approximate) |
| C | 998 | 342 ms (338–347) | 481 ms (466–497) (approximate) |
| a+r-fast | 997 | 2951 ms (2918–2981) | 3689 ms (3597–3775) (approximate) |

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | total_ms_incl_retries | 425 ms | 2537 ms | -2101 ms (95% CI -2125 to -2077 ms) | 998 | 99.7% B faster |
| C vs A | total_ms_incl_retries | 342 ms | 2537 ms | -2182 ms (95% CI -2217 to -2158 ms) | 998 | 99.7% C faster |
| A+R vs A | total_ms_incl_retries | 3009 ms | 2536 ms | +463 ms (95% CI +460 to +466 ms) | 997 | 0% A+R faster |
| A+R vs B | total_ms_incl_retries | 3009 ms | 425 ms | +2574 ms (95% CI +2550 to +2609 ms) | 997 | 0.1% A+R faster |
| A+R vs C | total_ms_incl_retries | 3009 ms | 342 ms | +2668 ms (95% CI +2633 to +2691 ms) | 997 | 0.1% A+R faster |
| a+r-fast vs A+R | total_ms_incl_retries | 2951 ms | 3009 ms | -66 ms (95% CI -72 to -63 ms) | 997 | 88.7% a+r-fast faster |
| a+r-fast vs A | total_ms_incl_retries | 2951 ms | 2536 ms | +400 ms (95% CI +397 to +403 ms) | 997 | 0% a+r-fast faster |

## A8. Sample size

1000 usable query groups, alpha 0.025, 80% power. Minimum detectable Hit@1 difference by assumed discordance rate:

| Discordance rate | Minimum detectable difference |
|---|---|
| 10% | 3.5 points |
| 20% | 4.5 points |
| 30% | 5.5 points |

**Observed discordance** (Hit@1)

| Contrast | Discordance rate | Only first right | Only second right |
|---|---|---|---|
| B vs A | 38.3% | 311 | 72 |
| C vs A | 18.2% | 78 | 104 |

## A9. Hit@1 by product type

Hit@1 for the 10 most frequent product types among the run's queries; exploratory, CIs only.

| Product type | Queries | A | B | C |
|---|---|---|---|---|
| RUG | 234 | 11.1% (7.3–15.4%) | 35.9% (29.9–42.3%) | 10.3% (6.4–14.1%) |
| WALL\_ART | 154 | 20.1% (14.3–26.6%) | 27.3% (20.1–34.4%) | 20.8% (14.9–27.3%) |
| CHAIR | 71 | 25.4% (15.5–35.2%) | 56.3% (45.1–67.6%) | 23.9% (14.1–33.8%) |
| PILLOW | 67 | 32.8% (22.4–44.8%) | 64.2% (52.2–74.7%) | 25.4% (14.9–35.8%) |
| TABLE | 57 | 24.6% (14.0–35.1%) | 50.9% (38.6–63.2%) | 12.3% (5.3–21.1%) |
| HOME\_MIRROR | 38 | 15.8% (5.3–28.9%) | 23.7% (10.5–39.5%) | 18.4% (7.9–31.6%) |
| SOFA | 37 | 18.9% (8.1–32.4%) | 40.5% (24.3–56.8%) | 16.2% (5.4–29.7%) |
| LIGHT\_FIXTURE | 33 | 15.2% (3.0–27.3%) | 69.7% (54.5–84.8%) | 12.1% (3.0–24.2%) |
| HOME\_FURNITURE\_AND\_DECOR | 32 | 28.1% (12.5–43.8%) | 59.4% (43.8–75.0%) | 18.8% (6.2–34.4%) |
| HEADBOARD | 30 | 3.3% (0.0–10.0%) | 16.7% (3.3–30.0%) | 0.0% (0.0–0.0%) |

## A10. Caption variability

No caption variability run was given.

## A11. Manifest

- **embedding\_dimension:** `2048`
- **faiss\_threads:** `1`
- **git\_commit:** `"82eaa8d8e17863ff3dc15fbb950710f047fb280f"`
- **gpu:** `null`
- **host:** `{"cpu_count": 10, "machine": "arm64", "platform": "macOS-15.4.1-arm64-arm-64bit-Mach-O"}`
- **indexes:** `["text-full-embed-v5.0-pro-f42dda98", "image-full-small-embed-v5.0-pro-bf1828c4"]`
- **library\_versions:** `{"faiss": "1.16.1", "numpy": "2.5.5", "python": "3.13.12"}`
- **models:** `{"a+r-fast": {"model_id": "rerank-v5.0-fast", "provider": "cohere"}, "embed": {"model_id": "embed-v5.0-pro", "provider": "cohere"}, "rerank": {"model_id": "rerank-v5.0-pro", "provider": "cohere"}, "vlm": {"extra_params": {"thinking": {"type": "between_tools"}}, "max_tokens": 300, "model_id": "claude-sonnet-5-5", "provider": "anthropic", "temperature": null}}`
- **prices:** `{"currency": "USD", "looked_up": {"claude-opus-5-5": "2026-12-15", "claude-sonnet-5-5": "2026-12-14", "embed-v5.0-pro": "2026-12-14", "rerank-v5.0-fast": "2026-12-14", "rerank-v5.0-pro": "2026-12-14"}}`
- **prompt:** `{"file": "prompts/caption_v1.txt", "sha256": "aa2c6a53ed0d1c5be820960cb50ac776cf1b1e32fa502730a7ad2bb3f663d26d"}`
- **rerank\_billing\_unit:** `"tokens"`
- **resolved\_models:** `{}`
- **run\_mode:** `"measured"`
- **seed:** `20261212`
- **sessions:** `[{"ended_at": "2026-12-15T18:21:07Z", "session": 0, "started_at": "2026-12-15T16:44:18Z"}]`
- **variants:** `["a+r-fast"]`

## A12. Limitations

- **Domain:** ABO is household products, not industrial parts. Real parts catalogs have more near-duplicates (sizes, thread pitches) that a caption cannot tell apart, so A's accuracy here is likely optimistic for parts.
- **Contamination:** Amazon listings are probably in VLM training data, which may favour A. Treat A's results as an upper bound.
- **Query photos:** The test photos are studio photos of the products on a turntable, not photos taken by customers: evenly lit, sharp, without clutter, and close in style to the catalog images, but taken from a side angle (45 to 135 degrees from the start of the turntable sequence); which side of the product that shows is not documented. The similar style probably flatters searching the catalog photos (B), the unusual angle may work against it.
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
