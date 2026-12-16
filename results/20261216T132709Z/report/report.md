# Report: run 20261216T132709Z

**Not confirmatory.** Only the one pre-registered run (the first measured MVR run on the full gallery at small resolution, and its direct replays) is confirmatory; here every difference is shown as an effect with its confidence interval and carries no verdict.

## What was compared

A customer sends a photo of a product and the shop must find that product in its catalog. This report compares four ways of doing it on 999 test photos, photos that customers posted with their reviews, searched against the whole catalog: Describe the photo, then search the text (A), A plus reranking (A+R), Search the catalog photos (B), Match the photo to the catalog text (C). It measures how often each finds the right product, how fast it answers and what it costs.

## Results

|  | Describe the photo, then search the text (A) | A plus reranking (A+R) | Search the catalog photos (B) | Match the photo to the catalog text (C) |
|---|---|---|---|---|
| Found the right product first | 28% (26–31%) | 31% (28–34%) | 28% (26–31%) | 21% (18–23%) |
| Found it in the first five | 53% (50–56%) | 56% (53–60%) | 50% (47–53%) | 42% (39–45%) |
| Found it in the first ten | 61% (58–64%) | 65% (62–68%) | 58% (55–61%) | 51% (48–55%) |
| Typical response time | 2.61 s | 3.07 s | 0.38 s | 0.30 s |
| Slowest 5% of responses (approximate) | 3.40 s | 3.87 s | 0.49 s | 0.38 s |
| Cost per 1,000 searches | $3.12 ($3.10–$3.14) | $4.29 ($4.27–$4.31) | $0.16 ($0.16–$0.17) | $0.16 ($0.16–$0.17) |
| Extra index needed | No | No | Yes (catalog images) | No (reuses A's) |

Figures in brackets are 95% bootstrap confidence intervals; plots are in the technical appendix ([accuracy](plots/hit_at_k.png), [latency](plots/latency_ecdf.png), [cost](plots/cost_per_1000.png)).

## How the systems differ

This run is not confirmatory (it is exploratory by design): every difference is described by its effect and confidence interval only, without a verdict.

- Found the right product first: B 28.3% versus A 28.4%; difference (B minus A) -0.1 points (95% CI -3.4 to +3.2 points), over 999 queries. In 140 queries only B was right, in 141 only A.
- Found the right product first: C 20.5% versus A 28.4%; difference (C minus A) -7.9 points (95% CI -10.6 to -5.2 points), over 999 queries. In 57 queries only C was right, in 136 only A.
- Found it in the first five: B 50.3% versus A 53.1%; difference (B minus A) -2.8 points (95% CI -6.2 to +0.6 points), over 999 queries. In 130 queries only B was right, in 158 only A.
- Mean reciprocal rank (MRR@100): B 0.386 versus A 0.396; difference (B minus A) -0.009 (95% CI -0.037 to +0.018), over 999 queries.
- Total response time: per query, B was faster than A in 100% of queries; the median per-query difference (B minus A) was -2221 ms (95% CI -2249 to -2194 ms), over 996 queries.
- Found it in the first five: C 41.6% versus A 53.1%; difference (C minus A) -11.4 points (95% CI -14.2 to -8.7 points), over 999 queries. In 48 queries only C was right, in 162 only A.
- Mean reciprocal rank (MRR@100): C 0.309 versus A 0.396; difference (C minus A) -0.086 (95% CI -0.108 to -0.064), over 999 queries.
- Total response time: per query, C was faster than A in 100% of queries; the median per-query difference (C minus A) was -2315 ms (95% CI -2343 to -2283 ms), over 996 queries.
- Found the right product first: A+R 31.2% versus A 28.4%; difference (A+R minus A) +2.8 points (95% CI +0.3 to +5.2 points), over 999 queries. In 92 queries only A+R was right, in 64 only A.
- Total response time: per query, A+R was faster than A in 0% of queries; the median per-query difference (A+R minus A) was +437 ms (95% CI +434 to +439 ms), over 995 queries.
- Found the right product first: A+R 31.2% versus B 28.3%; difference (A+R minus B) +2.9 points (95% CI -0.4 to +6.2 points), over 999 queries. In 161 queries only A+R was right, in 132 only B.
- Total response time: per query, A+R was faster than B in 0% of queries; the median per-query difference (A+R minus B) was +2672 ms (95% CI +2644 to +2696 ms), over 995 queries.
- Found the right product first: A+R 31.2% versus C 20.5%; difference (A+R minus C) +10.7 points (95% CI +7.8 to +13.6 points), over 999 queries. In 173 queries only A+R was right, in 66 only C.
- Total response time: per query, A+R was faster than C in 0% of queries; the median per-query difference (A+R minus C) was +2761 ms (95% CI +2732 to +2795 ms), over 995 queries.

## Side-by-side examples

Queries with a transport failure are left out of every bucket (they are counted in the appendix). A refused caption stays eligible: refusing is real behaviour of A. "Right" means the right product was found first (Hit@1), "wrong" means it was not. Four buckets are filled in this order: B right and A wrong, A right and B wrong, C right and A wrong, A right and C wrong. Within a bucket the queries are shuffled with a fixed seed and taken in that order, skipping any query an earlier bucket already took, until the bucket's quota is filled or the bucket is exhausted. Quotas (B right, A wrong: up to 3; A right, B wrong: up to 1; C right, A wrong: up to 3; A right, C wrong: up to 1). Nothing is picked by hand.

| Bucket | Queries in the bucket | Shown |
|---|---|---|
| B right, A wrong | 139 | 3 |
| A right, B wrong | 141 | 1 |
| C right, A wrong | 56 | 3 |
| A right, C wrong | 136 | 1 |

#### Example 1: B right, A wrong (`customer-1354baa713591382`)

Query photo: ![query photo](assets/1b1ef70af06c883a.jpg)

Caption by A: Organic Mountain Forest Raw Honey by 365 (Whole Foods Market private label). Dark amber, deep reddish-brown honey in a squat, rounded-square glass-style jar with a wide mouth and clear threaded neck. Includes a removable black plastic screw-on lid (shown off). White front label with green "365" logo, honey-colored bee/honeycomb illustrations, and USDA Organic seal, plus a small green certification mark. Raw, unfiltered honey, shown opened with the lid removed.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/0232953ffed4ed73.jpg)<br>365 by Whole Foods Market, Organic US Grade A Honey, Amber Mountain Forest, 24 Ounce | ![](assets/7bfe17fb64048e29.jpg)<br>365 by Whole Foods Market, Organic US Grade A Honey, Light Amber Mountain Forest, 24 Ounce | ![](assets/7655f6c874dc7065.jpg)<br>365 by Whole Foods Market, Organic US Grade A Honey, Light Amber Mountain Forest, 12 Ounce |
| B | ![](assets/c8c8d1f7b0643e6d.jpg)<br>365 by Whole Foods Market, Organic US Grade A Raw Honey, Mountain Forest, 16 Ounce (correct) | ![](assets/c8c8d1f7b0643e6d.jpg)<br>365 by Whole Foods Market, Organic US Grade A Raw Honey, Mountain Forest, 16 Ounce | ![](assets/7655f6c874dc7065.jpg)<br>365 by Whole Foods Market, Organic US Grade A Honey, Light Amber Mountain Forest, 12 Ounce |
| C | ![](assets/0232953ffed4ed73.jpg)<br>365 by Whole Foods Market, Organic US Grade A Honey, Amber Mountain Forest, 24 Ounce | ![](assets/7bfe17fb64048e29.jpg)<br>365 by Whole Foods Market, Organic US Grade A Honey, Light Amber Mountain Forest, 24 Ounce | ![](assets/7655f6c874dc7065.jpg)<br>365 by Whole Foods Market, Organic US Grade A Honey, Light Amber Mountain Forest, 12 Ounce |

Correct product (the listing the photo was posted for): 365 by Whole Foods Market, Organic US Grade A Raw Honey, Mountain Forest, 16 Ounce (`B074JD6DSD@fresh.amazon.com`) ![](assets/c8c8d1f7b0643e6d.jpg).

#### Example 2: B right, A wrong (`customer-49a1263ddc43b446`)

Query photo: ![query photo](assets/26d1aea72bbe5c9a.jpg)

Caption by A: Modern cylindrical table lamp with a slim, column-shaped base in mottled gray, concrete- or suede-look finish, set on a dark brown wood-tone round plinth. Topped with a tall, straight-sided drum shade in cream/off-white woven linen-style fabric, with a visible vertical seam strip. Finished with a small round dark finial. White cord exits at the base. No brand name or visible text on the lamp. Suited to bedside, console, or living-room use in contemporary or industrial-inspired décor.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/dacee5693d2cc486.jpg)<br>Amazon Brand – Stone & Beam Table Lamp with a Drum Shade, Bulb Included, 19.75"H, Gray | ![](assets/cbccda46fd014692.jpg)<br>Amazon Brand – Rivet Modern Suede Table Lamp, LED Bulb Included, 25"H, Grey (correct) | ![](assets/fb2287179ef19950.jpg)<br>Amazon Brand – Rivet Cement-Textured Table Lamp, Bulb Included, 16.5"H, White on Gray |
| B | ![](assets/cbccda46fd014692.jpg)<br>Amazon Brand – Rivet Modern Suede Table Lamp, LED Bulb Included, 25"H, Grey (correct) | ![](assets/35fe187d2f0e117c.jpg)<br>Amazon Brand – Stone & Beam Rustic Farmhouse Jug Living Room Table Lamp With LED Light Bulb and Drum Shade - 12.5 x 20 Inches, Pewter | ![](assets/13793d36465a0349.jpg)<br>Amazon Brand – Rivet Scandinavian Real Gray-Wood Table Lamp with Marble Bottom, LED Bulb Included, 18.5"H, Grey |
| C | ![](assets/a8d4c9dfae50a9b6.jpg)<br>Amazon Brand – Rivet Modern Shagreen and Marble Table Lamp, LED Bulb Included, 25"H, Charcoal Grey | ![](assets/05460276408108dc.jpg)<br>Amazon Brand – Rivet Cement-Textured Table Lamp, Bulb Included, 16.5"H, Dark Gray on Gray | ![](assets/aa96778f5ac05120.jpg)<br>Amazon Brand – Stone & Beam Modern 3 Sphere Ceramic Table Lamp With LED Light Bulb and Drum Shade - 14 x 28.5 Inches, Grey |

Correct product (the listing the photo was posted for): Amazon Brand – Rivet Modern Suede Table Lamp, LED Bulb Included, 25"H, Grey (`B0825D873Z@amazon.com`) ![](assets/cbccda46fd014692.jpg). Its group has 1 other listing(s).

#### Example 3: B right, A wrong (`customer-b48ed4520b27723c`)

Query photo: ![query photo](assets/2408bf5517d38211.jpg)

Caption by A: Square wooden wall art panel featuring an elongated hexagonal (picket-style) parquet mosaic in warm medium-brown, reddish mahogany-toned wood, likely mango or acacia, with a natural satin finish. Visible grain, knots, and rough-sawn texture vary between tiles. Set in a slim, flat matte black metal frame with a modern industrial look. Hangs flat on the wall; also suited as a tabletop. No visible brand name, logos, or text. Rustic-contemporary geometric design.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/6b35714b4ba5bddb.jpg)<br>Amazon Brand – Rivet Abstract Geometric Triangles Wall Art Decor - 33" x 33" Frame, Black | ![](assets/aa25d89eba53e6db.jpg)<br>Amazon Brand – Rivet Modern Hexagon Wood Frame Hanging Wall Mirror, 30 Inch Height, Natural | ![](assets/318a7c5b11250ed8.jpg)<br>Amazon Brand – Stone & Beam Modern Windowpane Wood Picture Frame, 29.6"H, Walnut and Black |
| B | ![](assets/960a2105fb501c8e.jpg)<br>Amazon Brand – Stone & Beam Industrial Parquetry Top with Metal Base Side Table, 19.69"W, Antique Bronze (correct) | ![](assets/0d676f04566cc817.jpg)<br>Amazon Brand – Stone & Beam Rustic Wood and Rope Geo Mirror, 36" H, Natural | ![](assets/f61f1e482d2dc2a8.jpg)<br>Amazon Brand – Stone & Beam Industrial Hexagonal Side Table with Solid Wood Top, 22.83"W, Brown and Gray |
| C | ![](assets/04c94ef6f4c5f2b4.jpg)<br>Amazon Brand – Stone & Beam Abstract Topographic Print in Black Wood Frame, 12" x 12" | ![](assets/87aa2df47edbd2a8.jpg)<br>Amazon Brand – Rivet Modern Gold Pyramid Triangle Print Wall Art, 12" x 12", Black Frame | ![](assets/9d650cb2f976c86b.jpg)<br>Amazon Brand – Rivet 9-Piece Southwest Bison Desert Mural Wall Art on Wood, 36" x 36" |

Correct product (the listing the photo was posted for): Amazon Brand – Stone & Beam Industrial Parquetry Top with Metal Base Side Table, 19.69"W, Antique Bronze (`B07QB8FYS9@amazon.com`) ![](assets/960a2105fb501c8e.jpg).

#### Example 4: A right, B wrong (`customer-da1a50e3d5c8f413`)

Query photo: ![query photo](assets/3848b56ce14c0bd4.jpg)

Caption by A: 365 Everyday Value Organic Unsweetened Original Soymilk, 64 fl oz (1/2 gallon, 1.89 L) refrigerated gabled paperboard carton with white screw-top cap. Teal-green top and banner, kraft-tan illustrated farmland panel reading "Taste the Difference" and "Pure Goodness," green "ORGANIC" band, and cream lower panel with maroon "Soymilk" script and a splash image. Features USDA Organic seal, "No Sugar Added" badge, "Carrageenan Free," excellent source of calcium and vitamins B12 and D. Marked "Shake well before opening"; Pareve.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/c69f299d9e55550f.jpg)<br>365 Everyday Value, Organic Soymilk Unsweetened, 64 fl oz (correct) | ![](assets/39ac2337f5f0ccc6.jpg)<br>365 Everyday Value, Organic Soy Milk, Unsweetened, 32 fl oz | ![](assets/bbc00d46da130865.jpg)<br>365 Everyday Value, Organic Soy Milk, Unsweetened, 32 fl oz |
| B | ![](assets/47c49cbbde16d96f.jpg)<br>365 by Whole Foods Market, Organic Shelf-Stable Soymilk, Orginal, 32 Fl Oz | ![](assets/c69f299d9e55550f.jpg)<br>365 Everyday Value, Organic Soymilk Unsweetened, 64 fl oz (correct) | ![](assets/7ec8f7c9e85882fc.jpg)<br>365 Everyday Value, Organic Soymilk Original, 64 fl oz |
| C | ![](assets/39ac2337f5f0ccc6.jpg)<br>365 Everyday Value, Organic Soy Milk, Unsweetened, 32 fl oz | ![](assets/bbc00d46da130865.jpg)<br>365 Everyday Value, Organic Soy Milk, Unsweetened, 32 fl oz | ![](assets/c69f299d9e55550f.jpg)<br>365 Everyday Value, Organic Soymilk Unsweetened, 64 fl oz (correct) |

Correct product (the listing the photo was posted for): 365 Everyday Value, Organic Soymilk Unsweetened, 64 fl oz (`B074H6R4YV@amazon.com/go`) ![](assets/c69f299d9e55550f.jpg).

#### Example 5: C right, A wrong (`customer-d1742b599d45a03f`)

Query photo: ![query photo](assets/d918afa9056302a4.jpg)

Caption by A: Square decorative throw pillow with woven, heathered texture in blue, navy, and cream. Appears to be a handloomed cotton or cotton-blend cover with a flat, tight weave and a mottled, slub-style pattern. Each of the four corners features a two-tone tassel, one blue and one cream, made of thick yarn. Envelope or zip closure not visible. No brand name, logo, or text is visible. Suitable as a coastal, bohemian, or farmhouse accent pillow, roughly 18–20 inches square.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/a997fc5707ccdedf.jpg)<br>Amazon Brand – Rivet Modern Geometric Throw Pillow - 18 x 18 Inch, Blue | ![](assets/3471895c0bb1011f.jpg)<br>Amazon Brand – Rivet Modern Throw Pillow with Tassels - 18 x 18 Inch, Blue (correct) | ![](assets/fa202751c101f666.jpg)<br>AmazonBasics 2-Pack Linen Style Decorative Throw Pillows - 18" Square, Navy Blue Geometric |
| B | ![](assets/3471895c0bb1011f.jpg)<br>Amazon Brand – Rivet Modern Throw Pillow with Tassels - 18 x 18 Inch, Blue (correct) | ![](assets/0459f65ed018a9a8.jpg)<br>Amazon Brand – Stone & Beam Casual Tassel Throw Pillow - 17 x 17 Inch, Light Grey | ![](assets/708327e25c2edfb4.jpg)<br>Amazon Brand – Rivet Coen Contemporary Modern Upholstered Accent Swivel Chair, 30"W, Cream |
| C | ![](assets/3471895c0bb1011f.jpg)<br>Amazon Brand – Rivet Modern Throw Pillow with Tassels - 18 x 18 Inch, Blue (correct) | ![](assets/fcdd693aaae67150.jpg)<br>Amazon Brand – Rivet Modern Macrame Fringe Lumbar Throw Pillow - 18 x 12 Inch, Blue | ![](assets/a997fc5707ccdedf.jpg)<br>Amazon Brand – Rivet Modern Geometric Throw Pillow - 18 x 18 Inch, Blue |

Correct product (the listing the photo was posted for): Amazon Brand – Rivet Modern Throw Pillow with Tassels - 18 x 18 Inch, Blue (`B07JKJSRQD@amazon.com`) ![](assets/3471895c0bb1011f.jpg).

#### Example 6: C right, A wrong (`customer-2429ba3886e2ad6f`)

Query photo: ![query photo](assets/a7c3261dc3f015cd.jpg)

Caption by A: Immersion (stick) hand blender shaft with detachable blending foot, shown separated from the motor unit. Brushed stainless steel shaft, straight and cylindrical, ending in a bell-shaped stainless blade guard with a cutout opening. The top end fits into a white, matte plastic or ceramic-look flared cup-shaped coupling, which attaches to the motor body. Silver and white colour scheme. No brand name, logo, or text visible. Likely a replacement shaft/blending attachment for a stick blender.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/2c12df3850535615.jpg)<br>AmazonBasics 500 Watt Multi-Speed Immersion Hand Blender with Attachments | ![](assets/daa0043496ad923e.jpg)<br>AmazonBasics Multi-Speed Immersion Hand Blender - White (correct) | ![](assets/97438de5aff372e1.jpg)<br>AmazonBasics Multi-Speed Immersion Hand Blender with Attachments, White (Renewed) |
| B | ![](assets/852be42dd14bf435.jpg)<br>AmazonBasics Multi-Speed Immersion Hand Blender, Black | ![](assets/cd2eb8e472d95385.jpg)<br>Amazon Brand - Solimo 200-Watt 2-Speed Hand Blender (Steel) | ![](assets/daa0043496ad923e.jpg)<br>AmazonBasics Multi-Speed Immersion Hand Blender - White (correct) |
| C | ![](assets/daa0043496ad923e.jpg)<br>AmazonBasics Multi-Speed Immersion Hand Blender - White (correct) | ![](assets/97438de5aff372e1.jpg)<br>AmazonBasics Multi-Speed Immersion Hand Blender with Attachments, White (Renewed) | ![](assets/28a2ea69e5c98620.jpg)<br>Amazon Brand - Solimo Hand Mixer/Blender/Whisker |

Correct product (the listing the photo was posted for): AmazonBasics Multi-Speed Immersion Hand Blender - White (`B07PW9VHTJ@amazon.com`) ![](assets/daa0043496ad923e.jpg).

#### Example 7: C right, A wrong (`customer-446810cd3d703298`)

Query photo: ![query photo](assets/fa9e0284cfe3e3c5.jpg)

Caption by A: Happy Belly Half & Half, Ultra-Pasteurized, Grade A dairy creamer in a gable-top paperboard carton with a white screw-on cap. The carton is white with a black top and a black-banded upper section, featuring a blue circular logo with a smile, a small cow icon, and purple "HALF & HALF" lettering over a thin black rule. Pint-size (approx. 16 fl oz) refrigerated carton; printed date code visible on the top fin (05/25/22). Amazon house brand.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/10dc931b23721a29.jpg)<br>Amazon Brand - Happy Belly Half & Half, Ultra-Pasteurized, Kosher, Pint, 16 fl oz | ![](assets/80d1c6d296fc9706.jpg)<br>Amazon Brand - Happy Belly Half & Half, Ultra-Pasteurized, Kosher, Half Gallon, 64 fl oz (correct) | ![](assets/639adaef5377bfce.jpg)<br>Amazon Brand - Happy Belly Half & Half, Ultra-Pasteurized, Kosher, 32 fl oz |
| B | ![](assets/10dc931b23721a29.jpg)<br>Amazon Brand - Happy Belly Half & Half, Ultra-Pasteurized, Kosher, Pint, 16 fl oz | ![](assets/2b3234e9f540a0af.jpg)<br>365 Everyday Value, Half & Half, Quart | ![](assets/10cd021a7723644c.jpg)<br>Amazon Brand - Happy Belly Half & Half (Fat Free), Ultra-Pasteurized, Kosher, Quart, 32 fl oz |
| C | ![](assets/80d1c6d296fc9706.jpg)<br>Amazon Brand - Happy Belly Half & Half, Ultra-Pasteurized, Kosher, Half Gallon, 64 fl oz (correct) | ![](assets/439f0c23efa2db3d.jpg)<br>Amazon Brand - Happy Belly 2% Reduced Fat Milk, Half Gallon, 64 Ounces | ![](assets/9cb58ffb724c2bf1.jpg)<br>Amazon Brand - Happy Belly 2% Reduced Fat Milk, Half Gallon, 64 Ounces |

Correct product (the listing the photo was posted for): Amazon Brand - Happy Belly Half & Half, Ultra-Pasteurized, Kosher, Half Gallon, 64 fl oz (`B07WR9HXYH@primenow.amazon.com`) ![](assets/80d1c6d296fc9706.jpg).

#### Example 8: A right, C wrong (`customer-1713d11d2298dd61`)

Query photo: ![query photo](assets/d7f8d8f66d3710d6.jpg)

Caption by A: 365 Whole Foods Market Organic Cauliflower Florets, a bilingual (English/French "Fleurons de chou-fleur biologiques") packaged fresh vegetable product. Clear, flexible plastic bag with green trim, containing off-white to creamy cauliflower florets. Front white label features colorful leaf graphics, a green "365 Whole Foods Market" logo, a USDA Organic seal, and a green circular "Microwave in Bag – Ready in 4 Minutes" badge. Product of USA; printed date code and lot information at top right.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/d475c54c83409e91.jpg)<br>365 EVERYDAY VALUE Organic Cauliflower Florets, 10 OZ (correct) | ![](assets/1a547f9530f8fa92.jpg)<br>365 EVERYDAY VALUE Organic Cauliflower Florets, 16 OZ | ![](assets/8c720ca788a9e960.jpg)<br>365 Everyday Value, Cauliflower Florets, 12 oz |
| B | ![](assets/6bece739de874a35.jpg)<br>365 by Whole Foods Market, Organic Cauliflower Florets, 16 Ounce (Frozen) | ![](assets/1a547f9530f8fa92.jpg)<br>365 EVERYDAY VALUE Organic Cauliflower Florets, 16 OZ | ![](assets/d475c54c83409e91.jpg)<br>365 EVERYDAY VALUE Organic Cauliflower Florets, 10 OZ (correct) |
| C | ![](assets/1a547f9530f8fa92.jpg)<br>365 EVERYDAY VALUE Organic Cauliflower Florets, 16 OZ | ![](assets/d475c54c83409e91.jpg)<br>365 EVERYDAY VALUE Organic Cauliflower Florets, 10 OZ (correct) | ![](assets/8c720ca788a9e960.jpg)<br>365 Everyday Value, Cauliflower Florets, 12 oz |

Correct product (the listing the photo was posted for): 365 EVERYDAY VALUE Organic Cauliflower Florets, 10 OZ (`B077L639WX@wholefoodsmarket.com`) ![](assets/d475c54c83409e91.jpg).

## How each system maps onto a typical stack

The search engine (Elasticsearch 9.5.x or 8.19.x behind Liferay) only stores vectors and runs the nearest-neighbour search; the application calls every model (VLM, embedding, rerank) itself.

- **A:** the application captions the photo with the VLM and embeds the caption; one vector field holds the product documents' text embeddings.
- **A+R:** as A, plus the application reranks A's top 100 with the reranker.
- **C:** the same text vector field as A; the application embeds the query photo with the multimodal model and searches the existing text vectors.
- **B:** as C, plus a second vector field holding the embedded catalog images.

## What this does not show

The test photos were posted by customers with their Amazon reviews. They were checked by an AI model before any search, and only photos in which the product can be recognised were kept, so the set is easier than everything customers would send. People who photograph a product for a review already own it and often show it in use or in its packaging; someone searching for a product may photograph it differently. The photos are public and may be in the training data of the models.

The catalog is one public catalog of household products; its text is richer than many real parts catalogs; one embedding model serves all systems; and response times depend on the host, the region and the provider's load on the day. Small differences may be undetectable with this many queries. The full list is in the appendix.

# Technical appendix

Query set: customer; gallery: full; 999 queries.

## A1. Metrics per system

| System | Hit@1 | Hit@5 | Hit@10 | MRR@100 | Hit@100 |
|---|---|---|---|---|---|
| A | 28.4% (25.7–31.2%) | 53.1% (50.1–56.2%) | 60.8% (57.8–63.9%) | 0.396 (0.371–0.421) | 81.7% (79.3–84.1%) |
| A+R | 31.2% (28.3–34.1%) | 56.5% (53.5–59.6%) | 65.0% (62.1–67.9%) | 0.429 (0.403–0.455) | 81.7% (79.3–84.1%) |
| B | 28.3% (25.5–31.1%) | 50.3% (47.1–53.4%) | 58.5% (55.4–61.5%) | 0.386 (0.361–0.412) | 81.6% (79.2–84.0%) |
| C | 20.5% (18.1–23.0%) | 41.6% (38.6–44.7%) | 51.5% (48.3–54.6%) | 0.309 (0.287–0.333) | 79.5% (77.0–82.0%) |

Hit@10 was added after the runs and is exploratory: it belongs to no pre-registered family, so its contrasts show effects and confidence intervals only, on every run.

A's Hit@100 is the ceiling of reranking: A+R reorders A's 100 candidates and cannot find a product A's list lacks. A Hit@100 81.7% (79.3–84.1%); A+R Hit@1 31.2% (28.3–34.1%), Hit@5 56.5% (53.5–59.6%).

## A2. Paired differences

**Exploratory contrasts**

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 28.3% | 28.4% | -0.1 points (95% CI -3.4 to +3.2 points) | 999 | 140 / 141 |
| B vs A | hit@5 | 50.3% | 53.1% | -2.8 points (95% CI -6.2 to +0.6 points) | 999 | 130 / 158 |
| B vs A | hit@10 | 58.5% | 60.8% | -2.3 points (95% CI -5.6 to +0.9 points) | 999 | 122 / 145 |
| B vs A | mrr@100 | 0.386 | 0.396 | -0.009 (95% CI -0.037 to +0.018) | 999 | n/a |
| C vs A | hit@1 | 20.5% | 28.4% | -7.9 points (95% CI -10.6 to -5.2 points) | 999 | 57 / 136 |
| C vs A | hit@5 | 41.6% | 53.1% | -11.4 points (95% CI -14.2 to -8.7 points) | 999 | 48 / 162 |
| C vs A | hit@10 | 51.5% | 60.8% | -9.3 points (95% CI -12.1 to -6.6 points) | 999 | 59 / 152 |
| C vs A | mrr@100 | 0.309 | 0.396 | -0.086 (95% CI -0.108 to -0.064) | 999 | n/a |
| C vs B | hit@1 | 20.5% | 28.3% | -7.8 points (95% CI -10.9 to -4.8 points) | 999 | 83 / 161 |
| C vs B | hit@5 | 41.6% | 50.3% | -8.6 points (95% CI -11.6 to -5.7 points) | 999 | 77 / 163 |
| C vs B | hit@10 | 51.5% | 58.5% | -7.0 points (95% CI -10.0 to -4.0 points) | 999 | 88 / 158 |
| C vs B | mrr@100 | 0.309 | 0.386 | -0.077 (95% CI -0.101 to -0.053) | 999 | n/a |
| A+R vs A | hit@1 | 31.2% | 28.4% | +2.8 points (95% CI +0.3 to +5.2 points) | 999 | 92 / 64 |
| A+R vs A | hit@5 | 56.5% | 53.1% | +3.4 points (95% CI +1.1 to +5.8 points) | 999 | 89 / 55 |
| A+R vs A | hit@10 | 65.0% | 60.8% | +4.2 points (95% CI +2.2 to +6.3 points) | 999 | 77 / 35 |
| A+R vs A | mrr@100 | 0.429 | 0.396 | +0.033 (95% CI +0.015 to +0.051) | 999 | n/a |
| A+R vs B | hit@1 | 31.2% | 28.3% | +2.9 points (95% CI -0.4 to +6.2 points) | 999 | 161 / 132 |
| A+R vs B | hit@5 | 56.5% | 50.3% | +6.2 points (95% CI +2.9 to +9.6 points) | 999 | 176 / 114 |
| A+R vs B | hit@10 | 65.0% | 58.5% | +6.5 points (95% CI +3.3 to +9.7 points) | 999 | 166 / 101 |
| A+R vs B | mrr@100 | 0.429 | 0.386 | +0.042 (95% CI +0.015 to +0.070) | 999 | n/a |
| A+R vs C | hit@1 | 31.2% | 20.5% | +10.7 points (95% CI +7.8 to +13.6 points) | 999 | 173 / 66 |
| A+R vs C | hit@5 | 56.5% | 41.6% | +14.8 points (95% CI +11.8 to +17.9 points) | 999 | 209 / 61 |
| A+R vs C | hit@10 | 65.0% | 51.5% | +13.5 points (95% CI +10.5 to +16.5 points) | 999 | 194 / 59 |
| A+R vs C | mrr@100 | 0.429 | 0.309 | +0.119 (95% CI +0.095 to +0.143) | 999 | n/a |
| B vs A | total_ms | 380 ms | 2615 ms | -2221 ms (95% CI -2249 to -2194 ms) | 996 | 100% B faster |
| C vs A | total_ms | 297 ms | 2615 ms | -2315 ms (95% CI -2343 to -2283 ms) | 996 | 100% C faster |
| C vs B | search_ms | 26 ms | 111 ms | -85 ms (95% CI -89 to -80 ms) | 999 | 99.9% C faster |
| A+R vs A | total_ms | 3068 ms | 2616 ms | +437 ms (95% CI +434 to +439 ms) | 995 | 0% A+R faster |
| A+R vs B | total_ms | 3068 ms | 380 ms | +2672 ms (95% CI +2644 to +2696 ms) | 995 | 0% A+R faster |
| A+R vs C | total_ms | 3068 ms | 297 ms | +2761 ms (95% CI +2732 to +2795 ms) | 995 | 0% A+R faster |

The `search_ms` contrast (C vs B) compares local index scan time only; the shared query-image embedding is not involved.

## A3. Pre-registered tests

This run is not confirmatory, so it has no pre-registered tests and no p-value is shown.

## A4. Latency

| System | Stage | Latency-eligible queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|---|
| A | total | 996 | 2615 ms (2587–2643) | 3396 ms (3309–3478) (approximate) |
| A | caption |  | 2383 ms (2361–2424) | 3143 ms (3072–3256) (approximate) |
| A | embed |  | 179 ms (179–179) | 194 ms (190–199) (approximate) |
| A | search |  | 39 ms (38–39) | 59 ms (58–60) (approximate) |
| A+R | total | 995 | 3068 ms (3037–3096) | 3872 ms (3757–3929) (approximate) |
| A+R | caption |  | 2383 ms (2361–2426) | 3144 ms (3072–3262) (approximate) |
| A+R | embed |  | 179 ms (179–179) | 194 ms (190–199) (approximate) |
| A+R | search |  | 39 ms (38–39) | 59 ms (58–60) (approximate) |
| A+R | rerank |  | 437 ms (434–439) | 548 ms (533–562) (approximate) |
| B | total | 999 | 380 ms (378–382) | 489 ms (457–515) (approximate) |
| B | embed |  | 265 ms (264–266) | 338 ms (323–366) (approximate) |
| B | search |  | 111 ms (109–112) | 140 ms (138–145) (approximate) |
| C | total | 999 | 297 ms (294–299) | 379 ms (366–400) (approximate) |
| C | embed |  | 265 ms (264–266) | 338 ms (323–366) (approximate) |
| C | search |  | 26 ms (23–29) | 55 ms (54–56) (approximate) |

An interval marked approximate is a percentile bootstrap interval for a tail quantile, which is unstable on skewed API latencies, so no conclusion rests on a p95 interval alone.

![Latency ECDF](plots/latency_ecdf.png) ([SVG](plots/latency_ecdf.svg))

**Connection reuse**

| System | Share of fresh connections | Stale reconnects |
|---|---|---|
| A | 0.1% | 0 |
| A+R | 0.1% | 0 |
| B | 0.0% | 0 |
| C | 0.0% | 0 |

## A5. Cost

The breakdown prices each component (usage times the listed price) per 1,000 queries; the mean usage per completed query is in the second table.

| System | Cost per 1,000 queries (95% CI) | Breakdown | Completed queries |
|---|---|---|---|
| A | $3.119 ($3.102–$3.135) | embed $0.012, vlm_input $1.320, vlm_output $1.787 | 998 |
| A+R | $4.289 ($4.269–$4.309) | embed $0.012, rerank $1.170, vlm_input $1.320, vlm_output $1.787 | 998 |
| B | $0.164 ($0.162–$0.166) | embed $0.164 | 999 |
| C | $0.164 ($0.162–$0.166) | embed $0.164 | 999 |

![Cost per 1,000](plots/cost_per_1000.png) ([SVG](plots/cost_per_1000.svg))

**Mean usage per completed query** (tokens and billed units, by `per_query` column)

| System | Column | Mean |
|---|---|---|
| A | a_embed_tokens | 99.9 |
| A | a_vlm_input_tokens | 659.9 |
| A | a_vlm_output_tokens | 178.7 |
| A+R | a_embed_tokens | 99.9 |
| A+R | a_vlm_input_tokens | 659.9 |
| A+R | a_vlm_output_tokens | 178.7 |
| A+R | r_billed | 23403.3 |

**Cost differences** (mean paired difference of per-query cost per 1,000; no test)

| Contrast | First system | Second system | Difference (95% CI) | Queries |
|---|---|---|---|---|
| B vs A | $0.164 | $3.119 | -2.955 USD (-2.970 to -2.940) | 998 |
| C vs A | $0.164 | $3.119 | -2.955 USD (-2.970 to -2.940) | 998 |
| C vs B | $0.164 | $0.164 | +0.000 USD (+0.000 to +0.000) | 999 |
| A+R vs A | $4.289 | $3.119 | +1.170 USD (+1.161 to +1.179) | 998 |
| A+R vs B | $4.289 | $0.164 | +4.125 USD (+4.107 to +4.143) | 998 |
| A+R vs C | $4.289 | $0.164 | +4.125 USD (+4.107 to +4.143) | 998 |

**Actual spend of this run:** $4.522 in total (measured $4.444, warmup $0.077); local GPU seconds 0.0.

**One-time indexing cost** (paid: what this build was billed; from scratch: what it would cost without any cache hit)

| Index | Paid tokens | Paid calls | Paid cost | From-scratch tokens | From-scratch cost | Wall seconds | Rows | Duplicate rows |
|---|---|---|---|---|---|---|---|---|
| image | 15832073 | 3442 | $6.333 | 18022557 | $7.209 | 55635.3 | 583194 | 253026 |
| text | 14366660 | 1266 | $1.724 | 15391662 | $1.847 | 4057.2 | 122573 | 1239 |

The build of `image`, `text` had cache hits: its paid cost is lower than the from-scratch cost, which is what the build would cost without any cache hit.

## A6. Results for variants

No variant was run.

Related runs, each with its own analysis and report; none of their figures are used here:

- [20261215T150512Z](../../20261215T150512Z/report/report.md)

## A7. Errors, retries and refusals

| System | Failures | Refusals | Retries | Excluded from latency: failure | refusal | cache hit | retry |
|---|---|---|---|---|---|---|---|
| A | 1 | 0 | 2 | 1 | 0 | 0 | 2 |
| A+R | 1 | 0 | 3 | 1 | 0 | 0 | 3 |
| B | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Excluded and refused queries** (the IDs behind the counts above)

| System | Reason | Query IDs |
|---|---|---|
| A | transport failure in the system's chain (scored as a miss) | `customer-ab208cf04e21ba2a` |
| A | caption refused (scored as a miss; stays in the examples) | none |
| A+R | transport failure in the system's chain (scored as a miss) | `customer-ab208cf04e21ba2a` |
| A+R | caption refused (scored as a miss; stays in the examples) | none |
| B | transport failure in the system's chain (scored as a miss) | none |
| C | transport failure in the system's chain (scored as a miss) | none |

**Sensitivity: accuracy without the queries that had a transport failure** (998 queries kept; refusals stay in). Effects and CIs only.

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 28.3% | 28.5% | -0.2 points (95% CI -3.5 to +3.0 points) | 998 | n/a |
| B vs A | hit@5 | 50.2% | 53.1% | -2.9 points (95% CI -6.3 to +0.4 points) | 998 | n/a |
| B vs A | hit@10 | 58.4% | 60.8% | -2.4 points (95% CI -5.6 to +0.8 points) | 998 | n/a |
| B vs A | mrr@100 | 0.386 | 0.396 | -0.010 (95% CI -0.038 to +0.017) | 998 | n/a |
| C vs A | hit@1 | 20.4% | 28.5% | -8.0 points (95% CI -10.7 to -5.3 points) | 998 | n/a |
| C vs A | hit@5 | 41.6% | 53.1% | -11.5 points (95% CI -14.3 to -8.8 points) | 998 | n/a |
| C vs A | hit@10 | 51.4% | 60.8% | -9.4 points (95% CI -12.2 to -6.6 points) | 998 | n/a |
| C vs A | mrr@100 | 0.309 | 0.396 | -0.087 (95% CI -0.109 to -0.066) | 998 | n/a |
| C vs B | hit@1 | 20.4% | 28.3% | -7.8 points (95% CI -10.9 to -4.8 points) | 998 | n/a |
| C vs B | hit@5 | 41.6% | 50.2% | -8.6 points (95% CI -11.6 to -5.6 points) | 998 | n/a |
| C vs B | hit@10 | 51.4% | 58.4% | -7.0 points (95% CI -10.0 to -3.9 points) | 998 | n/a |
| C vs B | mrr@100 | 0.309 | 0.386 | -0.077 (95% CI -0.102 to -0.053) | 998 | n/a |
| A+R vs A | hit@1 | 31.3% | 28.5% | +2.8 points (95% CI +0.4 to +5.3 points) | 998 | n/a |
| A+R vs A | hit@5 | 56.5% | 53.1% | +3.4 points (95% CI +1.1 to +5.7 points) | 998 | n/a |
| A+R vs A | hit@10 | 65.0% | 60.8% | +4.2 points (95% CI +2.2 to +6.3 points) | 998 | n/a |
| A+R vs A | mrr@100 | 0.429 | 0.396 | +0.033 (95% CI +0.015 to +0.051) | 998 | n/a |
| A+R vs B | hit@1 | 31.3% | 28.3% | +3.0 points (95% CI -0.3 to +6.4 points) | 998 | n/a |
| A+R vs B | hit@5 | 56.5% | 50.2% | +6.3 points (95% CI +3.0 to +9.5 points) | 998 | n/a |
| A+R vs B | hit@10 | 65.0% | 58.4% | +6.6 points (95% CI +3.4 to +9.8 points) | 998 | n/a |
| A+R vs B | mrr@100 | 0.429 | 0.386 | +0.043 (95% CI +0.016 to +0.071) | 998 | n/a |
| A+R vs C | hit@1 | 31.3% | 20.4% | +10.8 points (95% CI +7.9 to +13.7 points) | 998 | n/a |
| A+R vs C | hit@5 | 56.5% | 41.6% | +14.9 points (95% CI +11.9 to +18.0 points) | 998 | n/a |
| A+R vs C | hit@10 | 65.0% | 51.4% | +13.6 points (95% CI +10.6 to +16.6 points) | 998 | n/a |
| A+R vs C | mrr@100 | 0.429 | 0.309 | +0.120 (95% CI +0.096 to +0.144) | 998 | n/a |

**Sensitivity: latency with retried queries included.** Effects and CIs only.

| System | Queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|
| A | 998 | 2616 ms (2588–2646) | 3424 ms (3323–3484) (approximate) |
| A+R | 998 | 3070 ms (3039–3099) | 3878 ms (3778–3934) (approximate) |
| B | 999 | 380 ms (378–382) | 489 ms (457–515) (approximate) |
| C | 999 | 297 ms (294–299) | 379 ms (366–400) (approximate) |

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | total_ms_incl_retries | 380 ms | 2616 ms | -2222 ms (95% CI -2249 to -2195 ms) | 998 | 100% B faster |
| C vs A | total_ms_incl_retries | 297 ms | 2616 ms | -2315 ms (95% CI -2343 to -2283 ms) | 998 | 100% C faster |
| A+R vs A | total_ms_incl_retries | 3070 ms | 2616 ms | +437 ms (95% CI +435 to +439 ms) | 998 | 0% A+R faster |
| A+R vs B | total_ms_incl_retries | 3070 ms | 380 ms | +2673 ms (95% CI +2644 to +2697 ms) | 998 | 0% A+R faster |
| A+R vs C | total_ms_incl_retries | 3070 ms | 297 ms | +2762 ms (95% CI +2733 to +2795 ms) | 998 | 0% A+R faster |

## A8. Sample size

999 usable query groups, alpha 0.025, 80% power. Minimum detectable Hit@1 difference by assumed discordance rate:

| Discordance rate | Minimum detectable difference |
|---|---|
| 10% | 3.5 points |
| 20% | 4.5 points |
| 30% | 5.5 points |

**Observed discordance** (Hit@1)

| Contrast | Discordance rate | Only first right | Only second right |
|---|---|---|---|
| B vs A | 28.1% | 140 | 141 |
| C vs A | 19.3% | 57 | 136 |

## A9. Hit@1 by product type

Hit@1 for the 10 most frequent product types among the run's queries; exploratory, CIs only.

| Product type | Queries | A | B | C |
|---|---|---|---|---|
| GROCERY | 183 | 38.8% (31.7–45.9%) | 29.5% (23.0–36.1%) | 29.5% (23.0–36.1%) |
| FINERING | 36 | 11.1% (2.8–22.2%) | 13.9% (2.8–25.0%) | 5.6% (0.0–13.9%) |
| FINEEARRING | 35 | 31.4% (17.1–48.6%) | 25.7% (11.4–40.0%) | 5.7% (0.0–14.3%) |
| HARDWARE\_HANDLE | 35 | 8.6% (0.0–20.0%) | 2.9% (0.0–8.6%) | 5.7% (0.0–14.3%) |
| SHOES | 33 | 6.1% (0.0–15.2%) | 12.1% (3.0–24.2%) | 0.0% (0.0–0.0%) |
| FINENECKLACEBRACELETANKLET | 31 | 54.8% (38.7–71.0%) | 41.9% (25.8–58.1%) | 45.2% (29.0–61.3%) |
| HOME | 31 | 9.7% (0.0–22.6%) | 25.8% (12.9–41.9%) | 6.5% (0.0–16.1%) |
| HOME\_BED\_AND\_BATH | 28 | 25.0% (10.7–42.9%) | 14.3% (3.6–28.6%) | 14.3% (3.6–28.6%) |
| CHAIR | 25 | 32.0% (16.0–52.0%) | 20.0% (4.0–36.0%) | 8.0% (0.0–20.0%) |
| OFFICE\_PRODUCTS | 21 | 33.3% (14.3–52.4%) | 42.9% (23.8–61.9%) | 28.6% (9.5–47.6%) |

## A10. Caption variability

No caption variability run was given.

## A11. Manifest

- **embedding\_dimension:** `2048`
- **faiss\_threads:** `1`
- **git\_commit:** `"97a5937eba96f55943590df540900ed0c452b0f9"`
- **gpu:** `null`
- **host:** `{"cpu_count": 10, "machine": "arm64", "platform": "macOS-15.4.1-arm64-arm-64bit-Mach-O"}`
- **indexes:** `["text-full-embed-v5.0-pro-f42dda98", "image-full-small-embed-v5.0-pro-bf1828c4"]`
- **library\_versions:** `{"faiss": "1.16.1", "numpy": "2.5.5", "python": "3.13.12"}`
- **models:** `{"embed": {"model_id": "embed-v5.0-pro", "provider": "cohere"}, "rerank": {"model_id": "rerank-v5.0-pro", "provider": "cohere"}, "vlm": {"extra_params": {"thinking": {"type": "between_tools"}}, "max_tokens": 300, "model_id": "claude-sonnet-5-5", "provider": "anthropic", "temperature": null}}`
- **prices:** `{"currency": "USD", "looked_up": {"claude-opus-5-5": "2026-12-15", "claude-sonnet-5-5": "2026-12-14", "embed-v5.0-pro": "2026-12-14", "rerank-v5.0-fast": "2026-12-14", "rerank-v5.0-pro": "2026-12-14"}}`
- **prompt:** `{"file": "prompts/caption_v1.txt", "sha256": "aa2c6a53ed0d1c5be820960cb50ac776cf1b1e32fa502730a7ad2bb3f663d26d"}`
- **rerank\_billing\_unit:** `"tokens"`
- **resolved\_models:** `{}`
- **run\_mode:** `"measured"`
- **seed:** `20261212`
- **sessions:** `[{"ended_at": "2026-12-16T14:32:16Z", "session": 0, "started_at": "2026-12-16T13:27:31Z"}]`
- **variants:** `[]`

## A12. Limitations

- **Domain:** ABO is household products, not industrial parts. Real parts catalogs have more near-duplicates (sizes, thread pitches) that a caption cannot tell apart, so A's accuracy here is likely optimistic for parts.
- **Contamination:** Amazon listings are probably in VLM training data, which may favour A. Treat A's results as an upper bound.
- **Query photos:** The test photos were posted by customers with their Amazon reviews. They were checked by an AI model before any search, and only photos in which the product can be recognised were kept, so the set is easier than everything customers would send. People who photograph a product for a review already own it and often show it in use or in its packaging; someone searching for a product may photograph it differently. The photos are public and may be in the training data of the models.
- **Captions are not repeatable.** Current vision-language models of the major providers no longer offer a temperature setting, so the same photo gets a differently worded caption on each call, and A and A+R can return a different first product. The caption variability section shows how much, when it was measured.
- **Re-listed copies count as wrong.** Another listing of the same product that is not in its relevance group (for example a "(Renewed)" listing) is scored as a miss for every system.
- **Catalog text is rich** (brand, model, bullet points). Many real catalogs have only part numbers and terse specs, which would hurt A, A+R and C.
- **One embedding model** for all main systems. Other models will give other numbers; the point of the benchmark is the method, not the leaderboard.
- **Latency depends on the host, region and provider load** on the day of the run.
- **Catalog images are small by default** (long side at most 256 px), which may limit B.
- **The systems index their catalog differently** (one vector per image with max-sim for B, one text vector per product for A, A+R and C), as each would in a typical implementation.
- **Query count is limited** to one photo per relevance group and about 1,000 photos in total. Small accuracy differences may be undetectable.
- **Open-weight variant costs are a range** and depend on traffic.

The data (Amazon Berkeley Objects) is treated as non-commercial, under CC BY-NC 4.0 terms: the bucket's files say CC BY 4.0, the AWS registry says CC BY-NC 4.0, and the owner decided to apply the stricter terms.

The query photos come from the Amazon Reviews 2023 dataset (McAuley Lab, UC San Diego), which states no licence. The rights stay with the people who took the photos. They are used here for research only; the photo set is not redistributed, and only the few examples above are shown.
