# Report: run 20261216T071351Z

**Not confirmatory.** Only the one pre-registered run (the first measured MVR run on the full gallery at small resolution, and its direct replays) is confirmatory; here every difference is shown as an effect with its confidence interval and carries no verdict.

## What was compared

A customer sends a photo of a product and the shop must find that product in its catalog. This report compares four ways of doing it on 1164 test photos, computer renders of the catalog products, searched against a smaller part of the catalog: Describe the photo, then search the text (A), A plus reranking (A+R), Search the catalog photos (B), Match the photo to the catalog text (C). It measures how often each finds the right product, how fast it answers and what it costs.

## Results

|  | Describe the photo, then search the text (A) | A plus reranking (A+R) | Search the catalog photos (B) | Match the photo to the catalog text (C) |
|---|---|---|---|---|
| Found the right product first | 24% (22–27%) | 25% (22–27%) | 43% (40–46%) | 19% (17–21%) |
| Found it in the first five | 43% (40–46%) | 43% (40–46%) | 62% (59–64%) | 37% (34–40%) |
| Found it in the first ten | 52% (49–55%) | 49% (46–52%) | 68% (65–70%) | 45% (42–48%) |
| Typical response time | 2.48 s | 2.95 s | 0.29 s | 0.27 s |
| Slowest 5% of responses (approximate) | 3.20 s | 3.66 s | 0.34 s | 0.32 s |
| Cost per 1,000 searches | $2.60 ($2.60–$2.61) | $3.84 ($3.83–$3.85) | $0.10 ($0.10–$0.10) | $0.10 ($0.10–$0.10) |
| Extra index needed | No | No | Yes (catalog images) | No (reuses A's) |

Figures in brackets are 95% bootstrap confidence intervals; plots are in the technical appendix ([accuracy](plots/hit_at_k.png), [latency](plots/latency_ecdf.png), [cost](plots/cost_per_1000.png)).

## How the systems differ

This run is not confirmatory (it is exploratory by design): every difference is described by its effect and confidence interval only, without a verdict.

- Found the right product first: B 43.2% versus A 24.1%; difference (B minus A) +19.1 points (95% CI +16.0 to +22.3 points), over 1164 queries. In 303 queries only B was right, in 81 only A.
- Found the right product first: C 19.0% versus A 24.1%; difference (C minus A) -5.2 points (95% CI -7.4 to -2.9 points), over 1164 queries. In 60 queries only C was right, in 120 only A.
- Found it in the first five: B 61.6% versus A 43.0%; difference (B minus A) +18.6 points (95% CI +15.5 to +21.6 points), over 1164 queries. In 290 queries only B was right, in 74 only A.
- Mean reciprocal rank (MRR@100): B 0.514 versus A 0.332; difference (B minus A) +0.182 (95% CI +0.156 to +0.208), over 1164 queries.
- Total response time: per query, B was faster than A in 100% of queries; the median per-query difference (B minus A) was -2187 ms (95% CI -2214 to -2153 ms), over 1162 queries.
- Found it in the first five: C 37.0% versus A 43.0%; difference (C minus A) -6.0 points (95% CI -8.6 to -3.4 points), over 1164 queries. In 85 queries only C was right, in 155 only A.
- Mean reciprocal rank (MRR@100): C 0.278 versus A 0.332; difference (C minus A) -0.054 (95% CI -0.072 to -0.035), over 1164 queries.
- Total response time: per query, C was faster than A in 100% of queries; the median per-query difference (C minus A) was -2205 ms (95% CI -2230 to -2174 ms), over 1162 queries.
- Found the right product first: A+R 24.6% versus A 24.1%; difference (A+R minus A) +0.4 points (95% CI -1.6 to +2.5 points), over 1164 queries. In 75 queries only A+R was right, in 70 only A.
- Total response time: per query, A+R was faster than A in 0% of queries; the median per-query difference (A+R minus A) was +458 ms (95% CI +456 to +460 ms), over 1162 queries.
- Found the right product first: A+R 24.6% versus B 43.2%; difference (A+R minus B) -18.6 points (95% CI -21.9 to -15.5 points), over 1164 queries. In 88 queries only A+R was right, in 305 only B.
- Total response time: per query, A+R was faster than B in 0% of queries; the median per-query difference (A+R minus B) was +2650 ms (95% CI +2615 to +2681 ms), over 1162 queries.
- Found the right product first: A+R 24.6% versus C 19.0%; difference (A+R minus C) +5.6 points (95% CI +3.0 to +8.1 points), over 1164 queries. In 149 queries only A+R was right, in 84 only C.
- Total response time: per query, A+R was faster than C in 0% of queries; the median per-query difference (A+R minus C) was +2671 ms (95% CI +2636 to +2698 ms), over 1162 queries.

## Side-by-side examples

Queries with a transport failure are left out of every bucket (they are counted in the appendix). A refused caption stays eligible: refusing is real behaviour of A. "Right" means the right product was found first (Hit@1), "wrong" means it was not. Four buckets are filled in this order: B right and A wrong, A right and B wrong, C right and A wrong, A right and C wrong. Within a bucket the queries are shuffled with a fixed seed and taken in that order, skipping any query an earlier bucket already took, until the bucket's quota is filled or the bucket is exhausted. Quotas (B right, A wrong: up to 3; A right, B wrong: up to 1; C right, A wrong: up to 3; A right, C wrong: up to 1). Nothing is picked by hand.

| Bucket | Queries in the bucket | Shown |
|---|---|---|
| B right, A wrong | 303 | 3 |
| A right, B wrong | 81 | 1 |
| C right, A wrong | 60 | 3 |
| A right, C wrong | 120 | 1 |

#### Example 1: B right, A wrong (`mvr-1f0bb6cd9963e0e8`)

Query photo: ![query photo](assets/52a1d275a83e06cf.jpg)

Caption by A: Rectangular upholstered ottoman/bench in medium slate grey-blue woven fabric, with a flat padded top featuring button-tufted detailing arranged in two rows of three dimples. The cushioned seat has softly rounded edges and a slim, tailored side panel with subtle vertical seams, sitting low on very short, dark legs that are barely visible. Compact, modern, versatile footstool suited for living room, bedroom or entryway use. No brand name, logo, or text visible.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/49b0e062400ea221.jpg)<br>Amazon Brand – Stone & Beam Cedar Upholstered Ottoman with Nailheads, 32"W, Midnight Gray | ![](assets/15d1c87deaa3f7ba.jpg)<br>Amazon Brand – Ravenna Home Sage Diamond Tufted Ottoman, 36"W, Light Grey | ![](assets/004b6f3d2e5319df.jpg)<br>Amazon Brand – Stone & Beam Andover Modern Rectangle Ottoman, 32"W, Grey |
| B | ![](assets/34ba07daa4b729bf.jpg)<br>Amazon Brand – Stone & Beam Lyon Upholstered Ottoman, 45.5"W, Steel (correct) | ![](assets/c4e8aa52c9f1f192.jpg)<br>Amazon Brand – Rivet Ava Mid-Century Modern Upholstered Ottoman, 63.4"W, Denim | ![](assets/7a0804f9a4fc9fab.jpg)<br>AmazonBasics tufted accent chair with wood legs, Grey |
| C | ![](assets/0f1ef356c86317c6.jpg)<br>Amazon Brand – Rivet Adrian Side Storage Pocket Cube Ottoman Pouf, 24.5"W, Grey | ![](assets/9ceb2c3d56b8c3ca.jpg)<br>Amazon Brand – Rivet Modern Upholstered Cube Ottoman Pouf, 20"W, Charcoal | ![](assets/cd33af5ba54ec818.jpg)<br>Amazon Brand – Stone & Beam Andover Modern Square Ottoman, 33"W, Grey Linen |

Correct product (the listing the photo was made from): Amazon Brand – Stone & Beam Lyon Upholstered Ottoman, 45.5"W, Steel (`B0831X3W8K@amazon.com`) ![](assets/34ba07daa4b729bf.jpg). Its group has 5 other listing(s).

#### Example 2: B right, A wrong (`mvr-71db4ef1268f0f90`)

Query photo: ![query photo](assets/80866254fb2a00cf.jpg)

Caption by A: Industrial-style bar stool with a slim black powder-coated steel wire frame and sled-style base with two horizontal cross-rungs and small floor-protecting feet. Features a curved, open half-round backrest with vertical slats, and a round seat with a warm, multicolored wood surface (orange, yellow and red tones, possibly reclaimed or patterned wood). Tall counter/bar height, minimalist and lightweight design. No brand name or visible text or logos.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/f0c8793ca62743de.jpg)<br>Amazon Brand – Rivet Modern Industrial Wood and Metal Kitchen Counter Bar Stool, 25.6"H, Oak, Black | ![](assets/64d3e9ed19242c24.jpg)<br>Amazon Brand – Ravenna Home Wood and Metal Detailed Swivel Kitchen Bar Stool, 44.5 Inch Height, Dark Espresso | ![](assets/efec2d8de98eb8b5.jpg)<br>Amazon Brand – Rivet Eli Modern Curved-Back Counter-Height Barstool, 38.2"H, Flannel |
| B | ![](assets/afead25198187bce.jpg)<br>Amazon Brand – Rivet Modern Barstool 33.46"H, Set of 2, Black and Oak (correct) | ![](assets/8082316ecc858696.jpg)<br>Amazon Brand – Rivet Dayton Modern Metal Bar Stool, 35"H, Pack of 2, Black | ![](assets/959d36ea33c1ffde.jpg)<br>Amazon Brand – Rivet Decatur Modern Kitchen Counter-Height Stool, 37"H, Hemp |
| C | ![](assets/1a496274a59ef4da.jpg)<br>Amazon Brand – Ravenna Home Decorah Stackable Metal Kitchen Counter Bar Stools, 24"H, Yellow, Set of 4 | ![](assets/37e56ab4601be5d4.jpg)<br>Amazon Brand – Ravenna Home High Back Bistro Metal Bar Stool, 40.25 Inch Height, Black, Set of 4 | ![](assets/bc8d171c73c5fb00.jpg)<br>Amazon Brand – Rivet Decatur Modern Kitchen Bar Stool, 41"H, Chalk |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Modern Barstool 33.46"H, Set of 2, Black and Oak (`B07HSFJ2PF@amazon.com`) ![](assets/afead25198187bce.jpg).

#### Example 3: B right, A wrong (`mvr-ae70e7da48a485e0`)

Query photo: ![query photo](assets/57d5897fcc3aa7d0.jpg)

Caption by A: Rectangular floral canvas wall art print, vertical orientation, featuring large watercolor-style peony and rose blooms in coral pink, salmon and red, with teal green leaves, soft cream and pale blue background accents. Appears to be a printed canvas or panel with a smooth matte finish, possibly a multi-panel or split-image layout with a visible center seam. Flat, unframed edges. No brand name, logo, or text visible. Suitable for home décor, living room, or bedroom display.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/5c3f4442f2ff3374.jpg)<br>Amazon Brand – Stone & Beam Modern Red & Pink Floral Print Wall Art on Canvas, 16" x 20" | ![](assets/72cb07124a713cef.jpg)<br>Amazon Brand – Rivet 9-Piece Pastel Floral Art Mural on Wood, 48" x 48" (correct) | ![](assets/fc07aba8a2cf4066.jpg)<br>Amazon Brand – Stone & Beam Modern Impressionistic Floral Print Wall Art on Canvas, 45" x 30" |
| B | ![](assets/72cb07124a713cef.jpg)<br>Amazon Brand – Rivet 9-Piece Pastel Floral Art Mural on Wood, 36" x 36" (correct) | ![](assets/72cb07124a713cef.jpg)<br>Amazon Brand – Rivet 9-Piece Pastel Floral Art Mural on Wood, 48" x 48" (correct) | ![](assets/72cb07124a713cef.jpg)<br>9-Piece Pastel Floral Wall Art Mural on Wood (correct) |
| C | ![](assets/6a16fae90c527db3.jpg)<br>Amazon Brand – Rivet Metallic Bronze Mosaic Tile Print Wall Art, 16" x 16" | ![](assets/72cb07124a713cef.jpg)<br>Amazon Brand – Rivet 9-Piece Pastel Floral Art Mural on Wood, 48" x 48" (correct) | ![](assets/017f6734f24e6a59.jpg)<br>Amazon Brand – Rivet 9-Piece Floral Red and Green Art Print Mural on Wood, 48" x 48" |

Correct product (the listing the photo was made from): Amazon Brand – Rivet 9-Piece Pastel Floral Art Mural on Wood, 48" x 48" (`B073P5V2KP@amazon.com`) ![](assets/72cb07124a713cef.jpg). Its group has 2 other listing(s).

#### Example 4: A right, B wrong (`mvr-74fb2cfb066364ad`)

Query photo: ![query photo](assets/ef35695efa9e6de2.jpg)

Caption by A: Black animal-shaped figurine or spring rider, resembling a stylized hippo, pig, or bull, with a smooth matte finish. Likely molded plastic or rubber, though it could be a 3D-rendered model. Features a rounded body, small pointed ears, a short snout, and a flat oval base plate with a raised rim underneath. No brand name, logo, or visible text. Solid dark charcoal-black colour throughout, compact and low-profile, suitable as a playground ride-on, decorative statue, or toy.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/2e88fdbd0788bb80.jpg)<br>AmazonBasics Plastic Stackable Kids Chairs, Black Horse, 2-Pack (correct) | ![](assets/1ea0569ee251ae7a.jpg)<br>AmazonBasics 3-Shelf Multipurpose Plastic Tub Utility Cart with 500-Pound Capacity - Black | ![](assets/30b457d3bc6ddb19.jpg)<br>AmazonBasics 2-Shelf Multipurpose Plastic Tub Utility Cart with 500-Pound Capacity - Black |
| B | ![](assets/6068086e0f6186ab.jpg)<br>AmazonBasics Plastic Stackable Kids Chairs, Black Gorilla, 2-Pack | ![](assets/2e88fdbd0788bb80.jpg)<br>AmazonBasics Plastic Stackable Kids Chairs, Black Horse, 2-Pack (correct) | ![](assets/275f086c46b646c7.jpg)<br>AmazonBasics Plastic Stackable Kids Chairs, Blue Pig, 2-Pack |
| C | ![](assets/b7d58ebae3aa6af7.jpg)<br>Stone & Beam Modern Black and White Horse's Nose Photo | ![](assets/adfe76616188ef9d.jpg)<br>Amazon Brand – Stone & Beam Modern Black and White Lamb Photo Wall Art Decor - 13 x 15 Inch Frame, Rustic Brown | ![](assets/09ee5073a81e77b3.jpg)<br>Amazon Brand – Stone & Beam Black and White Curious Cow Photo Wall Art Decor - 13" x 15" Picture Frame, Black |

Correct product (the listing the photo was made from): AmazonBasics Plastic Stackable Kids Chairs, Black Horse, 2-Pack (`B07Y33F9KX@amazon.in`) ![](assets/2e88fdbd0788bb80.jpg).

#### Example 5: C right, A wrong (`mvr-e69c5632de1be774`)

Query photo: ![query photo](assets/295a4a164058e188.jpg)

Caption by A: Framed wall art print in a rectangular, portrait-orientation format. Features a matte black wood-effect frame with a deep, slightly textured profile and a white mat border. The artwork is a minimalist monochrome illustration of a dark palm tree or tropical leaf silhouette in black and grey tones against a pale blue-grey watercolor background. Glazed front, wall-mountable. No brand name or visible text, logo, or signature is shown. Suitable for living room, office, or waiting-area décor.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/0a8e63723333cc29.jpg)<br>Amazon Brand – Rivet Metallic Palm Tree Silhouette Black on Gold in Black Frame Wall Art, 15" x 13" | ![](assets/0f038b9fef003361.jpg)<br>Amazon Brand – Rivet Metallic Palm Tree Silhouette Black on Gold in Black Frame Wall Art, 22" x 18" | ![](assets/2bbe605392e50459.jpg)<br>Amazon Brand – Stone & Beam Modern Black and White Tropical Palm Branches Photo Wall Art Decor - 13 x 15 Inch Frame, Black |
| B | ![](assets/ecbc31a03f31d4d3.jpg)<br>Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 18" x 22" | ![](assets/ecbc31a03f31d4d3.jpg)<br>Urban Living PTM Images 1-29678 Collection Framed and matted giclee Print on Paper Under Glass Wall Art | ![](assets/1cbe2543e277e9e0.jpg)<br>Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 13" x 15" (correct) |
| C | ![](assets/1cbe2543e277e9e0.jpg)<br>Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 13" x 15" (correct) | ![](assets/ecbc31a03f31d4d3.jpg)<br>Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 18" x 22" | ![](assets/ed25266e308fdd14.jpg)<br>Amazon Brand – Stone & Beam Modern Black and White Cabin in Snow Photo Posster Print Framed Wall Art Decor - 18 x 22 Inch Picture Frame, Black |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Matted Flower X-Ray Photograph, Black Frame, 13" x 15" (`B073NZWZ8V@amazon.com`) ![](assets/1cbe2543e277e9e0.jpg). Its group has 1 other listing(s).

#### Example 6: C right, A wrong (`mvr-6113b7f4098711e5`)

Query photo: ![query photo](assets/b545cd0632a68d54.jpg)

Caption by A: Table lamp with a cylindrical white fabric drum shade and a matching cylindrical ceramic base. The base is white/off-white with a black geometric pattern of interlocking lines forming a star-and-hexagon, Japanese asanoha-style design, and a slightly matte, textured finish. Compact, modern Scandinavian/boho style bedside or accent lamp. Shade is smooth, plain, and uniform in tone with no trim. No brand name or text visible; cord, switch, and bulb are not shown.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/10f9544527859861.jpg)<br>Amazon Brand – Stone & Beam Geo Pattern Ceramic Nightstand Table Lamp With LED Light Bulb - 12 x 12 x 26 Inches, Blue and White | ![](assets/54d428ef63c33d56.jpg)<br>Amazon Brand – Stone & Beam Ceramic Geometric Cut-Out Table Desk Lamp With LED Light Bulb, 18.3"H, White | ![](assets/8fede06a9bcee88e.jpg)<br>Rivet Geometric Shape Ceramic Table Lamp with Bulb, Black and White, 8.0" x 8.0" x 16.75", Grey |
| B | ![](assets/05460276408108dc.jpg)<br>Amazon Brand – Rivet Cement-Textured Table Lamp, Bulb Included, 16.5"H, Dark Gray on Gray (correct) | ![](assets/fb2287179ef19950.jpg)<br>Amazon Brand – Rivet Cement-Textured Table Lamp, Bulb Included, 16.5"H, White on Gray (correct) | ![](assets/f941b4592e93ea31.jpg)<br>Amazon Brand – Rivet Modern Geometric Table Lamp with Bulb, 21"H, White |
| C | ![](assets/fb2287179ef19950.jpg)<br>Amazon Brand – Rivet Cement-Textured Table Lamp, Bulb Included, 16.5"H, White on Gray (correct) | ![](assets/54d428ef63c33d56.jpg)<br>Amazon Brand – Stone & Beam Ceramic Geometric Cut-Out Table Desk Lamp With LED Light Bulb, 18.3"H, White | ![](assets/8fede06a9bcee88e.jpg)<br>Rivet Geometric Shape Ceramic Table Lamp with Bulb, Black and White, 8.0" x 8.0" x 16.75", Grey |

Correct product (the listing the photo was made from): Amazon Brand – Rivet Cement-Textured Table Lamp, Bulb Included, 16.5"H, Dark Gray on Gray (`B07MBFDKTH@amazon.com`) ![](assets/05460276408108dc.jpg). Its group has 1 other listing(s).

#### Example 7: C right, A wrong (`mvr-1527d7ebc0f8e9b4`)

Query photo: ![query photo](assets/c7cb40a87a64122f.jpg)

Caption by A: Industrial-style two-light wall or ceiling bar fixture with a round wall-mount canopy plate and a horizontal rod arm. Finished in polished chrome/brushed nickel with a dark bronze-brown crossbar. Metal construction. Each end holds a socket with a cylindrical wire-cage shade, open-frame globe design, housing a visible white bulb. Exposed-bolt connector detail between canopy and rod adds a vintage, loft look. Adjustable swivel sockets. No brand name or text visible.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/adb62f1588646c9e.jpg)<br>Amazon Brand – Stone & Beam Hobbs Double Mesh Cage Pendant Ceiling Chandelier Fixture With 2 Light Bulbs - 36 Inch Shade, 24 - 66 Inch Cord, Oil-Rubbed Bronze | ![](assets/1ba0201b5ed5efe8.jpg)<br>Amazon Brand – Stone & Beam Industrial Rectangle Cage Flush Mount Indoor Ceiling Fixture With 2 Light Bulbs - 15.25 x 15.25 x 6.5 Inches, Oil-Rubbed Bronze | ![](assets/91521a88f5e30103.jpg)<br>Amazon Brand – Stone & Beam Modern Industrial Round Ceiling Pendant Chandelier Fixture - 6.5 Inch Shade, 10 - 58 Inch Cord, Chrome and Black |
| B | ![](assets/452bc8c3789371b4.jpg)<br>Amazon Brand – Stone & Beam Contemporary Vanity Light with Metal Cage Shades, Vintage Edison Bulbs Included, 10"H, Brushed Nickel (correct) | ![](assets/baf2a721d18f1ffa.jpg)<br>Amazon Brand – Stone & Beam Contemporary Vanity Light with Metal Cage Shades, Vintage Edison Bulbs Included, 10"H, Dark Bronze (correct) | ![](assets/ed113cca25de5222.jpg)<br>Amazon Brand – Stone & Beam Metal Vanity Light with Cage Shades, Vintage Edison Bulbs Included, 10"H, Brushed Nickel |
| C | ![](assets/452bc8c3789371b4.jpg)<br>Amazon Brand – Stone & Beam Contemporary Vanity Light with Metal Cage Shades, Vintage Edison Bulbs Included, 10"H, Brushed Nickel (correct) | ![](assets/baf2a721d18f1ffa.jpg)<br>Amazon Brand – Stone & Beam Contemporary Vanity Light with Metal Cage Shades, Vintage Edison Bulbs Included, 10"H, Dark Bronze (correct) | ![](assets/16b9d3989a689b8d.jpg)<br>Amazon Brand – Rivet Mid-Century Modern Metal Starburst 2-Light Wall Sconce Lamp, Bulbs Included, 17.5"H, Polished Nickel |

Correct product (the listing the photo was made from): Amazon Brand – Stone & Beam Contemporary Vanity Light with Metal Cage Shades, Vintage Edison Bulbs Included, 10"H, Brushed Nickel (`B082JH9VWG@amazon.com`) ![](assets/452bc8c3789371b4.jpg). Its group has 1 other listing(s).

#### Example 8: A right, C wrong (`mvr-63d2172f15be70b6`)

Query photo: ![query photo](assets/1547ccafb404304d.jpg)

Caption by A: Bistro-style dining chair in matte white, apparently moulded plastic or polypropylene, though it may be lacquered wood. Features a curved, wide rounded-rectangle backrest panel mounted on two slim rear uprights, a round flat seat with a thin raised rim, and four slender tapered splayed legs that flow into the seat frame. Minimalist Scandinavian-inspired design, suitable for indoor and outdoor dining. No brand name, logo, or text visible. The surface has a smooth, softly satin finish.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/9591896c2b78ae41.jpg)<br>AmazonBasics Armless Bistro Dining Chair - Set of 2, White, Premium Plastic (correct) | ![](assets/1f5a1764aa9e27d4.jpg)<br>AmazonBasics Curved Back Dining Chair - Set of 2, White, Premium Plastic | ![](assets/918eaabb06039312.jpg)<br>AmazonBasics Armless Slot-Back Dining Chair - Set of 2, White, Premium Plastic |
| B | ![](assets/0ecfc35e1200d43f.jpg)<br>AmazonBasics Armless Bistro Dining Chair - Set of 2, Beige, Premium Plastic (correct) | ![](assets/9591896c2b78ae41.jpg)<br>AmazonBasics Armless Bistro Dining Chair - Set of 2, White, Premium Plastic (correct) | ![](assets/09781bb6961d2ce5.jpg)<br>AmazonBasics Armless Slot-Back Dining Chair - Set of 2, Light Grey, Premium Plastic |
| C | ![](assets/f689d206f2a1bb96.jpg)<br>Stone & Beam Classic Wishbone Dining Chair, 22.4"W, White / Natural | ![](assets/7b91a8e07e33c464.jpg)<br>Stone & Beam Classic Wishbone Dining Chair, 43" H, Set of 2, White | ![](assets/918eaabb06039312.jpg)<br>AmazonBasics Armless Slot-Back Dining Chair - Set of 2, White, Premium Plastic |

Correct product (the listing the photo was made from): AmazonBasics Armless Bistro Dining Chair - Set of 2, Beige, Premium Plastic (`B0856G6QWP@amazon.com`) ![](assets/0ecfc35e1200d43f.jpg). Its group has 2 other listing(s).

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
| A | 24.1% (21.7–26.6%) | 43.0% (40.2–45.8%) | 51.7% (48.9–54.6%) | 0.332 (0.309–0.355) | 77.7% (75.3–80.2%) |
| A+R | 24.6% (22.2–27.1%) | 42.9% (40.0–45.7%) | 49.3% (46.4–52.1%) | 0.334 (0.311–0.358) | 77.7% (75.3–80.2%) |
| B | 43.2% (40.4–46.0%) | 61.6% (58.7–64.3%) | 67.5% (64.8–70.2%) | 0.514 (0.488–0.539) | 82.7% (80.5–84.9%) |
| C | 19.0% (16.8–21.2%) | 37.0% (34.2–39.8%) | 45.2% (42.3–48.0%) | 0.278 (0.256–0.299) | 75.2% (72.7–77.6%) |
| b-dinov2 | 35.4% (32.6–38.2%) | 48.3% (45.4–51.2%) | 54.5% (51.5–57.4%) | 0.416 (0.390–0.442) | 73.5% (70.9–75.9%) |
| b-siglip2 | 32.6% (29.9–35.3%) | 53.7% (50.9–56.5%) | 60.6% (57.7–63.4%) | 0.423 (0.398–0.447) | 81.4% (79.1–83.6%) |

Hit@10 was added after the runs and is exploratory: it belongs to no pre-registered family, so its contrasts show effects and confidence intervals only, on every run.

A's Hit@100 is the ceiling of reranking: A+R reorders A's 100 candidates and cannot find a product A's list lacks. A Hit@100 77.7% (75.3–80.2%); A+R Hit@1 24.6% (22.2–27.1%), Hit@5 42.9% (40.0–45.7%).

## A2. Paired differences

**Exploratory contrasts**

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 43.2% | 24.1% | +19.1 points (95% CI +16.0 to +22.3 points) | 1164 | 303 / 81 |
| B vs A | hit@5 | 61.6% | 43.0% | +18.6 points (95% CI +15.5 to +21.6 points) | 1164 | 290 / 74 |
| B vs A | hit@10 | 67.5% | 51.7% | +15.8 points (95% CI +12.8 to +18.8 points) | 1164 | 260 / 76 |
| B vs A | mrr@100 | 0.514 | 0.332 | +0.182 (95% CI +0.156 to +0.208) | 1164 | n/a |
| C vs A | hit@1 | 19.0% | 24.1% | -5.2 points (95% CI -7.4 to -2.9 points) | 1164 | 60 / 120 |
| C vs A | hit@5 | 37.0% | 43.0% | -6.0 points (95% CI -8.6 to -3.4 points) | 1164 | 85 / 155 |
| C vs A | hit@10 | 45.2% | 51.7% | -6.5 points (95% CI -9.2 to -3.9 points) | 1164 | 90 / 166 |
| C vs A | mrr@100 | 0.278 | 0.332 | -0.054 (95% CI -0.072 to -0.035) | 1164 | n/a |
| C vs B | hit@1 | 19.0% | 43.2% | -24.2 points (95% CI -27.1 to -21.3 points) | 1164 | 45 / 327 |
| C vs B | hit@5 | 37.0% | 61.6% | -24.6 points (95% CI -27.5 to -21.6 points) | 1164 | 40 / 326 |
| C vs B | hit@10 | 45.2% | 67.5% | -22.3 points (95% CI -25.3 to -19.3 points) | 1164 | 49 / 309 |
| C vs B | mrr@100 | 0.278 | 0.514 | -0.236 (95% CI -0.260 to -0.212) | 1164 | n/a |
| A+R vs A | hit@1 | 24.6% | 24.1% | +0.4 points (95% CI -1.6 to +2.5 points) | 1164 | 75 / 70 |
| A+R vs A | hit@5 | 42.9% | 43.0% | -0.2 points (95% CI -2.3 to +2.0 points) | 1164 | 81 / 83 |
| A+R vs A | hit@10 | 49.3% | 51.7% | -2.4 points (95% CI -4.5 to -0.4 points) | 1164 | 60 / 88 |
| A+R vs A | mrr@100 | 0.334 | 0.332 | +0.002 (95% CI -0.013 to +0.018) | 1164 | n/a |
| A+R vs B | hit@1 | 24.6% | 43.2% | -18.6 points (95% CI -21.9 to -15.5 points) | 1164 | 88 / 305 |
| A+R vs B | hit@5 | 42.9% | 61.6% | -18.7 points (95% CI -21.8 to -15.6 points) | 1164 | 77 / 295 |
| A+R vs B | hit@10 | 49.3% | 67.5% | -18.2 points (95% CI -21.2 to -15.2 points) | 1164 | 70 / 282 |
| A+R vs B | mrr@100 | 0.334 | 0.514 | -0.180 (95% CI -0.207 to -0.153) | 1164 | n/a |
| A+R vs C | hit@1 | 24.6% | 19.0% | +5.6 points (95% CI +3.0 to +8.1 points) | 1164 | 149 / 84 |
| A+R vs C | hit@5 | 42.9% | 37.0% | +5.8 points (95% CI +2.9 to +8.8 points) | 1164 | 184 / 116 |
| A+R vs C | hit@10 | 49.3% | 45.2% | +4.1 points (95% CI +1.2 to +7.0 points) | 1164 | 175 / 127 |
| A+R vs C | mrr@100 | 0.334 | 0.278 | +0.056 (95% CI +0.035 to +0.077) | 1164 | n/a |
| b-dinov2 vs B | hit@1 | 35.4% | 43.2% | -7.8 points (95% CI -10.9 to -4.8 points) | 1164 | 116 / 207 |
| b-dinov2 vs B | hit@5 | 48.3% | 61.6% | -13.3 points (95% CI -16.2 to -10.5 points) | 1164 | 71 / 226 |
| b-dinov2 vs B | hit@10 | 54.5% | 67.5% | -13.1 points (95% CI -15.6 to -10.5 points) | 1164 | 53 / 205 |
| b-dinov2 vs B | mrr@100 | 0.416 | 0.514 | -0.098 (95% CI -0.123 to -0.072) | 1164 | n/a |
| b-dinov2 vs A | hit@1 | 35.4% | 24.1% | +11.3 points (95% CI +8.1 to +14.4 points) | 1164 | 243 / 112 |
| b-dinov2 vs A | hit@5 | 48.3% | 43.0% | +5.2 points (95% CI +1.9 to +8.5 points) | 1164 | 223 / 162 |
| b-dinov2 vs A | hit@10 | 54.5% | 51.7% | +2.7 points (95% CI -0.4 to +5.9 points) | 1164 | 195 / 163 |
| b-dinov2 vs A | mrr@100 | 0.416 | 0.332 | +0.085 (95% CI +0.056 to +0.112) | 1164 | n/a |
| b-siglip2 vs B | hit@1 | 32.6% | 43.2% | -10.6 points (95% CI -13.6 to -7.6 points) | 1164 | 104 / 227 |
| b-siglip2 vs B | hit@5 | 53.7% | 61.6% | -7.9 points (95% CI -10.6 to -5.2 points) | 1164 | 84 / 176 |
| b-siglip2 vs B | hit@10 | 60.6% | 67.5% | -7.0 points (95% CI -9.5 to -4.5 points) | 1164 | 72 / 153 |
| b-siglip2 vs B | mrr@100 | 0.423 | 0.514 | -0.091 (95% CI -0.115 to -0.067) | 1164 | n/a |
| b-siglip2 vs A | hit@1 | 32.6% | 24.1% | +8.5 points (95% CI +5.5 to +11.5 points) | 1164 | 212 / 113 |
| b-siglip2 vs A | hit@5 | 53.7% | 43.0% | +10.7 points (95% CI +7.5 to +13.8 points) | 1164 | 243 / 119 |
| b-siglip2 vs A | hit@10 | 60.6% | 51.7% | +8.8 points (95% CI +5.8 to +11.9 points) | 1164 | 222 / 119 |
| b-siglip2 vs A | mrr@100 | 0.423 | 0.332 | +0.091 (95% CI +0.065 to +0.117) | 1164 | n/a |
| B vs A | total_ms | 288 ms | 2482 ms | -2187 ms (95% CI -2214 to -2153 ms) | 1162 | 100% B faster |
| C vs A | total_ms | 268 ms | 2482 ms | -2205 ms (95% CI -2230 to -2174 ms) | 1162 | 100% C faster |
| C vs B | search_ms | 4 ms | 26 ms | -20 ms (95% CI -21 to -20 ms) | 1164 | 100% C faster |
| A+R vs A | total_ms | 2950 ms | 2482 ms | +458 ms (95% CI +456 to +460 ms) | 1162 | 0% A+R faster |
| A+R vs B | total_ms | 2950 ms | 288 ms | +2650 ms (95% CI +2615 to +2681 ms) | 1162 | 0% A+R faster |
| A+R vs C | total_ms | 2950 ms | 268 ms | +2671 ms (95% CI +2636 to +2698 ms) | 1162 | 0% A+R faster |
| b-dinov2 vs B | total_ms | 94 ms | 288 ms | -197 ms (95% CI -199 to -196 ms) | 1164 | 100% b-dinov2 faster |
| b-dinov2 vs A | total_ms | 94 ms | 2482 ms | -2392 ms (95% CI -2417 to -2361 ms) | 1162 | 100% b-dinov2 faster |
| b-siglip2 vs B | total_ms | 237 ms | 288 ms | -55 ms (95% CI -58 to -54 ms) | 1164 | 99.3% b-siglip2 faster |
| b-siglip2 vs A | total_ms | 237 ms | 2482 ms | -2246 ms (95% CI -2275 to -2220 ms) | 1162 | 100% b-siglip2 faster |

The `search_ms` contrast (C vs B) compares local index scan time only; the shared query-image embedding is not involved.

## A3. Pre-registered tests

This run is not confirmatory, so it has no pre-registered tests and no p-value is shown.

## A4. Latency

| System | Stage | Latency-eligible queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|---|
| A | total | 1162 | 2482 ms (2454–2510) | 3198 ms (3134–3251) (approximate) |
| A | caption |  | 2285 ms (2255–2314) | 2996 ms (2942–3049) (approximate) |
| A | embed |  | 183 ms (182–184) | 212 ms (210–215) (approximate) |
| A | search |  | 6 ms (6–7) | 11 ms (11–11) (approximate) |
| A+R | total | 1162 | 2950 ms (2915–2978) | 3655 ms (3600–3716) (approximate) |
| A+R | caption |  | 2285 ms (2255–2314) | 2996 ms (2942–3049) (approximate) |
| A+R | embed |  | 183 ms (182–184) | 212 ms (210–215) (approximate) |
| A+R | search |  | 6 ms (6–7) | 11 ms (11–11) (approximate) |
| A+R | rerank |  | 458 ms (456–460) | 527 ms (520–533) (approximate) |
| B | total | 1164 | 288 ms (287–290) | 339 ms (333–345) (approximate) |
| B | embed |  | 263 ms (262–265) | 315 ms (307–321) (approximate) |
| B | search |  | 26 ms (25–26) | 33 ms (32–33) (approximate) |
| C | total | 1164 | 268 ms (267–269) | 320 ms (312–327) (approximate) |
| C | embed |  | 263 ms (262–265) | 315 ms (307–321) (approximate) |
| C | search |  | 4 ms (4–4) | 10 ms (10–10) (approximate) |
| b-dinov2 | total | 1164 | 94 ms (93–94) | 118 ms (113–122) (approximate) |
| b-dinov2 | preprocess |  | 5 ms (5–5) | 9 ms (9–10) (approximate) |
| b-dinov2 | embed |  | 82 ms (79–83) | 100 ms (97–106) (approximate) |
| b-dinov2 | search |  | 7 ms (7–7) | 11 ms (11–11) (approximate) |
| b-siglip2 | total | 1164 | 237 ms (235–238) | 254 ms (252–256) (approximate) |
| b-siglip2 | preprocess |  | 7 ms (6–7) | 13 ms (12–13) (approximate) |
| b-siglip2 | embed |  | 222 ms (220–223) | 234 ms (233–236) (approximate) |
| b-siglip2 | search |  | 9 ms (9–9) | 11 ms (11–11) (approximate) |

An interval marked approximate is a percentile bootstrap interval for a tail quantile, which is unstable on skewed API latencies, so no conclusion rests on a p95 interval alone.

![Latency ECDF](plots/latency_ecdf.png) ([SVG](plots/latency_ecdf.svg))

**Connection reuse**

| System | Share of fresh connections | Stale reconnects |
|---|---|---|
| A | 0.1% | 0 |
| A+R | 0.1% | 0 |
| B | 0.0% | 0 |
| C | 0.0% | 0 |
| b-dinov2 | n/a | 0 |
| b-siglip2 | n/a | 0 |

## A5. Cost

The breakdown prices each component (usage times the listed price) per 1,000 queries; the mean usage per completed query is in the second table.

| System | Cost per 1,000 queries (95% CI) | Breakdown | Completed queries |
|---|---|---|---|
| A | $2.602 ($2.595–$2.608) | embed $0.011, vlm_input $0.932, vlm_output $1.658 | 1164 |
| A+R | $3.841 ($3.832–$3.851) | embed $0.011, rerank $1.240, vlm_input $0.932, vlm_output $1.658 | 1164 |
| B | $0.103 ($0.103–$0.103) | embed $0.103 | 1164 |
| C | $0.103 ($0.103–$0.103) | embed $0.103 | 1164 |
| b-dinov2 | GPU range: lower bound $0.035 ($0.034–$0.035); dedicated GPU: 1000 queries/day $37.44, 10000 queries/day $3.74 | n/a | 1164 |
| b-siglip2 | GPU range: lower bound $0.095 ($0.094–$0.095); dedicated GPU: 1000 queries/day $37.44, 10000 queries/day $3.74 | n/a | 1164 |

![Cost per 1,000](plots/cost_per_1000.png) ([SVG](plots/cost_per_1000.svg))

**Mean usage per completed query** (tokens and billed units, by `per_query` column)

| System | Column | Mean |
|---|---|---|
| A | a_embed_tokens | 93.5 |
| A | a_vlm_input_tokens | 466.0 |
| A | a_vlm_output_tokens | 165.8 |
| A+R | a_embed_tokens | 93.5 |
| A+R | a_vlm_input_tokens | 466.0 |
| A+R | a_vlm_output_tokens | 165.8 |
| A+R | r_billed | 24798.8 |

**Cost differences** (mean paired difference of per-query cost per 1,000; no test)

| Contrast | First system | Second system | Difference (95% CI) | Queries |
|---|---|---|---|---|
| B vs A | $0.103 | $2.602 | -2.498 USD (-2.505 to -2.492) | 1164 |
| C vs A | $0.103 | $2.602 | -2.498 USD (-2.505 to -2.492) | 1164 |
| C vs B | $0.103 | $0.103 | +0.000 USD (+0.000 to +0.000) | 1164 |
| A+R vs A | $3.841 | $2.602 | +1.240 USD (+1.234 to +1.246) | 1164 |
| A+R vs B | $3.841 | $0.103 | +3.738 USD (+3.729 to +3.747) | 1164 |
| A+R vs C | $3.841 | $0.103 | +3.738 USD (+3.729 to +3.747) | 1164 |

**GPU price:** the GPU seconds of the open-weight variants were measured on Apple M1 Pro (mps) and are priced as Apple M2 Pro (AWS mac2-m2pro Dedicated Host, on demand) at $1.56 per hour; latency and GPU seconds describe the measured machine and are not comparable across devices.

**Actual spend of this run:** $4.671 in total (measured $4.592, warmup $0.079); local GPU seconds 352.8.

**One-time indexing cost** (paid: what this build was billed; from scratch: what it would cost without any cache hit)

| Index | Paid tokens | Paid calls | Paid cost | From-scratch tokens | From-scratch cost | Wall seconds | Rows | Duplicate rows |
|---|---|---|---|---|---|---|---|---|
| image | 2190484 | 386 | $0.876 | 2190484 | $0.876 | 6147.7 | 45596 | 8770 |
| image__b-dinov2 | n/a | 578 | $0.679 | n/a | $0.679 | 1666.4 | 45596 | 8770 |
| image__b-siglip2 | n/a | 578 | $2.927 | n/a | $2.927 | 6937.6 | 45596 | 8770 |
| text | 1025002 | 76 | $0.123 | 1025002 | $0.123 | 237.6 | 7075 | 37 |

## A6. Results for variants

Variants run: b-dinov2, b-siglip2. They appear in the tables above under their IDs; all their contrasts are exploratory.

Related runs, each with its own analysis and report; none of their figures are used here:

- [20261215T150512Z](../../20261215T150512Z/report/report.md)

## A7. Errors, retries and refusals

| System | Failures | Refusals | Retries | Excluded from latency: failure | refusal | cache hit | retry |
|---|---|---|---|---|---|---|---|
| A | 0 | 0 | 2 | 0 | 0 | 0 | 2 |
| A+R | 0 | 0 | 2 | 0 | 0 | 0 | 2 |
| B | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| b-dinov2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| b-siglip2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Excluded and refused queries** (the IDs behind the counts above)

| System | Reason | Query IDs |
|---|---|---|
| A | transport failure in the system's chain (scored as a miss) | none |
| A | caption refused (scored as a miss; stays in the examples) | none |
| A+R | transport failure in the system's chain (scored as a miss) | none |
| A+R | caption refused (scored as a miss; stays in the examples) | none |
| B | transport failure in the system's chain (scored as a miss) | none |
| C | transport failure in the system's chain (scored as a miss) | none |
| b-dinov2 | transport failure in the system's chain (scored as a miss) | none |
| b-siglip2 | transport failure in the system's chain (scored as a miss) | none |

**Sensitivity: accuracy without the queries that had a transport failure** (1164 queries kept; refusals stay in). Effects and CIs only.

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 43.2% | 24.1% | +19.1 points (95% CI +16.0 to +22.3 points) | 1164 | n/a |
| B vs A | hit@5 | 61.6% | 43.0% | +18.6 points (95% CI +15.5 to +21.6 points) | 1164 | n/a |
| B vs A | hit@10 | 67.5% | 51.7% | +15.8 points (95% CI +12.8 to +18.8 points) | 1164 | n/a |
| B vs A | mrr@100 | 0.514 | 0.332 | +0.182 (95% CI +0.156 to +0.208) | 1164 | n/a |
| C vs A | hit@1 | 19.0% | 24.1% | -5.2 points (95% CI -7.4 to -2.9 points) | 1164 | n/a |
| C vs A | hit@5 | 37.0% | 43.0% | -6.0 points (95% CI -8.6 to -3.4 points) | 1164 | n/a |
| C vs A | hit@10 | 45.2% | 51.7% | -6.5 points (95% CI -9.2 to -3.9 points) | 1164 | n/a |
| C vs A | mrr@100 | 0.278 | 0.332 | -0.054 (95% CI -0.072 to -0.035) | 1164 | n/a |
| C vs B | hit@1 | 19.0% | 43.2% | -24.2 points (95% CI -27.1 to -21.3 points) | 1164 | n/a |
| C vs B | hit@5 | 37.0% | 61.6% | -24.6 points (95% CI -27.5 to -21.6 points) | 1164 | n/a |
| C vs B | hit@10 | 45.2% | 67.5% | -22.3 points (95% CI -25.3 to -19.3 points) | 1164 | n/a |
| C vs B | mrr@100 | 0.278 | 0.514 | -0.236 (95% CI -0.260 to -0.212) | 1164 | n/a |
| A+R vs A | hit@1 | 24.6% | 24.1% | +0.4 points (95% CI -1.6 to +2.5 points) | 1164 | n/a |
| A+R vs A | hit@5 | 42.9% | 43.0% | -0.2 points (95% CI -2.3 to +2.0 points) | 1164 | n/a |
| A+R vs A | hit@10 | 49.3% | 51.7% | -2.4 points (95% CI -4.5 to -0.4 points) | 1164 | n/a |
| A+R vs A | mrr@100 | 0.334 | 0.332 | +0.002 (95% CI -0.013 to +0.018) | 1164 | n/a |
| A+R vs B | hit@1 | 24.6% | 43.2% | -18.6 points (95% CI -21.9 to -15.5 points) | 1164 | n/a |
| A+R vs B | hit@5 | 42.9% | 61.6% | -18.7 points (95% CI -21.8 to -15.6 points) | 1164 | n/a |
| A+R vs B | hit@10 | 49.3% | 67.5% | -18.2 points (95% CI -21.2 to -15.2 points) | 1164 | n/a |
| A+R vs B | mrr@100 | 0.334 | 0.514 | -0.180 (95% CI -0.207 to -0.153) | 1164 | n/a |
| A+R vs C | hit@1 | 24.6% | 19.0% | +5.6 points (95% CI +3.0 to +8.1 points) | 1164 | n/a |
| A+R vs C | hit@5 | 42.9% | 37.0% | +5.8 points (95% CI +2.9 to +8.8 points) | 1164 | n/a |
| A+R vs C | hit@10 | 49.3% | 45.2% | +4.1 points (95% CI +1.2 to +7.0 points) | 1164 | n/a |
| A+R vs C | mrr@100 | 0.334 | 0.278 | +0.056 (95% CI +0.035 to +0.077) | 1164 | n/a |
| b-dinov2 vs B | hit@1 | 35.4% | 43.2% | -7.8 points (95% CI -10.9 to -4.8 points) | 1164 | n/a |
| b-dinov2 vs B | hit@5 | 48.3% | 61.6% | -13.3 points (95% CI -16.2 to -10.5 points) | 1164 | n/a |
| b-dinov2 vs B | hit@10 | 54.5% | 67.5% | -13.1 points (95% CI -15.6 to -10.5 points) | 1164 | n/a |
| b-dinov2 vs B | mrr@100 | 0.416 | 0.514 | -0.098 (95% CI -0.123 to -0.072) | 1164 | n/a |
| b-dinov2 vs A | hit@1 | 35.4% | 24.1% | +11.3 points (95% CI +8.1 to +14.4 points) | 1164 | n/a |
| b-dinov2 vs A | hit@5 | 48.3% | 43.0% | +5.2 points (95% CI +1.9 to +8.5 points) | 1164 | n/a |
| b-dinov2 vs A | hit@10 | 54.5% | 51.7% | +2.7 points (95% CI -0.4 to +5.9 points) | 1164 | n/a |
| b-dinov2 vs A | mrr@100 | 0.416 | 0.332 | +0.085 (95% CI +0.056 to +0.112) | 1164 | n/a |
| b-siglip2 vs B | hit@1 | 32.6% | 43.2% | -10.6 points (95% CI -13.6 to -7.6 points) | 1164 | n/a |
| b-siglip2 vs B | hit@5 | 53.7% | 61.6% | -7.9 points (95% CI -10.6 to -5.2 points) | 1164 | n/a |
| b-siglip2 vs B | hit@10 | 60.6% | 67.5% | -7.0 points (95% CI -9.5 to -4.5 points) | 1164 | n/a |
| b-siglip2 vs B | mrr@100 | 0.423 | 0.514 | -0.091 (95% CI -0.115 to -0.067) | 1164 | n/a |
| b-siglip2 vs A | hit@1 | 32.6% | 24.1% | +8.5 points (95% CI +5.5 to +11.5 points) | 1164 | n/a |
| b-siglip2 vs A | hit@5 | 53.7% | 43.0% | +10.7 points (95% CI +7.5 to +13.8 points) | 1164 | n/a |
| b-siglip2 vs A | hit@10 | 60.6% | 51.7% | +8.8 points (95% CI +5.8 to +11.9 points) | 1164 | n/a |
| b-siglip2 vs A | mrr@100 | 0.423 | 0.332 | +0.091 (95% CI +0.065 to +0.117) | 1164 | n/a |

**Sensitivity: latency with retried queries included.** Effects and CIs only.

| System | Queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|
| A | 1164 | 2483 ms (2454–2510) | 3201 ms (3140–3255) (approximate) |
| A+R | 1164 | 2952 ms (2916–2979) | 3656 ms (3605–3721) (approximate) |
| B | 1164 | 288 ms (287–290) | 339 ms (333–345) (approximate) |
| C | 1164 | 268 ms (267–269) | 320 ms (312–327) (approximate) |
| b-dinov2 | 1164 | 94 ms (93–94) | 118 ms (113–122) (approximate) |
| b-siglip2 | 1164 | 237 ms (235–238) | 254 ms (252–256) (approximate) |

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | total_ms_incl_retries | 288 ms | 2483 ms | -2188 ms (95% CI -2214 to -2154 ms) | 1164 | 100% B faster |
| C vs A | total_ms_incl_retries | 268 ms | 2483 ms | -2206 ms (95% CI -2231 to -2174 ms) | 1164 | 100% C faster |
| A+R vs A | total_ms_incl_retries | 2952 ms | 2483 ms | +458 ms (95% CI +456 to +460 ms) | 1164 | 0% A+R faster |
| A+R vs B | total_ms_incl_retries | 2952 ms | 288 ms | +2650 ms (95% CI +2616 to +2682 ms) | 1164 | 0% A+R faster |
| A+R vs C | total_ms_incl_retries | 2952 ms | 268 ms | +2671 ms (95% CI +2638 to +2699 ms) | 1164 | 0% A+R faster |
| b-dinov2 vs B | total_ms_incl_retries | 94 ms | 288 ms | -197 ms (95% CI -199 to -196 ms) | 1164 | 100% b-dinov2 faster |
| b-dinov2 vs A | total_ms_incl_retries | 94 ms | 2483 ms | -2393 ms (95% CI -2419 to -2362 ms) | 1164 | 100% b-dinov2 faster |
| b-siglip2 vs B | total_ms_incl_retries | 237 ms | 288 ms | -55 ms (95% CI -58 to -54 ms) | 1164 | 99.3% b-siglip2 faster |
| b-siglip2 vs A | total_ms_incl_retries | 237 ms | 2483 ms | -2247 ms (95% CI -2277 to -2220 ms) | 1164 | 100% b-siglip2 faster |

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
| B vs A | 33.0% | 303 | 81 |
| C vs A | 15.5% | 60 | 120 |

## A9. Hit@1 by product type

Hit@1 for the 10 most frequent product types among the run's queries; exploratory, CIs only.

| Product type | Queries | A | B | C |
|---|---|---|---|---|
| WALL\_ART | 142 | 22.5% (15.5–29.6%) | 28.9% (21.8–36.6%) | 26.1% (19.0–33.1%) |
| CHAIR | 118 | 18.6% (11.9–26.3%) | 47.5% (38.1–56.8%) | 14.4% (8.5–21.2%) |
| TABLE | 116 | 22.4% (15.5–30.2%) | 52.6% (44.0–61.2%) | 12.9% (6.9–19.0%) |
| SOFA | 87 | 9.2% (3.4–16.1%) | 21.8% (13.8–31.0%) | 6.9% (2.3–12.6%) |
| HOME\_FURNITURE\_AND\_DECOR | 80 | 20.0% (11.2–28.7%) | 36.2% (26.2–46.2%) | 11.2% (5.0–18.8%) |
| LAMP | 61 | 13.1% (4.9–21.3%) | 41.0% (29.5–54.1%) | 9.8% (3.3–18.0%) |
| RUG | 51 | 11.8% (3.9–21.6%) | 31.4% (19.6–45.1%) | 3.9% (0.0–9.8%) |
| PILLOW | 46 | 23.9% (13.0–37.0%) | 45.7% (30.4–60.9%) | 23.9% (13.0–37.0%) |
| LIGHT\_FIXTURE | 43 | 27.9% (16.3–41.9%) | 39.5% (25.6–53.5%) | 20.9% (9.3–32.6%) |
| STOOL\_SEATING | 42 | 23.8% (11.9–38.1%) | 71.4% (57.1–85.7%) | 11.9% (2.4–21.4%) |

## A10. Caption variability

No caption variability run was given.

## A11. Manifest

- **embedding\_dimension:** `2048`
- **faiss\_threads:** `1`
- **git\_commit:** `"fbbea3f521c29558d9e7a92e28e40dac54027ae8"`
- **gpu:** `{"cuda": null, "device": "mps", "driver": "15.4.1", "dtype": "fp16", "torch": "2.15.0", "transformers": "5.27.1", "type": "Apple M1 Pro"}`
- **host:** `{"cpu_count": 10, "machine": "arm64", "platform": "macOS-15.4.1-arm64-arm-64bit-Mach-O"}`
- **indexes:** `["text-small-mvr-embed-v5.0-pro-6e8c6956", "image-small-mvr-small-embed-v5.0-pro-12239c08", "image-small-mvr-small-facebook--dinov2-large-6e60fdee", "image-small-mvr-small-google--siglip2-so400m-patch14-384-cf4d8dbf"]`
- **library\_versions:** `{"faiss": "1.16.1", "numpy": "2.5.5", "python": "3.13.12"}`
- **models:** `{"embed": {"model_id": "embed-v5.0-pro", "provider": "cohere"}, "rerank": {"model_id": "rerank-v5.0-pro", "provider": "cohere"}, "vlm": {"extra_params": {"thinking": {"type": "between_tools"}}, "max_tokens": 300, "model_id": "claude-sonnet-5-5", "provider": "anthropic", "temperature": null}}`
- **prices:** `{"currency": "USD", "gpu": {"price_per_hour": 1.56, "type": "Apple M2 Pro (AWS mac2-m2pro Dedicated Host, on demand)"}, "looked_up": {"claude-opus-5-5": "2026-12-15", "claude-sonnet-5-5": "2026-12-14", "embed-v5.0-pro": "2026-12-14", "rerank-v5.0-fast": "2026-12-14", "rerank-v5.0-pro": "2026-12-14"}}`
- **prompt:** `{"file": "prompts/caption_v1.txt", "sha256": "aa2c6a53ed0d1c5be820960cb50ac776cf1b1e32fa502730a7ad2bb3f663d26d"}`
- **rerank\_billing\_unit:** `"tokens"`
- **resolved\_models:** `{"b-dinov2": {"device": "mps", "dimension": 1024, "hf_model": "facebook/dinov2-large", "processor_class": "BitImageProcessorPil", "revision": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"}, "b-siglip2": {"device": "mps", "dimension": 1152, "hf_model": "google/siglip2-so400m-patch14-384", "processor_class": "SiglipImageProcessorPil", "revision": "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"}}`
- **run\_mode:** `"measured"`
- **seed:** `20261212`
- **sessions:** `[{"ended_at": "2026-12-16T08:30:46Z", "session": 0, "started_at": "2026-12-16T07:14:17Z"}]`
- **variants:** `["b-dinov2", "b-siglip2"]`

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
- **Small catalog images handicap `b-siglip2`**: The model expects 384 px images. At the default `small` resolution the catalog images (long side at most 256 px) are enlarged to that size, which adds no detail, while the query photos are reduced to it. Its accuracy may be higher with larger catalog images.
- **The systems index their catalog differently** (one vector per image with max-sim for B, one text vector per product for A, A+R and C), as each would in a typical implementation.
- **Query count is limited** by the number of ABO groups with 3D models. Small accuracy differences may be undetectable.
- **Open-weight variant costs are a range** and depend on traffic.

The data (Amazon Berkeley Objects) is treated as non-commercial, under CC BY-NC 4.0 terms: the bucket's files say CC BY 4.0, the AWS registry says CC BY-NC 4.0, and the owner decided to apply the stricter terms.
