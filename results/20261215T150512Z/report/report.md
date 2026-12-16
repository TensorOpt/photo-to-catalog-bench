# Report: run 20261215T150512Z

## What was compared

A customer sends a photo of a product and the shop must find that product in its catalog. This report compares four ways of doing it on 1164 test photos, computer renders of the catalog products, searched against the whole catalog: Describe the photo, then search the text (A), A plus reranking (A+R), Search the catalog photos (B), Match the photo to the catalog text (C). It measures how often each finds the right product, how fast it answers and what it costs.

## Results

|  | Describe the photo, then search the text (A) | A plus reranking (A+R) | Search the catalog photos (B) | Match the photo to the catalog text (C) |
|---|---|---|---|---|
| Found the right product first | 18% (16–20%) | 18% (16–20%) | 37% (34–40%) | 13% (11–15%) |
| Found it in the first five | 37% (34–40%) | 37% (34–40%) | 57% (54–60%) | 31% (28–33%) |
| Found it in the first ten | 46% (44–49%) | 45% (42–48%) | 62% (60–65%) | 38% (36–41%) |
| Typical response time | 2.50 s | 2.97 s | 0.38 s | 0.29 s |
| Slowest 5% of responses (approximate) | 3.29 s | 3.80 s | 0.48 s | 0.40 s |
| Cost per 1,000 searches | $2.61 ($2.60–$2.61) | $3.83 ($3.82–$3.84) | $0.10 ($0.10–$0.10) | $0.10 ($0.10–$0.10) |
| Extra index needed | No | No | Yes (catalog images) | No (reuses A's) |

Figures in brackets are 95% bootstrap confidence intervals; plots are in the technical appendix ([accuracy](plots/hit_at_k.png), [latency](plots/latency_ecdf.png), [cost](plots/cost_per_1000.png)).

## How the systems differ

Each sentence gives the size of the difference with its confidence interval; "holds up" means exactly the Holm-adjusted significance decision of the pre-registered tests, which the interval does not override. A+R is exploratory, so its differences come without a verdict.

- Found the right product first: B 36.8% versus A 18.0%; difference (B minus A) +18.7 points (95% CI +15.5 to +21.8 points), over 1164 queries. In 300 queries only B was right, in 82 only A. This holds up statistically (Holm-adjusted).
- Found the right product first: C 13.2% versus A 18.0%; difference (C minus A) -4.8 points (95% CI -7.0 to -2.6 points), over 1164 queries. In 56 queries only C was right, in 112 only A. This holds up statistically (Holm-adjusted).
- Found it in the first five: B 57.2% versus A 37.1%; difference (B minus A) +20.1 points (95% CI +17.0 to +23.2 points), over 1164 queries. In 302 queries only B was right, in 68 only A. This holds up statistically (Holm-adjusted).
- Mean reciprocal rank (MRR@100): B 0.458 versus A 0.271; difference (B minus A) +0.187 (95% CI +0.160 to +0.213), over 1164 queries. This holds up statistically (Holm-adjusted).
- Total response time: per query, B was faster than A in 99.8% of queries; the median per-query difference (B minus A) was -2096 ms (95% CI -2126 to -2079 ms), over 1161 queries. This holds up statistically (Holm-adjusted).
- Found it in the first five: C 30.8% versus A 37.1%; difference (C minus A) -6.4 points (95% CI -8.9 to -3.8 points), over 1164 queries. In 78 queries only C was right, in 152 only A. This holds up statistically (Holm-adjusted).
- Mean reciprocal rank (MRR@100): C 0.218 versus A 0.271; difference (C minus A) -0.053 (95% CI -0.070 to -0.035), over 1164 queries. This holds up statistically (Holm-adjusted).
- Total response time: per query, C was faster than A in 99.8% of queries; the median per-query difference (C minus A) was -2185 ms (95% CI -2216 to -2163 ms), over 1161 queries. This holds up statistically (Holm-adjusted).
- Found the right product first: A+R 17.7% versus A 18.0%; difference (A+R minus A) -0.3 points (95% CI -2.4 to +1.8 points), over 1164 queries. In 77 queries only A+R was right, in 81 only A.
- Total response time: per query, A+R was faster than A in 0% of queries; the median per-query difference (A+R minus A) was +460 ms (95% CI +458 to +462 ms), over 1161 queries.
- Found the right product first: A+R 17.7% versus B 36.8%; difference (A+R minus B) -19.1 points (95% CI -22.2 to -15.9 points), over 1164 queries. In 79 queries only A+R was right, in 301 only B.
- Total response time: per query, A+R was faster than B in 0.2% of queries; the median per-query difference (A+R minus B) was +2575 ms (95% CI +2552 to +2605 ms), over 1161 queries.
- Found the right product first: A+R 17.7% versus C 13.2%; difference (A+R minus C) +4.5 points (95% CI +2.1 to +6.9 points), over 1164 queries. In 126 queries only A+R was right, in 74 only C.
- Total response time: per query, A+R was faster than C in 0.2% of queries; the median per-query difference (A+R minus C) was +2663 ms (95% CI +2643 to +2693 ms), over 1161 queries.

## Side-by-side examples

Queries with a transport failure are left out of every bucket (they are counted in the appendix). A refused caption stays eligible: refusing is real behaviour of A. "Right" means the right product was found first (Hit@1), "wrong" means it was not. Four buckets are filled in this order: B right and A wrong, A right and B wrong, C right and A wrong, A right and C wrong. Within a bucket the queries are shuffled with a fixed seed and taken in that order, skipping any query an earlier bucket already took, until the bucket's quota is filled or the bucket is exhausted. Quotas (B right, A wrong: up to 3; A right, B wrong: up to 1; C right, A wrong: up to 3; A right, C wrong: up to 1). Nothing is picked by hand.

| Bucket | Queries in the bucket | Shown |
|---|---|---|
| B right, A wrong | 300 | 3 |
| A right, B wrong | 82 | 1 |
| C right, A wrong | 56 | 3 |
| A right, C wrong | 112 | 1 |

#### Example 1: B right, A wrong (`mvr-afb4a7d513899e63`)

Query photo: ![query photo](assets/e3ba5213cf62df46.jpg)

Caption by A: Floor chair (legless adjustable lounge seat) in heathered grey woven fabric upholstery, likely polyester or linen-blend. Features a curved, reclined backrest joined to a wide padded seat with visible quilted panel stitching and piped seams. Rounded, softly cushioned edges and a low-profile, compact silhouette suited to meditation, gaming, or casual reading. Appears to have a folding back mechanism. No brand name, logo, or text visible. Neutral mid-grey colour with subtle speckled texture.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/38ca87269434f60c.jpg)<br>Amazonbasics Swivel Foam Lounge Chair - with Headrest, Adjustable, Grey | ![](assets/a45b94497307687a.jpg)<br>Strathwood Basics Anti-Gravity Adjustable Recliner Chair, Gray | ![](assets/a93a4ad0d2837a32.jpg)<br>Amazon Brand – Stone & Beam Appleton Farmhouse Recliner, 35"W, Grey Linen |
| B | ![](assets/8820276ee86a1fc5.jpg)<br>Amazonbasics Adjustable Foam Floor Sofa - Grey (correct) | ![](assets/895ed1f69e719ef5.jpg)<br>Ravenna Home Breckenridge Upholstered Rocking Recliner Chair with Swivel, 37"W, Beige | ![](assets/2f297287aafa8e5d.jpg)<br>Alkove Modular Sofa |
| C | ![](assets/a45b94497307687a.jpg)<br>Strathwood Basics Anti-Gravity Adjustable Recliner Chair, Gray | ![](assets/cc032723b1c7978c.jpg)<br>Amazon Brand – Ravenna Home Wingback Swivel Glider Recliner Chair, 33.5"W, Light Grey | ![](assets/448a9489ad85b25b.jpg)<br>Amazon Brand – Ravenna Home Wingback Swivel Glider Recliner Chair, 33.5"W, Grey |

Correct product (the listing the photo was made from): Amazonbasics Adjustable Foam Floor Sofa - Grey (`B07Q2PCN2H@amazon.com`) ![](assets/8820276ee86a1fc5.jpg). Its group has 1 other listing(s).

#### Example 2: B right, A wrong (`mvr-87ec871aa61893d6`)

Query photo: ![query photo](assets/8168a909570c45c5.jpg)

Caption by A: Vintage-style swivel office desk chair with a high, curved wingback-inspired backrest and rounded, padded seat. Upholstered in textured woven fabric in muted burgundy-brown tweed with subtle reddish flecks. Features a central pedestal column on a five-prong star base in dark stained mahogany wood, finished with small caster wheels. Classic traditional/antique design with tapered contoured back and tufting-free smooth panels. No brand name, logo, or visible text is shown.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/87ef1926f524ae70.jpg)<br>AmazonBasics Classic, Adjustable, Swivel Office Desk Chair with Casters and Twill Fabric, Brick Red | ![](assets/0c6e3ed352450bde.jpg)<br>AmazonBasics Classic Adjustable Office Desk Chair - Twill Fabric, Brick Red, BIFMA Certified (Renewed) | ![](assets/d9d3a4722f613a98.jpg)<br>AmazonBasics High-Back Executive Swivel Office Desk Chair with Ribbed Puresoft Upholstery - Brick Red, Lumbar Support, Modern Style |
| B | ![](assets/bec683765627dda4.jpg)<br>Stone & Beam Leather Swivel Office Chair on Wheels, 26.4"W, Brown (correct) | ![](assets/4ec3c2af635e92a4.jpg)<br>Stone & Beam Modern Swivel Chair, 22.8"W, Brown | ![](assets/cb39737fd6d1ec74.jpg)<br>Stone & Beam Modern Swivel Chair, 22.8"W, Brown (Renewed) |
| C | ![](assets/9ae9ebe2c5d32344.jpg)<br>AmazonBasics Big & Tall Executive Computer Desk Chair - Adjustable with Armrest, 350-Pound Capacity - Brown with Pewter Finish (Renewed) | ![](assets/188eda22ac2fa15f.jpg)<br>Amazon Brand – Rivet Mid-Century Bonded Leather Swivel Office Chair with Chrome Metal Base, 22.8"W, Saddle Brown | ![](assets/4fe13befa2793041.jpg)<br>AmazonBasics High-Back Bonded Leather Executive Office Computer Desk Chair - Brown |

Correct product (the listing the photo was made from): Stone & Beam Leather Swivel Office Chair on Wheels, 26.4"W, Brown (`B075Z6S8FF@amazon.com`) ![](assets/bec683765627dda4.jpg).

#### Example 3: B right, A wrong (`mvr-97e158c6505c1aec`)

Query photo: ![query photo](assets/a906ad44709415dd.jpg)

Caption by A: Black bonded leather executive office chair with a high, rounded-top backrest featuring a diamond-quilted lumbar insert and padded side bolsters. Contoured, cushioned seat with waterfall front edge, padded armrests with slim black supports, and a gas-lift swivel base (partially visible). Upholstered in smooth black faux/bonded leather with subtle stitching along the seams. Ergonomic, manager-style design suited for home or office use. No brand name or text visible.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/0a2bbdb362def742.jpg)<br>AmazonCommercial Ergonomic High-Back Bonded Leather Executive Chair with Flip-Up Arms and Lumbar Support, Black | ![](assets/f28ff590fd314d9d.jpg)<br>AmazonBasics Bonded Leather Big & Tall Executive Office Computer Desk Chair, 350-Pound Capacity - Black | ![](assets/42368fa19e7735db.jpg)<br>AmazonCommercial Ergonomic High-Back Rhombus-Stitched Leather Executive Chair, with Flip-up Armrests and Motive Lumbar Support, Grey (correct) |
| B | ![](assets/42368fa19e7735db.jpg)<br>AmazonCommercial Ergonomic High-Back Rhombus-Stitched Leather Executive Chair, with Flip-up Armrests and Motive Lumbar Support, Grey (correct) | ![](assets/4fe13befa2793041.jpg)<br>AmazonBasics High-Back Bonded Leather Executive Office Computer Desk Chair - Brown | ![](assets/e47a66e5b86a8c2b.jpg)<br>UMI. Essentials Ergonomic Office Chair, Desk Chair, Executive Chair |
| C | ![](assets/0a2bbdb362def742.jpg)<br>AmazonCommercial Ergonomic High-Back Bonded Leather Executive Chair with Flip-Up Arms and Lumbar Support, Black | ![](assets/f28ff590fd314d9d.jpg)<br>AmazonBasics Bonded Leather Big & Tall Executive Office Computer Desk Chair, 350-Pound Capacity - Black | ![](assets/42368fa19e7735db.jpg)<br>AmazonCommercial Ergonomic High-Back Rhombus-Stitched Leather Executive Chair, with Flip-up Armrests and Motive Lumbar Support, Grey (correct) |

Correct product (the listing the photo was made from): AmazonCommercial Ergonomic High-Back Rhombus-Stitched Leather Executive Chair, with Flip-up Armrests and Motive Lumbar Support, Grey (`B07V5WKJM4@amazon.com`) ![](assets/42368fa19e7735db.jpg). Its group has 1 other listing(s).

#### Example 4: A right, B wrong (`mvr-592891330a691faa`)

Query photo: ![query photo](assets/17e61d378d15ac61.jpg)

Caption by A: White square coffee table with a thick, flat tabletop and chunky block-style legs on two sides. Features a lower open shelf set between the legs for storage. Appears to be a matte white laminate or painted wood-composite (MDF/particleboard) with a clean, minimalist, modern design. Low-profile living room furniture. No visible brand name, logo, or text. Note: the image appears digitally rendered or overexposed, so the exact material and finish are difficult to confirm.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/de253d1213d3c651.jpg)<br>Amazon Brand - Movian Taro Square Coffee Table with 1-Shelf, 67 x 67 x 30.5 cm, White (correct) | ![](assets/2e42041d3f2b03c1.jpg)<br>Amazon Brand - Movian Square Coffee Table 67x89 | ![](assets/575dd27edd7ece76.jpg)<br>Amazon Brand – Ravenna Home Angela Modern Turned Leg Wood Shelf Storage Coffee Table, 44"W, White |
| B | ![](assets/e3cc60e905d70e87.jpg)<br>Amazon Brand - Movian Belaya Classic Desk with Curved Top, 80 x 160 x 75cm, White | ![](assets/8d5d0816d39e8b68.jpg)<br>Movian Segre Coffee Table 70 x 70 x 29 cm (L x D x H), White | ![](assets/e58006fd25bc808c.jpg)<br>Amazon Brand - Movian Narcea 2-Drawer TV stand with Open Storage Compartments, 168 x 42 x 32 cm, White |
| C | ![](assets/df03548dbaf59fd8.jpg)<br>AmazonBasics Lift-Top Storage Coffee Table, White | ![](assets/8a65500b93b0d6d6.jpg)<br>Amazon Brand - Movian Aggol Lift-Top Coffee Table with 1-Shelf, 50 x 100 x 44cm, White | ![](assets/062d50d35021e6f7.jpg)<br>Amazon Brand - Movian Aggol Lift-Top Coffee Table, 50 x 100 x 44cm, White |

Correct product (the listing the photo was made from): Amazon Brand - Movian Taro Square Coffee Table with 1-Shelf, 67 x 67 x 30.5 cm, White (`B07S6XKT45@amazon.co.uk`) ![](assets/de253d1213d3c651.jpg).

#### Example 5: C right, A wrong (`mvr-caddff0639d128c1`)

Query photo: ![query photo](assets/0a1249840b5a5928.jpg)

Caption by A: Rectangular hanging planter box with a warm reddish-brown stained wood exterior, likely cedar or pine, featuring visible grain and small dark metal fasteners at the corners. Includes a removable black plastic liner insert with a slightly flared rim. Two black metal over-the-rail hooks extend upward from the back for mounting on railings or fences. Slim, elongated trough shape suited for herbs or flowers. No visible brand name, logo, or text.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/8166733670ca69d0.jpg)<br>AmazonBasics Recycled Wood Deck Hanging Planter - 2-Pack, 18.9" x 7.87" x 7.5" (Renewed) | ![](assets/9f2967bedbcedcb9.jpg)<br>AmazonBasics Recycled Wood Deck Hanging Planter - 2-Pack, 18.9" x 7.87" x 7.5" (correct) | ![](assets/05e92743d88f94cc.jpg)<br>AmazonBasics Recycled Wood Rectangular Garden Planter - 27.5” x 9.6” x 33” (correct) |
| B | ![](assets/9f2967bedbcedcb9.jpg)<br>AmazonBasics Recycled Wood Deck Hanging Planter - 2-Pack, 18.9" x 7.87" x 7.5" (correct) | ![](assets/8166733670ca69d0.jpg)<br>AmazonBasics Recycled Wood Deck Hanging Planter - 2-Pack, 18.9" x 7.87" x 7.5" (Renewed) | ![](assets/05e92743d88f94cc.jpg)<br>AmazonBasics Recycled Wood Rectangular Garden Planter - 27.5” x 9.6” x 33” (correct) |
| C | ![](assets/9f2967bedbcedcb9.jpg)<br>AmazonBasics Recycled Wood Deck Hanging Planter - 2-Pack, 18.9" x 7.87" x 7.5" (correct) | ![](assets/8166733670ca69d0.jpg)<br>AmazonBasics Recycled Wood Deck Hanging Planter - 2-Pack, 18.9" x 7.87" x 7.5" (Renewed) | ![](assets/9bde65b29cee019a.jpg)<br>AmazonBasics Recycled Wood Square Garden Planter - 17.75" x 17.75" (correct) |

Correct product (the listing the photo was made from): AmazonBasics Recycled Wood Deck Hanging Planter - 2-Pack, 18.9" x 7.87" x 7.5" (`B07ZVLRCSG@amazon.com`) ![](assets/9f2967bedbcedcb9.jpg). Its group has 4 other listing(s).

#### Example 6: C right, A wrong (`mvr-15c515bc3da3c915`)

Query photo: ![query photo](assets/b7d630af456f953f.jpg)

Caption by A: Wall-mounted cork memo board with light natural wood frame, rectangular landscape format. Burlap-style tan cork surface displays eight black metal binder clips holding assorted postcards or art prints in a two-row grid, featuring geometric quilt patterns, colorful floral designs, botanical green leaf pattern, and illustrated scenes. Clips are evenly spaced for hanging photos, cards, and notes. Slim beveled frame edges, no visible brand name or text. Suitable for home, office, or décor display.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/ba21d32768634e0b.jpg)<br>Amazon Brand – Stone & Beam Decorative Cork Bulletin Board with Rustic White Wood Frame - 25.5 x 37.5 Inch | ![](assets/193acb8d5e1d21cd.jpg)<br>Amazon Brand – Stone & Beam Decorative Cork Bulletin Board with Rustic Silver Wood Frame - 25.5 x 37.5 Inch | ![](assets/0988778417399d92.jpg)<br>AmazonBasics Cork Board, 11 x 17 Inch, 6 Pack |
| B | ![](assets/9c4aa9d16954f0e7.jpg)<br>Amazon Brand – Stone & Beam Modern Multiclip Collage Picture Frame, 26.7"H, White (correct) | ![](assets/0c294237c03e6437.jpg)<br>AmazonBasics Map Push Pins, Plastic Head, Steel Point, Silver, 100-Count | ![](assets/73f318cf5d6b8ee4.jpg)<br>AmazonBasics Map Push Pins, Plastic Head, Steel Point, Silver, 400-Count |
| C | ![](assets/9c4aa9d16954f0e7.jpg)<br>Amazon Brand – Stone & Beam Modern Multiclip Collage Picture Frame, 26.7"H, White (correct) | ![](assets/93520767e77afee1.jpg)<br>Umi. Essentials Collage Photo Frame with 12 Photos 10 x 15 cm Format Black | ![](assets/472b20c396042890.jpg)<br>Amazon Brand - Solimo Collage Photo Frames, Set of 9,Wall Hanging (6 pcs - 5x7 inch, 3 pcs - 8x10 inch),Brown |

Correct product (the listing the photo was made from): Amazon Brand – Stone & Beam Modern Multiclip Collage Picture Frame, 26.7"H, White (`B07B8MWCR8@amazon.com`) ![](assets/9c4aa9d16954f0e7.jpg).

#### Example 7: C right, A wrong (`mvr-2db0997355eece3f`)

Query photo: ![query photo](assets/b520ccdd51af4a6f.jpg)

Caption by A: Square side/accent table with a white marble tabletop featuring soft grey veining, thin slab profile, and a slender light-wood frame in warm honey or natural finish. The legs are narrow and tapered, joined by slim cross stretchers beneath the top. Minimalist mid-century or classic-modern style, suitable for living room, lounge, or hospitality use. No brand name, logo, or text is visible on the product.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/85a08e2c601be3a4.jpg)<br>Amazon Brand – Rivet Mid-Century Modern White Marble and Metal Side End Table, 22", Black &amp; Marble | ![](assets/1d3cb67391eadcc1.jpg)<br>Amazon Brand – Rivet Mid-Century Modern White Marble and Metal Side End Table, 17"W, Black &amp; Marble | ![](assets/764fdd4bc8221874.jpg)<br>Amazon Brand – Rivet Modern White Marble and Metal Side End Table Nightstand, 18"W, Silver &amp; Marble |
| B | ![](assets/504c85eb78dba605.jpg)<br>Amazon Brand - Movian Rome Coffee Table (correct) | ![](assets/ebdbce1d04fb44cd.jpg)<br>Amazon Brand – Ravenna Home Parker Coffee Table, 47.2"W, Marble &amp; Gold | ![](assets/fe69f948f29d4145.jpg)<br>Amazon Brand – Ravenna Home Wood and Metal Detailed Swivel Kitchen Bar Stool |
| C | ![](assets/504c85eb78dba605.jpg)<br>Amazon Brand - Movian Rome Coffee Table (correct) | ![](assets/1d3cb67391eadcc1.jpg)<br>Amazon Brand – Rivet Mid-Century Modern White Marble and Metal Side End Table, 17"W, Black &amp; Marble | ![](assets/85a08e2c601be3a4.jpg)<br>Amazon Brand – Rivet Mid-Century Modern White Marble and Metal Side End Table, 22", Black &amp; Marble |

Correct product (the listing the photo was made from): Amazon Brand - Movian Rome Coffee Table (`B07QVRRMLK@amazon.de`) ![](assets/504c85eb78dba605.jpg). Its group has 5 other listing(s).

#### Example 8: A right, C wrong (`mvr-3df1ec069b985f5e`)

Query photo: ![query photo](assets/9be42e791882bc56.jpg)

Caption by A: Round C-shaped side table (end table) with a white marble or faux-marble top featuring soft gray veining and fine cracks. The top sits on a slim gold-finish metal frame, likely brass-plated or powder-coated steel, with a circular ring base and an open, cantilevered design that slides beside sofas or beds. Contemporary glam style, approximately 24 inches tall. Thin tabletop edge with a metal trim band. No brand name, logo, or text is visible.

| System | 1st | 2nd | 3rd |
|---|---|---|---|
| A | ![](assets/2fb1cff9fef52a28.jpg)<br>UMI. by Amazon Gold Sofa Side Table C Shaped Table Nightstand Modern with Metal Frame for Living Room Bedroom (Marble Top) (correct) | ![](assets/cb4c172c68b4519e.jpg)<br>Amazon Brand – Rivet Nesting Side Table, Set of 2, Circular Modern, Marble and Gold | ![](assets/764fdd4bc8221874.jpg)<br>Amazon Brand – Rivet Modern White Marble and Metal Side End Table Nightstand, 18"W, Silver &amp; Marble |
| B | ![](assets/19548cf1c6ded58c.jpg)<br>Amazon Brand – Stone & Beam Industrial Side Table with Metal Base, 19.69"W, Gold | ![](assets/cb4c172c68b4519e.jpg)<br>Amazon Brand – Rivet Nesting Side Table, Set of 2, Circular Modern, Marble and Gold | ![](assets/2fb1cff9fef52a28.jpg)<br>UMI. by Amazon Gold Sofa Side Table C Shaped Table Nightstand Modern with Metal Frame for Living Room Bedroom (Marble Top) (correct) |
| C | ![](assets/19548cf1c6ded58c.jpg)<br>Amazon Brand – Stone & Beam Industrial Side Table with Metal Base, 19.69"W, Gold | ![](assets/cb4c172c68b4519e.jpg)<br>Amazon Brand – Rivet Nesting Side Table, Set of 2, Circular Modern, Marble and Gold | ![](assets/40f0a7d9c104b3f0.jpg)<br>Amazon Brand - Movian Rom Round Coffee Table, 80 x 80 x 45 cm , Glass Top with Grey/Green Marble Effect/Metal Frame |

Correct product (the listing the photo was made from): UMI. by Amazon Gold Sofa Side Table C Shaped Table Nightstand Modern with Metal Frame for Living Room Bedroom (Marble Top) (`B0861YKM8S@amazon.co.uk`) ![](assets/2fb1cff9fef52a28.jpg). Its group has 1 other listing(s).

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
| A | 18.0% (15.9–20.3%) | 37.1% (34.3–39.9%) | 46.5% (43.6–49.3%) | 0.271 (0.250–0.293) | 71.2% (68.6–73.8%) |
| A+R | 17.7% (15.5–19.9%) | 36.9% (34.1–39.7%) | 45.4% (42.4–48.2%) | 0.271 (0.250–0.293) | 71.2% (68.6–73.8%) |
| B | 36.8% (33.9–39.5%) | 57.2% (54.3–60.1%) | 62.5% (59.5–65.3%) | 0.458 (0.432–0.483) | 79.6% (77.1–81.8%) |
| C | 13.2% (11.3–15.2%) | 30.8% (28.1–33.4%) | 38.4% (35.6–41.2%) | 0.218 (0.199–0.238) | 68.7% (66.1–71.4%) |

Hit@10 was added after the runs and is exploratory: it belongs to no pre-registered family, so its contrasts show effects and confidence intervals only, on every run.

A's Hit@100 is the ceiling of reranking: A+R reorders A's 100 candidates and cannot find a product A's list lacks. A Hit@100 71.2% (68.6–73.8%); A+R Hit@1 17.7% (15.5–19.9%), Hit@5 36.9% (34.1–39.7%).

## A2. Paired differences

**Primary contrasts**

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 36.8% | 18.0% | +18.7 points (95% CI +15.5 to +21.8 points) | 1164 | 300 / 82 |
| C vs A | hit@1 | 13.2% | 18.0% | -4.8 points (95% CI -7.0 to -2.6 points) | 1164 | 56 / 112 |

**Secondary contrasts**

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@5 | 57.2% | 37.1% | +20.1 points (95% CI +17.0 to +23.2 points) | 1164 | 302 / 68 |
| B vs A | mrr@100 | 0.458 | 0.271 | +0.187 (95% CI +0.160 to +0.213) | 1164 | n/a |
| C vs A | hit@5 | 30.8% | 37.1% | -6.4 points (95% CI -8.9 to -3.8 points) | 1164 | 78 / 152 |
| C vs A | mrr@100 | 0.218 | 0.271 | -0.053 (95% CI -0.070 to -0.035) | 1164 | n/a |
| B vs A | total_ms | 378 ms | 2496 ms | -2096 ms (95% CI -2126 to -2079 ms) | 1161 | 99.8% B faster |
| C vs A | total_ms | 295 ms | 2496 ms | -2185 ms (95% CI -2216 to -2163 ms) | 1161 | 99.8% C faster |

**Exploratory contrasts**

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@10 | 62.5% | 46.5% | +16.0 points (95% CI +13.0 to +19.0 points) | 1164 | 265 / 79 |
| C vs A | hit@10 | 38.4% | 46.5% | -8.1 points (95% CI -10.7 to -5.5 points) | 1164 | 74 / 168 |
| C vs B | hit@1 | 13.2% | 36.8% | -23.5 points (95% CI -26.5 to -20.6 points) | 1164 | 42 / 316 |
| C vs B | hit@5 | 30.8% | 57.2% | -26.5 points (95% CI -29.4 to -23.5 points) | 1164 | 36 / 344 |
| C vs B | hit@10 | 38.4% | 62.5% | -24.1 points (95% CI -27.1 to -21.1 points) | 1164 | 44 / 324 |
| C vs B | mrr@100 | 0.218 | 0.458 | -0.240 (95% CI -0.264 to -0.215) | 1164 | n/a |
| A+R vs A | hit@1 | 17.7% | 18.0% | -0.3 points (95% CI -2.4 to +1.8 points) | 1164 | 77 / 81 |
| A+R vs A | hit@5 | 36.9% | 37.1% | -0.2 points (95% CI -2.3 to +2.0 points) | 1164 | 78 / 80 |
| A+R vs A | hit@10 | 45.4% | 46.5% | -1.1 points (95% CI -3.3 to +1.0 points) | 1164 | 72 / 85 |
| A+R vs A | mrr@100 | 0.271 | 0.271 | +0.000 (95% CI -0.016 to +0.016) | 1164 | n/a |
| A+R vs B | hit@1 | 17.7% | 36.8% | -19.1 points (95% CI -22.2 to -15.9 points) | 1164 | 79 / 301 |
| A+R vs B | hit@5 | 36.9% | 57.2% | -20.3 points (95% CI -23.4 to -17.2 points) | 1164 | 71 / 307 |
| A+R vs B | hit@10 | 45.4% | 62.5% | -17.1 points (95% CI -20.0 to -14.1 points) | 1164 | 71 / 270 |
| A+R vs B | mrr@100 | 0.271 | 0.458 | -0.187 (95% CI -0.213 to -0.161) | 1164 | n/a |
| A+R vs C | hit@1 | 17.7% | 13.2% | +4.5 points (95% CI +2.1 to +6.9 points) | 1164 | 126 / 74 |
| A+R vs C | hit@5 | 36.9% | 30.8% | +6.2 points (95% CI +3.5 to +8.8 points) | 1164 | 167 / 95 |
| A+R vs C | hit@10 | 45.4% | 38.4% | +7.0 points (95% CI +4.1 to +9.9 points) | 1164 | 186 / 105 |
| A+R vs C | mrr@100 | 0.271 | 0.218 | +0.053 (95% CI +0.033 to +0.073) | 1164 | n/a |
| C vs B | search_ms | 26 ms | 111 ms | -85 ms (95% CI -89 to -80 ms) | 1164 | 100% C faster |
| A+R vs A | total_ms | 2974 ms | 2496 ms | +460 ms (95% CI +458 to +462 ms) | 1161 | 0% A+R faster |
| A+R vs B | total_ms | 2974 ms | 378 ms | +2575 ms (95% CI +2552 to +2605 ms) | 1161 | 0.2% A+R faster |
| A+R vs C | total_ms | 2974 ms | 295 ms | +2663 ms (95% CI +2643 to +2693 ms) | 1161 | 0.2% A+R faster |

The `search_ms` contrast (C vs B) compares local index scan time only; the shared query-image embedding is not involved.

## A3. Pre-registered tests

| Family | Contrast | Metric | Test | Effect (95% CI) | Statistic | Raw p | Holm-adjusted p | Significant | Discordant (first only / second only) | Queries |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | B vs A | hit@1 | sign-flip permutation | +18.7 points (95% CI +15.5 to +21.8 points) | 0.1873 | <0.0001 | 0.0002 | yes | 300 / 82 | 1164 |
| primary | C vs A | hit@1 | sign-flip permutation | -4.8 points (95% CI -7.0 to -2.6 points) | -0.0481 | <0.0001 | 0.0002 | yes | 56 / 112 | 1164 |
| secondary | B vs A | hit@5 | sign-flip permutation | +20.1 points (95% CI +17.0 to +23.2 points) | 0.2010 | <0.0001 | 0.0004 | yes | 302 / 68 | 1164 |
| secondary | B vs A | mrr@100 | sign-flip permutation | +0.187 (95% CI +0.160 to +0.213) | 0.1867 | <0.0001 | 0.0004 | yes | n/a | 1164 |
| secondary | C vs A | hit@5 | sign-flip permutation | -6.4 points (95% CI -8.9 to -3.8 points) | -0.0636 | <0.0001 | 0.0004 | yes | 78 / 152 | 1164 |
| secondary | C vs A | mrr@100 | sign-flip permutation | -0.053 (95% CI -0.070 to -0.035) | -0.0528 | <0.0001 | 0.0004 | yes | n/a | 1164 |
| secondary | B vs A | total_ms | Wilcoxon signed-rank | -2096 ms (95% CI -2126 to -2079 ms) | 600.0000 | <0.0001 | <0.0001 | yes | n/a | 1161 |
| secondary | C vs A | total_ms | Wilcoxon signed-rank | -2185 ms (95% CI -2216 to -2163 ms) | 362.0000 | <0.0001 | <0.0001 | yes | n/a | 1161 |

Exploratory rows (B vs C, A+R, variants, product types) show effects and CIs only.

The two families are controlled independently, each with Holm-Bonferroni at family-wise alpha 0.05, not gated one after the other, so the chance of at least one false positive across both families together is at most 0.10.

The signed-rank test checks whether the per-query differences are symmetric around zero (its estimand is the pseudomedian of the differences); it does not test whether the two systems' medians are equal. The effect shown next to each p-value is the bootstrap CI of the median per-query difference.

## A4. Latency

| System | Stage | Latency-eligible queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|---|
| A | total | 1161 | 2496 ms (2471–2522) | 3293 ms (3207–3426) (approximate) |
| A | caption |  | 2253 ms (2226–2283) | 3034 ms (2951–3158) (approximate) |
| A | embed |  | 183 ms (183–184) | 218 ms (209–223) (approximate) |
| A | search |  | 49 ms (47–50) | 63 ms (62–64) (approximate) |
| A+R | total | 1161 | 2974 ms (2952–2998) | 3796 ms (3715–3924) (approximate) |
| A+R | caption |  | 2253 ms (2226–2283) | 3034 ms (2951–3158) (approximate) |
| A+R | embed |  | 183 ms (183–184) | 218 ms (209–223) (approximate) |
| A+R | search |  | 49 ms (47–50) | 63 ms (62–64) (approximate) |
| A+R | rerank |  | 460 ms (458–462) | 579 ms (567–590) (approximate) |
| B | total | 1164 | 378 ms (376–380) | 483 ms (474–495) (approximate) |
| B | embed |  | 256 ms (254–257) | 357 ms (350–369) (approximate) |
| B | search |  | 111 ms (109–113) | 143 ms (142–144) (approximate) |
| C | total | 1164 | 295 ms (293–296) | 397 ms (383–408) (approximate) |
| C | embed |  | 256 ms (254–257) | 357 ms (350–369) (approximate) |
| C | search |  | 26 ms (22–28) | 59 ms (58–60) (approximate) |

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
| A | $2.606 ($2.599–$2.612) | embed $0.011, vlm_input $0.932, vlm_output $1.663 | 1164 |
| A+R | $3.833 ($3.824–$3.843) | embed $0.011, rerank $1.228, vlm_input $0.932, vlm_output $1.663 | 1164 |
| B | $0.103 ($0.103–$0.103) | embed $0.103 | 1164 |
| C | $0.103 ($0.103–$0.103) | embed $0.103 | 1164 |

![Cost per 1,000](plots/cost_per_1000.png) ([SVG](plots/cost_per_1000.svg))

**Mean usage per completed query** (tokens and billed units, by `per_query` column)

| System | Column | Mean |
|---|---|---|
| A | a_embed_tokens | 93.6 |
| A | a_vlm_input_tokens | 466.0 |
| A | a_vlm_output_tokens | 166.3 |
| A+R | a_embed_tokens | 93.6 |
| A+R | a_vlm_input_tokens | 466.0 |
| A+R | a_vlm_output_tokens | 166.3 |
| A+R | r_billed | 24552.5 |

**Cost differences** (mean paired difference of per-query cost per 1,000; no test)

| Contrast | First system | Second system | Difference (95% CI) | Queries |
|---|---|---|---|---|
| B vs A | $0.103 | $2.606 | -2.503 USD (-2.509 to -2.496) | 1164 |
| C vs A | $0.103 | $2.606 | -2.503 USD (-2.509 to -2.496) | 1164 |
| C vs B | $0.103 | $0.103 | +0.000 USD (+0.000 to +0.000) | 1164 |
| A+R vs A | $3.833 | $2.606 | +1.228 USD (+1.222 to +1.233) | 1164 |
| A+R vs B | $3.833 | $0.103 | +3.730 USD (+3.721 to +3.740) | 1164 |
| A+R vs C | $3.833 | $0.103 | +3.730 USD (+3.721 to +3.740) | 1164 |

**Actual spend of this run:** $4.660 in total (measured $4.582, warmup $0.077); local GPU seconds 0.0.

**One-time indexing cost** (paid: what this build was billed; from scratch: what it would cost without any cache hit)

| Index | Paid tokens | Paid calls | Paid cost | From-scratch tokens | From-scratch cost | Wall seconds | Rows | Duplicate rows |
|---|---|---|---|---|---|---|---|---|
| image | 15832073 | 3442 | $6.333 | 18022557 | $7.209 | 55635.3 | 583194 | 253026 |
| text | 14366660 | 1266 | $1.724 | 15391662 | $1.847 | 4057.2 | 122573 | 1239 |

The build of `image`, `text` had cache hits: its paid cost is lower than the from-scratch cost, which is what the build would cost without any cache hit.

## A6. Results for variants

No variant was run.

Related runs, each with its own analysis and report; none of their figures are used here:

- [20261215T164356Z](../../20261215T164356Z/report/report.md)
- [20261215T183524Z](../../20261215T183524Z/report/report.md)
- [20261215T195604Z](../../20261215T195604Z/report/report.md)
- [20261216T071351Z](../../20261216T071351Z/report/report.md)

## A7. Errors, retries and refusals

| System | Failures | Refusals | Retries | Excluded from latency: failure | refusal | cache hit | retry |
|---|---|---|---|---|---|---|---|
| A | 0 | 0 | 4 | 0 | 0 | 0 | 3 |
| A+R | 0 | 0 | 5 | 0 | 0 | 0 | 3 |
| B | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Excluded and refused queries** (the IDs behind the counts above)

| System | Reason | Query IDs |
|---|---|---|
| A | transport failure in the system's chain (scored as a miss) | none |
| A | caption refused (scored as a miss; stays in the examples) | none |
| A+R | transport failure in the system's chain (scored as a miss) | none |
| A+R | caption refused (scored as a miss; stays in the examples) | none |
| B | transport failure in the system's chain (scored as a miss) | none |
| C | transport failure in the system's chain (scored as a miss) | none |

**Sensitivity: accuracy without the queries that had a transport failure** (1164 queries kept; refusals stay in). Effects and CIs only.

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | hit@1 | 36.8% | 18.0% | +18.7 points (95% CI +15.5 to +21.8 points) | 1164 | n/a |
| B vs A | hit@5 | 57.2% | 37.1% | +20.1 points (95% CI +17.0 to +23.2 points) | 1164 | n/a |
| B vs A | hit@10 | 62.5% | 46.5% | +16.0 points (95% CI +13.0 to +19.0 points) | 1164 | n/a |
| B vs A | mrr@100 | 0.458 | 0.271 | +0.187 (95% CI +0.160 to +0.213) | 1164 | n/a |
| C vs A | hit@1 | 13.2% | 18.0% | -4.8 points (95% CI -7.0 to -2.6 points) | 1164 | n/a |
| C vs A | hit@5 | 30.8% | 37.1% | -6.4 points (95% CI -8.9 to -3.8 points) | 1164 | n/a |
| C vs A | hit@10 | 38.4% | 46.5% | -8.1 points (95% CI -10.7 to -5.5 points) | 1164 | n/a |
| C vs A | mrr@100 | 0.218 | 0.271 | -0.053 (95% CI -0.070 to -0.035) | 1164 | n/a |
| C vs B | hit@1 | 13.2% | 36.8% | -23.5 points (95% CI -26.5 to -20.6 points) | 1164 | n/a |
| C vs B | hit@5 | 30.8% | 57.2% | -26.5 points (95% CI -29.4 to -23.5 points) | 1164 | n/a |
| C vs B | hit@10 | 38.4% | 62.5% | -24.1 points (95% CI -27.1 to -21.1 points) | 1164 | n/a |
| C vs B | mrr@100 | 0.218 | 0.458 | -0.240 (95% CI -0.264 to -0.215) | 1164 | n/a |
| A+R vs A | hit@1 | 17.7% | 18.0% | -0.3 points (95% CI -2.4 to +1.8 points) | 1164 | n/a |
| A+R vs A | hit@5 | 36.9% | 37.1% | -0.2 points (95% CI -2.3 to +2.0 points) | 1164 | n/a |
| A+R vs A | hit@10 | 45.4% | 46.5% | -1.1 points (95% CI -3.3 to +1.0 points) | 1164 | n/a |
| A+R vs A | mrr@100 | 0.271 | 0.271 | +0.000 (95% CI -0.016 to +0.016) | 1164 | n/a |
| A+R vs B | hit@1 | 17.7% | 36.8% | -19.1 points (95% CI -22.2 to -15.9 points) | 1164 | n/a |
| A+R vs B | hit@5 | 36.9% | 57.2% | -20.3 points (95% CI -23.4 to -17.2 points) | 1164 | n/a |
| A+R vs B | hit@10 | 45.4% | 62.5% | -17.1 points (95% CI -20.0 to -14.1 points) | 1164 | n/a |
| A+R vs B | mrr@100 | 0.271 | 0.458 | -0.187 (95% CI -0.213 to -0.161) | 1164 | n/a |
| A+R vs C | hit@1 | 17.7% | 13.2% | +4.5 points (95% CI +2.1 to +6.9 points) | 1164 | n/a |
| A+R vs C | hit@5 | 36.9% | 30.8% | +6.2 points (95% CI +3.5 to +8.8 points) | 1164 | n/a |
| A+R vs C | hit@10 | 45.4% | 38.4% | +7.0 points (95% CI +4.1 to +9.9 points) | 1164 | n/a |
| A+R vs C | mrr@100 | 0.271 | 0.218 | +0.053 (95% CI +0.033 to +0.073) | 1164 | n/a |

**Sensitivity: latency with retried queries included.** Effects and CIs only.

| System | Queries | Median (95% CI) | p95 (95% CI) |
|---|---|---|---|
| A | 1164 | 2499 ms (2472–2522) | 3306 ms (3228–3438) (approximate) |
| A+R | 1164 | 2976 ms (2953–2999) | 3822 ms (3719–3932) (approximate) |
| B | 1164 | 378 ms (376–380) | 483 ms (474–495) (approximate) |
| C | 1164 | 295 ms (293–296) | 397 ms (383–408) (approximate) |

| Contrast | Metric | First system | Second system | Difference (95% CI) | Queries | Discordant (first only / second only) or share faster |
|---|---|---|---|---|---|---|
| B vs A | total_ms_incl_retries | 378 ms | 2499 ms | -2099 ms (95% CI -2127 to -2079 ms) | 1164 | 99.8% B faster |
| C vs A | total_ms_incl_retries | 295 ms | 2499 ms | -2185 ms (95% CI -2218 to -2163 ms) | 1164 | 99.8% C faster |
| A+R vs A | total_ms_incl_retries | 2976 ms | 2499 ms | +460 ms (95% CI +458 to +462 ms) | 1164 | 0% A+R faster |
| A+R vs B | total_ms_incl_retries | 2976 ms | 378 ms | +2576 ms (95% CI +2554 to +2606 ms) | 1164 | 0.2% A+R faster |
| A+R vs C | total_ms_incl_retries | 2976 ms | 295 ms | +2664 ms (95% CI +2643 to +2694 ms) | 1164 | 0.2% A+R faster |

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
| B vs A | 32.8% | 300 | 82 |
| C vs A | 14.4% | 56 | 112 |

## A9. Hit@1 by product type

Hit@1 for the 10 most frequent product types among the run's queries; exploratory, CIs only.

| Product type | Queries | A | B | C |
|---|---|---|---|---|
| WALL\_ART | 142 | 16.2% (10.6–22.5%) | 23.2% (16.9–30.3%) | 16.2% (10.6–22.5%) |
| CHAIR | 118 | 14.4% (8.5–21.2%) | 38.1% (29.7–47.5%) | 6.8% (2.5–11.9%) |
| TABLE | 116 | 19.0% (12.1–26.7%) | 49.1% (40.5–57.8%) | 12.1% (6.9–18.1%) |
| SOFA | 87 | 6.9% (2.3–12.6%) | 14.9% (8.0–23.0%) | 5.7% (1.1–11.5%) |
| HOME\_FURNITURE\_AND\_DECOR | 80 | 16.2% (8.8–25.0%) | 33.8% (23.8–43.8%) | 7.5% (2.5–13.8%) |
| LAMP | 61 | 18.0% (8.2–27.9%) | 41.0% (29.5–54.1%) | 9.8% (3.3–18.0%) |
| RUG | 51 | 5.9% (0.0–13.7%) | 23.5% (11.8–35.3%) | 3.9% (0.0–9.8%) |
| PILLOW | 46 | 13.0% (4.3–23.9%) | 41.3% (28.3–56.5%) | 15.2% (6.5–26.1%) |
| LIGHT\_FIXTURE | 43 | 20.9% (9.3–32.6%) | 30.2% (16.3–44.2%) | 16.3% (7.0–27.9%) |
| STOOL\_SEATING | 42 | 19.0% (7.1–31.0%) | 66.7% (52.4–81.0%) | 9.5% (2.4–19.0%) |

## A10. Caption variability

Variability run 20261215T182206Z: 100 queries, 3 repeats; its own spend $0.775.

| Measure | Share (95% CI) |
|---|---|
| Top-1 product changes between repeats | 0.600 (0.510–0.700) |
| Hit@1 changes between repeats | 0.070 (0.020–0.120) |
| Caption text changes between repeats | 1.000 (1.000–1.000) |

## A11. Manifest

- **embedding\_dimension:** `2048`
- **faiss\_threads:** `1`
- **git\_commit:** `"69a8aa310700b6e9447d96a053f9cd523ee4b427"`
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
- **sessions:** `[{"ended_at": "2026-12-15T16:17:35Z", "session": 0, "started_at": "2026-12-15T15:05:35Z"}]`
- **variants:** `[]`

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
