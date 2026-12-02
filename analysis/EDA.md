# Preliminary EDA of the circular fashion dataset

The archive contains **3,052 readable garment annotations**, of which **3,051 have both front and back photographs**. It supports exploring how well a photo-based system can reproduce a second-hand sorter's recorded decision. To estimate business value, the team would also need evidence about current sorting speed, error costs or downstream outcomes.

## What one observation represents

Expert sorters at Wargön Innovation AB annotated second-hand garments. Each record describes an item at sorting time. The archive groups front, back and optional brand-label photographs with a JSON annotation by directory and timestamp. The 22 annotation fields describe garment identity and appearance, wear and defects, suggested price, the recorded usage route and annotation metadata. The producer describes price as an indicative band. There is no field for a completed sale, actual sale price or realized route. [Farrukh Nauman, *Clothing Dataset for Second-Hand Fashion*, v1, CC BY 4.0](https://doi.org/10.5281/zenodo.8386668)

The local archive matches the publisher's MD5. All 7,711 JPEGs decoded. One otherwise complete image set has a JSON file with a trailing comma, and one readable annotation has no photos under its item key. The analysis retains that annotation in label totals and excludes the malformed JSON from those totals. Filenames span 74 capture dates from 1 September 2022 to 22 February 2023. The monthly analysis uses the filename date consistently because 321 files disagree with their folder date. [Full archive profile](archive_profile.md)

## What the usage labels show

| Sorter's recorded route | Garments | Share |
| --- | ---: | ---: |
| Export | 1,705 | 55.9% |
| Reuse | 1,125 | 36.9% |
| Recycle | 159 | 5.2% |
| Repair | 63 | 2.1% |

These counts combine six lowercase annotations with their matching route. Always choosing Export would agree with the annotation on **55.9%** of this archive and miss every Repair and Recycle item. This is a descriptive benchmark. The team's operational baseline still depends on what the sorter does today.

Condition is informative, though it does not determine the route. Sorters marked 756 of 776 condition-5 garments for Reuse (97.4%). Among 726 condition-4 garments, they marked 368 for Export and 330 for Reuse. A system that receives only images would have to infer condition itself. Testing it with the human condition score would answer a different question.

## Coverage and data quality

| Finding | Implication |
| --- | --- |
| Only 1,606 labeled garments have a brand photograph (52.6%). | Requiring all three views would discard nearly half the labeled set. Front and back together offer the broadest paired coverage. |
| 109 distinct image hashes recur across item keys, affecting 101 items. | The working set excludes all 101 records. This check covers byte-identical photos, including brand close-ups. |
| October contributes 51 of 63 Repair cases. September and January contribute none. | Report class counts for each evaluation period. A held-out month can contain too few Repair cases to estimate recall. |
| 2,866 items (93.9%) carry the category label `Ladies`. | Overall performance would largely reflect this category. Show counts alongside results for smaller categories. |
| Weight is absent on 741 records and numerically zero on every other record. Damage is blank on 2,354 records, while 404 explicitly say `0`. | Weight has no observed variation where present. Preserve the difference between blank damage and recorded zero. |
| Material has 757 distinct nonempty strings after trimming. The same cotton description appears as both `100%cotton` and `100% cotton`. | Counting raw strings overstates material diversity. Normalize equivalent spellings before comparing material groups. |

## Three-route working dataset

After duplicate exclusion, 2,951 readable records remain, including 2,950 paired with front and back photographs. The notebook allocates the 1,645 remaining Export records across Reuse, Recycle and Repair using the observed non-Export distribution within each condition score. The source annotation, original route, assigned route and imputation flag are retained in `data/processed/circular_fashion_routes_v1.jsonl`. Image paths refer to members of the original archive.

| Route | Observed expert labels | Assigned from Export | Working total |
| --- | ---: | ---: | ---: |
| Reuse | 1,086 | 641 | 1,727 |
| Recycle | 157 | 699 | 856 |
| Repair | 63 | 305 | 368 |

At condition 1, the reference group contains 1 Reuse, 29 Recycle and 1 Repair. The 95 Exports receive 3 Reuse, 89 Recycle and 3 Repair assignments after whole-item rounding. Use observed non-Export labels to evaluate a three-route predictor. A reassigned item's actual downstream route remains unknown.

## Which fields to collect for pricing

The first pricing experiment should use **condition and garment type**, then test **pilling** and use **brand when known**. Across 2,951 garments, holding out each capture month in turn, condition and type gave 77.5% accuracy across three suggested price bands. Adding the expert pilling score raised accuracy to 78.6% and macro F1 from 0.592 to 0.615. Brand improved probability estimates, though it was usable on only 60.5% of records.

**Skip size as a routine pricing question.** A size was usable for 2,409 garments. Adding it to the six current intake fields worsened mean log loss from 0.5797 to 0.5837 (lower is better), with a gain in only one of six months. Hole severity offered about the same pricing signal as knowing whether the field was annotated at all. Keep defect information for routing; its independent contribution to price is uncertain.

The [executed pricing section](circular_fashion_eda.ipynb#Which-inputs-earn-their-place-in-a-pricing-model?) includes field coverage, size-level counts, the month-by-month size comparison and the input selection table. The comparison uses expert annotations and suggested price bands. Actual Gemini intake measurements and resale transactions would answer different questions.

## Decision for the team

A candidate use case is helping an intake sorter choose which garments need a closer look before assigning a route. The team still needs to decide who would use it, which photographs or manual inputs they would have, and which mistakes justify human review. For a photo-only workflow, evaluate the full chain using image-derived attributes. Compare each route with a simple baseline and inspect rare-route errors separately.

## Inspect and reproduce the analysis

Open the [executed EDA notebook](circular_fashion_eda.ipynb) to inspect the computations, photographs, charts and tables. To reproduce the results, place the v1 archive at `data/raw/circular_fashion_v1.tar.gz` and run all cells with the environment described in the notebook.
