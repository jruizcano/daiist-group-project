# Garment intake drift

The intake needs both a front and a back view to price a garment. An upload problem that repeatedly drops the back view can increase requests for another photo and the number of cases sent to review.

## Input sets

| Set | Garments | Capture |
|---|---:|---|
| Reference | 30 | One front and one back photo per garment |
| Normal evaluation | 17 | Every case marked `normal` in the pricing evaluation |
| Shifted | 10 | Only the front photo of each originally paired garment reaches intake |

The reference and shifted lists record the original Station 3 garment IDs. They use distinct garments and do not overlap the 30 pricing cases, the five pilot cases, or the skirt demonstration. We sampled source items from the intersection of the pricing and garment-attribute held-out sets in a fixed order, using the SHA-256 hash of `selvedge-monitoring-01|` followed by the item ID. The monitoring requests use descriptions and scripted replies from the garment annotations. Images were resized and re-encoded as JPEGs. [Clothing Dataset for Second-Hand Fashion, v3](https://zenodo.org/records/13788681) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## What triggers the alert

The app records the number of submitted photos and the mean CLIP front/back confidence. For confidence, each photo contributes the larger of its two side probabilities. Seller corrections to the view label leave these photo measurements intact.

The existing monitor uses the population stability index (PSI). A feature fires when its PSI exceeds the larger of 0.25 and twice the estimated sampling noise. The 0.25 floor targets a material change in distribution. The noise term raises the bar for small batches, where even comparable samples can occupy different bins. With 30 reference garments, the threshold is 0.737 for 17 normal cases and 1.067 for 10 shifted cases. The live monitoring tab uses its recent-request window and minimum sample size.

## Measured result

Both features stayed below threshold on the 17 normal requests. Both crossed threshold on the 10 front-only requests. The photo-count PSI was 0.000 for the normal group and 18.419 for the shifted group. Mean side-confidence PSI was 0.223 and 4.009, respectively. These are batch-level results from one normal group and one deliberate shift. The four measurements are in `drift_results.csv`.

The submission commands are `uv run python main.py reference` and `uv run python main.py drift-demo`. The latter reads the current reference table and runs every normal and shifted input. Both commands replay the product and require the configured Gemini service. The two input features can also be measured directly from the saved JPEGs using the same local CLIP photo analysis. These local measurements matched the saved product logs on all ten normal cases with completed runs at the time of this test.

The saved reference table was computed locally after Gemini returned HTTP 429 on the fifteenth reference garment. From the repository root, `uv run python monitoring/verify_input_drift.py` reproduces the saved features and drift table with the local models. Garment photos and annotations are credited to Farrukh Nauman, Wargön Innovation AB and Myrorna AB.

The official checker accepted the three evaluation lists and verified a real logged app request. On the December 2 rerun, its full drift replay stopped on normal input 6 of 17 when Gemini returned HTTP 429. The local image-feature verifier covers all 17 normal and 10 shifted inputs. The official live drift replay is still pending.

Failed app and Listing Studio intakes now have request IDs. Their logs identify the failure stage and any provider HTTP status, retain completed component outputs and measured usage, and indicate when the provider did not return token counts. A logged evaluation failure keeps the same request ID in its CSV row and counts as an incorrect product decision. Earlier service failures without a request log remain in the first-attempt evaluation CSV.
