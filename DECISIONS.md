# Project decisions

Build an AI product that helps a specific user make one business decision. The test of its value is whether the two connected components improve on what that user does today. The first milestone is to understand what the project dataset can tell us about that decision. [Assignment brief](README.md)

## Decision history

| Date | Decision | Reason and implications |
| --- | --- | --- |
| 2026-11-30 | Work in a local clone of `ami232/daiist-group-project`. | The project lead requested a clone for development. The team submission instructions in the README apply separately at handoff. |
| 2026-11-30 | Start with exploratory analysis of the file supplied by the project lead. | Establish what one record represents, which fields are available and how complete they are before choosing a product use case. The existing files under `eval/` have specific evaluation and drift-testing roles. [Evaluation file guide](eval/README.md) |
| 2026-11-30 | Use the local v1 circular fashion archive as the data source for this EDA. Keep the 2.27 GB raw file under `data/raw/` and outside Git. | The archive checksum matches the published release. Teammates can obtain the same data from [Zenodo](https://doi.org/10.5281/zenodo.8386668). |
| 2026-11-30 | For the preliminary counts, join views by directory and timestamp, count each readable annotation once and combine case variants of the usage label. | This yields 3,052 labeled items and four recorded routes. One label lacks matching photos and one image set has malformed JSON. The raw archive is preserved. [Executed EDA](analysis/circular_fashion_eda.ipynb) |
| 2026-11-30 | Maintain the exploratory analysis as an executed Jupyter notebook. | The team can inspect the code, photographs, tables and figures together. Cite the version-specific DOI and verify the checksum before rerunning on the raw archive. [Version 1 source record](https://zenodo.org/records/8386668) |
| 2026-11-30 | Exclude all labeled items that share a byte-identical image with another item in the archive. Apply this across front, back and brand views before calculating route proportions. | The working set retains 2,951 of 3,052 readable records. This supersedes the earlier proposal to keep linked records together in a split. The v1 release documents no exception for shared views. A match can involve a brand photo shared by different garments. [Source](https://zenodo.org/records/8386668) |
| 2026-11-30 | Derive a three-route working target by redistributing Export within each condition according to the observed Reuse, Recycle and Repair counts in the retained data. | Use largest-remainder rounding and a fixed hash ordering of item keys. Preserve the observed route and flag the 1,645 imputed targets. Evaluate three-route accuracy against held-out expert non-Export labels. For a training experiment, estimate imputation shares on training rows only. [Executed analysis](analysis/circular_fashion_eda.ipynb) |
| 2026-11-30 | Train a front/back garment-view classifier using the CLIP ViT-B/32 image encoder. | Use the front and back image paths on the 2,950 paired garments. Keep views of each garment in one split. The initial configuration fine-tunes the final vision block, final layer normalization and binary head, with checkpoint selection by validation loss. Training and test results are pending the local run. [Training notebook](analysis/train_front_back.ipynb) |
| 2026-11-30 | Proposed intake flow for one garment: CLIP checks for front and back views, Gemini inspects the photos and asks for missing attributes, and a separate predictor consumes the structured record. | Use Gemini for observations about possible holes because v1 has garment-level severity labels and no spatial hole annotations. A final list of predictor inputs and a way to evaluate observations on intake photos are still open. [EDA examples](analysis/circular_fashion_eda.ipynb) |
| 2026-11-30 | Trial a low maximum front/back score as a possible close-up during intake. | Keep that image available to Gemini and leave the required view unfilled until confirmed. The two softmax scores sum to one. Choose a cutoff using held-out front, back and brand-detail photos, and measure how often a close-up passes as a full view. |
| 2026-11-30 | Start the local Gemini garment intake agent with one question per turn and a structured handoff. | The provisional inputs are type, condition, brand, material, holes and stains. Require whole front and back views, type and condition for handoff. Preserve unknowns and evidence sources. Trial the 0.70 view cutoff until held-out photos support a threshold. [Agent instructions](intake_instructions.md) |
| 2026-11-30 | Accept an optional garment note with the initial photos. | Gemini receives volunteered details on the first turn, can cite a note as user evidence and asks follow-up questions about unresolved fields. |
| 2026-11-30 | Group condition and defect screening in a single turn. Ask for defect details only after the user reports that defect and more evidence would affect the record. | This revises the initial one-question rule. An explicit negative settles that defect, an unknown remains unknown, and a sufficiently described defect needs no follow-up. |

## Questions for the next team decision

| Question | Evidence to bring |
| --- | --- |
| Would the first product recommend a three-way route or flag garments for human review? | Only 63 retained garments have expert Repair labels. Another 305 Repair assignments are imputed. Confirm which outcome the team can evaluate credibly. [Executed EDA](analysis/circular_fashion_eda.ipynb) |
| How should the team split items for evaluation? | Check per-route counts across dates in the expert-labeled subset. Exact cross-item image matches have been removed from the working set. |
| Who could act on these data, and what would they know at the time? | A concrete decision, the fields available beforehand, any observed outcome and any fields that reveal it after the fact. |
| How would we know the product helped? | The current workflow, a baseline we can measure, the cost of a wrong decision and a success metric the team can defend. |

## Keeping the record current

When the team settles a question, add a dated entry with the choice, its rationale and a link to the supporting analysis or experiment. If a choice changes, add a new entry that names the earlier decision and explains what changed. Carry the decisions that affect the final evaluation into [the assignment report](REPORT.md).

## Version 3 dataset decisions · 2026-12-01

Use the 31,638 ordinary station records as the starting population. Reserve the 398 repeated-assessment records in `test100` for agreement analysis. Applying the existing exact-image exclusion leaves 30,989 garments with paired front and back photos. Reassign Export within each condition using the three observed route frequencies. Preserve the observed Remake and Energy recovery labels and leave their three-route targets empty.

Version 3 adds image-side and coarse region annotations for some damage descriptions. The retained set includes 274 garments with an explicit hole mention linked to a view and region. Use these examples when assessing intake responses and keep the original severity labels available. [Executed v3 EDA](analysis/circular_fashion_eda_v3.ipynb)

## Local listing studio · 2026-12-01

Launch the local listing interface with `Start Listing Studio.cmd`. One intake covers one garment. The local CLIP checkpoints score uploaded photos before Gemini reads the images, view hints and user notes. A seller can supply another image or correct the side assigned to one already uploaded. Attribute clues from the multi-head model require a front/back pair and saved validation thresholds. Gemini hands off a structured record after both views and the essential attributes are confirmed.

Use the saved stratified station 3 Resale CatBoost model to estimate the retailer listing band in SEK. For display, choose the midpoint of each finite band, treat the first band as 0–50, and use 425 SEK for the open-ended band above 400. The single amount is a display convention. Pricing uses type, brand, cut, pilling, stains and holes. [Pricing analysis](analysis/price_predictor.ipynb)

## Text-only Gemini pricing intake · 2026-12-01

This decision supersedes the earlier image-sharing and calibrated-only intake design. Both CLIP classifiers run locally. The first scores front/back, and the second recognizes label views and scores attributes over a front/back pair. Conflicting side and label predictions prompt view clarification. For the demo, accept paired attribute candidates at or above 90% and use lower scores as confirmation prompts for pricing fields. The 90% cutoff is provisional while calibration is incomplete. Seller confirmations and corrections take precedence. Gemini receives structured model results and seller text only. Brand names and holes come from the seller. The validated six-field Gemini record feeds the existing resale price model.

In the pricing interview, a seller's description of the garment as being in perfect condition settles stains (No) and pilling (5 out of 5). Both values cite the seller's statement. Specific defects and corrections take precedence. This applies to initial notes and follow-up answers.

The Developer panel exposes per-tab confidence thresholds with defaults of 70% for front/back, 70% for a brand-label close-up, and 90% for paired garment attributes. On the next submission, the studio reapplies changed thresholds to stored model scores and preserves seller corrections. Each seller message can resolve multiple pricing fields, even when answering a question about a different field.
