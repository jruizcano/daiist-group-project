# Group Assignment Report

- **Team** (Blackboard group name): Group 2 
- **Section**: PPLEDBA 5A
- **App URL** (on Render): N/A RUNS LOCALLY: read the installation_readme and run the python file
- **Final commit** (tag `final`): Final

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.*

## Business case

*Who uses it, which decision or task it supports, what happens today without it (the baseline), the success metric, and a rough value in euros with the assumptions behind it.*

The second hand online marketplace for clothes is currently saturated with companies, each offering the exact same service as the other: a place to sell your clothes. There is no distinction between them, and oftentimes this leads firms to compete elsewhere, such as marketing, rather than creating features that could attract more users to their platform. We've built a tool that we believe could give a comparative advantage to a firm in order to attract new customers and allow them to sell their clothes with even less friction. 

This is meant to be used by the consumer. Usually, the part that people struggle the most with, since it is the part that they care most about, is the amount that they're going to sell an item for. This friction can lead to people not listing or selling their product. For reference, places like vinted list 400,000 new items each day. Even if it's just 1% of those cases that do not list due to this friction, that's already 4000 new items that could be added to the market, increasing the network effect that the app could have. 

The thing is, currently, there is nothing like this adopted by the major platforms. If someone has no idea how much their piece of clothes costs, then they have to search for the brand, the type of clothes, comparable condition etc. This can be very time consuming and could lead to people not selling. We would define our success metric as whether or not people use the estimate that we give to price their item. However, we believe that this should not soley be the success metric. We should also look at the pure usuage rate and whether that's giving the website more traffic as that could indicate if our inital hypothesis works.

## Architecture

*The two components and how one feeds the other: a diagram plus a short walk-through of one request from input to output. Which models or APIs, and why those. What you reused from assignments 1–3, and whose it was.*

First, the user uploads a photo or photos of their clothing item, with a description if necessary. The first check is to pass each photo through a CLIP model that we fine-tuned to identify whether it shows the front or back of the item. The reason we check for this is that an item may look fine on the front, while the other side has holes, pilling or stains. Classifying the view helps the Gemini agent decide whether to ask the user to confirm which side a photo shows or submit another photo. The CLIP model that we’re using is the CLIP ViT-B/16. For the first two epochs, we only trained the new front/back classification layer. Then for the next six epochs, we fine-tuned the encoder’s final transformer block and normalisation layer. We divided the data by individual garment. So, if a jacket was assigned to the training set, both the front and the back of that jacket went into the training set together. This prevented the same jacket from also appearing in the validation or test set.

Once we have both views, a second CLIP model uses them together to identify the clothes type, colours, pattern and cut. It also estimates the overall condition, degree of pilling and severity of visible stains. We also developed a separate detector for possible holes. In the demo, the user can confirm whether the item has any holes. The way we trained it was similar to the last, but we added a separate prediction layer for each task. For the first two epochs we again only trained these new layers. Then for the next three epochs, we fine-tuned the encoder’s final transformer block and normalisation layer.

Something to note here is that this second CLIP model was quite expensive to train, so we limited the amount of training data we used. It was trained on 26,979 photos, compared with 4,720 photos for the front/back model.

There is a confidence threshold for accepting the CLIP model’s predictions. If a prediction falls below that threshold, the agent can ask the user to clarify that detail through a follow-up question. In the demo, this threshold can be adjusted to show what happens when we increase or decrease the confidence required to accept a prediction. We use the Gemini API for this part because the user can answer in their own words, and one answer may clarify several details. We check the agent’s output by recording where each value came from. A value attributed to the user must refer to an actual upload note or answer, and the user can correct a prediction before the item is priced.

Once the agent has collected the relevant data, six attributes are passed to our CatBoost pricing model: clothes type, brand, cut, pilling, stains and holes. We chose CatBoost because it performed better than XGBoost on our validation data. We trained the listing model on Station 3 because it was the only station whose organisation sets resale prices in practice. All three stations recorded price bands, but the prices from stations 1 and 2 were suggestions. We performed a stratified test on 1,070 pieces of clothing from Station 3. The model predicted the exact listing-price band for 683 of them (63.8%). For another 340 garments, it was one band away from the recorded band. So overall, the model was either exactly right or one band away in 95.6% of cases.


COMPONENT 1 — GARMENT INTAKE (AI generated)

User uploads garment photos and an optional description
                         ↓
CLIP checks the photo views and estimates garment attributes
                         ↓
Gemini reviews the predictions and the user's description
                         ↓
        Is a required view or detail unclear?
          Yes → Ask the user → Update the record
          No  → Pass the garment record to pricing
                         ↓
COMPONENT 2 — PRICE PREDICTION

CatBoost uses type, brand, cut, pilling, stains and holes
                         ↓
Predicted resale price band (e.g. 50–100 SEK)
                         ↓
Suggested listing price (e.g. 75 SEK)

## Data

*Where each component's data comes from, with links, licences and sizes. Confirm that there is no personal data in your inputs or logs.*
https://zenodo.org/records/8386668
https://zenodo.org/records/13788681

So for this project we used the above links for the project. We used version 1 for the initial exploration since the download was just 2.3 gb and had around 3k clothes annotations. Then for model development we used v3. The download was far larger ~26.8 gbs with around 32k clothes records. After cleaning the data of any duplicates, we were left with around 31k clothes. Both releases use the Creative Commons Attribution 4.0 International licence.

A key difference between the stations, as mentioned before, was that Station 3 was run by a retailer that actually sets prices for resale. All three stations recorded price bands, but the bands from Stations 1 and 2 were suggestions. This was why we chose Station 3 for the resale pricing model. We know which band the retailer gave each item, but we don’t know whether it sold or how much someone paid for it. A further reason we chose this dataset was that it had labelled data for holes. The issue we ran into was that small holes can be difficult to pick up from the photos. When we tested our hole detector, it only picked up 35 of the 253 garments labelled as having a hole. That’s why the Gemini agent asks whether there are holes if the seller hasn’t already said.


## Evaluation

### Components

*Each component on its own: the metric, the result, the test data and its size.*

To test the front/back classifier, we ran it on 590 garment photos that were held out from training, split evenly between 295 front views and 295 back views. We then compared the side it predicted for each photo with the recorded label. It got 436 of the 590 photos right, which gives an accuracy of 73.9%. The classifier was better at recognising backs than fronts, getting 234 of the 295 back views right (79.3%) compared with 202 of the 295 front views (68.5%). 

For the garment attributes, we tested the second CLIP model on photos of 4,648 held-out garments. We compared each prediction with the matching annotation in the dataset, and for each attribute we only used the garments that had a value recorded for it. For colours and cut, a garment can have more than one label, so we only counted a prediction as correct when the whole set of labels matched.

(Ai helped format this table)
| Attribute | Garments evaluated | Exact-match accuracy |
|---|---|---|
| Garment type | 4,648 | 59.0% |
| Pattern | 4,648 | 65.8% |
| Colours | 4,636 | 47.6% |
| Cut | 4,155 | 55.4% |
| Overall condition | 4,648 | 39.2% |
| Pilling grade | 4,648 | 54.9% |
| Stain presence | 4,648 | 77.4% |
| Stain severity | 4,556 | 77.3% |

We also wanted to know how far we could trust an individual prediction. For garment type, we picked a confidence threshold on the validation set and then applied it to the held-out test set. Of the predictions above that threshold, 94.9% were correct, but only 553 of the 4,648 garments (11.9%) made it over the threshold. Stains had a different problem. The model flagged 487 garments as stained, and only 279 of them actually had a stain, which is a precision of 57.3%. There were 1,120 stained garments in the dataset in total, so the model only found 279 of them (24.9% recall). This is why the seller can still add important information even when the photos look clear.

To test the completed intake, we took 22 Station 3 garments and ran them through with their photos and scripted replies from the seller, then checked the record that gets passed to pricing. For each garment we compared six fields with the dataset annotations, which gives 132 possible comparisons. Eight of these had no reference cut and two had a brand that was hidden in the logs, so we could verify 122 fields. Of those, 113 matched (92.6%). Garment type, stain presence and holes matched on all 22 garments, brand on 19 of 20, pilling on 19 of 22 and cut on 9 of 14. Since this is the final record, it reflects the photo analysis, Gemini and the seller's input together. However, all 22 garments were recorded as having no holes, so this test doesn't tell us how well the intake would handle a garment that actually has one.

Of the 30 end-to-end cases, 26 had at least one follow-up question from Gemini. We graded each of these conversations as a whole. To pass, the questions had to be clear, help get to a pricing or review decision, and make use of what the seller had already said. In the end we passed 23 conversations and failed three. In the first failure, a question wasn't clear about which garment needed a back photo. In the second, the app asked about the brand again after the seller had already answered. In the third, it kept going with the resale interview when the seller actually wanted a repair estimate. The LLM judge, on the other hand, passed all 26 conversations. Its 88.5% agreement with our grades came entirely from the 23 passes, and it missed every one of the failures we found.

To test CatBoost by itself, we gave it the recorded garment attributes directly and checked whether the listing-price band it predicted was exactly the same as the retailer's band. On the stratified Station 3 test split, it matched 683 of 1,070 garments (63.8%). We also ran a separate chronological test, where we trained on earlier garments and tested on later ones. Here it matched 626 of 1,091 garments (57.4%), so accuracy dropped by 6.4 percentage points on the later sample. 


### End to end

*How you wrote `eval/cases.csv` (counts by kind, two examples). Results against the baseline. Where the output is free text: the judge's rubric and your agreement with it on your own labels.*

So for the evaluation we used AI for the set up. This is because the complete path needed structured inputs and as such, we created a little fake mock up where we inputed all the steps and then when we exported the data, it was correctly formatted. Each case includes a seller's opening message, replies and follow up questions. After this is all done, we recorded an expected outcome. 

We did 30 cases, 17 of which were normal, 5 hard, 5 required a "human review" and 3 were outside the scope of the app. For the cases that could be priced (normal and hard), we set the price as a recorded price band. These decisions were blind to the baseline. 

On the first attempt, the app gave the correct price band in 13/30 cases compared to our baseline of 9/30/. For the manual baseline, a reviewer saw the garment photos and seller’s note and chose a price band, human review, or refusal before seeing the app’s answer or the expected outcome. The reviewer matched the expected outcome in 9 of 30 cases. The app matched it in 13 of 30 on the first attempt, counting five service errors as failures, and in 16 of 30 after retries. On the 22 garments with a reference price band, the app matched 10 and the reviewer matched four. However, this check took into account 5 service errors which counted as incorrect. After re running these, the app scored 16/30. An example of this was a pair of jeans with minor stains which our basline placed in the 100-150 range, when in realisty they were 150-250 range. One case stood out. We set up a out of scope test where the seller asked how much it would cost to repair a hole in their cardigan. The app returned a resale band, even though it should have rejected the question and not priced the cardigan. 

We also graded those questions where the app decided to ask a follow up (26). We passed a conversation if the questions were clear and direct (ie did they help price the garment or did it need a human review). One thing that we tried to do was to ensure that the user would not have to repeat themselves. So for instance, if they were asked whether the item had holes, and they said it was in perfect condition, and then the agent asked whether it had any stains, this was treated as a bad request. The gemini judge passed all 26 of the questions, but when we reviewed it, we only passed 23, and failed 3. 


### Cost and latency

*Per request: tokens, euros and seconds, for each component and in total. What it would cost per month at the volume in your business case.*

So for the 30 tests that we ran, we found that on average, the app used 7k tokens and around 17 seconds per use. On average, there were 4.2 gemini calls (gemini 3.1 flash lite). The average time for processing our image using the CLIP model was around 2 seconds. Once all the data was collected, the pricing model time to compute was negligible. 

To estimate prices, we assume that training the clip and the pricing algorithim are free. For the api these are the standard rates: 0.25 per million input tokens and $1.50 per million output tokens. Changing this to euros, this gives us an estimated price of 2.98 euros per 1000 clothing pieces. 

If we take Vinted for example, even though we don't know exactly how many listings are specifically clothing, if we take a conversative estimate of out of the 400,000 daily listings only 30% of them are clothes, this means that 120,000 listings are eligible for this check. This means that the daily cost is 357.6, and per month is 4,291.2. For a company that makes 1.12b in revenue, this is pocket change and the comparative advantage it could offer in capturing more market share could be huge.


## Operations

*What you log. The quality signal and the drift check you monitor, the reference set, and the alert threshold with its justification. The drift demo: what you shifted, and the result with the alert firing (screenshot or numbers). The rate of false alarms on normal inputs.*

For each request, we record a request ID and a timestamp so that we can trace what happened all the way from the photos to the final decision. We also log how many photos and seller answers there were, which model and prompt versions were used, and what each stage produced. That way we can see what CLIP picked up, which details the intake passed on to pricing, and whether the app ended up suggesting a band or sending the garment to review. On top of that, we record how long the request took, how many tokens it used and what it roughly cost in API calls. When a request fails, we note where it stopped and, if the provider gives one, the error code. The uploaded photos and the seller's original wording are kept out of the request logs.

We keep an eye on quality through two signals: the share of requests that get sent to human review, and the share of rated requests that get a thumbs-down. Sellers can rate a result, and that rating is linked back to the request ID. The feedback alert looks at the last 100 requests and fires if at least 20 of them have been rated and more than 40% of those ratings are negative. The reason for the minimum is that otherwise two or three unhappy sellers early on could set off an alert before we have enough feedback to tell whether there is actually a pattern.

For input drift, we track how many photos come in per request and how confident CLIP is about whether each photo shows the front or the back. For each photo we take whichever of its front and back probabilities is higher, and then average those values across the request. The advantage of this is that we can monitor it even when we don't have a verified label for a new upload. Our reference set is made up of 30 held-out Station 3 garments, each with a front and a back photo, and we compare new batches against it using the population stability index (PSI). An alert fires when the PSI goes above either 0.25 or twice the estimated sampling noise, whichever is larger. The 0.25 minimum is there to catch a meaningful shift, while the noise adjustment gives smaller batches more room to vary by chance.

For the drift demo, we simulated an upload problem by removing the back photo from 10 garments. A seller would actually run into this problem, since the app needs both views before it can suggest a price. We also ran 17 normal requests to check whether the same test would give a false alarm.

(asked the AI to format this table)
| Batch | Photo-count PSI | Front/back confidence PSI | Alert threshold | Result |
|---|---|---|---|---|
| 17 normal requests | 0.000 | 0.223 | 0.737 | Neither signal triggered |
| 10 requests with the back photo removed | 18.419 | 4.009 | 1.067 | Both signals triggered |

The checker picked up the upload problem and didn't raise a false alarm on the one normal batch we tested. That said, we would need to run more normal batches to know how often false alarms would happen in production. In the successful checker run, the intake conversation was handled by OpenAI and the photos by CLIP, whereas the separate 30-case evaluation used Gemini.



## Failures

*Failed end-to-end cases grouped by cause (which component, or the hand-off between them), with counts, and what you would fix first.*

So out of the 30 cases we tried, the app returned the expected outcome 16 out of the 30 cases. The 14 failed cases can be split into 2 groups: 

The first one is pricing, which is the biggest issue. The app can price the correct garment and retrieve the information necessary, but oftentimes it gives the wrong price. These accounted for 12 of the 14 errors. The most common mistake was pricing garments 50-100, when it should be under 50. This occured 6 times. The largest miss was a clothing item which should have been priced over 400, but was priced at 100-150. To test whether the pricing errors came from the information, or the actual pricing mechanisim, we re ran the same model with the 6 attributes of the items. They failed again. The reason for this high faliure rate is likely just due to the quality of our data. Furthermore, it's highly likely that these prices are subjective to trends which is something that our current model cannot pick up reliably from the variables that we had. For an actual company like vinted who have access to a lot more data, especially time sensitive data, then we'd expect that the prices would be far more correct. This would be the largest improvement to the model by far. 

The other 2 errors came from the agents responses. For instance, in the second example, we input 2 images at the same time. We were expecting the model to ask for one piece of clothing at a time, but instead it sent it to a human review. There was another case, mentioned before in the reportm that a person asked how much it would cost to repair a hole, and the app gave a resale price instead of declining to help.

## Decision

*Which cases go to a person: the rule, and how many cases a day that would be. Go / no-go / go with conditions: the conditions, and the evidence behind them.*

We would go ahead with a limited pilot where the seller still makes the final decision on price. Of the 22 garments that had a recorded price band, the app suggested the exact band for 10, while our manual baseline only got 4. That's enough to justify testing whether sellers actually find the suggestion useful, but not enough for us to let it set prices automatically.

In the prototype, a case is sent to human review when the app can't work out the garment type or can't confirm that it has both a front and a back view. If the seller can clarify which photo shows the back, or can give the missing information, the agent asks them first. In our evaluation, the app flagged all five of the cases we meant to go to review, and each of these was missing a view. It also flagged a request with two garments in it, which it should have declined instead. The repair estimate failed in a different way. Repair costs are outside the scope of resale pricing, but the app returned a price anyway.

Overall, the prototype flagged 6 of the 30 requests (20%). Our business case assumes 120,000 eligible listings per day, so if every one of those used the tool and the same rate held, that would mean 24,000 reviews a day. That number is only meant to give a sense of the workload, though. We deliberately put five review cases into the test, so we would need real traffic from the pilot to estimate what the rate would be in production.

In production, we would handle these cases without sending them to staff. When a required view or the garment type is still missing, the app would explain what it needs and let the seller resubmit. A seller who submits two garments would be asked to list them separately, and anyone asking how much it costs to fix a hole would be told that the app only estimates resale prices. With this approach, none of these cases would be referred to a person automatically. Before starting the pilot, we would check that these responses work on the cases the prototype got wrong. Then during the pilot, we would measure how often sellers use the suggested band and whether they go on to complete their listings, before deciding whether to expand.

## How to run it

*Anything beyond SETUP.md that the professor needs to run it: which keys, any download step, how long the first run takes.*

Some of the tests were done with a private open ai key because the gemini one kept timing out and that made the process extremely long.

Please see the INSTALLATION_README 

## AI use

*What you used and how, or "none".*

AI was used to write the code and to find the dataset for the idea. It also helped come up with ideas to fine tune models. 