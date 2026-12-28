# Predicting 911 call priority in Tempe

Predicts how urgent a police call will be from what's known when it comes in. Trained on 386,000 calls from 2022 to 2024 and scored on 134,000 calls from 2025.

**24th of 141 teams** on the public leaderboard of the [2026 Data 4 Good Analytics Competition](https://www.kaggle.com/competitions/2026-data-4-good-analytics-competition), with 0.912 balanced accuracy after three submissions. Final standings haven't been posted yet (December 2026).

![Confusion matrix for 2024, and what each group of features adds](figures/results.png)

## The hard part is 660 calls

Tempe sorts calls into seven priorities. The competition is scored on balanced accuracy, which is recall averaged over the seven, so each one is worth a seventh of the score no matter how often it shows up:

| Priority | 1 | 2 | 3 | 4 | 5 | 6 | 9 |
|---|---|---|---|---|---|---|---|
| Calls, 2022 to 2024 | 10,072 | 257,780 | 61,235 | 29,423 | 21,779 | **660** | 5,507 |

One priority 6 call counts as much as 390 priority 2 calls. LightGBM used the ordinary way gets **95% of 2024 calls right and finds none of the 309 priority 6 calls**, which drops its balanced accuracy to 0.82.

That led to three decisions:

1. Predict the priority that's most likely *compared with how common it is*, meaning the largest $P(\text{priority} \mid \text{call}) / P(\text{priority})$. That's the best choice under this metric.
2. Give priority 6 its own model. One model sorts calls into the other six priorities as if priority 6 didn't exist. A second one only asks whether a call is priority 6. Both report the same kind of ratio, so their scores can be compared directly.
3. Average LightGBM with a logistic regression in both halves. On 2024 this helps a little for priority 6 and makes no real difference for the other six.

## Results

The test calls are from the year after the training data, so we validated the same way: train on everything before a date and test on what follows. Random folds would let the model learn from calls minutes away from the ones it's tested on.

| Balanced accuracy | 2024 | Jul to Dec 2024 |
|---|---|---|
| LightGBM, most likely priority | 0.819 | 0.824 |
| Call code alone, using step 1 | 0.842 | 0.845 |
| One model for all seven priorities | 0.909 | 0.918 |
| **Six-way model + priority 6 detector** | **0.918** | **0.923** |

That's 136,074 test calls for 2024, and 67,058 of them for the second half of the year. The leaderboard score on 2025 came out close, at 0.912. The model catches 82% of priority 6 calls in 2024. Priority 2 and 3 are the next hardest, at 85% and 88%, mostly because they get confused with each other and with priority 6.

## What the model looks at

- *Earlier calls to the same place.* About half of priority 6 calls come within a day of another call to the same spot, compared with a quarter of priority 2 calls. How long ago that was, and whether it had a related code, are among the detector's strongest inputs.
- *Record timing.* Case numbers are handed out in order, but timestamps say when the call came in. When they disagree, the record was opened early or typed in afterward, which says a lot about what kind of call it was.
- *Combinations.* Some, like record timing with the call code, have thousands of values. Each value is replaced by how much more often each priority shows up there than overall. That's computed on other folds, so a call never sees its own label.

Two problems in the data needed fixing first. About a fifth of 2022 and 2023 calls have no coordinates and almost none do in 2024 and 2025, so "missing location" would have been a clue that disappears in the test year. We filled those in from the patrol grid. The first half of 2022 is also missing about 35,000 calls that Tempe had coded as priority 0, so training starts in June 2022.

The chart at the top shows what each group is worth. Follow-ups and activity counts overlap, since both include the last call to the same spot, so dropping one barely matters. Dropping both costs 3.2 points.

## Why this isn't ready for a dispatch center

- Most of its priority 6 predictions are false alarms. In 2024 it flagged 7,573 calls to find 254 of the 309 real ones, so about 1 in 30 flags was right. The metric rewards that trade, but a dispatch center probably wouldn't want it.
- Record timing uses the next few case numbers. That works on a finished log, but a live system wouldn't have them yet.
- It copies past decisions. If calls from some areas were ranked too low before, the model will rank them too low again.

## Running it

The competition data can't be redistributed. Download `train.csv` and `test.csv` from [Kaggle](https://www.kaggle.com/competitions/2026-data-4-good-analytics-competition) into `data/`, then:

```bash
git clone https://github.com/am12523/tempe-911-priority.git
cd tempe-911-priority
pip install -r requirements.txt
python -m tempe.run validate      # about 15 minutes on 2 cores
python -m tempe.run predict       # writes submission.csv
python -m tempe.run ablation
python -m tempe.figures
python -m pytest                  # runs on made-up calls, no data needed
```

| | |
|---|---|
| `tempe/data.py` | loading, time zones, missing locations |
| `tempe/features.py` | 75 features in six groups |
| `tempe/encoding.py` | target encoding by fold |
| `tempe/models.py` | the two models and how they're combined |
| `tempe/run.py` | validation, submission, ablation |
| `results/` | tables behind the numbers above |

This is a cleaned-up version of our competition notebook. Its 2025 predictions match our last submission on 99.6% of calls. Tempe publishes these records as open data, including the 2025 priorities. We never matched them to the test set.

Team entry, listed on Kaggle as Tit for Tat.
