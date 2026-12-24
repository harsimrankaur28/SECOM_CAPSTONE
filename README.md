#  Predicting Hardware Test Failures from Sensor Data  
**Harsimran Kaur | UC Berkeley Haas AI/ML Certificate | Capstone Assignment 20.1** 

**Notebook:**[Initial report, EDA and baseline model](notebooks/eda_baseline_model.ipynb)  
## Research question 
 
Can production sensor data flag units that are likely to fail final testing, and which sensors should engineers check first?


## Why it matters

Finding likely failures early can reduce scrap, inspection cost and faulty products reaching customers.

## Data

I use the [UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom), which has 1,567 production units and 590 sensor readings per unit. Each unit passed or failed final testing.

SECOM comes from a semiconductor factory. My motivation is quality control for network hardware, so I use it as a public example of hardware manufacturing. It is not network hardware data.

In the CSV, 582 dates have the day and month swapped, so I took the correct dates from `secom_labels.data` in the original UCI download.

## What I did

1. **Cleaned the data:** corrected the dates, checked for duplicates (none found), and removed 144 sensors that were constant or more than 50% empty.
2. **Explored the data:** looked at failure rates, missing values, outliers, changes over time and the sensors most related to failure. I checked outliers with the IQR rule and kept them, because extreme readings may be real warning signs.
3. **Created two features:** the number of missing readings and the number of extreme readings (more than 3 standard deviations from the average) for each unit.
4. **Built a baseline model:** logistic regression, with missing values filled by the median and extra weight on the rare failures. I tuned it with cross-validation on the training set only.

## Results

### What the data shows

- Only **6.6%** of units failed (104 of 1,567), so accuracy is misleading.
- The monthly failure rate ranged from **22.2%** in July to **2.9%** in September. July has only 63 units.
- No single sensor separates pass from fail. The strongest correlation with failure is only 0.16.

### Baseline model on the test set (314 units, 21 failures)

| Metric | Always predict pass | Logistic regression |
|---|---|---|
| **Recall (main metric)** | 0% | **76%** (16 of 21 failures caught) |
| Precision | 0% | 12% |
| F1 | 0.00 | 0.21 |
| Average precision | 0.07 | 0.14 |

**Why recall?** Missing a faulty unit usually costs more than checking a good one again. I report precision with it because flagging every unit would also give 100% recall.

**In plain words:** the model catches about 3 out of 4 failures, but it flags 42% of all units to do it. It could help decide which units to inspect first, but it cannot replace final testing.

**Sensors to check first:** 103 and 59. They are linked to failure, but this does not prove they cause it.

## Limitations

- Sensor names are hidden, so I cannot say what they measure.
- The test set has only 21 failures, so the results are uncertain.
- I removed unusable sensors and calculated the sensor correlations using all rows, including the test rows. Removing sensors did not use the pass/fail labels, and I used the correlations only to explore the data.
- The failure rate changes over time, so results on future production could be worse.

## Changes since Module 16

- The dataset and the quality control motivation are the same.
- I do not use the process capability measures Cp and Cpk because the data has no specification limits.
- I moved the comparison with a three-sigma alert rule to Module 24. In this report, the three-sigma idea is used to create a feature.

## Next steps (Module 24)

1. Compare the baseline with a decision tree, random forest and gradient boosting.
2. Tune the models and reduce false alarms.
3. Compare the best model with a simple three-sigma alert rule.
4. Train on earlier months and test on later months.

## Project files

```
├── README.md
├── data
│   ├── uci-secom.csv
│   └── secom_labels.data
└── notebooks
    └── 01_eda_baseline_model.ipynb
```

## How to run

Install pandas, matplotlib, seaborn and scikit-learn (version 1.8 or newer), then open the notebook from the `notebooks` folder and run all cells.

## Data citation

McCann, M. and Johnston, A. (2008). SECOM. UCI Machine Learning Repository. https://doi.org/10.24432/C54305
