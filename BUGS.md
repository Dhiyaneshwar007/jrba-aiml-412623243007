# Bug Fix Report

## Malligai Fibernet – AI/ML Assessment

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels() | Labels such as "Yes", "YES" and " no " are not accepted correctly. | The dictionary lookup does not handle uppercase letters or extra spaces. | Used strip() and lower() before looking up the label. | Tested labels with different cases and spaces. The original function raised a KeyError. |
| 2 | split_and_scale() | The test data influences the scaling process, causing data leakage. | StandardScaler was fitted on the entire dataset before splitting. | Split the dataset first and fitted the scaler only on the training data. | Checked the mean of the scaled training features and found that it was not approximately zero. |
| 3 | apply_threshold() | A probability equal to the threshold is classified as 0 instead of 1. | The function uses the greater-than operator instead of greater-than-or-equal-to. | Changed the comparison operator from > to >=. | Tested probabilities equal to, below and above the threshold. |
| 4 | confusion_counts() | False positive and false negative counts are interchanged. | The wrong counters are incremented for incorrect predictions. | Corrected the conditions that increment FP and FN. | Compared the function output with manually calculated confusion matrix values. |
| 5 | precision_recall() | Precision and recall calculations can fail when the denominator is zero. | There is no check before dividing by TP + FP or TP + FN. | Added conditional checks to return 0.0 when the denominator is zero. | Reviewed the division expressions and verified the correction using tests with no predicted or actual positives. |
| 6 | f1() | The function calculates an incorrect F1 score. | It uses the arithmetic mean instead of the harmonic mean. | Used the harmonic mean formula and handled the zero denominator case. | Compared the formula with the standard F1 formula and verified the corrected results using unit tests. |

## Verification Results

All six bugs were corrected and committed separately.
Automated tests were used to verify the corrected functions
and ensure that the existing functionality was not affected.

- Total bugs fixed: 6
- Total automated tests: 32
- Tests passed: 32
- Tests failed: 0
- Individual Fix commits: 6

## Git Commit References

| Bug | Commit ID |
|---|---|
| Bug 1 | 7491a2c |
| Bug 2 | 2b7b809 |
| Bug 3 | 2eeb5c1 |
| Bug 4 | 673485a |
| Bug 5 | 45b3bc4 |
| Bug 6 | 597eb5f |