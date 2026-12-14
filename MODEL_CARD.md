# Malligai Fibernet - Customer Churn Model Card

## 1. What the model does
1. It predicts customer churn for Malligai Fibernet.
2. Binary classification:
- Class 0: Customer stays.
- Class 1: Customer leaves.
3. The selected model is balanced logistic regression.
4. Helps the retention team identify at-risk customers.

## 2. Data

| Parameter | Value |
|---|---:|
| Raw records | 621 |
| Clean records | 600 |
| Removed records | 21 |
| Training records | 450 |
| Testing records | 150 |
| Total churners | 158 |
| Numerical features | 6 |
| Categorical features | 2 |
| Random state | 42 |
| Missing speed values | 31 |

Missing speed values are handled using median imputation. 
Standard scaling is used to bring numerical features to a similar scale. 
One-hot encoding converts categorical values such as plan and payment mode into numerical values that the model can understand. All preprocessing is fitted only on the training data to avoid data leakage and ensure a fair evaluation.

## 3. Results
| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage Experiment | 0.993 | 1.000 | 0.975 | 0.987 |

- Five-fold CV F1: 0.527 ± 0.055.
- Balanced logistic regression detects 24 out of 40 churners.
- The leakage model is not suitable for deployment.

I selected balanced logistic regression because it identifies 24 out of 40 customers who are likely to leave, while normal logistic regression identifies only 15. Even though its accuracy is lower, it has a better recall of 60%. Since a retention call costs only ₹50 and losing a customer can cost ₹8,388 in annual revenue, identifying more at-risk customers is more beneficial for the company.

## 4. Fairness check
Rural versus urban recall
Rural - 50.0%
Urban - 68.2%
Recall disparity - 18.2 percentage points

The model performs better for urban customers than rural customers, with a recall difference of 18.2 percentage points. This difference may be due to network quality, customer behaviour or differences in the training data, but the exact reason is unknown. Collecting more representative customer data from both areas may help reduce this gap. The company should regularly monitor model performance to ensure that both rural and urban customers receive fair treatment.

## 5. Limitations and safe use
- Small dataset of 600 customers.
- Model predictions are not always correct.
- Performance may change over time.
- Rural customers have lower recall.
- Do not use final_bill_raised for real predictions.
- Do not automatically disconnect customers or deny services based on predictions.
- Use predictions to assist human retention decisions.