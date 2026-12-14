# jrba-aiml-412623243007
Customer Churn Prediction and NLP Support Ticket Classification for Malligai Fibernet


## How to Run

Run all commands from the repository root.

| Task | Command | Purpose |
|---|---|---|
| Data Preparation | `python prep.py` | Clean customer data and generate EDA charts |
| Churn Prediction | `python train.py` | Train and evaluate customer churn models |
| Ticket Classification | `python tickets.py "Net not working"` | Classify customer support tickets |

## Run Automated Tests

```bash
python -m pytest -v
```

## Ticket Categories

- billing
- installation
- no_connection
- slow_speed

Tickets with confidence below 0.5 are sent to a human support agent.
