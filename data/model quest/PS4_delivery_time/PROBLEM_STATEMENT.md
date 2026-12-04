# PS-4 · Last-Mile Delivery Time

## Context
A quick-commerce company runs 12 dark-store hubs in a mid-sized city. Every order is packed at a hub and delivered by a rider attached to that hub. The app shows customers an estimated delivery time, and a wrong estimate leads to cancellations and refunds. The company wants a delivery-time model that stays accurate **even on unusually busy days**.

## Task
Predict `delivery_minutes`, the time from order placement to delivery, for every order in `test.csv`.

- `train.csv` contains **every order** placed from **1 Sep 2025 to 30 Oct 2025**.
- `test.csv` contains **every order** placed from **31 Oct 2025 to 11 Nov 2025**.

## Files
| File | Rows | Description |
|---|---|---|
| `train.csv` | 94,907 | Orders with delivery time |
| `test.csv` | 20,909 | Orders without delivery time |
| `sample_submission.csv` | 20,909 | Submission format |

## Data dictionary
| Column | Description |
|---|---|
| `order_id` | Order id |
| `order_timestamp` | Time the order was placed |
| `hub_id` | Hub that packed the order |
| `pickup_lat`, `pickup_lon` | Pickup point (hub dock) |
| `drop_lat`, `drop_lon` | Customer location |
| `rider_id` | Rider assigned to the order |
| `vehicle_type` | motorbike / scooter / bicycle |
| `weather` | Weather at the time of the order |
| `item_count` | Number of items in the order |
| `delivery_minutes` | **Target** (train only) |

## Metric
**RMSE in minutes** on the hidden test set. Lower is better.

## Submission format
```
order_id,delivery_minutes
OE1a2b3c4d5,27.4
...
```

Efficiency counts for a lot in this problem. Read the multiplier table in `RULES.md`.
