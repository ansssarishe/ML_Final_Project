# RentScope Almaty

The project predicts a fair rent for a flat in Almaty from its Krisha.kz listing and says if the asking price is suspicious, a good deal, fair or overpriced.

## Results

Average error (MAPE) on buildings that the model has not seen:

| | Daily rent | Monthly rent |
|---|---|---|
| Median price (baseline) | 25.7% | 35.6% |
| Our model (XGBoost) | 13.2% | 15.0% |

## How to run

```
docker compose up --build
```

Then open http://localhost:8501
