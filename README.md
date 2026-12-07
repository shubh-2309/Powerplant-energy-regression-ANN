# ANN Regression — Power Plant Energy Output

A small deep-learning project: a feed-forward Artificial Neural Network (ANN) built in
PyTorch to predict the net hourly electrical energy output of a Combined Cycle Power Plant
from four ambient sensor readings.

## Dataset

[`powerplant_data.csv`](powerplant_data.csv) — 9,568 records, 5 columns (no missing values).

| Column | Meaning | Role |
|--------|------------------------|---------|
| `AT`   | Ambient temperature (°C)   | feature |
| `V`    | Exhaust vacuum (cm Hg)     | feature |
| `AP`   | Ambient pressure (mbar)    | feature |
| `RH`   | Relative humidity (%)      | feature |
| `PE`   | Net energy output (MW)     | target  |

## Approach

- 80/20 train/test split, features standardized with `StandardScaler`.
- ANN: `4 → 6 (ReLU) → 6 (ReLU) → 1`, trained for 50 epochs with Adam and MSE loss.
- Best weights (lowest validation loss) are checkpointed to `best_model.pt`.

## Results

| Metric      | Value          |
|-------------|----------------|
| Test MSE    | ≈ 18.8 MW²     |
| Test RMSE   | ≈ 4.3 MW       |

Predictions land within roughly ±4 MW of the actual output on held-out data.

## Files

| File | Description |
|------|-------------|
| [`ANN_Regression.ipynb`](ANN_Regression.ipynb) | Main notebook: data prep, model, training, evaluation. |
| [`Neuron.ipynb`](Neuron.ipynb) | Scratch notebook demonstrating a single `nn.Linear` neuron. |
| [`powerplant_data.csv`](powerplant_data.csv) | The dataset. |

## Run it

```bash
pip install pandas numpy scikit-learn torch matplotlib
jupyter notebook ANN_Regression.ipynb
```
