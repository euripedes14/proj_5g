# Deep Learning for 5G Network Traffic Forecasting, YouTube Case Study

A comparative study of recurrent and attention-based neural networks for one-step-ahead uplink (UL) and downlink (DL) bitrate forecasting. implementation consists of an end-to-end experimental workflow covering data preparation, model training, evaluation and interactive benchmarking.

This project was created within the framework of course: **5G Architectures, Technologies, Applications and Key Performance Indicators** at  University of Patras, Dept of Computer Engineering and Informatics during 2024–2025, spring semester.

#Authors: Angeliki Papoutsi and Dimitra Balasi

#Objectives
- Implement separate bidirectional LSTM models for univariate UL and DL forecasting.
- Implement a Transformer encoder for joint multivariate UL and DL forecasting.
- Investigate the effect of temporal aggregation (1, 5 and 10 minutes) on prediction performance.
- Compare model predictions using RMSE and MAPE, including repeated training and evaluation runs.
- Provide a graphical interface for selecting models and inspecting experimental results.

# Dataset and preprocessing
The included `youtube_dataset.csv` contains 82,791 data rows (excluding the header), with two columns: `DL_bitrate` and `UL_bitrate`. The preprocessing pipeline:

1. Converts both columns to numeric values and removes rows containing missing or invalid values.
2. Assigns a synthetic timestamp index starting on 1 January 2024, assuming one observation per second.
3. Aggregates observations by summation into 1-, 5- or 10-minute intervals.
4. Splits the aggregated series chronologically: the first 60% is reserved for training and validation, with 5% of that portion used for validation; the remaining 40% is reserved for testing (approximately 57/3/40 overall).
5. Fits separate Min-Max scalers for UL and DL on the training partition only and applies them to validation and test data.
6. Creates rolling windows of five consecutive observations, using the next observation as the prediction target.

Zero-valued observations are retained. The aggregation interval determines the forecast horizon: one step corresponds to one, five or ten minutes, respectively.

## Model architectures and training
### Bidirectional LSTM — univariate forecasting
Separate models are trained for uplink and downlink bitrate prediction.
- Input shape: 5 × 1; output: one bitrate value.
- Architecture: three bidirectional LSTM layers followed by a linear output layer.
- Hidden dimension: 50; dropout: 0.2.
- Loss: MSE; optimizer: AdamW; learning rate: 0.0005.
- Batch size: 16; maximum epochs: 50; early stopping patience: 3.
- Learning rate schedule: StepLR with gamma 0.5 every 5 epochs.

### Transformer encoder — multivariate forecasting
A single model predicts uplink and downlink bitrate jointly.
- Input shape: 5 × 2; output: two bitrate values.
- Architecture: linear embedding, four Transformer encoder layers and a linear output layer.
- Model dimension: 64; attention heads: 8; dropout: 0.1 (PyTorch encoder default).
- Loss: MSE; optimizer: AdamW; learning rate: 0.0001.
- Batch size: 16; maximum epochs: 30; early stopping patience: 12.

Both architectures use the representation of the final input timestep for prediction. Checkpoints are selected using the validation-loss logic in the training scripts.

## Evaluation and benchmarking
The evaluation scripts calculate root mean squared error (RMSE) and mean absolute percentage error (MAPE), excluding zero targets from the MAPE calculation. Metrics are computed on normalized data, not inverse-transformed physical bitrate values. Prediction-versus-target plots are generated with Matplotlib.

The Tkinter GUI allows users to select the DL LSTM, UL LSTM or Transformer and specify a number of repeated runs. It retrains and evaluates the selected model and reports the mean and standard deviation of RMSE and MAPE. Transformer metrics are reported separately for UL and DL.

The Transformer performed well across all three temporal resolutions, while LSTM performance was less satisfactory at 5 and 10 minutes.

## Repository structure
- `youtube_dataset.csv` — Input UL/DL bitrate observations.
- `proepeksergasia_dl.py` — Cleaning, resampling, splitting, scaling and univariate sequence generation for both UL and DL.
- `proepejergasia_multi.py` — Combines univariate datasets into joint UL/DL datasets.
- `train_lstm_ul.py`, `train_lstm_dl.py` — Bidirectional LSTM training.
- `train_transformer.py` — Transformer encoder training.
- `ul_eval.py`, `dl_eval.py`, `transformer_eval.py` — Model evaluation and visualisation.
- `cmp_models.py` — Interactive repeated-experiment GUI.
- `ul.py`, `dl.py` — Dataset inspection and shape debugging.

## Installation and usage

```bash
pip install torch numpy pandas scikit-learn matplotlib
```
Tkinter is required for the GUI (`python3-tk`) and run commands from the repository root.

### 1. Prepare data

```bash
python proepeksergasia_dl.py
python proepejergasia_multi.py
```

To change temporal resolution, select exactly one of the following lines in `proepeksergasia_dl.py`, then rerun both preprocessing scripts:

```python
df_minute = df.resample("1min").sum()
# df_minute = df.resample("5min").sum()
# df_minute = df.resample("10min").sum()
```

### 2. Train models

```bash
python train_lstm_dl.py
python train_lstm_ul.py
python train_transformer.py
```

### 3. Evaluate and compare

```bash
python dl_eval.py
python ul_eval.py
python cmp_models.py
```

For Transformer evaluation, select Transformer in the GUI, which calls `evaluate_transformer()` in `transformer_eval.py`.

## Limitations

- The DL LSTM training script constructs its validation tensors from the training partition.
- Both LSTM evaluation scripts shift predictions by one sample and truncate the arrays; this differs from the direct target alignment used in Transformer evaluation.
- Repeated runs capture variability but do not guarantee reproducibility.


## Acknowledgements

Developed as an academic course project at the University of Patras. The project topic was provided by Nikos Raptis (nraptis@isi.gr).
