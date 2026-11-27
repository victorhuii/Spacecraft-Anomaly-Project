# Architecture

Historical NASA telemetry research comparing statistical detectors and LSTM forecasting in a full-stack dashboard.

## Data flow

```mermaid
flowchart TD
    n0["Historical SMAP and MSL channels"]
    n1["Chronological preprocessing and windows"]
    n2["Statistical detectors or LSTM forecasts"]
    n3["Backend model and result API"]
    n4["React telemetry and analytics views"]
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

## Source map

- [src/data.py](../src/data.py)
- [src/models.py](../src/models.py)
- [src/detection.py](../src/detection.py)
- [src/evaluate.py](../src/evaluate.py)
- [src/holdout.py](../src/holdout.py)
- [src/export_demo.py](../src/export_demo.py)
- [api/demo.py](../api/demo.py)
- [api/main.py](../api/main.py)
- [frontend/src/App.tsx](../frontend/src/App.tsx)

## Evidence and boundaries

Existing telemetry study and model-comparison documentation; no new evaluation in this profile update. Historical research, not an operational spacecraft monitoring or safety system.

The local application runs model inference. The hosted demo instead serves precomputed historical predictions through `api/demo.py`; browser interaction does not retrain the model. Existing reports document the research protocol. No new model evaluation was performed for this documentation update.

See [setup and recorded results](../README.md), [design choices](DECISIONS.md), and [portfolio notes](../README.md).
