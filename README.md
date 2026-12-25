# Gas classification with an H₂S sensor

Classify resistance waveforms as H₂S, CH₄, CO₂ or air with a 1D CNN,
random forest, linear SVM, XGBoost or KNN.

Run from the repository root with Python 3.9.18 on Linux.

```sh
python -m pip install -r code/requirements.txt
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 MPLBACKEND=Agg
```

## Test

Use the models in `results/` and inputs in `data/`.

```sh
python code/evaluate.py
```

Predictions and metrics are saved to `runs/source_data/`.

## Train

Models and metrics are saved to `runs/`.

```sh
# Five-fold cross-validation
python code/train_cnn_cv.py --seed 42
python code/train_ml_cv.py --seed 123
python code/train_knn_cv.py --seed 1

# Evaluate on held-out concentrations
python code/train_cnn_concentration.py --seed 42
python code/train_ml_concentration.py --seed 1
python code/eval_knn_concentration.py --seed 1
```
