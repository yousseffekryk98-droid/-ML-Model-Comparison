# ML Algorithm Comparison

## Run
1. Extract the ZIP. Open a terminal in the project folder.
2. `python -m pip install -r requirements.txt`
3. `python comparison.py` or `jupyter notebook comparison.ipynb` (Run All).

The notebook is already executed and includes results. The Python script generates the same charts and metrics in results/.

## Dataset
Kaggle: https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data
UCI: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
Actual run: scikit-learn's bundled copy of UCI WDBC, exported as breast_cancer.csv. Direct Kaggle download was unavailable in the execution environment. Download Kaggle's data.csv and place it beside the notebook/script to use the original CSV instead; that file takes priority. Feature column names differ, but both represent the same underlying benchmark. Exact tree results may differ between versions/formats. Target: 0 benign, 1 malignant.

Educational use only; not a clinical tool.
