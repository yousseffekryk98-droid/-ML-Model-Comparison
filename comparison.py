# # Machine Learning Algorithm Comparison
# **Breast Cancer Wisconsin (Diagnostic)**  
# Logistic Regression • Random Forest • Decision Tree
# 
# Goal: classify tumors as benign (0) or malignant (1) and compare the three models on the same held-out test set. This is an educational experiment, not a clinical diagnostic tool.
# 
# Dataset: [Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) | [UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). The included CSV is a normalized export of scikit-learn's bundled copy of the same UCI dataset, not a direct Kaggle download. To use the original Kaggle file, place `data.csv` beside this notebook or attach the Kaggle dataset to a Kaggle notebook.
import utils.session
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)

Path('results').mkdir(exist_ok=True)


# ## 1. Load and inspect the dataset
# Remove the patient ID and empty columns if using Kaggle's CSV. Encode malignant as 1 and benign as 0. Check dimensions, missing values and class counts.
kaggle_paths = [Path('data.csv'), Path('/kaggle/input/breast-cancer-wisconsin-data/data.csv')]
if Path('/kaggle/input').exists():
    kaggle_paths += list(Path('/kaggle/input').glob('**/breast-cancer-wisconsin-data/data.csv'))
kaggle_file = next((f for f in kaggle_paths if f.exists()), None)
if kaggle_file is not None:
    df = pd.read_csv(kaggle_file)
    df = df.drop(columns=['id'], errors='ignore').dropna(axis=1, how='all')
    df['diagnosis'] = df['diagnosis'].map({'B': 0, 'M': 1})
    source = f'Kaggle CSV: {kaggle_file}'
elif Path('breast_cancer.csv').exists():
    df = pd.read_csv('breast_cancer.csv')
    source = 'Included CSV: scikit-learn UCI copy'
else:
    data = load_breast_cancer(as_frame=True)
    df = data.data.copy()
    df['diagnosis'] = 1 - data.target  # malignant = 1
    source = 'scikit-learn UCI copy'

assert df['diagnosis'].isin([0, 1]).all()
X = df.drop(columns='diagnosis')
y = df['diagnosis'].astype(int)
print(source)
print('Samples:', len(df), '| Features:', X.shape[1])
print('Missing feature values:', X.isna().sum().sum())
print('Class counts:', y.value_counts().rename(index={0:'Benign', 1:'Malignant'}).to_dict())
print(df.head().to_string(index=False))


# ## 2. Explore the target distribution
ax = y.value_counts().sort_index().rename(index={0:'Benign', 1:'Malignant'}).plot.bar(rot=0)
ax.set(title='Class distribution', ylabel='Number of samples')
for bars in ax.containers:
    ax.bar_label(bars)
plt.tight_layout()
plt.savefig('results/class_distribution.png', dpi=160)
plt.show()


# ## 3. Split data and define the models
# 80% training and 20% testing, with stratification and random state 42. The imputer and scaler are fitted only on training data via pipelines. Scaling is used for logistic regression; trees do not need it. Fixed model settings, no test-set tuning.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print('Training:', len(X_train), '| Testing:', len(X_test))
models = {
    'Logistic Regression': make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)),
    'Random Forest': make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=100, random_state=42)),
    'Decision Tree': make_pipeline(SimpleImputer(strategy='median'), DecisionTreeClassifier(random_state=42))
}


# ## 4. Train and evaluate
# Accuracy = proportion of correct predictions. Precision = true malignant predictions / all predicted malignant. Recall = detected malignant / all actual malignant. F1 balances precision and recall. ROC-AUC measures ranking ability. Five-fold stratified CV uses training data only and estimates stability.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
predictions = {}
probabilities = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    predictions[name] = pred
    probabilities[name] = prob
    rows.append({'Model': name, 'Accuracy': accuracy_score(y_test, pred),
                 'Precision': precision_score(y_test, pred, zero_division=0),
                 'Recall': recall_score(y_test, pred, zero_division=0),
                 'F1': f1_score(y_test, pred, zero_division=0),
                 'ROC-AUC': roc_auc_score(y_test, prob),
                 'CV accuracy mean': scores.mean(), 'CV accuracy std': scores.std()})
results = pd.DataFrame(rows).set_index('Model')
results.to_csv('results/metrics.csv')
print(results.round(4).to_string())


# ## 5. Compare metrics visually
ax = results[['Accuracy','Precision','Recall','F1']].plot.bar(figsize=(9, 4.8), rot=0)
ax.set(ylim=(0,1.12), ylabel='Score', title='Held-out test performance')
ax.legend(loc='upper center', ncol=4, frameon=False)
for bars in ax.containers:
    ax.bar_label(bars, fmt='%.2f', fontsize=8)
plt.tight_layout()
plt.savefig('results/comparison.png', dpi=180)
plt.show()


# ## 6. Confusion matrices
# Rows are actual labels; columns are predicted labels. The lower-left cell is a false negative (missed malignant sample).
for name, pred in predictions.items():
    fig, ax = plt.subplots(figsize=(4.2,3.6))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=[0,1],
        display_labels=['Benign','Malignant'], ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(name)
    plt.tight_layout()
    plt.savefig('results/confusion_' + name.lower().replace(' ','_') + '.png', dpi=160)
    plt.show()


# ## 7. ROC curves
fig, ax = plt.subplots(figsize=(6,4.5))
for name, prob in probabilities.items():
    RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=ax)
ax.plot([0,1],[0,1], '--', label='Chance')
ax.legend(loc='lower right')
ax.set_title('ROC curves (malignant = positive)')
plt.tight_layout()
plt.savefig('results/roc.png', dpi=160)
plt.show()


# ## 8. Conclusion
# Logistic regression learns a linear decision boundary; a decision tree learns feature-based rules; random forest averages predictions from many trees to reduce variance. Compare the scores below rather than assuming any model always wins. The small dataset and a single held-out split limit generalization.
best = results['Accuracy'].idxmax()
print(f'Highest test accuracy: {best} ({results.loc[best, "Accuracy"]:.2%})')
print(f'Highest training CV mean: {results["CV accuracy mean"].idxmax()}')
print(f'Highest malignant recall: {results["Recall"].idxmax()}')
print('These results are specific to this experiment, not clinical validation.')
