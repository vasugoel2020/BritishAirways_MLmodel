# booking_pipeline_no_ppt.py
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, roc_auc_score, accuracy_score,
                             confusion_matrix, precision_score, recall_score,
                             roc_curve, auc)
# -------------- Load ----------------
file_path = r"C:\Users\yzyas\Downloads\customer_booking.csv"   # update path if needed
df = pd.read_csv(file_path, encoding='latin1')

# -------------- Feature engineering --------------
# Split route into origin and dest (assumes route is 6 chars like AKLDEL)
df['origin'] = df['route'].str[:3]
df['dest'] = df['route'].str[-3:]
df['is_long_flight'] = (df['flight_duration'] > 6).astype(int)

# target and X
target = 'booking_complete'
drop_cols = ['route']
X = df.drop(columns=[target] + drop_cols)
y = df[target]


sample_size = 20000
if len(df) > sample_size:
    X, _, y, _ = train_test_split(X, y, stratify=y, train_size=sample_size, random_state=42)

# -------------- Columns --------------
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

# -------------- Preprocessing & Model --------------
numeric_transformer = Pipeline([('scaler', StandardScaler())])
categorical_transformer = Pipeline([('ohe', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_cols),
    ('cat', categorical_transformer, categorical_cols)
], remainder='drop')

model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')

pipeline = Pipeline([('pre', preprocessor), ('clf', model)])

# -------------- Train/Test + CV --------------
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
print("5-fold CV ROC AUC scores:", cv_auc)
print("CV ROC AUC mean: {:.4f} ± {:.4f}".format(cv_auc.mean(), cv_auc.std()))

# -------------- Fit and evaluate --------------
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_proba)
cm = confusion_matrix(y_test, y_pred)

print("\nTest set metrics:")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"ROC AUC: {roc:.4f}")
print("Confusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))

# get OHE categories to build feature names
ohe = pipeline.named_steps['pre'].named_transformers_['cat'].named_steps['ohe']
cat_feature_names = []
for i, col in enumerate(categorical_cols):
    cats = ohe.categories_[i]
    cat_feature_names.extend([f"{col}__{c}" for c in cats])

feature_names = numeric_cols + cat_feature_names
importances = pipeline.named_steps['clf'].feature_importances_
feat_imp = pd.DataFrame({'feature': feature_names, 'importance': importances})
feat_imp = feat_imp.sort_values('importance', ascending=False).reset_index(drop=True)
feat_imp.to_csv('feature_importances.csv', index=False)
print("\nSaved feature importances to feature_importances.csv")

# -------------- Plots --------------
# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.savefig('roc_curve.png', bbox_inches='tight')
plt.close()

# Confusion matrix (normalized)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(4,4))
plt.imshow(cm_norm, interpolation='nearest')
plt.title('Confusion Matrix (normalized)')
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['0','1'])
plt.yticks(tick_marks, ['0','1'])
for i in range(cm_norm.shape[0]):
    for j in range(cm_norm.shape[1]):
        plt.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]:.2f})", ha='center', va='center', color='white' if cm_norm[i,j] > 0.5 else 'black')
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.savefig('confusion_matrix.png', bbox_inches='tight')
plt.close()

# Top feature importances bar
top_n = 15
top = feat_imp.head(top_n)
plt.figure(figsize=(6, max(3, top_n*0.25)))
plt.barh(top['feature'][::-1], top['importance'][::-1])
plt.xlabel('Importance')
plt.title('Top Feature Importances')
plt.tight_layout()
plt.savefig('feature_importance.png', bbox_inches='tight')
plt.close()

# -------------- Save model --------------
joblib.dump(pipeline, 'random_forest_pipeline.joblib')
print("Saved trained pipeline to random_forest_pipeline.joblib")

# End
