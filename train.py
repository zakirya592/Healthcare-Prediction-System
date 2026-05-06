import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score ,classification_report
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression


# 1. Load Data
# =========================
df = pd.read_csv("data/heart.csv")

# print('To check null value ',df.isnull().sum())
# print('To check data type ',df.info())
# print('To check duplicate value ',df.duplicated().sum())
# print("\nFinal Data Shape:", df.shape)
# print('To check statistical value ',df.describe())
# print('To check target value count ',df['target'].value_counts())

# 2. Cleaning
# =========================
df.drop_duplicates(inplace=True)
df.fillna(df.median(), inplace=True)

# 3. Encoding (IMPORTANT)
# =========================
df = pd.get_dummies(df, columns=['cp','restecg','slope','thal'], drop_first=True)

# 4. Split Features & Target
# =========================
X = df.drop('target', axis=1)
y = df['target']
# print("Features shape:", X.shape)
# print("Target shape:", y.shape)

# 5. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Display train data details
print("Features (X_train):\n", X_train)
print("\nLabels (y_train):\n", y_train)

# Display test data details
print("Features (X_test):\n", X_test)
print("\nLabels (y_test):\n", y_test)

# 6. Handle Imbalance
# =========================
# smote = SMOTE()
# X_train, y_train = smote.fit_resample(X_train, y_train)

# 7. Scale Features
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 8. Train Model
# =========================
# model = RandomForestClassifier(n_estimators=100,
#     max_depth=5,
#     min_samples_split=5,
#     min_samples_leaf=2,
#     random_state=42)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 9. Evaluate
# =========================

# Train Accuracy
y_train_pred = model.predict(X_train)
train_acc = accuracy_score(y_train, y_train_pred)

# Test Accuracy
y_test_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, y_test_pred)

# print("\n🎯 Train Accuracy:", train_acc)
# print("🎯 Test Accuracy :", test_acc)

# print("\n📊 Classification Report:\n")
# print(classification_report(y_test, y_test_pred))

# 10. Save Files
# =========================
# joblib.dump(model, "model/model.pkl")
# joblib.dump(scaler, "model/scaler.pkl")
# joblib.dump(X.columns.tolist(), "model/columns.pkl")

# print("Model saved successfully!")


