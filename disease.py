# ===============================
# 1. Import Libraries
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ===============================
# 2. Load Dataset (FIXED)
# ===============================
df = pd.read_csv(r"C:\Users\Acer\Desktop\python training\diabetes.csv")
print(df.head())

# ===============================
# 3. Data Preprocessing
# ===============================
cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

for col in cols:
    df[col] = df[col].replace(0, df[col].median())

# ===============================
# 4. Visualization
# ===============================
sns.countplot(x="Outcome", data=df)
plt.title("Diabetes Count")
plt.show()

# ===============================
# 5. Split Data
# ===============================
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# 6. Model Training
# ===============================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ===============================
# 7. Prediction
# ===============================
y_pred = model.predict(X_test)

# ===============================
# 8. Results
# ===============================
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ===============================
# 9. Test New Data (FIXED)
# ===============================
sample = np.array([[2,120,70,20,79,25.0,0.5,33]])
sample_df = pd.DataFrame(sample, columns=X.columns)

prediction = model.predict(sample_df)

if prediction[0] == 1:
    print("⚠️ High risk of Diabetes")
else:
    print("✅ Low risk of Diabetes")