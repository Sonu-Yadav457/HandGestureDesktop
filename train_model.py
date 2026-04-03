import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import joblib

# Load the dataset
df = pd.read_csv('gesture_data.csv', header=None)
print('shape of dataset:', df.shape)
print('\nSameple per gesture:\n', df[42].value_counts())

# Split the dataset into features and labels

X = df.iloc[:, :-1].values  # Features (landmark coordinates)
y = df.iloc[:, -1].values   # Labels (gesture classes)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train a Random Forest Classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

#evaluate the model
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred,target_names=['Cursor Move', 'Click', 'Scroll', 'Brightness Control', 'Screenshot']))

#confusion matrix
ConfusionMatrixDisplay.from_estimator(
    clf, X_test, y_test,
    display_labels=['Cursor Move', 'Click', 'Scroll', 'Brightness Control', 'Screenshot'],
    cmap='Blues'
)

plt.title('Gesture Classification — Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

# 7. Save model
joblib.dump(clf, 'model.pkl')
print("\nmodel.pkl saved!")