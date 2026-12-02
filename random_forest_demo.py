from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import train_test_split

# 讀取內建資料集，並以 Pandas DataFrame 整理特徵與標籤。
data = load_breast_cancer(as_frame=True)
df = data.frame
X = df.drop(columns="target")
y = df["target"]

# 分層切分資料，保留 25% 作為測試集。
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(f"Test accuracy: {accuracy_score(y_test, y_pred):.2%}")

# 繪製混淆矩陣，並在程式所在資料夾輸出 300 dpi 圖檔。
fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=model.classes_, display_labels=data.target_names,
    cmap="Blues", colorbar=False, values_format="d", ax=ax,
)
ax.set(title="Random Forest | Confusion Matrix", xlabel="Predicted", ylabel="Actual")
fig.savefig(Path(__file__).with_name("confusion_matrix.png"), dpi=300)
plt.show()
