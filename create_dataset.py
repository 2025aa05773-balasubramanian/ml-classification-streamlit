import pandas as pd
from sklearn.datasets import load_breast_cancer

# Load dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# Combine features and target
df = pd.concat([X, y], axis=1)

# Save full dataset
df.to_csv("breast_cancer_full.csv", index=False)

# Create test dataset (for Streamlit upload)
test_df = df.sample(frac=0.2, random_state=42)
test_df.to_csv("breast_cancer_test.csv", index=False)

print("Files created:")
print("1. breast_cancer_full.csv (for training)")
print("2. breast_cancer_test.csv (for Streamlit upload)")
