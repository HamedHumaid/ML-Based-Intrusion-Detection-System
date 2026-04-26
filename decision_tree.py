import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')
from sklearn.tree import plot_tree
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.tree import export_text

data = pd.read_csv("final_dataset.csv")

X = data.drop("label", axis=1)
y = data["label"]

X = pd.get_dummies(X)

# Replace inf and -inf with NaN and then fill NaN with 0
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

decision_tree = DecisionTreeClassifier() # create a DT
decision_tree.fit(X_train, y_train)  # Train the DT

y_pred = decision_tree.predict(X_test)  

accuracy = accuracy_score(y_test, y_pred) 
print(f'Accuracy: {accuracy:.2f}')

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Tree rule text format
tree_rules = export_text(
    decision_tree,
    feature_names=list(X.columns)
)
print(tree_rules)

# Visualize the decision tree
fig = plt.figure(figsize=(20,10))
plot_tree(decision_tree, 
          feature_names=X.columns, 
          class_names=True, 
          filled=True, 
          rounded=True)

fig.savefig('decision_tree.png')
print("Tree saved as 'decision_tree.png' in your project folder!")
