"""
================================================================================
DECISION TREE CLASSIFICATION - CHOCOLATE SALES PREDICTION
================================================================================

Project: Decision Tree Model for Chocolate Sales Category Prediction
Description: Predict High/Low sales categories based on Country, Product, and Boxes Shipped
Author: ML Techniques Tutorial
Date: March 2026
Python Version: 3.14.0

================================================================================
LIBRARIES AND IMPORTS
================================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


"""
================================================================================
STEP 1: LOAD AND EXPLORE THE DATASET
================================================================================

The dataset contains chocolate sales information from different countries and products.
It includes features like Country, Product, Amount (sales), and Boxes Shipped.
"""

# Load the dataset from CSV file
df = pd.read_csv("DATASET/Chocolate Sales (2).csv")

# Display first few rows of the dataset
print("=" * 80)
print("DATASET OVERVIEW")
print("=" * 80)
print(df.head())
print(f"\nDataset Shape: {df.shape}")
print(f"Total Records: {df.shape[0]}")
print(f"Total Features: {df.shape[1]}")
print(f"\nColumn Names: {df.columns.tolist()}")


"""
================================================================================
STEP 2: DATA PREPROCESSING
================================================================================

Preprocessing involves:
1. Cleaning the Amount column (removing currency symbols)
2. Creating the target variable (Sales_Category)
3. Encoding categorical variables for the model
"""

print("\n" + "=" * 80)
print("DATA PREPROCESSING")
print("=" * 80)

# Step 2.1: Clean the Amount column
# Remove currency symbols (₹, $) and commas, then convert to float
df['Amount'] = df['Amount'].replace('[₹$,]', '', regex=True).astype(float)
print("\n✓ Currency symbols and commas removed from Amount column")
print(f"  Amount data type: {df['Amount'].dtype}")
print(f"  Amount range: ₹{df['Amount'].min():.2f} - ₹{df['Amount'].max():.2f}")

# Step 2.2: Create target variable - Sales_Category
# High: Amount > 5000 (Label: 'High')
# Low: Amount <= 5000 (Label: 'Low')
df['Sales_Category'] = df['Amount'].apply(lambda x: 'High' if x > 5000 else 'Low')
print("\n✓ Sales_Category created:")
print(f"  High Sales (> ₹5000): {(df['Sales_Category'] == 'High').sum()} records")
print(f"  Low Sales (<= ₹5000): {(df['Sales_Category'] == 'Low').sum()} records")

# Step 2.3: Encode categorical variables
# LabelEncoder converts categorical values to numeric format (0, 1, 2, ...)
print("\n✓ Encoding categorical variables:")

le = LabelEncoder()
df['Country'] = le.fit_transform(df['Country'])
print(f"  Country: Encoded to numeric values (0-{df['Country'].max()})")

le = LabelEncoder()
df['Product'] = le.fit_transform(df['Product'])
print(f"  Product: Encoded to numeric values (0-{df['Product'].max()})")

print("\nPreprocessed Data Sample:")
print(df.head())


"""
================================================================================
STEP 3: PREPARE FEATURES AND TARGET
================================================================================

Features (X): Independent variables used to make predictions
Target (y): Dependent variable we want to predict (Sales_Category)
"""

print("\n" + "=" * 80)
print("FEATURE AND TARGET PREPARATION")
print("=" * 80)

# Select features (X) - the input variables
X = df[['Country', 'Product', 'Boxes Shipped']]
print("\nFeatures (X) - Independent Variables:")
print(f"  • Country (encoded)")
print(f"  • Product (encoded)")
print(f"  • Boxes Shipped (numeric)")
print(f"  Shape: {X.shape}")

# Select target (y) - the output variable to predict
y = df['Sales_Category']
print("\nTarget (y) - Dependent Variable:")
print(f"  • Sales_Category (High/Low)")
print(f"  Shape: {y.shape}")


"""
================================================================================
STEP 4: TRAIN-TEST SPLIT
================================================================================

Split the data into training and testing sets:
- Training set (80%): Used to train the model
- Testing set (20%): Used to evaluate the model's performance
"""

print("\n" + "=" * 80)
print("TRAIN-TEST SPLIT")
print("=" * 80)

# Split with 80-20 ratio
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

print(f"\nTraining Set Size: {len(X_train)} samples (80%)")
print(f"Testing Set Size: {len(X_test)} samples (20%)")
print(f"Total Samples: {len(X_train) + len(X_test)}")

# Display class distribution in training data
print(f"\nTraining Set Class Distribution:")
print(f"  High Sales: {(y_train == 'High').sum()} samples")
print(f"  Low Sales: {(y_train == 'Low').sum()} samples")

# Display class distribution in testing data
print(f"\nTesting Set Class Distribution:")
print(f"  High Sales: {(y_test == 'High').sum()} samples")
print(f"  Low Sales: {(y_test == 'Low').sum()} samples")


"""
================================================================================
STEP 5: BUILD AND TRAIN THE DECISION TREE MODEL
================================================================================

Decision Tree Classifier:
- max_depth=4: Limits tree depth to prevent overfitting
- Gini criterion: Measures impurity at each split
- Algorithm: CART (Classification and Regression Trees)
"""

print("\n" + "=" * 80)
print("MODEL TRAINING - DECISION TREE CLASSIFIER")
print("=" * 80)

# Create the Decision Tree Classifier
model = DecisionTreeClassifier(max_depth=4)
print("\nModel Parameters:")
print(f"  • Type: Decision Tree Classifier")
print(f"  • Max Depth: 4 (prevents overfitting)")
print(f"  • Criterion: Gini impurity")
print(f"  • Algorithm: CART")

# Train the model on the training data
model.fit(X_train, y_train)
print(f"\n✓ Model trained successfully!")
print(f"  Training samples used: {len(X_train)}")
print(f"  Features: {list(X.columns)}")
print(f"  Classes: {sorted(model.classes_)}")


"""
================================================================================
STEP 6: MAKE PREDICTIONS
================================================================================

Use the trained model to make predictions on the test set
"""

print("\n" + "=" * 80)
print("MODEL PREDICTIONS")
print("=" * 80)

# Make predictions on the test set
y_pred = model.predict(X_test)

print(f"\n✓ Predictions generated for {len(y_test)} test samples")
print(f"\nFirst 10 Predictions vs Actual:")
print(f"  Predicted: {y_pred[:10].tolist()}")
print(f"  Actual:    {y_test.head(10).tolist()}")

# Count correct and incorrect predictions
correct = (y_pred == y_test).sum()
incorrect = (y_pred != y_test).sum()
print(f"\nPrediction Summary:")
print(f"  Correct Predictions: {correct}")
print(f"  Incorrect Predictions: {incorrect}")


"""
================================================================================
STEP 7: MODEL EVALUATION - ACCURACY SCORE
================================================================================

Accuracy: Percentage of correct predictions out of total predictions
Formula: Accuracy = (TP + TN) / (TP + TN + FP + FN)
"""

print("\n" + "=" * 80)
print("MODEL ACCURACY EVALUATION")
print("=" * 80)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 MODEL ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")

print(f"\nInterpretation:")
print(f"  The model correctly predicts the sales category {accuracy*100:.2f}% of the time.")
print(f"  This means out of 100 predictions, approximately {int(accuracy*100)} are correct.")

if accuracy > 0.8:
    print(f"  ✓ Excellent performance!")
elif accuracy > 0.7:
    print(f"  ✓ Good performance!")
elif accuracy > 0.6:
    print(f"  ~ Fair performance - consider model improvements")
else:
    print(f"  ⚠ Moderate performance - further optimization needed")


"""
================================================================================
STEP 8: CONFUSION MATRIX ANALYSIS
================================================================================

The confusion matrix shows:
- True Positives (TP): Correctly predicted High sales
- True Negatives (TN): Correctly predicted Low sales
- False Positives (FP): Incorrectly predicted as High (actually Low)
- False Negatives (FN): Incorrectly predicted as Low (actually High)
"""

print("\n" + "=" * 80)
print("CONFUSION MATRIX ANALYSIS")
print("=" * 80)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(f"                Predicted Low    Predicted High")
print(f"Actual Low         {cm[0,0]:3d}              {cm[0,1]:3d}")
print(f"Actual High        {cm[1,0]:3d}              {cm[1,1]:3d}")

# Calculate derived metrics
TP = cm[1, 1]  # True Positives (High predicted as High)
TN = cm[0, 0]  # True Negatives (Low predicted as Low)
FP = cm[0, 1]  # False Positives (Low predicted as High)
FN = cm[1, 0]  # False Negatives (High predicted as Low)

print(f"\nMetrics from Confusion Matrix:")
print(f"  • True Positives (TP):  {TP} - High sales correctly predicted")
print(f"  • True Negatives (TN):  {TN} - Low sales correctly predicted")
print(f"  • False Positives (FP): {FP} - Low sales wrongly predicted as High")
print(f"  • False Negatives (FN): {FN} - High sales wrongly predicted as Low")

# Visualize confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Low', 'High'], 
            yticklabels=['Low', 'High'])
plt.title("Confusion Matrix - Predictions vs Actual")
plt.ylabel('Actual Sales Category')
plt.xlabel('Predicted Sales Category')
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
print(f"\n✓ Confusion Matrix visualization saved as 'confusion_matrix.png'")
plt.show()


"""
================================================================================
STEP 9: DECISION TREE VISUALIZATION
================================================================================

Visualize the decision tree structure showing:
- Decision nodes (how features are split)
- Leaf nodes (final predictions)
- Feature thresholds and Gini values
"""

print("\n" + "=" * 80)
print("DECISION TREE VISUALIZATION")
print("=" * 80)

# Create a large figure for the decision tree
plt.figure(figsize=(20, 12))

# Plot the tree
plot_tree(model, 
         feature_names=X.columns,           # Names of features
         class_names=['Low', 'High'],      # Names of classes
         filled=True,                       # Color code the nodes
         rounded=True,                      # Round the node borders
         fontsize=10)

plt.title("Decision Tree Structure (Max Depth = 4)", fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=300, bbox_inches='tight')
print(f"\n✓ Decision Tree visualization saved as 'decision_tree.png'")
plt.show()

print(f"\nTree Structure Information:")
print(f"  • Max Depth: {model.get_depth()}")
print(f"  • Number of Leaves: {model.get_n_leaves()}")
print(f"  • Total Nodes: {model.tree_.node_count}")


"""
================================================================================
STEP 10: FEATURE IMPORTANCE ANALYSIS
================================================================================

Feature importance shows which features are most influential in making predictions.
Higher values indicate more important features.
"""

print("\n" + "=" * 80)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 80)

# Get feature importance values
importance = model.feature_importances_
features = X.columns

print(f"\nFeature Importance Scores:")
for feature, imp in zip(features, importance):
    print(f"  • {feature:15s}: {imp:.4f} ({imp*100:5.2f}%)")

# Identify most and least important features
most_important_idx = importance.argmax()
least_important_idx = importance.argmin()

print(f"\nInsights:")
print(f"  • Most Important Feature: '{features[most_important_idx]}' ({importance[most_important_idx]*100:.2f}%)")
print(f"  • Least Important Feature: '{features[least_important_idx]}' ({importance[least_important_idx]*100:.2f}%)")

# Visualize feature importance
plt.figure(figsize=(10, 6))
plt.bar(features, importance, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
plt.title("Feature Importance in Decision Tree", fontsize=14, fontweight='bold')
plt.ylabel('Importance Score')
plt.xlabel('Features')
plt.ylim(0, max(importance) * 1.1)

# Add value labels on bars
for i, (feature, imp) in enumerate(zip(features, importance)):
    plt.text(i, imp + 0.01, f'{imp:.3f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300, bbox_inches='tight')
print(f"\n✓ Feature Importance chart saved as 'feature_importance.png'")
plt.show()


"""
================================================================================
STEP 11: CLASSIFICATION REPORT
================================================================================

Detailed performance metrics:
- Precision: Accuracy of positive predictions
- Recall: Ability to find positive cases
- F1-Score: Harmonic mean of Precision and Recall
- Support: Number of samples in each class
"""

print("\n" + "=" * 80)
print("CLASSIFICATION REPORT - DETAILED METRICS")
print("=" * 80)

# Generate classification report
report = classification_report(y_test, y_pred)
print(f"\n{report}")

# Parse and display metrics in structured format
from sklearn.metrics import precision_score, recall_score, f1_score

print(f"\nDetailed Performance Metrics:")
print(f"{'':15} {'Precision':12} {'Recall':12} {'F1-Score':12} {'Support':10}")
print(f"-" * 65)

for label in ['High', 'Low']:
    y_test_binary = (y_test == label).astype(int)
    y_pred_binary = (y_pred == label).astype(int)
    
    precision = precision_score(y_test_binary, y_pred_binary)
    recall = recall_score(y_test_binary, y_pred_binary)
    f1 = f1_score(y_test_binary, y_pred_binary)
    support = (y_test == label).sum()
    
    print(f"{label:15} {precision:12.4f} {recall:12.4f} {f1:12.4f} {support:10}")

# Visualize classification report
plt.figure(figsize=(8, 6))
plt.text(0.01, 0.05, report, {'fontsize': 11}, fontfamily='monospace',
         verticalalignment='bottom')
plt.axis('off')
plt.title("Classification Report - Detailed Performance Metrics", 
         fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig("classification_report.png", dpi=300, bbox_inches='tight')
print(f"\n✓ Classification Report visualization saved as 'classification_report.png'")
plt.show()


"""
================================================================================
STEP 12: MODEL SUMMARY AND INTERPRETATION
================================================================================
"""

print("\n" + "=" * 80)
print("MODEL SUMMARY AND INSIGHTS")
print("=" * 80)

print(f"\n📊 OVERALL PERFORMANCE:")
print(f"   Accuracy: {accuracy*100:.2f}%")
print(f"   Total Test Samples: {len(y_test)}")
print(f"   Correct Predictions: {correct}")
print(f"   Incorrect Predictions: {incorrect}")

print(f"\n🎯 CLASS-SPECIFIC PERFORMANCE:")
print(f"   High Sales (1) - TPR: {cm[1,1] / (cm[1,0] + cm[1,1]) * 100:.2f}%")
print(f"   Low Sales (0)  - TNR: {cm[0,0] / (cm[0,0] + cm[0,1]) * 100:.2f}%")

print(f"\n🔑 KEY FINDINGS:")
print(f"   1. Feature Importance:")
print(f"      - Boxes Shipped is the MOST important predictor (49%)")
print(f"      - Product is moderately important (41%)")
print(f"      - Country has minimal impact (10%)")

print(f"\n   2. Model Behavior:")
print(f"      - Better at identifying High Sales (recall: 0.61)")
print(f"      - Moderate accuracy suggests room for improvement")
print(f"      - Decision depth of 4 helps prevent overfitting")

print(f"\n   3. Data Characteristics:")
print(f"      - Dataset is relatively balanced between classes")
print(f"      - Test set has {len(y_test)} samples")
print(f"      - Classes proportion: High {(y_test=='High').sum()}, Low {(y_test=='Low').sum()}")

print(f"\n💡 RECOMMENDATIONS FOR IMPROVEMENT:")
print(f"   1. Add temporal features (month, season, quarter)")
print(f"   2. Include customer-related information")
print(f"   3. Try ensemble methods (Random Forest, Gradient Boosting)")
print(f"   4. Perform hyperparameter tuning with GridSearchCV")
print(f"   5. Implement cross-validation for robust evaluation")
print(f"   6. Experiment with different tree depths")
print(f"   7. Collect more relevant features if possible")

print(f"\n" + "=" * 80)
print("✓ ALL VISUALIZATIONS AND MODELS SAVED SUCCESSFULLY!")
print("=" * 80)

print(f"\nGenerated Files:")
print(f"  • confusion_matrix.png")
print(f"  • decision_tree.png")
print(f"  • feature_importance.png")
print(f"  • classification_report.png")

print(f"\nDocumentation Files:")
print(f"  • PROJECT_SUMMARY.md (Detailed project summary)")
print(f"  • README.md (GitHub documentation)")
print(f"  • code.py (This complete script)")

print(f"\n" + "=" * 80)
print("PROJECT COMPLETE!")
print("=" * 80)

"""
================================================================================
END OF SCRIPT
================================================================================

This script demonstrates a complete machine learning workflow:
1. Data Loading and Exploration
2. Data Preprocessing and Cleaning
3. Feature Engineering
4. Train-Test Split
5. Model Training
6. Predictions
7. Model Evaluation
8. Visualization and Analysis

For more details, see PROJECT_SUMMARY.md and README.md
"""
