# Decision Tree Chocolate Sales Classification - Complete Project Summary

## Project Overview
This project implements a **Decision Tree Classification Model** to predict chocolate sales categories (High/Low) based on country, product type, and boxes shipped. The model analyzes historical chocolate sales data and classifies sales into two categories: High Sales (>₹5000) and Low Sales (≤₹5000).

---

## Dataset Information

### Data Source
- **File**: Chocolate Sales (2).csv
- **Location**: DATASET/ folder
- **Format**: CSV (Comma-Separated Values)

### Data Features
The dataset contains the following key features:
- **Country**: Geographic location of the sale (encoded)
- **Product**: Type of chocolate product sold (encoded)
- **Boxes Shipped**: Number of boxes shipped in the transaction
- **Amount**: Sales amount in currency (₹/$ format) - used to create target variable

### Data Preprocessing
1. **Currency Cleaning**: Removed currency symbols (₹, $) and commas from the Amount column
2. **Target Variable Creation**: Created 'Sales_Category' by classifying sales amounts:
   - 'High': Amount > ₹5000
   - 'Low': Amount ≤ ₹5000
3. **Encoding**: Applied LabelEncoder to convert categorical variables (Country, Product) to numeric format

---

## Model Architecture

### Model Type
**Decision Tree Classifier** with the following parameters:
- **Max Depth**: 4 (prevents overfitting by limiting tree depth)
- **Algorithm**: CART (Classification and Regression Trees)
- **Criterion**: Gini impurity (default)

### Features Used for Prediction
1. Country (encoded)
2. Product (encoded)
3. Boxes Shipped

### Target Variable
Sales_Category (Binary Classification):
- Class 0: Low Sales (≤₹5000)
- Class 1: High Sales (>₹5000)

---

## Model Performance Results

### Overall Accuracy
**Accuracy: 54.95%** (0.5494672754946728)

### Confusion Matrix
```
                Predicted Low    Predicted High
Actual Low          214               138
Actual High         158               147
```

**Breakdown:**
- **True Negatives (TN)**: 214 - Correctly predicted Low sales
- **False Positives (FP)**: 138 - Incorrectly predicted High sales
- **False Negatives (FN)**: 158 - Incorrectly predicted Low sales
- **True Positives (TP)**: 147 - Correctly predicted High sales

### Classification Report

#### Precision
- **High Sales**: 0.58 (58% of predicted High sales were actually High)
- **Low Sales**: 0.52 (52% of predicted Low sales were actually Low)
- **Macro Avg**: 0.55

#### Recall (Sensitivity)
- **High Sales**: 0.61 (61% of actual High sales were correctly identified)
- **Low Sales**: 0.48 (48% of actual Low sales were correctly identified)
- **Macro Avg**: 0.54

#### F1-Score (Harmonic Mean of Precision & Recall)
- **High Sales**: 0.59
- **Low Sales**: 0.50
- **Macro Avg**: 0.54

#### Support
- **High Sales**: 305 samples in test set
- **Low Sales**: 352 samples in test set
- **Total**: 657 test samples

---

## Feature Importance Analysis

The relative importance of features in making predictions:

| Feature | Importance |
|---------|-----------|
| **Boxes Shipped** | 0.49 (49%) - Most important |
| **Product** | 0.41 (41%) - Moderately important |
| **Country** | 0.10 (10%) - Least important |

**Insight**: The number of boxes shipped is the strongest predictor of sales category, followed by the product type. The country has minimal impact on sales category classification.

---

## Data Characteristics

### Train-Test Split
- **Training Set**: 80% of data
- **Testing Set**: 20% of data
- **Random State**: Default (for reproducibility)

### Class Distribution
- **Total Samples**: 657 (test set)
- **High Sales**: 305 samples (46.4%)
- **Low Sales**: 352 samples (53.6%)

Note: The dataset is relatively balanced between classes, making accuracy a suitable metric.

---

## Model Insights

### Strengths
1. ✓ Simple and interpretable model - easy to understand decision rules
2. ✓ Fast prediction time - suitable for real-time applications
3. ✓ Handles both numerical and categorical features
4. ✓ Provides feature importance rankings
5. ✓ Depth-limited (max_depth=4) prevents overfitting

### Challenges & Areas for Improvement
1. ✗ **Moderate Accuracy (54.95%)**: Only slightly better than random guessing (50%)
2. ✗ **Imbalanced Performance**: Better at identifying High sales (recall 0.61) than Low sales (recall 0.48)
3. ✗ **Missing Features**: Only 3 features may be insufficient for accurate predictions

### Recommendations for Enhancement
1. **Feature Engineering**:
   - Include temporal features (month, season, day of week)
   - Add customer-related information
   - Create polynomial or interaction features
   - Include historical sales velocity

2. **Model Improvement**:
   - Try other algorithms (Random Forest, Gradient Boosting, SVM)
   - Use hyperparameter tuning (GridSearchCV)
   - Implement class weights to balance predictions
   - Experiment with different tree depths

3. **Data Enhancement**:
   - Collect more relevant features
   - Increase dataset size if possible
   - Handle any class imbalance through resampling

4. **Validation Strategy**:
   - Implement Cross-Validation (K-Fold)
   - Use different random states for multiple train-test splits
   - Generate ROC-AUC curves for better evaluation

---

## Visualizations Generated

### 1. Confusion Matrix
- Shows the distribution of correct and incorrect predictions
- Saved as: `confusion_matrix.png`

### 2. Decision Tree Structure
- Visual representation of the decision-making process
- Shows 4 levels of splits based on feature thresholds
- Saved as: `decision_tree.png`

### 3. Feature Importance Bar Chart
- Displays relative importance of each feature
- Saved as: `feature_importance.png`

### 4. Classification Report
- Comprehensive metrics including precision, recall, F1-score
- Saved as: `classification_report.png`

---

## Technologies & Libraries Used

| Technology | Version | Purpose |
|-----------|---------|----------|
| Python | 3.14.0 | Programming Language |
| pandas | 3.0.1 | Data manipulation & analysis |
| scikit-learn | 1.8.0 | Machine learning algorithms |
| matplotlib | 3.10.8 | Data visualization |
| seaborn | 0.13.2 | Statistical visualization |
| numpy | 2.4.3 | Numerical computations |

---

## File Structure

```
decision tree/
├── decision_tree_chocolate_sales.ipynb    # Main Jupyter notebook
├── code.py                                 # Complete Python script
├── PROJECT_SUMMARY.md                      # This file
├── README.md                               # GitHub documentation
├── DATASET/
│   ├── Chocolate Sales (2).csv            # Original dataset
│   └── ChocolateSales.pbit                # Power BI dashboard
├── confusion_matrix.png                    # Evaluation visualization
├── decision_tree.png                       # Tree structure visualization
├── feature_importance.png                  # Feature importance chart
└── classification_report.png               # Performance metrics
```

---

## How to Run the Project

### Prerequisites
```bash
pip install pandas scikit-learn matplotlib seaborn numpy
```

### Method 1: Using Jupyter Notebook
```bash
jupyter notebook decision_tree_chocolate_sales.ipynb
# Run all cells in sequence
```

### Method 2: Using Python Script
```bash
python code.py
```

### Method 3: Command Line Execution
```bash
python -c "exec(open('code.py').read())"
```

---

## Key Takeaways

1. **Model Performance**: The decision tree achieved 54.95% accuracy, which is modest and indicates room for improvement.

2. **Feature Importance**: "Boxes Shipped" is the most critical factor (49%), suggesting shipment volume strongly indicates sales category.

3. **Class Performance**: The model performs better at identifying High Sales (precision 0.58, recall 0.61) than Low Sales (precision 0.52, recall 0.48).

4. **Practical Use**: While the model shows some predictive capability, it should be used with caution for critical business decisions without further improvements.

5. **Next Steps**: Consider ensemble methods, additional features, and hyperparameter optimization to improve model performance.

---

## Author Notes
- **Created**: ML Technique Training - Decision Tree Tutorial
- **Dataset**: Chocolate Sales (2).csv
- **Focus**: Classification, Feature Importance, Model Evaluation
- **Model Type**: Supervised Learning - Decision Tree Classifier

---

## Contact & Support
For questions or improvements to this project, please review the code in `code.py` and the notebook `decision_tree_chocolate_sales.ipynb`.
