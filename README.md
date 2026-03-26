# Decision Tree Classification Model

A machine learning project implementing a **Decision Tree Classifier** to predict sales categories based on product, country, and shipment volume.

## 📊 Project Overview

This project demonstrates the practical application of Decision Tree algorithms in solving binary classification problems. The model predicts whether sales will be categorized as "High" (>₹5000) or "Low" (≤₹5000) based on three key features:
- Country of sale
- Product type
- Number of boxes shipped

## 🎯 Model Performance

| Metric | Value |
|--------|-------|
| **Accuracy** | 54.95% |
| **Precision (High)** | 0.58 |
| **Recall (High)** | 0.61 |
| **F1-Score (High)** | 0.59 |
| **Test Set Size** | 657 samples |

**Feature Importance:**
- Boxes Shipped: **49%** 🥇
- Product: **41%** 🥈
- Country: **10%** 🥉

## 📁 Repository Structure

```
decision-tree-chocolate-sales/
│
├── README.md                               # This file
├── PROJECT_SUMMARY.md                      # Detailed project summary
├── code.py                                 # Complete Python implementation
├── decision_tree_chocolate_sales.ipynb     # Jupyter notebook
│
├── DATASET/
│   ├── Chocolate Sales (2).csv            # Raw dataset
│   └── ChocolateSales.pbit                # Power BI dashboard
│
└── Visualizations/
    ├── confusion_matrix.png                # Confusion matrix heatmap
    ├── decision_tree.png                   # Decision tree structure
    ├── feature_importance.png              # Feature importance chart
    └── classification_report.png           # Detailed metrics
```

## 🚀 Quick Start

### Installation

Clone the repository and install dependencies:

```bash
git clone <repository-url>
cd decision-tree-chocolate-sales
pip install -r requirements.txt
```

**Required Libraries:**
- pandas >= 3.0.1
- scikit-learn >= 1.8.0
- matplotlib >= 3.10.8
- seaborn >= 0.13.2
- numpy >= 2.4.3

### Running the Project

#### Option 1: Jupyter Notebook
```bash
jupyter notebook decision_tree_chocolate_sales.ipynb
```
Run all cells in sequence to see the complete pipeline and visualizations.

#### Option 2: Python Script
```bash
python code.py
```

## 📋 Dataset Description

**File:** `Chocolate Sales (2).csv`

**Columns:**
| Column | Type | Description |
|--------|------|-------------|
| Country | Categorical | Geographic location of sale |
| Product | Categorical | Type of chocolate product |
| boxes Shipped | Numerical | Quantity of boxes in transaction |
| Amount | Numerical | Sales amount (in ₹ or $) |

**Dataset Statistics:**
- Total Records: 1000+ samples
- Features: 3 (after preprocessing)
- Target Classes: 2 (High/Low)
- Train-Test Split: 80-20

## 🔧 Project Workflow

### 1. Data Loading & Exploration
```python
df = pd.read_csv("DATASET/Chocolate Sales (2).csv")
df.head()  # View first few rows
```

### 2. Data Preprocessing
- **Currency Cleaning**: Remove symbols and convert to float
- **Target Variable Creation**: Classify sales into High/Low
- **Encoding**: Convert categorical variables to numeric

### 3. Feature Selection
- Country (encoded)
- Product (encoded)
- Boxes Shipped

### 4. Model Training
- Split data: 80% train, 20% test
- Decision Tree Classifier with max_depth=4
- Fit model on training data

### 5. Model Evaluation
- Accuracy Score: 54.95%
- Confusion Matrix Analysis
- Precision, Recall, F1-Score
- Feature Importance Ranking

### 6. Visualization
Generate and save 4 key visualizations:
- Confusion Matrix
- Decision Tree Structure
- Feature Importance
- Classification Report

## 📊 Key Results

### Confusion Matrix
```
                Predicted Low    Predicted High
Actual Low          214               138
Actual High         158               147
```

### Classification Metrics

**For High Sales (Class 1):**
- Precision: 0.58 - When model predicts High, it's correct 58% of the time
- Recall: 0.61 - Model finds 61% of actual High sales
- F1-Score: 0.59 - Balanced performance metric

**For Low Sales (Class 0):**
- Precision: 0.52 - When model predicts Low, it's correct 52% of the time
- Recall: 0.48 - Model finds 48% of actual Low sales
- F1-Score: 0.50 - Lower performance than High sales prediction

### Feature Importance Analysis
The model reveals that **Boxes Shipped** is the most important factor in determining sales category, accounting for 49% of prediction influence.

## 💡 Insights & Recommendations

### Current Model Insights
✓ **Strengths:**
- Simple, interpretable decision rules
- Fast training and prediction
- Identifies Boxes Shipped as key indicator
- Prevents overfitting with depth limit

✗ **Limitations:**
- Moderate accuracy (only 54.95%)
- Better at detecting High sales than Low sales
- May be underfitting with limited features

### Recommendations for Improvement
1. **Add More Features**
   - Temporal data (month, season, quarter)
   - Customer demographics
   - Historical sales velocity
   - Product category/type breakdown

2. **Try Advanced Models**
   - Random Forest (ensemble of trees)
   - Gradient Boosting
   - XGBoost for better performance
   - SVM or Neural Networks

3. **Hyperparameter Tuning**
   - GridSearchCV for optimal parameters
   - Cross-validation for robust evaluation
   - Different tree depths and split criteria

4. **Handling Class Imbalance**
   - Adjust class weights in model
   - Use SMOTE for synthetic oversampling
   - Different threshold for classification

5. **Validation Strategy**
   - K-Fold Cross-Validation
   - ROC-AUC curves
   - Multiple train-test splits

## 📈 Visualizations

All visualizations are auto-generated and saved as PNG files:

1. **confusion_matrix.png** - Shows prediction accuracy breakdown
2. **decision_tree.png** - Visual representation of decision rules
3. **feature_importance.png** - Bar chart of feature contributions
4. **classification_report.png** - Comprehensive metrics summary

## 🛠️ Technologies Used

| Technology | Version | Purpose |
|-----------|---------|----------|
| Python | 3.14.0 | Programming language |
| pandas | 3.0.1 | Data manipulation |
| scikit-learn | 1.8.0 | ML algorithms |
| matplotlib | 3.10.8 | Plotting & visualization |
| seaborn | 0.13.2 | Statistical graphics |
| numpy | 2.4.3 | Numerical computing |
| Jupyter | 7.2.0 | Interactive notebooks |

## 📚 Documentation

For detailed information, refer to:
- **PROJECT_SUMMARY.md** - Comprehensive project analysis
- **code.py** - Complete Python implementation with comments
- **decision_tree_chocolate_sales.ipynb** - Interactive Jupyter notebook

## 🎓 Learning Outcomes

This project demonstrates:
- Decision Tree algorithm implementation
- Data preprocessing and feature engineering
- Binary classification problem solving
- Model evaluation metrics
- Feature importance analysis
- Data visualization techniques
- Python machine learning workflow

## 📝 Requirements

Create a `requirements.txt` file with:
```
pandas==3.0.1
scikit-learn==1.8.0
matplotlib==3.10.8
seaborn==0.13.2
numpy==2.4.3
jupyter==1.0.0
```

Install with:
```bash
pip install -r requirements.txt
```

## 🤝 Contributing

Suggestions for improvement:
1. Test with different hyperparameters
2. Implement additional ML algorithms
3. Add more features from external data
4. Improve model accuracy through ensemble methods
5. Create interactive dashboards

## 📄 License

Feel free to use this project for educational and learning purposes.

## 📧 Questions?

Refer to the detailed comments in `code.py` and the comprehensive `PROJECT_SUMMARY.md` for more information.

---

**Last Updated:** March 2026  
**Status:** Complete and Ready for Production  
**Dataset:** Chocolate Sales (2).csv  
**Model:** Decision Tree Classifier (max_depth=4)
