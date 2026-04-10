# 🏠 House Price Prediction – Mumbai Housing Dataset
### CS / Data Science Mini Project | Python · scikit-learn · Pandas

---

## 1. Problem Statement

> **Build a Machine Learning regression model that predicts the total price of a residential property in Mumbai based on its area (neighbourhood), size, number of bedrooms, and year of transaction.**

---

## 2. Dataset Description

**File:** `mumbai_housing_prices.csv`  
**Rows:** 230 transactions | **Columns:** 6

| Feature | Type | Description |
|---|---|---|
| `Area` | Categorical | Mumbai neighbourhood: Andheri, Bandra, Borivali, Colaba, Powai |
| `Year` | Numeric | Transaction year (2018 – 2025) |
| `Price_per_sqm_Local` | Numeric | Property rate per sq metre in INR |
| `Size_sqm` | Numeric | Property area in square metres (52 – 350) |
| `Bedrooms` | Numeric | Number of bedrooms (1 – 6) |
| `Total_Price_Local` | Numeric | **TARGET** – Total sale price in INR |

**Key Statistics:**
- Average price: ₹4.97 Crore
- Price range: ₹42 Lakh – ₹15.3 Crore
- No missing values

---

## 3. Data Pre-processing

| Step | Details |
|---|---|
| Missing values | None found; `df.dropna()` used as safety net |
| Categorical encoding | `LabelEncoder` → Area to integers (0–4) |
| Feature selection | 5 features: Area_Encoded, Year, Size_sqm, Bedrooms, Price_per_sqm_Local |
| Feature scaling | `StandardScaler` (zero mean, unit variance) |
| Train/Test split | 80 % train (184 samples) / 20 % test (46 samples) |

---

## 4. Exploratory Data Analysis (6 plots generated)

| Plot | File | Insight |
|---|---|---|
| Price by Area (box) | `plot1_price_vs_area.png` | Bandra & Colaba command highest prices |
| Bedrooms vs Price | `plot2_bedrooms_vs_price.png` | More bedrooms → higher average price |
| Size vs Price (scatter + regression) | `plot3_size_vs_price.png` | Strong positive linear correlation |
| Correlation heatmap | `plot4_correlation_heatmap.png` | Price_per_sqm_Local is top predictor |
| Model comparison bar | `plot5_model_comparison.png` | RF beats LR on all metrics |
| Actual vs Predicted | `plot6_actual_vs_predicted.png` | RF predictions tightly follow diagonal |

---

## 5. Models Built

### Model A – Linear Regression
- Assumes a linear relationship between features and price
- Fast to train, highly interpretable
- Baseline model

### Model B – Random Forest Regressor
- Ensemble of 100 decision trees
- Handles non-linear patterns and feature interactions
- `n_estimators=100`, `random_state=42`

---

## 6. Evaluation Results

| Metric | Linear Regression | Random Forest |
|---|---|---|
| MSE | ₹1.13 × 10¹⁴ | ₹1.54 × 10¹³ |
| RMSE | ₹1.07 Crore | ₹0.39 Crore |
| R² Score | **87.38 %** | **98.29 %** ⭐ |

**Winner: Random Forest Regressor** — 98% variance explained.

---

## 7. Sample Predictions (Random Forest)

| Area | Year | Size (sqm) | Beds | ₹/sqm | Predicted Price |
|---|---|---|---|---|---|
| Andheri | 2024 | 120 | 2 | 1,80,000 | ₹2.24 Crore |
| Bandra | 2023 | 200 | 3 | 3,50,000 | ₹7.39 Crore |
| Powai | 2025 | 85 | 1 | 1,40,000 | ₹1.52 Crore |
| Colaba | 2024 | 250 | 4 | 4,00,000 | ₹9.83 Crore |

---

## 8. How to Run

### Python CLI
```bash
# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn

# Run (generates all plots + sample predictions)
python house_price_prediction.py

# Run with interactive prediction mode
python house_price_prediction.py --cli
```

### HTML Frontend
Open `house_price_predictor.html` in any web browser — no server needed.

---

## 9. Project File Structure

```
house_price_prediction/
├── house_price_prediction.py       ← Full ML pipeline (Python)
├── house_price_predictor.html      ← HTML/CSS/JS frontend
├── mumbai_housing_prices.csv       ← Dataset
├── README.md                       ← This file
└── outputs/
    ├── plot1_price_vs_area.png
    ├── plot2_bedrooms_vs_price.png
    ├── plot3_size_vs_price.png
    ├── plot4_correlation_heatmap.png
    ├── plot5_model_comparison.png
    └── plot6_actual_vs_predicted.png
```

---

## 10. Viva Questions & Answers

**Q1. What is regression?**
> Regression is a supervised ML task that predicts a continuous numeric output. House price is continuous → regression.

**Q2. Why Random Forest over Linear Regression?**
> Linear Regression assumes features and target have a linear relationship. House prices are influenced by complex non-linear interactions (location × size × year), which Random Forest handles by combining 100 decision trees.

**Q3. What is R² Score?**
> R² measures what proportion of the target's variance the model explains. R² = 0.9829 means the model explains ~98% of price variation — excellent performance.

**Q4. What is RMSE?**
> Root Mean Squared Error = √(average of squared prediction errors). It's in the same unit as the target (₹), so ₹39 Lakh RMSE means average prediction error is ~₹39L.

**Q5. What is Label Encoding?**
> Converts text categories to integers. "Andheri"→0, "Bandra"→1, etc. Required because scikit-learn only processes numeric inputs.

**Q6. What is the purpose of train-test split?**
> Reserves unseen data (20%) for evaluation. Prevents overfitting — if we tested on training data, the model looks perfect because it memorised it.

**Q7. What is StandardScaler?**
> Transforms features to mean=0, std=1. Important for Linear Regression (sensitive to scale); Random Forest doesn't need it but using it uniformly is good practice.

**Q8. What is overfitting?**
> When a model performs well on training data but poorly on new data (it "memorised" the data). Detected by comparing train vs. test metrics.

**Q9. What is feature importance?**
> Random Forest tracks how much each feature contributes to reducing prediction error across all 100 trees. Price_per_sqm_Local is most important in this dataset.

**Q10. What is an ensemble method?**
> Combining multiple weak models to create a stronger predictor. Random Forest ensembles 100 trees by training each on a random data subset (bagging) and averaging their predictions.

---

*Project prepared for college submission — Data Science / Machine Learning course.*
