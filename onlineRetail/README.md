# Online Retail Data Analysis, Customer Segmentation & Repurchase Prediction

## 📌 Overview
This project analyzes transactional e-commerce data from `OnlineRetail.csv` using Python. It covers end-to-end data cleaning, feature engineering, exploratory data analysis (EDA), RFM-based customer segmentation using **K-Means**, linear regression on synthetic discount data, and repeat-purchase prediction using a **Random Forest Classifier**.

---

## 📂 Dataset
- **Source File:** `/content/OnlineRetail.csv` (loaded with `ISO-8859-1` encoding).
- **Key Fields Used:** `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`.

---

## 🛠️ Tech Stack & Libraries
- **Data Manipulation:** `pandas`, `numpy`
- **Machine Learning & Preprocessing:** `scikit-learn` (`StandardScaler`, `SimpleImputer`, `LabelEncoder`, `KMeans`, `LinearRegression`, `RandomForestClassifier`, `train_test_split`, `classification_report`)
- **Visualization:** `matplotlib`

---

## 🔄 Workflow & Key Steps

1. **Data Inspection & Cleaning**
   - Inspected dataset shape, data types, summary statistics, unique counts, duplicates, missing values, and negative quantities/prices.
   - Dropped rows with missing `CustomerID` and imputed missing product `Description` values using a `StockCode` mapping.
   - Removed duplicate rows, invalid/short descriptions, non-positive `Quantity` and `UnitPrice` values, and IQR outliers for `Quantity` and `UnitPrice`.

2. **Feature Engineering**
   - Parsed `InvoiceDate` into datetime and extracted `Year`, `Month`, `Day`, `Hour`, and `Weekday`.
   - Engineered `TotalPrice`, `IsCanceled` (invoices starting with `C`), `Frequency` (unique invoices per customer), `CustomerSpend`, and `AverageBasketValue`.
   - Encoded categorical features (`Weekday` via `LabelEncoder` and `Country` via one-hot encoding).

3. **Exploratory Data Analysis (EDA)**
   - Tracked monthly and seasonal sales trends, top/low-selling products overall and specifically in **March**, return counts in March, and country-level sales.

4. **Customer Segmentation (K-Means + RFM)**
   - Built **Recency**, **Frequency**, and **Monetary** features, imputed missing values, standardized features with `StandardScaler`, and clustered customers into `3` segments (`Important`, `Normal`, `Low-Value`) using `KMeans(n_clusters=3, random_state=42)`.

5. **Discount Impact Modeling (Linear Regression)**
   - Generated a simulated `Discount` column (`0.0` to `0.5` with `seed=42`) and fitted a `LinearRegression` model to inspect the relationship between `Discount` and `TotalPrice`, along with a scatter/regression plot.

6. **Repurchase Prediction (Random Forest)**
   - Defined a binary target (`WillPurchaseAgain`) based on recency relative to cutoff date `2011-12-10` (less than 90 days), split data (`80/20`), trained a `RandomForestClassifier`, evaluated with `classification_report`, and generated `PredictedRepurchase`.

---

## ▶️ How to Run
1. Place `OnlineRetail.csv` at `/content/OnlineRetail.csv` (or update the path in the notebook).
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib scikit-learn
   ```
3. Open the notebook in Jupyter Notebook or Google Colab and run all cells sequentially.

---

## ⚠️ Notes for Portfolio / Production Polish
- The `Discount` variable in the linear regression section is synthetically generated (`np.random.uniform`), so it should be noted as a simulation rather than real promotional data.
- For cleaner reproducibility, you can also fix `random_state=42` on `RandomForestClassifier` and inspect cluster centroids/averages before assigning segment labels.
