# 🏡 House Price Sales Prediction  

This project predicts house sale prices using Regression Machine Learning algorithms and deploys the model on a **Flask-based web application** for real-time predictions.  

---

## 📌 Project Workflow  

1. **Data Collection**  
   - Used `Data.csv` dataset containing house attributes and sale prices.  

2. **Data Cleaning & Preprocessing**  
   - Handled missing values  
   - Removed duplicates  
   - Encoded categorical variables  
   - Scaled numerical features  

3. **Exploratory Data Analysis (EDA)**  
   - Distribution plots of features  
   - Correlation heatmaps  
   - Outlier detection  
   - Feature importance analysis  

4. **Model Building**  
   - Applied multiple Regression algorithms:  
     - Linear Regression  
     - Decision Tree Regressor  
     - Random Forest Regressor  
     - K-Nearest Neighbors (KNN)  
   - Selected the best performing model: **KNeighborsRegressor**  

5. **Model Evaluation**  
   Metrics used:  
   - Mean Absolute Error (MAE)  
   - Mean Squared Error (MSE)  
   - R² Score  

---

## 📊 Results  

- **Best Performing Model:** KNeighborsRegressor  
- **R² Score:** -0.2538906681296613  
- **MAE:** 1,629,950.0  
- **MSE:** 4,133,854,450,000.0  

---

## ⚙️ Tech Stack  

- **Python 🐍**  
- **Pandas, NumPy** – Data Cleaning & Preprocessing  
- **Matplotlib, Seaborn** – Data Visualization (EDA)  
- **Scikit-learn** – Regression Models & Evaluation  
- **Joblib** – Model Saving & Loading  
- **Flask** – Web Framework for Deployment  

---

## 🌐 Web Integration  

The trained **KNeighborsRegressor** model is integrated into a **Flask web application**:  

- Users can enter house features (e.g., carpet area, built-up area, distances to facilities).  
- Flask backend loads the trained model and generates predictions.  
- Predicted house prices are displayed instantly on the web interface.  

---

## 🚀 How to Run  

1. Clone this repository:  
   ```bash
   git clone https://github.com/yourusername/house-price-prediction.git
   cd house-price-prediction
