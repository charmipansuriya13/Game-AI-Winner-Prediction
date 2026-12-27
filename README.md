# 🎮 PUBG Winner Probability Prediction Using Machine Learning

## 📌 Project Overview

PUBG Winner Probability Prediction is a Machine Learning regression project that predicts a player's expected final placement in a PUBG match based on their gameplay performance and match statistics.

The project analyses player activities such as kills, damage dealt, assists, boosts, healing, movement distance and weapons acquired to estimate the player's relative winning probability.

The project implements multiple regression algorithms, compares their performance and identifies the most suitable model for predicting player placement.

The final selected model is **Gradient Boosting Regressor**, which is saved using Joblib for future predictions.

## 🎯 Project Objectives

- Predict the relative final placement of PUBG players.
- Analyse gameplay statistics and player performance.
- Identify important factors affecting winning probability.
- Perform Exploratory Data Analysis (EDA).
- Handle missing values and categorical features.
- Implement multiple Machine Learning regression algorithms.
- Compare model performance using evaluation metrics.
- Perform hyperparameter tuning.
- Identify important gameplay features.
- Save the final trained model for deployment.

## 📊 Dataset Information

The project uses the PUBG Finish Placement Prediction dataset.

| Dataset Details | Information |
|---|---|
| Total Records | 4,446,966 |
| Total Original Features | 29 |
| Features After Encoding | 41 |
| Target Variable | winPlacePerc |
| Learning Type | Supervised Learning |
| Problem Type | Regression |

### Important Dataset Features

| Feature | Description |
|---|---|
| assists | Number of assists made by a player. |
| boosts | Number of boost items used. |
| damageDealt | Total damage dealt to opponents. |
| DBNOs | Number of opponents knocked down. |
| headshotKills | Number of headshot kills. |
| heals | Number of healing items used. |
| killPlace | Player ranking based on kills. |
| kills | Total number of opponents killed. |
| killStreaks | Longest consecutive kill streak. |
| longestKill | Distance of the longest kill. |
| matchDuration | Total match duration. |
| rideDistance | Distance travelled using vehicles. |
| walkDistance | Distance travelled by walking. |
| weaponsAcquired | Number of weapons acquired. |
| winPlacePerc | Relative final placement of the player. |

## 🎯 Target Variable

**winPlacePerc** represents the player's relative final placement in a PUBG match.

- Minimum Value: 0
- Maximum Value: 1
- Values closer to 1 indicate a better final placement.
- Values closer to 0 indicate a lower final placement.

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## 🔄 Project Workflow

### 1. Data Collection
- Loaded the PUBG dataset using Pandas.
- Explored player and match information.
- Identified input features and target variable.

### 2. Data Understanding
- Analysed dataset dimensions and data types.
- Checked missing values.
- Examined statistical summaries.
- Identified numerical and categorical columns.

### 3. Exploratory Data Analysis (EDA)

Performed three types of analysis:

**Univariate Analysis**
- Analysed kills and assists.
- Examined match types.
- Studied winPlacePerc distribution.
- Identified highly skewed features.

**Bivariate Analysis**
- Analysed damage dealt against winning probability.
- Studied the relationship between killPlace and winPlacePerc.
- Examined walking distance and winning probability.
- Analysed boosts and assists.

**Multivariate Analysis**
- Created correlation heatmaps.
- Identified relationships between kills, damage dealt and DBNOs.
- Analysed relationships between different gameplay features.

### 4. Data Preprocessing

Performed the following preprocessing steps:

- Checked missing values.
- Removed the record containing a missing target value.
- Identified categorical features.
- Removed unnecessary identifier columns:
  - Id
  - groupId
  - matchId
- Applied One-Hot Encoding to the matchType feature.
- Retained genuine gameplay outliers because they represent actual player performance.

### 5. Feature Selection

Selected gameplay-related features for model training.

The target variable `winPlacePerc` was separated from the input features.

### 6. Train-Test Split

Divided the dataset into training and testing sets.

- Training Data: 70%
- Testing Data: 30%
- Random State: 42

### 7. Feature Scaling

Applied StandardScaler to the input features for Linear Regression.

Tree-based models were trained using unscaled features.

### 8. Model Selection

Implemented four Machine Learning regression algorithms:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

### 9. Model Training and Evaluation

Trained the models and evaluated their performance using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### 10. Hyperparameter Tuning

Applied RandomizedSearchCV to optimize the Gradient Boosting Regressor.

The following parameters were tuned:

- n_estimators
- max_depth
- min_samples_leaf
- learning_rate

### 11. Model Selection

Compared the original Gradient Boosting model with the tuned model.

The original Gradient Boosting model was selected because it achieved lower MAE and RMSE and a higher R² score.

### 12. Feature Importance

Analysed feature importance using the final Gradient Boosting model.

The most influential features were:

- walkDistance
- killPlace
- numGroups
- matchDuration
- maxPlace
- kills

### 13. Model Deployment Preparation

Saved the final trained model and feature names using Joblib.

- `pubg_winPlace_predict.pkl` – Trained Gradient Boosting model.
- `pubg_feature_names.pkl` – Model input feature names.

## 📈 Model Performance Comparison

The following results were obtained from the model evaluation.

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 0.08990 | 0.12308 | 0.83955 |
| Decision Tree | 0.08120 | 0.11647 | 0.85632 |
| Random Forest | 0.06080 | 0.08659 | 0.92042 |
| **Gradient Boosting** | **0.05794** | **0.08193** | **0.92875** |

<badge color="success">Best Model: Gradient Boosting</badge>

### Hyperparameter Tuning Results

| Evaluation Metrics | Before Tuning | After Tuning |
|---|---:|---:|
| MAE | **0.05794** | 0.05954 |
| RMSE | **0.08193** | 0.08286 |
| R² Score | **0.92875** | 0.92669 |

The original Gradient Boosting model performed slightly better than the tuned model. Therefore, the original model was retained as the final model.

## 🏆 Feature Importance

Feature importance analysis identified the following major factors:

| Feature | Importance |
|---|---:|
| walkDistance | 72.37% |
| killPlace | 18.95% |
| numGroups | 1.65% |
| matchDuration | 1.21% |
| maxPlace | 1.03% |
| kills | 0.82% |

**Key Insight:** Walking distance and kill placement are the two most influential features in predicting a player's final placement.

## 🚀 How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/charmipansuriya13/PUBG-Winner-Probability-Prediction.git
```

### Step 2: Open Project Folder

```bash
cd PUBG-Winner-Probability-Prediction
```

### Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
```

### Step 4: Open the Notebook

```bash
jupyter notebook
```

Open `WinnerPred.ipynb` and execute the cells.

## 🔮 Future Improvements

- Develop an interactive web application using Streamlit.
- Predict winning probability using live player statistics.
- Improve model performance with additional gameplay features.
- Explore advanced boosting algorithms such as XGBoost.
- Build a player performance monitoring dashboard.
- Deploy the trained model online.

## 👩‍💻 Author

**Charmi Pansuriya**

GitHub: [@charmipansuriya13](https://github.com/charmipansuriya13)

## ⭐ Conclusion

This project demonstrates how Machine Learning regression algorithms can predict PUBG player placement using gameplay statistics.

Four regression algorithms were implemented and compared. Gradient Boosting achieved the best performance with an R² score of 0.92875.

Hyperparameter tuning and feature importance analysis were also performed to understand model behaviour and identify the major factors affecting player placement.
