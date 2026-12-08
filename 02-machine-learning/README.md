# 02 · Machine Learning

Supervised and unsupervised machine learning with scikit-learn, from the math behind linear regression to ensembles, model evaluation and the full ML project lifecycle.

✅ = done · 📓 = has a notebook in this repo

## 1. Regression ✅

| Topic | Status | Notebook |
|---|---|---|
| Introduction to ML · supervised vs unsupervised · classification vs regression | ✅ | |
| Simple linear regression | ✅ | 📓 [01-linear-regression](01-regression/01-linear-regression) |
| Multiple linear regression | ✅ | 📓 [02-multiple-linear-regression](01-regression/02-multiple-linear-regression) |
| Cost function (MAE, MSE) | ✅ | |
| Derivatives, partial derivatives, chain rule | ✅ | |
| Gradient descent | ✅ | |
| Model evaluation: train-test split, MSE, MAE, R² | ✅ | 📓 [03-train-test-split](01-regression/03-train-test-split) |
| Data preprocessing: one-hot encoding | ✅ | 📓 [04-one-hot-encoding](01-regression/04-one-hot-encoding) |
| Polynomial regression | ✅ | |
| Overfitting and underfitting | ✅ | |
| L1 and L2 regularization (Lasso, Ridge) | ✅ | 📓 [05-L1-L2-Regularisation](01-regression/05-L1-L2-Regularisation) |
| Bias-variance trade-off | ✅ | |
| Exercise: weather temperature prediction | ✅ | 📓 [exercises/01-weather-temperature](01-regression/exercises/01-weather-temperature) |

### Key takeaways

- `model.predict()` just plugs new inputs into the learned equation `y = m1·x1 + m2·x2 + … + b`. I verified this by hand.
- MSE is the usual cost function for linear regression. It's differentiable everywhere and penalises large errors more heavily. MAE is the better choice when the data has many outliers.
- Gradient descent finds the best `m` and `b` step by step instead of trying every combination. Learning rate and epochs control how it converges.
- Always evaluate on data the model hasn't seen. `random_state` keeps the split reproducible.
- One-hot encode nominal categories and drop one dummy column. If you know N−1 of the columns you already know the last one, which causes multicollinearity.
- High bias leads to underfitting and high variance leads to overfitting. Regularization (Ridge/Lasso) helps control overfitting. With 150 features and only 150 training rows, plain linear regression scored R² 0.74 on test data, while Lasso scored 0.99 and Ridge 0.95.
- Memory trick for bias-variance, **BUVO**: high **B**ias → **U**nderfitting, high **V**ariance → **O**verfitting.
- Fix underfitting with more relevant features, a more complex model or less regularization. Fix overfitting with more data, fewer features or more regularization.
- Ridge (L2) shrinks coefficients towards zero. Lasso (L1) can shrink some to exactly zero, which removes features that don't help.

## 2. Classification

| Topic | Status | Notebook |
|---|---|---|
| Logistic regression: binary classification | ✅ | 📓 [01-Logistic-Regression](02-classification/01-Logistic-Regression) |
| Model evaluation: accuracy, precision, recall, F1 score, confusion matrix | ✅ | 📓 [01-Logistic-Regression](02-classification/01-Logistic-Regression) · [02-Multi-Class-Classification](02-classification/02-Multi-Class-Classification) |
| Logistic regression: multiclass classification | ✅ | 📓 [02-Multi-Class-Classification](02-classification/02-Multi-Class-Classification) |
| Cost function: log loss | ⏳ | |
| Support Vector Machine (SVM) | ✅ | 📓 [03-SVM](02-classification/03-SVM) |
| Data preprocessing: scaling | ✅ | 📓 [03-SVM](02-classification/03-SVM) |
| scikit-learn pipelines | ✅ | 📓 [03-SVM](02-classification/03-SVM) · [04-Naive-Bayes](02-classification/04-Naive-Bayes-SMS%20Spam%20Classifier) |
| Naive Bayes | ✅ | 📓 [04-Naive-Bayes-SMS Spam Classifier](02-classification/04-Naive-Bayes-SMS%20Spam%20Classifier) |
| Decision tree | ✅ | 📓 [05- Decision Tree](02-classification/05-%20Decision%20Tree) |
| Handling class imbalance | ✅ | 📓 [06 - Class Imbalance](02-classification/06%20-%20Class%20Imbalance) |

### Key takeaways

- Logistic regression's probability is just `sigmoid(m·x + b)`. I recalculated it by hand from `coef_` and `intercept_`: a monthly salary of 62,000 gives 0.955, the same as `predict_proba()`.
- Accuracy alone hides per-class mistakes. The car-ownership model scored 0.89 accuracy, but the confusion matrix shows it missed one of the four car owners (recall 0.75 for that class).
- SVM is sensitive to feature scale. On the raisin data the RBF kernel went from 0.83 to 0.88 accuracy after `StandardScaler`, and the linear kernel needed about 42.8 million solver iterations unscaled versus 1,214 scaled. Fit the scaler on the training data only and reuse it on the test data.
- A scikit-learn `Pipeline` chains preprocessing and the model so `fit`/`predict` run both steps. It gave exactly the same results as doing the steps by hand (SVM 0.88, Naive Bayes 0.99).
- `CountVectorizer` + `MultinomialNB` is a strong, simple baseline for text: 0.99 accuracy and 0.97 F1 on spam SMS.
- Decision trees can use gini impurity or entropy (information gain); on the salary data both produced the same tree. Scoring 100% on the training rows says nothing about unseen data.
- With imbalanced classes, accuracy looks good while the minority class is missed. On the churn data (2,655 stay vs 495 churn) plain logistic regression scored 0.89 accuracy but caught only 41% of churners. Undersampling, SMOTE and SMOTE Tomek all raised churn recall to 0.84–0.86, at the cost of precision (about 0.45) and overall accuracy (0.81). Resample only the training set and keep the test set as it is.

## 3. Ensemble learning

| Topic | Status | Notebook |
|---|---|---|
| Introduction to ensemble learning | ⏳ | |
| Majority voting, average and weighted average | ✅ | 📓 [01-Voting-classifier-regressor](03-Ensemble-learning/01-Voting-classifier-regressor) |
| Bagging and Random Forest | ✅ | 📓 [02-Randomforest-raisinclassification](03-Ensemble-learning/02-Randomforest-raisinclassification) |
| Boosting: AdaBoost | ⏳ | |
| Gradient Boosting | ✅ | 📓 [03-Gradientboosting-prediction](03-Ensemble-learning/03-Gradientboosting-prediction) · [04-gbclassification](03-Ensemble-learning/04-gbclassification) |
| XGBoost | ✅ | 📓 [05-XGBoost](03-Ensemble-learning/05-XGBoost) |

### Key takeaways

- A hard-voting `VotingClassifier` (logistic regression + decision tree + SVM) beat a single SVM on the raisin data: accuracy 0.83 → 0.89.
- Ensembling doesn't always help. A `VotingRegressor` (linear + ridge + decision tree) scored R² 0.87 on home prices, slightly below plain linear regression at 0.89.
- Random Forest (20 trees) reached 0.88 accuracy on the raisins, ahead of a single decision tree (0.81) and an SVM (0.83) on the same split.
- Gradient boosting gave the best R² on the ad-spend data (0.91 vs 0.89 for linear regression and decision tree), but percentage error is misleading when actual values are near zero or negative. On Titanic survival it scored 0.83 accuracy vs 0.79 for a decision tree and 0.78 for a random forest.
- XGBoost was both better and faster on California housing (20,640 rows): R² 0.83 in 0.12 s, vs 0.78 in 6.1 s for scikit-learn's `GradientBoostingRegressor` and 0.60 for linear regression.
- On a synthetic 3-class problem with redundant features, `XGBClassifier` scored 0.86 accuracy vs 0.65 for logistic regression.

## 4. Model evaluation and tuning

| Topic | Status | Notebook |
|---|---|---|
| ROC curve and AUC | ✅ | 📓 [Credit risk model](../projects/Credit-Risk-Modelling/credit_risk_model_codebasics.ipynb) |
| Cost-benefit analysis using ROC | ⏳ | |
| K-fold and stratified K-fold cross-validation | ⏳ | |
| Hyperparameter tuning | ✅ | 📓 [Credit risk model](../projects/Credit-Risk-Modelling/credit_risk_model_codebasics.ipynb) (`RandomizedSearchCV`, Optuna) |
| Feature selection using correlation | ✅ | 📓 [Correlation](04-Feature-Engineering/Correlation) |
| Variance Inflation Factor (VIF) | ✅ | 📓 [VIF-Salary-Prediction](04-Feature-Engineering/VIF-Salary-Prediction) |

### Key takeaways

- Correlation with the target is a quick filter. On the home-price data, area (0.95) and bedrooms (0.44) passed a 0.2 threshold while every one-hot colour column was around 0.05, and a linear regression on just area and bedrooms scored R² 0.97.
- VIF catches features that duplicate each other. On the salary data, age and years of experience both had a VIF of about 27.8. Dropping age brought every VIF down to about 1.0 and the test R² barely moved (0.9526 → 0.9524).
- In the credit risk project, Information Value (IV) worked as a filter for both numeric and categorical features: keeping features with IV above 0.02 left 10 of 21, led by credit utilization ratio (IV 2.35) and delinquency ratio (0.72).
- AUC measures how well a model ranks defaulters above non-defaulters, independent of the threshold. The final credit risk model scored AUC 0.98 (Gini = 2·AUC − 1 = 0.97), and its top probability decile held 84% of all defaults (KS 86 by the second decile).
- Optuna searched logistic regression and XGBoost hyperparameters on SMOTE Tomek–resampled data. Tuned XGBoost had the higher F1 for defaulters (0.78 vs 0.71), but logistic regression caught more of them (recall 0.94 vs 0.86) and is easier to explain, so it was kept as the final model.

## 5. Unsupervised learning

| Topic | Status | Notebook |
|---|---|---|
| K-means clustering | ✅ | 📓 [K-Means-Clustering](UnSupervised-Learning/K-Means-Clustering) |
| Hierarchical clustering | ✅ | 📓 [Heirarchial-Clustering](UnSupervised-Learning/Heirarchial-Clustering) |
| DBSCAN | ✅ | 📓 [DB-Scan](UnSupervised-Learning/DB-Scan) |

### Key takeaways

- K-means is distance based, so scale first. Clusters on raw age and income were off until `MinMaxScaler`; the elbow chart then showed k = 3 (SSE 5.43 → 2.09 → 0.48, flattening after that).
- Hierarchical clustering can be read from a dendrogram: scipy's `linkage` records each merge and its distance, and `fcluster` cuts the tree into a chosen number of clusters.
- On two noisy concentric circles, K-means split the data down the middle, while single-linkage agglomerative clustering separated the inner and outer rings.
- DBSCAN doesn't need the number of clusters and labels outliers as `-1`. On 750 synthetic points it found 3 clusters (243–245 points each) and marked 18 as noise.

## 6. ML project lifecycle

- [ ] 10 stages of an AI project lifecycle
- [ ] Requirements and scope of work (SOW)
- [ ] Data collection, data cleaning and EDA
- [ ] Feature engineering
- [ ] Model selection, training and fine-tuning
- [ ] Model deployment
- [ ] Monitoring and feedback with MLOps

## Projects for this module

- [ ] [Healthcare premium prediction](../projects/Healthcare-Premium-Prediction) (regression) 🟡 in progress: notebooks and a Streamlit app
- [ ] [Credit risk modelling](../projects/Credit-Risk-Modelling) (classification) 🟡 in progress: notebook and a Streamlit app
- [ ] Beverage price range prediction (classification)

See [projects](../projects).
