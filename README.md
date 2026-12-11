# AI & Machine Learning

My complete AI/ML learning repository, from math and statistics through machine learning, deep learning and NLP, to Generative AI and agentic systems.

I'm an automation engineer (RPA) moving into AI engineering. Everything here is hands-on: each topic has a notebook, the dataset it uses, and the results it produced. I'm following the [Codebasics AI Engineering & Data Science Bootcamp](https://codebasics.io) and adding my own notes and experiments along the way.

![Linear regression on home prices](assets/linear_regression_plot.png)

## Progress

| # | Module | Status | Highlights |
|---|---|---|---|
| 01 | [Math & Statistics](01-math-and-statistics) | ✅ Done | Probability, distributions, hypothesis testing, A/B testing |
| 02 | [Machine Learning](02-machine-learning) | 🟡 In progress | **Regression ✅** · **Classification 🟡** · **Ensembles 🟡** · **Feature selection 🟡** · **Unsupervised 🟡** · ML lifecycle |
| 03 | [Deep Learning](03-deep-learning) | 🟡 In progress | **Hugging Face & BERT 🟡** · **GPT-2 next-word prediction 🟡** · PyTorch, CNNs, transfer learning, RNN/LSTM, Transformers |
| 04 | [NLP](04-nlp) | ⏳ Not started | Text preprocessing, TF-IDF, embeddings, spaCy, Hugging Face, BERT |
| 05 | [Gen AI & Agentic AI](05-gen-ai-and-agentic-ai) | ⏳ Not started | LLMs, RAG, LangChain, LangGraph, CrewAI, MCP, AI agents |
| ⭐ | [Projects](projects) | 🟡 In progress | End-to-end, deployed projects for each module · **Healthcare premium prediction 🟡** · **Credit risk modelling 🟡** |

## Latest work

### Deep learning: Transformers

| Notebook | What it does | Result |
|---|---|---|
| [BERT basics](03-deep-learning/transformers/transformers.ipynb) | Tokenizes a sentence with `BertTokenizer` (`bert-base-uncased`) and runs it through `BertModel` to inspect the token embeddings and the pooled sentence embedding | `last_hidden_state` [1, 12, 768], `pooler_output` [1, 768] |
| [BERT spam classification](03-deep-learning/Spam-Classification/bert_spam_classification.ipynb) | Balances the SMS spam data (747 spam + 1,000 sampled ham), tokenizes to 128 tokens, freezes BERT and trains a small PyTorch classifier head on the `[CLS]` embedding for 2 epochs with Adam and `BCELoss`, then predicts on new messages | Validation accuracy **0.97** on 350 messages (training loss 0.27 → 0.09) |
| [GPT-2 next-word prediction](03-deep-learning/Next-Word-Prediction/gpt2_next_word_prediction.ipynb) | Generates text with the Hugging Face `pipeline('text-generation', model='gpt2')`, then does it by hand: `GPT2Tokenizer` into `GPT2LMHeadModel`, takes the logits of the last token and picks the `argmax` | "Apollo 11 was the first crewed" → **" mission"** |

### Project: Credit risk modelling

| Notebook | What it does | Result |
|---|---|---|
| [Credit risk model](projects/Credit-Risk-Modelling/credit_risk_model_codebasics.ipynb) | Merges customer, loan and credit-bureau tables (50,000 loans, 8.6% defaults), splits before EDA to avoid leakage, cleans the data (missing residence type, processing fees over 3% of the loan, a `Personaal` typo), and engineers loan-to-income, delinquency ratio and average DPD per delinquency. Drops collinear loan-amount columns with VIF, keeps 10 features with Information Value above 0.02, then compares logistic regression, random forest and XGBoost with no resampling, undersampling and SMOTE Tomek, tuned with `RandomizedSearchCV` and Optuna | Final logistic regression: default recall 0.72 → **0.94**, AUC **0.98**, Gini 0.97, KS 86 |
| [Streamlit app](projects/Credit-Risk-Modelling/app) | Takes a loan application, predicts the default probability and turns it into a 300–900 credit score and a Poor / Average / Good / Excellent rating (`main.py` + `prediction_helper.py`) | |

### Project: Healthcare premium prediction

| Notebook | What it does | Result |
|---|---|---|
| [Full-data model](projects/Healthcare-Premium-Prediction/ml_premium_prediction.ipynb) | Cleans 50,000 insurance policies (missing values, negative dependants, ages over 100, top 0.1% incomes), builds a medical-history risk score, drops `income_level` after a VIF check, then compares linear regression, ridge and a tuned `XGBRegressor` (`RandomizedSearchCV`) | R² **0.98** (linear 0.93), but 30% of test predictions were off by more than 10%, mostly for customers 25 and under |
| [Age segmentation](projects/Healthcare-Premium-Prediction/data_segmentation.ipynb) | Splits the data into age 25 and under (20,096 rows) and over 25 (29,904 rows) so each group gets its own model | |
| [Model: age 25 and under](projects/Healthcare-Premium-Prediction/ml_premium_prediction_young.ipynb) | Same pipeline on the young segment with linear regression and XGBoost | R² 0.60 for both, 73% of predictions off by more than 10% |
| [Model: over 25](projects/Healthcare-Premium-Prediction/ml_premium_prediction_rest.ipynb) | Same pipeline on the older segment with linear regression, ridge and tuned XGBoost | XGBoost R² **0.99** (linear 0.95), only 0.3% of predictions off by more than 10% |
| [Model: age 25 and under + genetic risk](projects/Healthcare-Premium-Prediction/ml_premium_prediction_young_with_gr.ipynb) | Adds a `genetical_risk` feature to the young segment and exports the linear regression model and scaler with `joblib` | R² 0.60 → **0.99**, predictions off by more than 10%: 73% → **2%** |
| [Model: over 25 + genetic risk](projects/Healthcare-Premium-Prediction/ml_premium_prediction_rest_with_gr.ipynb) | Adds a `genetical_risk` column set to 0 so both models take the same inputs, and exports the XGBoost model and scaler | Same as the over-25 model (R² 0.99) |
| [Streamlit app](projects/Healthcare-Premium-Prediction/Premium-Prediction-App) | A form that picks the young or over-25 model by age and predicts the annual premium (`app.py` + `prediction_helper.py`) | |

### Unsupervised learning

| Notebook | What it does | Result |
|---|---|---|
| [K-means](02-machine-learning/UnSupervised-Learning/K-Means-Clustering/income_clustering_kmeans.ipynb) | Segments people by age and income with K-means, rescales both with `MinMaxScaler`, and uses the elbow method to pick k | k = **3** (SSE 5.43 → 2.09 → 0.48) |
| [Hierarchical clustering](02-machine-learning/UnSupervised-Learning/Heirarchial-Clustering/income_hierarchical_clustering.ipynb) | Clusters 8 people by age and income with `AgglomerativeClustering`, then with scipy `linkage`, a dendrogram and `fcluster` | 2 and 3 clusters |
| [Noisy circles: K-means vs hierarchical](02-machine-learning/UnSupervised-Learning/Heirarchial-Clustering/noisy_circles_kmeans_vs_hc.ipynb) | Clusters 1,500 points in two concentric circles with K-means and single-linkage agglomerative clustering | Only single linkage separates the two rings |
| [DBSCAN: synthetic data](02-machine-learning/UnSupervised-Learning/DB-Scan/dbscan_synthetic_data.ipynb) | Runs DBSCAN (`eps=0.3`, `min_samples=10`) on 750 scaled points from 3 blobs | **3** clusters + 18 noise points |
| [DBSCAN: customer segmentation](02-machine-learning/UnSupervised-Learning/DB-Scan/dbscan_customer_segmentation.ipynb) | Clusters 8 people by age and income with DBSCAN (`eps=10`, `min_samples=2`) | 2 clusters, 3 people marked as noise |

### Feature selection

| Notebook | What it does | Result |
|---|---|---|
| [Correlation](02-machine-learning/04-Feature-Engineering/Correlation/feature_selection_using_corr.ipynb) | One-hot encodes house colour, keeps only features with absolute correlation to price above 0.2, and trains a linear regression on them | Area + bedrooms kept, R² **0.97** |
| [VIF](02-machine-learning/04-Feature-Engineering/VIF-Salary-Prediction/salaries_vif.ipynb) | Predicts salary (1,000 rows), finds age and experience are collinear (VIF ≈ 27.8 each) with `statsmodels`, drops age and retrains | R² 0.9526 → 0.9524 with one feature fewer |

### Ensemble learning

| Notebook | What it does | Result |
|---|---|---|
| [Voting classifier](02-machine-learning/03-Ensemble-learning/01-Voting-classifier-regressor/ensemble_voting_classifier.ipynb) | Combines logistic regression, a decision tree and an SVM with hard (majority) voting to classify raisins, compared with a single SVM | Accuracy 0.83 → **0.89** |
| [Voting regressor](02-machine-learning/03-Ensemble-learning/01-Voting-classifier-regressor/emsemble_voting_regressor.ipynb) | Averages linear regression, ridge and a decision tree to predict home prices from area and bedrooms | R² **0.87** (single linear regression: 0.89) |
| [Random Forest](02-machine-learning/03-Ensemble-learning/02-Randomforest-raisinclassification) | Classifies raisins with SVM, a decision tree and a 20-tree `RandomForestClassifier` on the same split | Accuracy **0.88** (SVM 0.83, tree 0.81) |
| [Gradient boosting regression](02-machine-learning/03-Ensemble-learning/03-Gradientboosting-prediction) | Predicts revenue from ad spend and season (one-hot encoded) after a quick EDA, comparing linear regression, a decision tree and `GradientBoostingRegressor` | R² **0.91** (0.89 for the other two) |
| [Gradient boosting classification](02-machine-learning/03-Ensemble-learning/04-gbclassification) | Predicts Titanic survival (887 passengers), comparing a decision tree, a random forest and `GradientBoostingClassifier` | Accuracy **0.83** (tree 0.79, forest 0.78) |
| [XGBoost regressor](02-machine-learning/03-Ensemble-learning/05-XGBoost/xgb_california_housing.ipynb) | Predicts California median house values (20,640 rows) with linear regression, scikit-learn gradient boosting and `XGBRegressor`, timing each fit | R² **0.83** in 0.12 s (GB 0.78 in 6.1 s, linear 0.60) |
| [XGBoost classifier](02-machine-learning/03-Ensemble-learning/05-XGBoost/xgb_classifier_tutorial.ipynb) | Classifies a synthetic 3-class dataset (10,000 rows, 4 informative + 6 redundant features) with logistic regression vs `XGBClassifier` | Accuracy **0.86** (logistic 0.65) |

### Classification

| Notebook | What it does | Result |
|---|---|---|
| [Logistic regression (binary)](02-machine-learning/02-classification/01-Logistic-Regression) | Predicts whether someone owns a car from their monthly salary, then recalculates the probability by hand with the sigmoid function to confirm it matches `predict_proba()` | Accuracy **0.89** (8 of 9 test rows) |
| [Multiclass logistic regression](02-machine-learning/02-classification/02-Multi-Class-Classification) | Classifies iris flowers into 3 species from sepal and petal measurements, with a classification report and confusion matrix heatmap | Accuracy **0.98** on 45 test flowers |
| [Support Vector Machine](02-machine-learning/02-classification/03-SVM) | Classifies 900 raisins (Kecimen vs Besni) from 7 shape features, comparing RBF and linear kernels with and without `StandardScaler`, then wraps scaler + SVM in a `Pipeline` | RBF accuracy 0.83 → **0.88** with scaling |
| [Naive Bayes spam classifier](02-machine-learning/02-classification/04-Naive-Bayes-SMS%20Spam%20Classifier) | Classifies 5,572 SMS messages as spam or ham using `CountVectorizer` word counts and `MultinomialNB`, then rebuilds it as a two-step `Pipeline` | Accuracy **0.99**, spam F1 0.97 |
| [Decision tree](02-machine-learning/02-classification/05-%20Decision%20Tree) | Predicts whether a salary is above 100k from company, job and degree (16 rows), comparing gini and entropy and printing the tree with `export_text` | Same tree with both criteria (no test split, the dataset is tiny) |
| [Handling class imbalance](02-machine-learning/02-classification/06%20-%20Class%20Imbalance) | Predicts telecom customer churn (3,150 customers, 16% churn) with logistic regression, then retrains after random undersampling, SMOTE and SMOTE Tomek using `imbalanced-learn` | Churn recall 0.41 → **0.86** (SMOTE Tomek) |

### Regression

| Notebook | What it does | Result |
|---|---|---|
| [Linear regression](02-machine-learning/01-regression/01-linear-regression) | Predicts home price from area with `y = mx + b` | `price = 0.0517·area + 18.05` |
| [Multiple linear regression](02-machine-learning/01-regression/02-multiple-linear-regression) | Adds bedrooms as a feature, then recalculates the prediction by hand to confirm it matches `model.predict()` | ₹106.83L both ways |
| [Train-test split & metrics](02-machine-learning/01-regression/03-train-test-split) | Predicts car fuel efficiency on the UCI Auto MPG dataset (398 cars), with missing-value handling and an 80/20 split | **R² = 0.85**, MSE = 8.2 |
| [One-hot encoding](02-machine-learning/01-regression/04-one-hot-encoding) | Encodes a text `locality` column with `drop_first=True` to avoid multicollinearity | **R² = 0.86** on test data |
| [L1 & L2 regularization](02-machine-learning/01-regression/05-L1-L2-Regularisation) | Compares plain linear regression with Lasso (L1) and Ridge (L2) on a dataset with 150 features and only 150 training rows, a setup that encourages overfitting | R² **0.74 → 0.99** (Lasso), 0.95 (Ridge) |
| [Exercise: weather](02-machine-learning/01-regression/exercises/01-weather-temperature) | Predicts daily temperature from sunlight hours, then from sunlight + humidity | |

See the [Machine Learning module](02-machine-learning) for the full topic list and notes.

## Repository structure

```
├── 01-math-and-statistics/
├── 02-machine-learning/
│   ├── 01-regression/
│   │   ├── 01-linear-regression/
│   │   ├── 02-multiple-linear-regression/
│   │   ├── 03-train-test-split/
│   │   ├── 04-one-hot-encoding/
│   │   ├── 05-L1-L2-Regularisation/
│   │   └── exercises/
│   ├── 02-classification/
│   │   ├── 01-Logistic-Regression/
│   │   ├── 02-Multi-Class-Classification/
│   │   ├── 03-SVM/
│   │   ├── 04-Naive-Bayes-SMS Spam Classifier/
│   │   ├── 05- Decision Tree/
│   │   └── 06 - Class Imbalance/
│   ├── 03-Ensemble-learning/
│   │   ├── 01-Voting-classifier-regressor/
│   │   ├── 02-Randomforest-raisinclassification/
│   │   ├── 03-Gradientboosting-prediction/
│   │   ├── 04-gbclassification/
│   │   └── 05-XGBoost/
│   ├── 04-Feature-Engineering/
│   │   ├── Correlation/
│   │   └── VIF-Salary-Prediction/
│   └── UnSupervised-Learning/
│       ├── DB-Scan/
│       ├── Heirarchial-Clustering/
│       └── K-Means-Clustering/
├── 03-deep-learning/
│   ├── Next-Word-Prediction/
│   ├── Spam-Classification/
│   └── transformers/
├── 04-nlp/
├── 05-gen-ai-and-agentic-ai/
├── projects/
│   ├── Credit-Risk-Modelling/
│   │   ├── app/
│   │   └── dataset/
│   └── Healthcare-Premium-Prediction/
│       └── Premium-Prediction-App/
└── assets/
```

Each module folder has its own README with the topics it covers and a checklist of my progress. Inside a module, every topic gets its own folder with the notebook and its data.

## Tech stack

**Used so far:** Python · pandas · NumPy · scikit-learn · XGBoost · imbalanced-learn · statsmodels · SciPy · Optuna · PyTorch · Hugging Face Transformers · Matplotlib · Seaborn · Streamlit · Jupyter

**Coming up in this repo:**

| Area | Tools |
|---|---|
| Machine learning | MLflow |
| NLP | spaCy |
| Gen AI & agents | LangChain, LangGraph, CrewAI, ChromaDB, MCP, Amazon Bedrock AgentCore |
| Apps & deployment | FastAPI |

## Run it locally

```bash
git clone https://github.com/hauntedguest/machine-learning.git
cd machine-learning
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Open each notebook from its own folder so the relative data paths resolve. Some notebooks download public datasets (for example UCI Auto MPG), so they need an internet connection.

## Connect

I post what I learn on [LinkedIn](https://www.linkedin.com/in/pranav-gupta-264438228/). Feedback and suggestions are welcome; feel free to open an issue.
