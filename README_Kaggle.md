# 🏆 1st Place Solution: AI CCP Challenge Spring 2026

This repository contains the code for my **1st Place winning solution** in the Kaggle AI CCP Challenge (Spring 2026). The solution relies on a robust data preprocessing pipeline and a highly tuned Extra Trees Classifier, evaluated using the Quadratic Weighted Kappa (QWK) metric.

## 🏅 Competition Results
* **Final Standing:** 1st Place 🥇
* **Public Leaderboard Score:** `0.83529`
* **Private Leaderboard Score:** `0.82869`
* **Local Out-of-Fold (OOF) QWK:** `0.4449`

## 🧠 Model Architecture
The core of this solution is a single, heavily optimized **ExtraTreesClassifier** from `scikit-learn`.
* **Estimators:** 1750
* **Criterion:** Entropy
* **Max Depth:** 25
* **Max Features:** `log2`
* **Min Samples Leaf:** 1

### Validation Strategy
To ensure the model generalized well and avoided overfitting, I implemented a **Repeated Stratified K-Fold** cross-validation strategy:
* 5 Splits, 2 Repeats (10 training folds total).
* Predictions on the test set were averaged across all 10 folds to produce the final, highly stable submission.

## 📊 Data Processing Pipeline
The dataset required careful handling of missing values and categorical features to achieve optimal tree performance:
1. **High-Missing Value Dropping:** Identified and removed 4 features (`Medical_History_10`, `Medical_History_15`, `Medical_History_24`, `Medical_History_32`) that contained over 73% missing data.
2. **Categorical Encoding:** Applied One-Hot Encoding (`pd.get_dummies`) to the `Product_Info_2` categorical feature, strictly aligning the train and test sets to prevent feature mismatch.
3. **Imputation:** Filled all remaining missing numerical values using the **median** of each respective column.
4. **Data Typing:** Casted all final feature matrices to `np.float32` to optimize memory footprint and computation speed during the 1750-tree training process. Final feature count: 140.

## 🚀 How to Run
1. Ensure the Kaggle dataset is extracted and placed in the correct directory: `/kaggle/input/competitions/ai-ccp-challenge-spring-2026/`.
2. Install the required dependencies: 
   ```bash
   pip install pandas numpy scikit-learn
   ```
3. Run the Python script. The script will output the cross-validation progress and generate the final `submission.csv` in your working directory.
