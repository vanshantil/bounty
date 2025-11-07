import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score
from sklearn.utils import resample

# Set a style for all plots
sns.set(style="whitegrid")

def create_simulated_data():
    """
    Creates a simulated dataset for the SkillHigh challenge.
    This mimics the "Data Collection" step.
    """
    print("--- 1. Simulating Data Collection ---")
    np.random.seed(42)
    num_students = 2000
    
    # Create base data
    data = {
        'student_id': range(1, num_students + 1),
        'age': np.random.randint(18, 45, num_students),
        'region': np.random.choice(['North', 'South', 'East', 'West', 'Central'], num_students, p=[0.2, 0.3, 0.15, 0.25, 0.1]),
        'course_type': np.random.choice(['Data Science', 'Web Dev', 'Marketing', 'Design'], num_students, p=[0.3, 0.4, 0.2, 0.1]),
        'registered_days_ago': np.random.randint(10, 365, num_students),
        'total_logins': np.random.randint(1, 100, num_students),
        'time_spent_hours': np.random.uniform(1.0, 150.0, num_students)
    }
    df = pd.DataFrame(data)

    # --- Simulate the target variable 'dropped_out' ---
    # We make dropout more likely for students with low logins, low time spent,
    # and those who registered long ago (and are still not engaged).
    dropout_prob = 0.1 \
                   - (df['total_logins'] / 100 * 0.2) \
                   - (df['time_spent_hours'] / 150 * 0.3) \
                   + (df['registered_days_ago'] / 365 * 0.15)
    
    # Add noise
    dropout_prob += np.random.normal(0, 0.1, num_students)
    
    # Students who are highly engaged are very unlikely to drop out
    dropout_prob[df['time_spent_hours'] > 120] = 0.05
    dropout_prob[df['total_logins'] > 80] = 0.05

    # Students with very low engagement are likely to drop out
    dropout_prob[df['time_spent_hours'] < 10] = 0.7
    dropout_prob[df['total_logins'] < 5] = 0.8

    # Set threshold
    df['dropped_out'] = (dropout_prob > 0.45).astype(int)

    # --- Introduce Missing Values to simulate a real dataset ---
    for col, frac in [('age', 0.05), ('region', 0.02), ('time_spent_hours', 0.03)]:
        df.loc[df.sample(frac=frac).index, col] = np.nan
        
    print(f"Simulated data with {num_students} students created.\n")
    return df

def perform_eda(df):
    """
    Performs Exploratory Data Analysis (EDA) as per step 2.
    """
    print("\n--- 2. Performing Exploratory Data Analysis (EDA) ---")

    # Plot 1: Overall Dropout Rate
    plt.figure(figsize=(7, 5))
    sns.countplot(x='dropped_out', data=df, palette='pastel')
    plt.title('Overall Student Dropout Rate (1 = Dropped Out)', fontsize=14)
    plt.ylabel('Number of Students')
    plt.xlabel('Dropout Status')
    plt.show()

    # Plot 2: Course Popularity and Dropout Rate by Course
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    sns.countplot(x='course_type', data=df, ax=ax[0], order=df['course_type'].value_counts().index, palette='muted')
    ax[0].set_title('Course Popularity')
    ax[0].set_xlabel('Course Type')
    ax[0].set_ylabel('Number of Enrollments')
    
    sns.barplot(x='course_type', y='dropped_out', data=df, ax=ax[1], palette='muted')
    ax[1].set_title('Dropout Rate by Course Type')
    ax[1].set_xlabel('Course Type')
    ax[1].set_ylabel('Average Dropout Rate')
    plt.tight_layout()
    plt.show()

    # Plot 3: Engagement vs. Dropout
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='time_spent_hours', y='total_logins', hue='dropped_out', data=df, alpha=0.6, palette='bright')
    plt.title('Engagement: Logins vs. Time Spent (Colored by Dropout)', fontsize=14)
    plt.xlabel('Total Time Spent (Hours)')
    plt.ylabel('Total Logins')
    plt.show()
    
    # Plot 4: Correlation Heatmap (for numerical features)
    plt.figure(figsize=(10, 7))
    numerical_df = df.select_dtypes(include=np.number)
    sns.heatmap(numerical_df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Correlation Heatmap of Numerical Features', fontsize=14)
    plt.show()

def clean_and_engineer_features(df):
    """
    Applies Data Cleaning and Feature Engineering (Step 1 continued).
    This function will be used to prepare the data for modeling.
    """
    print("\n--- 1b. Applying Data Cleaning & Feature Engineering ---")
    
    # Create a copy to avoid changing the original df used for EDA
    df_clean = df.copy()

    # --- Handle Missing Values ---
    df_clean['age'] = df_clean['age'].fillna(df_clean['age'].median())
    df_clean['time_spent_hours'] = df_clean['time_spent_hours'].fillna(df_clean['time_spent_hours'].median())
    df_clean['region'] = df_clean['region'].fillna(df_clean['region'].mode()[0])

    # --- Feature Engineering ---
    # Create an 'engagement_score'
    # We normalize logins and time_spent before combining
    df_clean['login_norm'] = (df_clean['total_logins'] - df_clean['total_logins'].min()) / (df_clean['total_logins'].max() - df_clean['total_logins'].min())
    df_clean['time_norm'] = (df_clean['time_spent_hours'] - df_clean['time_spent_hours'].min()) / (df_clean['time_spent_hours'].max() - df_clean['time_spent_hours'].min())
    
    # Simple weighted average
    df_clean['engagement_score'] = 0.4 * df_clean['login_norm'] + 0.6 * df_clean['time_norm']

    # Average logins per day since registration
    # Add 1 to registered_days_ago to avoid division by zero (if 0 days)
    df_clean['logins_per_day'] = df_clean['total_logins'] / (df_clean['registered_days_ago'] + 1)
    
    # --- Preprocessing: Standardize Categorical Variables ---
    # Use One-Hot Encoding for nominal variables
    df_processed = pd.get_dummies(df_clean, columns=['region', 'course_type'], drop_first=True)
    
    # Drop intermediate and original columns
    df_processed = df_processed.drop(['student_id', 'login_norm', 'time_norm'], axis=1)

    print("Data cleaning and feature engineering complete.")
    print("Final features for modeling:")
    print(df_processed.columns)
    
    return df_processed

def train_and_evaluate_models(df, target_column='dropped_out'):
    """
    Performs Predictive Modeling (Step 3) and Model Evaluation (Step 4).
    """
    print("\n--- 3. & 4. Building & Evaluating Predictive Models ---")

    # Define Features (X) and Target (y)
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Split data: 75% training, 25% testing
    # We use 'stratify=y' to ensure the class distribution is the same in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # --- Scale Numerical Features ---
    # This is crucial for Logistic Regression
    numerical_cols = ['age', 'registered_days_ago', 'total_logins', 'time_spent_hours', 'engagement_score', 'logins_per_day']
    
    scaler = StandardScaler()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    print(f"Data split: {len(X_train)} training samples, {len(X_test)} testing samples.")

    # --- Initialize Models ---
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
        "XGBoost": XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    }
    
    trained_models = {}
    evaluation_results = {}

    # --- Train and Evaluate each model ---
    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Evaluate
        print(f"Evaluation Metrics for {name}:")
        report = classification_report(y_test, y_pred, target_names=['Not Dropped', 'Dropped'])
        print(report)
        
        # Store results
        trained_models[name] = model
        evaluation_results[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1-score': f1_score(y_test, y_pred)
        }

    # Identify the best-performing model (based on F1-score for the 'Dropped' class)
    best_model_name = max(evaluation_results, key=lambda k: evaluation_results[k]['f1-score'])
    print(f"\n--- Best Performing Model (based on F1-Score): {best_model_name} ---")
    
    return trained_models, X_train.columns

def show_actionable_insights(trained_models, feature_names):
    """
    Generates Actionable Insights (Step 5) by interpreting feature importance.
    """
    print("\n--- 5. Actionable Insights & Recommendations ---")
    
    # Get the best model (Random Forest or XGBoost are best for this)
    best_model = trained_models.get('Random Forest', trained_models.get('XGBoost'))
    
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values(by='importance', ascending=False)
        
        print("Key Factors Influencing Student Dropout (from Random Forest/XGBoost):")
        print(feature_importance_df.head(10))
        
        # Plot feature importance
        plt.figure(figsize=(10, 7))
        sns.barplot(x='importance', y='feature', data=feature_importance_df.head(10), palette='viridis')
        plt.title('Top 10 Most Important Features for Predicting Dropout', fontsize=14)
        plt.xlabel('Importance Score')
        plt.ylabel('Feature')
        plt.show()

    # --- Recommendations ---
    print("\n--- Recommended Interventions ---")
    print(f"""
    1.  **Identify At-Risk Students:** Use the trained '{best_model.__class__.__name__}' model to predict
        dropout probability for all currently enrolled students.
        
    2.  **Targeted Intervention (based on importance):**
        * **High-Risk (Low Engagement):** For students with top predictors like
          'time_spent_hours' and 'total_logins' being very low, trigger an
          automated intervention (e.g., an email from a mentor, a pop-up
          offering help, or a small discount on their next course).
        * **Long-Term (High 'registered_days_ago', Low Engagement):** These students
          are "drifting away." A personalized re-engagement campaign
          highlighting new course features or career benefits could be effective.

    3.  **Improve Course Experience:** Analyze which courses (e.g., 'course_type_Web Dev')
        have high feature importance and/or high dropout rates (from EDA).
        This suggests these courses may need content or engagement improvements.
    """)

# --- Main execution function ---
def main():
    """
    Runs the entire data science challenge workflow.
    """
    # 1. & 2. Load and Analyze
    raw_df = create_simulated_data()
    perform_eda(raw_df)
    
    # 1 (cont.) Clean and Engineer
    clean_df = clean_and_engineer_features(raw_df)
    
    # 3. & 4. Model and Evaluate
    trained_models, feature_names = train_and_evaluate_models(clean_df, target_column='dropped_out')
    
    # 5. Get Insights
    show_actionable_insights(trained_models, feature_names)
    
    print("\n--- SkillHigh Data Science Challenge Program Complete ---")


if __name__ == "__main__":
    main()