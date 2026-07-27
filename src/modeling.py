import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, log_loss, classification_report
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit

train = pd.read_csv('data/processed/PL_data_train_final.csv', sep=',', decimal='.')
test = pd.read_csv('data/processed/PL_data_test_final.csv', sep=',', decimal='.')

y_train = train['FTR']
y_test = test['FTR']
X_train = train.drop(columns=['FTR'])
X_test = test.drop(columns=['FTR'])


# LOGISTIC REGRESSION
def tune_hyperparams_log_reg():
    tscv = TimeSeriesSplit(n_splits=5, test_size=380)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    log_reg = LogisticRegression( 
        max_iter=1000,
        random_state=123,
    )
    
    param_grid = {
        'class_weight' : [None, 'balanced'],
        'C' : [0.01, 0.1, 1, 2, 3, 5, 8, 10, 12],
    }
      
    grid_search = GridSearchCV(
        estimator=log_reg,
        param_grid=param_grid,
        cv=tscv,
        scoring='f1_macro'
    )
    grid_search.fit(X_train_scaled, y_train)
    print(grid_search.best_params_)

def evaluate_logistic_regression(show_plot=False):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        C=8
    )
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)
    
    print("LogReg")
    print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
    print(f"Precision: {precision_score(y_test, y_pred, average='macro')}")
    print(f"Recall: {recall_score(y_test, y_pred, average='macro')}")
    print(f"F1-score: {f1_score(y_test, y_pred, average='macro')}")
    print(f"Log loss: {log_loss(y_test, y_proba)}")
    
    print(f"Precision class: {precision_score(y_test, y_pred, average=None, labels=['A','D','H'])}")
    print(f"Recall class: {recall_score(y_test, y_pred, average=None, labels=['A','D','H'])}")
    print(f"F1-score class: {f1_score(y_test, y_pred, average=None, labels=['A','D','H'])}")

    # Plot for feautre importance
    if show_plot:
        data_lr = pd.DataFrame(
            model.coef_.T,
            index=X_train.columns,
            columns=["A", "D", "H"],
        )
        data_lr["abs_max"] = data_lr.abs().max(axis=1)
        data_lr = data_lr.sort_values(by="abs_max", ascending=True).tail(10)
        data_lr = data_lr.drop(columns=["abs_max"])
        
        colors=['orange', 'grey', 'lightblue']
        ax = data_lr.plot(
            kind="barh",
            figsize=(12, 8),
            width=0.8,
            color=colors
        )
        plt.axvline(x=0, color="black", linestyle="-", linewidth=1.2)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=4, fontsize=9)
        
        max_val = data_lr.abs().max().max()
        plt.xlim(-max_val * 1.25, max_val * 1.25)
        plt.title("Multinomial logistic regression coefficients",)
        plt.xlabel("Coefficient value (direction and strength of effect)")
        plt.ylabel("Target")
        plt.grid(axis="x", linestyle="--", alpha=0.4)

        plt.legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.show()


# RANDOM FOREST
def tune_hyperparams_random_forest():
    tscv = TimeSeriesSplit(n_splits=5, test_size=380)

    rf = RandomForestClassifier(random_state=123)
    param_dist = {
        'n_estimators': [100, 200, 300, 400, 500],
        'max_depth': [5, 8, 10, 12, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'class_weight' : [None, 'balanced', 'balanced_subsample']
    }

    random_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_dist,
        n_iter=50,             
        cv=tscv,
        scoring='f1_macro', 
        random_state=123,
        n_jobs=-1
    )
    random_search.fit(X_train, y_train)
    print(random_search.best_params_)
    
def evaluate_random_forest(iter=50, show_plot=False):
    scores_accuracy = []
    scores_precision = []
    scores_recall = []
    scores_f1 = []
    scores_logloss = []
    
    class_precision = []
    class_recall = []
    class_f1 = []
    
    importances = np.zeros(X_train.shape[1])
    
    for i in range(iter):
        model = RandomForestClassifier(
            n_estimators=400,
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=4,
            class_weight='balanced_subsample',
            random_state=i,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        importances += model.feature_importances_

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        
        scores_accuracy.append(accuracy_score(y_test, y_pred))
        scores_precision.append(precision_score(y_test, y_pred, average='macro'))
        scores_recall.append(recall_score(y_test, y_pred, average='macro'))
        scores_f1.append(f1_score(y_test, y_pred, average='macro'))
        scores_logloss.append(log_loss(y_test, y_proba))
        
        class_precision.append(precision_score(y_test, y_pred, average=None))
        class_recall.append(recall_score(y_test, y_pred, average=None))
        class_f1.append(f1_score(y_test, y_pred, average=None))

    # Show global and per class results
    class_precision = np.array(class_precision)
    class_recall = np.array(class_recall)
    class_f1 = np.array(class_f1)
    summary_df = pd.DataFrame({
        'Avg': [
            np.mean(scores_accuracy),
            np.mean(scores_precision),
            np.mean(scores_recall),
            np.mean(scores_f1),
            np.mean(scores_logloss),
        ],
        'Std': [
            np.std(scores_accuracy),
            np.std(scores_precision),
            np.std(scores_recall),
            np.std(scores_f1),
            np.std(scores_logloss),
        ],
    }, index=['Accuracy', 'Precision', 'Recall', 'F1-score', 'Log loss'])
 
    print("Random Forest - global metrics")
    print(summary_df.round(4).to_string())
    print()
 
    per_class_df = pd.DataFrame({
        'Precision_avg': np.mean(class_precision, axis=0),
        'Precision_std': np.std(class_precision, axis=0),
        'Recall_avg': np.mean(class_recall, axis=0),
        'Recall_std': np.std(class_recall, axis=0),
        'F1_avg': np.mean(class_f1, axis=0),
        'F1_std': np.std(class_f1, axis=0),
    }, index=['A', 'D', 'H']).loc[['H', 'D', 'A']]
 
    print("Random Forest - metrics per class")
    print(per_class_df.round(4).to_string())
    print()
    
    # Feature importance
    if show_plot:
        importances /= iter
        feature_importance_df = pd.DataFrame({
            'feature': X_train.columns,
            'importance': importances
        }).sort_values('importance', ascending=False).head(10)
        print(feature_importance_df)
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 8))
        bars = ax.barh(
            feature_importance_df['feature'][::-1],
            feature_importance_df['importance'][::-1]
        )
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        plt.title("Feature importance - Random Forest")
        plt.xlabel("Average feature importance")
        plt.ylabel("Feature")
        plt.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.show()


# XGBOOST
def tune_hyperparams_xgboost():
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    match_weights = compute_sample_weight(class_weight='balanced', y=y_train_encoded)
    tscv = TimeSeriesSplit(n_splits=5, test_size=380)
    
    xgb_model = xgb.XGBClassifier(
        objective='multi:softmax', 
        random_state=123,
        n_jobs=-1
    )
    param_dist = {
        'n_estimators': [100, 200, 300, 400],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'reg_alpha': [0, 1, 5, 10],
        'reg_lambda': [1, 5, 10]
    }

    random_search = RandomizedSearchCV(
        estimator=xgb_model,
        param_distributions=param_dist,
        n_iter=200,            
        cv=tscv,
        scoring='f1_macro',
        random_state=123,
        n_jobs=-1,  
    )
    random_search.fit(X_train, y_train_encoded, sample_weight=match_weights)
    
    print(random_search.best_params_)

def evaluate_xgboost(iter=50, show_plot=False):
    scores_accuracy = []
    scores_precision = []
    scores_recall = []
    scores_f1 = []
    scores_logloss = []
    
    class_precision = []
    class_recall = []
    class_f1 = []
    
    importances = np.zeros(X_train.shape[1])
    
    # Encode classes and assign weights
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    match_weights = compute_sample_weight(class_weight='balanced', y=y_train_encoded)

    # Evalaute model i times
    for i in range(iter):
        model = xgb.XGBClassifier(
            objective='multi:softmax',
            n_estimators=200,
            learning_rate=0.01,
            max_depth=3,
            subsample=0.6,
            colsample_bytree=0.6,
            reg_alpha=10,
            reg_lambda=1,
            random_state=i,
            n_jobs=-1
        )
        model.fit(X_train, y_train_encoded, sample_weight=match_weights)
        importances += model.feature_importances_
        
        y_pred_encoded = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        y_pred = le.inverse_transform(y_pred_encoded)
        
        # Update scores
        scores_accuracy.append(accuracy_score(y_test, y_pred))
        scores_precision.append(precision_score(y_test, y_pred, average='macro'))
        scores_recall.append(recall_score(y_test, y_pred, average='macro'))
        scores_f1.append(f1_score(y_test, y_pred, average='macro'))
        scores_logloss.append(log_loss(y_test, y_proba))
        
        class_precision.append(precision_score(y_test, y_pred, average=None))
        class_recall.append(recall_score(y_test, y_pred, average=None))
        class_f1.append(f1_score(y_test, y_pred, average=None))
    
    # Show global and per class results
    class_precision = np.array(class_precision)
    class_recall = np.array(class_recall)
    class_f1 = np.array(class_f1)

    summary_df = pd.DataFrame({
        'Avg': [
            np.mean(scores_accuracy),
            np.mean(scores_precision),
            np.mean(scores_recall),
            np.mean(scores_f1),
            np.mean(scores_logloss),
        ],
        'Std': [
            np.std(scores_accuracy),
            np.std(scores_precision),
            np.std(scores_recall),
            np.std(scores_f1),
            np.std(scores_logloss),
        ],
    }, index=['Accuracy', 'Precision', 'Recall', 'F1-score', 'Log loss'])
 
    print("XGBoost - global metrics")
    print(summary_df.round(4).to_string())
    print()
 
    per_class_df = pd.DataFrame({
        'Precision_avg': np.mean(class_precision, axis=0),
        'Precision_std': np.std(class_precision, axis=0),
        'Recall_avg': np.mean(class_recall, axis=0),
        'Recall_std': np.std(class_recall, axis=0),
        'F1_avg': np.mean(class_f1, axis=0),
        'F1_std': np.std(class_f1, axis=0),
    }, index=['A', 'D', 'H']).loc[['H', 'D', 'A']]
 
    print("XGBoost - metrics per class")
    print(per_class_df.round(4).to_string())
    print()
    
    # Feature importance
    if show_plot:
        importances /= iter
        feature_importance_df = pd.DataFrame({
            'feature': X_train.columns,
            'importance': importances
        }).sort_values('importance', ascending=False).head(10)
        print(feature_importance_df)
        
        # Plot for feautre importance
        fig, ax = plt.subplots(figsize=(12, 8))
        bars = ax.barh(
            feature_importance_df['feature'][::-1],
            feature_importance_df['importance'][::-1]
        )
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        plt.title("Feature importance - XGBoost")
        plt.xlabel("Average feature importance")
        plt.ylabel("Feature")
        plt.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.show()


# DUMMY CLASIFIER
def evaluate_dummy_random(iter=50):
    scores_accuracy = []
    scores_precision = []
    scores_recall = []
    scores_f1 = []
    
    class_precision = []
    class_recall = []
    class_f1 = []
    
    # Evaluate model i times
    for i in range(iter):
        model = DummyClassifier(
            strategy='stratified',
            random_state=i
        )
        model.fit(X_train, y_train)
    
        y_pred = model.predict(X_test)
        
        scores_accuracy.append(accuracy_score(y_test, y_pred))
        scores_precision.append(precision_score(y_test, y_pred, average='macro'))
        scores_recall.append(recall_score(y_test, y_pred, average='macro'))
        scores_f1.append(f1_score(y_test, y_pred, average='macro'))
        
        class_precision.append(precision_score(y_test, y_pred, average=None))
        class_recall.append(recall_score(y_test, y_pred, average=None))
        class_f1.append(f1_score(y_test, y_pred, average=None))
        
    # Show global and per class results
    class_precision = np.array(class_precision)
    class_recall = np.array(class_recall)
    class_f1 = np.array(class_f1)
    
    summary_df = pd.DataFrame({
        'Avg': [
            np.mean(scores_accuracy),
            np.mean(scores_precision),
            np.mean(scores_recall),
            np.mean(scores_f1),
        ],
        'Std': [
            np.std(scores_accuracy),
            np.std(scores_precision),
            np.std(scores_recall),
            np.std(scores_f1),
        ],
    }, index=['Accuracy', 'Precision', 'Recall', 'F1-score'])
 
    print("Random Classifier - global metrics")
    print(summary_df.round(4).to_string())
    print()

    per_class_df = pd.DataFrame({
        'Precision_avg': np.mean(class_precision, axis=0),
        'Precision_std': np.std(class_precision, axis=0),
        'Recall_avg': np.mean(class_recall, axis=0),
        'Recall_std': np.std(class_recall, axis=0),
        'F1_avg': np.mean(class_f1, axis=0),
        'F1_std': np.std(class_f1, axis=0),
    }, index=['A', 'D', 'H']).loc[['H', 'D', 'A']]
 
    print("Random Classifier - metrics per class")
    print(per_class_df.round(4).to_string())
    
def evaluate_dummy_most_frequent():
    model = DummyClassifier(
        strategy='prior'
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    print("Majority classifier")
    print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
    print(f"Precision: {precision_score(y_test, y_pred, average='macro', zero_division=0)}")
    print(f"Recall: {recall_score(y_test, y_pred, average='macro', zero_division=0)}")
    print(f"F1-score: {f1_score(y_test, y_pred, average='macro', zero_division=0)}")
    print(f"Log loss: {log_loss(y_test, y_proba)}\n")
    
    print(f"Precision class: {precision_score(y_test, y_pred, average=None, zero_division=0, labels=['A','D','H'])}")
    print(f"Recall class: {recall_score(y_test, y_pred, average=None, zero_division=0, labels=['A','D','H'])}")
    print(f"F1-score class: {f1_score(y_test, y_pred, average=None, zero_division=0, labels=['A','D','H'])}")


# ALWAYS TEAM WITH HIGHER ELO (ALWAYS FAVOURITE)
def evaluate_always_favourite():
    predictions = []
    test_af = test.copy()
    
    for _, row in test_af.iterrows():
        elo_home = row['HEloRating']
        elo_away = row['AEloRating']
        
        if elo_home > elo_away:
            predictions.append('H')
        elif elo_home < elo_away:
            predictions.append('A')
        else:
            predictions.append('H')
    
    test_af['PredictedFTR'] = predictions
    
    print('Favourite')
    print(f"Accuracy: {accuracy_score(y_test, test_af['PredictedFTR'])}")
    print(f"Precision: {precision_score(y_test, test_af['PredictedFTR'], average='macro', zero_division=0)}")
    print(f"Recall: {recall_score(y_test, test_af['PredictedFTR'], average='macro', zero_division=0)}")
    print(f"F1-score: {f1_score(y_test, test_af['PredictedFTR'], average='macro', zero_division=0)}\n")
    
    print(f"Precision class: {precision_score(y_test, test_af['PredictedFTR'], average=None, zero_division=0, labels=['A','D','H'])}")
    print(f"Recall class: {recall_score(y_test, test_af['PredictedFTR'], average=None, zero_division=0, labels=['A','D','H'])}")
    print(f"F1-score class: {f1_score(y_test, test_af['PredictedFTR'], average=None, zero_division=0, labels=['A','D','H'])}")
    

# HYPERPARAMS TUNNING
# tune_hyperparams_log_reg()
# tune_hyperparams_random_forest()
# tune_hyperparams_xgboost()


# MODEL EVALUATION
evaluate_logistic_regression(True)
evaluate_random_forest(show_plot=True)
evaluate_xgboost(show_plot=True)

# evaluate_dummy_random()
# evaluate_dummy_most_frequent()
# evaluate_always_favourite()