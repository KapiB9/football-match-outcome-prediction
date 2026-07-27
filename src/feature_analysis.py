import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
import statsmodels.api as sm
from sklearn.feature_selection import VarianceThreshold
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.preprocessing import LabelEncoder

test = pd.read_csv('data/processed/PL_data_test.csv', sep=',', decimal='.')
X_train = pd.read_csv('data/processed/PL_data_train.csv', sep=',', decimal='.')
y_train = X_train['FTR']
X_train = X_train.drop(columns=['FTR'])

# Variance threshold
variances = X_train.var().sort_values()
#print(variances)
low_var = variances[variances < 0.01]
print("Low variance:", low_var.index.tolist())
print()

# Correlation analysis
corr = X_train.corr()
plt.figure(figsize=(12, 8))
sb.heatmap(corr, cmap='coolwarm', center=0, annot=False, square=True)
plt.title('Feature correlation')
plt.tight_layout()
plt.show()

threshold = 0.7
high_corr = []
for i in range(len(corr.columns)):
    for j in range(i+1, len(corr.columns)):
        if abs(corr.iloc[i, j]) > threshold:
            high_corr.append((corr.columns[i], corr.columns[j], corr.iloc[i, j]))

high_corr_df = pd.DataFrame(high_corr, columns=['Feature 1', 'Feature 2', 'Correlation'])
print(high_corr_df.sort_values('Correlation', key=abs, ascending=False))
print()

# After analysis
cols_to_drop = ['HxGLong', 'AxGLong', 'HST5', 'AST5', 'H2H_DR', 'HPoints', 'APoints']
X_train = X_train.drop(columns=cols_to_drop)


# VIF - multicollinear test
X_with_const = sm.add_constant(X_train)

vif_data = pd.DataFrame()
vif_data["feature"] = X_with_const.columns 
vif_data["VIF"] = [variance_inflation_factor(X_with_const.values, i) for i in range(len(X_with_const.columns))]
vif_data = vif_data[vif_data["feature"] != "const"].sort_values(by="VIF", ascending=False).reset_index(drop=True)
print(vif_data)
print()

# ANOVA F-test
le = LabelEncoder()
y_enc = le.fit_transform(y_train)  # H/D/A → 0/1/2

f_scores, p_values = f_classif(X_train, y_enc)
f_test_df = pd.DataFrame({
    'feature': X_train.columns,
    'f_score': f_scores,
    'p_value': p_values
}).sort_values('f_score', ascending=False)
print(f_test_df)


# Final dataset after analysis
cols_to_drop2 = ['HF5', 'AF5', 'HY5', 'AY5', 'HR5', 'AR5'] 
X_train = X_train.drop(columns=cols_to_drop2)
test = test.drop(columns=cols_to_drop)
test = test.drop(columns=cols_to_drop2)

train_final = pd.concat([X_train, y_train], axis=1)
train_final.to_csv('data/processed/PL_data_train_final.csv', index=False)
test.to_csv('data/processed/PL_data_test_final.csv', index=False)