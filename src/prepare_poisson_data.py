import pandas as pd

data = pd.read_csv('data/interim/PL_data.csv', decimal=',', sep=';')
data['Date'] = pd.to_datetime(data['Date'], format='%d.%m.%Y')
data = data.sort_values(['Season', 'Date']).reset_index(drop=True)
cols_to_drop = ['HTHG', 'HTAG', 'HTR', 'Referee', 'HS', 'AS', 'HST', 'AST', 'HF', 'AF', 'HC', 'AC','HY','AY','HR','AR','xGH','xGA']
data = data.drop(columns=cols_to_drop)
data.to_csv("data/processed/PL_data_train_poisson.csv", index=False)