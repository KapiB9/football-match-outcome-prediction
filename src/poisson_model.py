import pandas as pd
import numpy as np
from scipy.stats import poisson
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, log_loss, classification_report

# Load and prepare data
data = pd.read_csv('data/processed/PL_data_train_poisson.csv', sep=',')

# Base value of average scored/concded goals taken from season 2013/14
baseline_league_avg = 1.38

teams = data['HomeTeam'].unique()
def make_team_stats(teams):
     return {
        team: {
            'GoalsScored' : [],
            'GoalsConceded' : [],
        }
        for team in teams
    }

team_stats = make_team_stats(teams)

def calculate_lambdas(data):
    # Initalize list
    lambdas_home = []
    lambdas_away = []
    
    for _, row in data.iterrows():
        # Get teams and goals scored
        home = row['HomeTeam']
        away = row['AwayTeam']
        home_goals = row['FTHG']
        away_goals = row['FTAG']
        
        # Calcualte league average goals scored/conceded
        all_historic_goals = [goal for team in team_stats for goal in team_stats[team]['GoalsScored']]
        league_avg = np.mean(all_historic_goals) if len(all_historic_goals) > 0 else baseline_league_avg
        
        # Calcualte averages for both teams
        home_scored_avg = np.mean(team_stats[home]['GoalsScored']) if len(team_stats[home]['GoalsScored']) > 0 else baseline_league_avg
        home_conceded_avg = np.mean(team_stats[home]['GoalsConceded']) if len(team_stats[home]['GoalsConceded']) > 0 else baseline_league_avg
        
        away_scored_avg = np.mean(team_stats[away]['GoalsScored']) if len(team_stats[away]['GoalsScored']) > 0 else baseline_league_avg
        away_conceded_avg = np.mean(team_stats[away]['GoalsConceded']) if len(team_stats[away]['GoalsConceded']) > 0 else baseline_league_avg

        # Calculate offensive and defensive strength for both teams
        home_off = home_scored_avg / league_avg
        home_def = home_conceded_avg / league_avg
        
        away_off = away_scored_avg / league_avg
        away_def = away_conceded_avg / league_avg
        
        lambda_home = home_off * away_def * league_avg
        lambda_away = away_off * home_def * league_avg
        
        lambdas_home.append(lambda_home)
        lambdas_away.append(lambda_away)
        
        team_stats[home]['GoalsScored'].append(home_goals)
        team_stats[home]['GoalsConceded'].append(away_goals)
        team_stats[away]['GoalsScored'].append(away_goals)
        team_stats[away]['GoalsConceded'].append(home_goals)
        
        if len(team_stats[home]['GoalsScored']) > 38:
            team_stats[home]['GoalsScored'].pop(0)
            team_stats[home]['GoalsConceded'].pop(0)
        
        if len(team_stats[away]['GoalsScored']) > 38:
            team_stats[away]['GoalsScored'].pop(0)
            team_stats[away]['GoalsConceded'].pop(0)
    
    data['LambdaHome'] = lambdas_home
    data['LambdaAway'] = lambdas_away
    
    return data

def find_probabilities(data):
    prob_H = []
    prob_D = []
    prob_A = []

    for _, row in data.iterrows():
        lambda_home = row['LambdaHome']
        lambda_away = row['LambdaAway']
        
        # Calculate goal distribution for both teams
        max_goals = 8
        home_goals_probabilities = [poisson.pmf(i, lambda_home) for i in range(max_goals + 1)]
        away_goals_probabilities = [poisson.pmf(i, lambda_away) for i in range(max_goals + 1)]
        
        match_matrix = np.outer(home_goals_probabilities, away_goals_probabilities)
        
        # Sum up probablities for each class
        prob_H.append(np.sum(np.tril(match_matrix, -1)))
        prob_D.append(np.sum(np.diag(match_matrix,)))
        prob_A.append(np.sum(np.triu(match_matrix, 1)))
    
    data['ProbH'] = prob_H    
    data['ProbD'] = prob_D 
    data['ProbA'] = prob_A
    mapping = {'ProbH': 'H', 'ProbD': 'D', 'ProbA': 'A'}
    data['PredictedFTR'] = data[['ProbH', 'ProbD', 'ProbA']].idxmax(axis=1).map(mapping)
    
    return data

data = calculate_lambdas(data)

test_seasons = ['2023/24', '2024/25']
test_data = data[data['Season'].isin(test_seasons)].copy()
test_data = test_data.drop(columns=['Season', 'Date'])
test_data = find_probabilities(test_data)
test_data.to_csv('data/processed/PL_data_test_poisson.csv', index=False)

y_proba = test_data[['ProbA', 'ProbD', 'ProbH']].values
y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)

print(f"Accuracy: {accuracy_score(test_data['FTR'], test_data['PredictedFTR'])}")
print(f"Precision: {precision_score(test_data['FTR'], test_data['PredictedFTR'], average='macro', zero_division=0)}")
print(f"Recall: {recall_score(test_data['FTR'], test_data['PredictedFTR'], average='macro', zero_division=0)}")
print(f"F1-score: {f1_score(test_data['FTR'], test_data['PredictedFTR'], average='macro', zero_division=0)}")
print(f"Log loss: {log_loss(test_data['FTR'], y_proba)}\n")

print(f"Precision class: {precision_score(test_data['FTR'], test_data['PredictedFTR'], average=None, zero_division=0, labels=['A','D','H'])}")
print(f"Recall class: {recall_score(test_data['FTR'], test_data['PredictedFTR'], average=None, zero_division=0, labels=['A','D','H'])}")
print(f"F1-score class: {f1_score(test_data['FTR'], test_data['PredictedFTR'], average=None, zero_division=0, labels=['A','D','H'])}")