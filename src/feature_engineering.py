import numpy as np
import pandas as pd

# This file is irreproducible due to lack of file with data in repository.

data = pd.read_csv('data/interim/PL_data.csv', sep=';', decimal=',')
data['Date'] = pd.to_datetime(data['Date'], format='%d.%m.%Y')
data = data.sort_values(['Season', 'Date']).reset_index(drop=True)
data = data.drop(columns='Referee')
#print(data.isnull().sum())

teams = data['HomeTeam'].unique()
def make_team_stats(teams):
    return {
        team: {
            "elo": 1500,
            "season_points": 0,
            "shots_avg_last5": 0.0,
            "shots_target_avg_last5": 0.0,
            "corners_avg_last5": 0.0,
            "fouls_avg_last5": 0.0,
            "form_points_last5": 0,
            "long_goals_scored": [],
            "long_goals_conceded": [],
            "long_xG": [],
            "last5_goals_scored": [],
            "last5_goals_conceded": [],
            "last5_shots": [],
            "last5_shots_target": [],
            "last5_corners": [],
            "last5_fouls": [],
            "last5_points": [],
            "last5_xG": [],
        }
        for team in teams
    }

team_stats = make_team_stats(teams)

promoted_teams = {
    "2014/15": ["Leicester", "Burnley", "QPR"],
    "2015/16": ["Bournemouth", "Watford", "Norwich"],
    "2016/17": ["Hull", "Middlesbrough", "Burnley"],
    "2017/18": ["Brighton", "Newcastle", "Huddersfield"],
    "2018/19": ["Wolves", "Cardiff", "Fulham"],
    "2019/20": ["Norwich", "Sheffield United", "Aston Villa"],
    "2020/21": ["West Brom", "Leeds", "Fulham"],
    "2021/22": ["Norwich", "Brentford", "Watford"],
    "2022/23": ["Fulham", "Bournemouth", "Nottingham Forest"],
    "2023/24": ["Burnley", "Sheffield United", "Luton"],
    "2024/25": ["Leicester", "Southampton", "Ipswich"]
}

def add_elo_feature(data, k = 20, home_advantage = 70):
    # Initialize lists for storing prematch Elo rating
    elo_home_list = []
    elo_away_list = []
    
    for _, row in data.iterrows():
        # Get team names
        home = row['HomeTeam']
        away = row['AwayTeam']
        
        # Get scored goals
        home_goals = row['FTHG']
        away_goals = row['FTAG']
        goals_diff = abs(home_goals - away_goals)
        
        # Get prematch Elo for both teams
        elo_home = team_stats[home]['elo']
        elo_away = team_stats[away]['elo']
        
        # Add elo to lists
        elo_home_list.append(elo_home)
        elo_away_list.append(elo_away)
        
        # Calculate goal rate
        if goals_diff in (0, 1):
            g = 1
        elif goals_diff == 2:
            g = 3 / 2
        elif goals_diff >= 3:
            g = (11 + goals_diff) / 8
        
        # Calculate Elo
        elo_home_adj = elo_home + home_advantage
        elo_away_adj = elo_away - home_advantage
        dr = elo_home_adj - elo_away_adj
        exp_res = 1 / (10**(-dr / 400) + 1)
        
        if row['FTR'] == 'H':
            res_home, res_away  = 1, 0
        elif row['FTR'] == 'D':
            res_home, res_away  = 0.5, 0.5
        else:
            res_home, res_away  = 0, 1
        
        team_stats[home]['elo'] = elo_home + (res_home - exp_res) * k * g
        team_stats[away]['elo'] = elo_away + (res_away - (1 - exp_res)) * k * g
    
    # Add columns to df
    data['HEloRating'] = elo_home_list
    data['AEloRating'] = elo_away_list
    #data['EloDiff'] = data['EloHome'] - data['EloAway']
 
    return data

def add_goals_feature(data):
    # Initialize lists for storing prematch stats
    home_goals_scored_avg_list = []
    away_goals_scored_avg_list = []
    home_goals_conceded_avg_list = []
    away_goals_conceded_avg_list = []

    home_goals_scored_long_list = []
    away_goals_scored_long_list = []
    home_goals_conceded_long_list = []
    away_goals_conceded_long_list = []
    
    # Get seasons 
    seasons = data['Season'].unique()
    for season in seasons:
        for team in team_stats:
            team_stats[team]['last5_goals_scored'] = []
            team_stats[team]['last5_goals_conceded'] = []
            
        data_season = data[data['Season'] == season]
    
        for _, row in data_season.iterrows():
            # Get team names
            home = row['HomeTeam']
            away = row['AwayTeam']
            
            # Get prematch statistics for both teams
            home_scored_list   = team_stats[home]['last5_goals_scored']
            away_scored_list   = team_stats[away]['last5_goals_scored']
            home_conceded_list = team_stats[home]['last5_goals_conceded']
            away_conceded_list = team_stats[away]['last5_goals_conceded']
            
            # Update goals_scored_avg & goals_conceded_avg for both teams
            home_goals_scored_avg_list.append(sum(home_scored_list) / len(home_scored_list) if home_scored_list else 0.0)
            away_goals_scored_avg_list.append(sum(away_scored_list) / len(away_scored_list) if away_scored_list else 0.0)
            
            home_goals_conceded_avg_list.append(sum(home_conceded_list) / len(home_conceded_list) if home_conceded_list else 0.0)
            away_goals_conceded_avg_list.append(sum(away_conceded_list) / len(away_conceded_list) if away_conceded_list else 0.0)
            
            # GOALS FROM 3 SEASONS
            # Get long period stats
            home_long_scored   = team_stats[home]['long_goals_scored']
            away_long_scored   = team_stats[away]['long_goals_scored']
            home_long_conceded = team_stats[home]['long_goals_conceded']
            away_long_conceded = team_stats[away]['long_goals_conceded']
            
            # Update long_scored & long_conceded for both teams
            home_goals_scored_long_list.append(sum(home_long_scored) / len(home_long_scored) if home_long_scored else 0.0)
            away_goals_scored_long_list.append(sum(away_long_scored) / len(away_long_scored) if away_long_scored else 0.0)
            
            home_goals_conceded_long_list.append(sum(home_long_conceded) / len(home_long_conceded) if home_long_conceded else 0.0)
            away_goals_conceded_long_list.append(sum(away_long_conceded) / len(away_long_conceded) if away_long_conceded else 0.0)
            
            # Update goals from last 5 games for both teams
            for list_key, val in [('last5_goals_scored', row['FTHG']), ('last5_goals_conceded', row['FTAG'])]:
                list = team_stats[home][list_key]
                if len(list) == 5:
                    list.pop(0)
                list.append(val)

            for list_key, val in [('last5_goals_scored', row['FTAG']), ('last5_goals_conceded', row['FTHG'])]:
                list = team_stats[away][list_key]
                if len(list) == 5:
                    list.pop(0)
                list.append(val)
        
        for team in team_stats:
            data_team = data_season[(data_season['HomeTeam'] == team) | (data_season['AwayTeam'] == team)]
            if data_team.empty:
                continue

            scored = sum(row['FTHG'] if row['HomeTeam'] == team else row['FTAG'] for _, row in data_team.iterrows())
            
            conceded = sum(row['FTAG'] if row['HomeTeam'] == team else row['FTHG']for _, row in data_team.iterrows())
            
            games = len(data_team)
            long_scored   = team_stats[team]['long_goals_scored']
            long_conceded = team_stats[team]['long_goals_conceded']

            if len(long_scored) == 3:
                long_scored.pop(0)
            if len(long_conceded) == 3:
                long_conceded.pop(0)

            long_scored.append(scored / games)
            long_conceded.append(conceded / games)
            
    # Add columns to df  
    # Long
    data['HGSLong'] = home_goals_scored_long_list
    data['AGSLong'] = away_goals_scored_long_list
    #data['GSDiffLong'] = data['HGSLong'] - data['AGSLong']

    data['HGCLong'] = home_goals_conceded_long_list
    data['AGCLong'] = away_goals_conceded_long_list
    #data['GCDiffLong'] = data['HGCLong'] - data['AGCLong']
    
    # Short
    data['HGS5'] = home_goals_scored_avg_list
    data['AGS5'] = away_goals_scored_avg_list
    #data['GSDiff'] = data['HGSAvg'] - data['AGSAvg']
    
    data['HGC5'] = home_goals_conceded_avg_list
    data['AGC5'] = away_goals_conceded_avg_list
    #data['GCDiff'] = data['HGCAvg'] - data['AGCAvg']
    
    return data

def add_xG_feature(data):
    # Initialize lists for storing prematch stats
    home_xg_avg_list = []
    away_xg_avg_list = []

    home_xg_long_list = []
    away_xg_long_list = []

    # Get seasons
    seasons = data['Season'].unique()
    for season in seasons:
        for team in team_stats:
            team_stats[team]['last5_xG'] = []

        data_season = data[data['Season'] == season]

        for _, row in data_season.iterrows():
            # Get team names
            home = row['HomeTeam']
            away = row['AwayTeam']

            # Get prematch statistics for both teams
            home_xg_list = team_stats[home]['last5_xG']
            away_xg_list = team_stats[away]['last5_xG']

            # Update xg_avg for both teams
            home_xg_avg_list.append(sum(home_xg_list) / len(home_xg_list) if home_xg_list else 0.0)
            away_xg_avg_list.append(sum(away_xg_list) / len(away_xg_list) if away_xg_list else 0.0)

            # XG FROM 3 SEASONS
            # Get long period stats
            home_long_xg = team_stats[home]['long_xG']
            away_long_xg = team_stats[away]['long_xG']

            # Update long_xg for both teams
            home_xg_long_list.append(sum(home_long_xg) / len(home_long_xg) if home_long_xg else 0.0)
            away_xg_long_list.append(sum(away_long_xg) / len(away_long_xg) if away_long_xg else 0.0)

            # Update xg from last 5 games for both teams
            for list_key, val in [('last5_xG', row['xGH'])]:
                lst = team_stats[home][list_key]
                if len(lst) == 5:
                    lst.pop(0)
                lst.append(val)

            for list_key, val in [('last5_xG', row['xGA'])]:
                lst = team_stats[away][list_key]
                if len(lst) == 5:
                    lst.pop(0)
                lst.append(val)

        for team in team_stats:
            data_team = data_season[(data_season['HomeTeam'] == team) | (data_season['AwayTeam'] == team)]
            if data_team.empty:
                continue

            xg_sum = sum(row['xGH'] if row['HomeTeam'] == team else row['xGA'] for _, row in data_team.iterrows())

            games = len(data_team)
            long_xg = team_stats[team]['long_xG']

            if len(long_xg) == 3:
                long_xg.pop(0)

            long_xg.append(xg_sum / games)

    # Add columns to df
    # Long
    data['HxGLong'] = home_xg_long_list
    data['AxGLong'] = away_xg_long_list
    
    # Short
    data['HxG5'] = home_xg_avg_list
    data['AxG5'] = away_xg_avg_list

    return data

def add_form_feature(data):
    # Initialize lists for storing teams form
    home_form_last5_list = []
    away_form_last5_list = []
    
    # Get seasons 
    seasons = data['Season'].unique()
    
    for season in seasons:
        for team in team_stats:
            team_stats[team]['last5_points'] = []
        
        data_season = data[data['Season'] == season]
        for _, row in data_season.iterrows():
            # Get team names
            home = row['HomeTeam']
            away = row['AwayTeam']
                        
            # Get prematch points from last 5 games for both teams
            home_points = team_stats[home]['last5_points']
            away_points = team_stats[away]['last5_points']
            
            # Calculate average points from last 5 games
            home_form_last5 = sum(home_points) / len(home_points) if home_points else 0
            away_form_last5 = sum(away_points) / len(away_points) if away_points else 0
            
            # Update team_stats metric
            team_stats[home]['form_points_last5'] = home_form_last5
            team_stats[away]['form_points_last5'] = away_form_last5

            home_form_last5_list.append(home_form_last5)
            away_form_last5_list.append(away_form_last5)
            
            # Get points form match result
            if row['FTR'] == 'H':
                res_home, res_away  = 3, 0
            elif row['FTR'] == 'D':
                res_home, res_away  = 1, 1
            else:
                res_home, res_away  = 0, 3
            
            # Update points from last 5 games
            if len(team_stats[home]['last5_points']) == 5:
                team_stats[home]['last5_points'].pop(0)
                
            if len(team_stats[away]['last5_points']) == 5:
                team_stats[away]['last5_points'].pop(0)
                
            team_stats[home]['last5_points'].append(res_home)
            team_stats[away]['last5_points'].append(res_away)

    # Add columns to df
    data['HForm5'] = home_form_last5_list
    data['AForm5'] = away_form_last5_list
    #data['FormDiff'] = data['HForm5'] - data['AForm5']

    return data

def add_stats_last5_feature(data):
    # Initialize metrics for stats
    metrics = ['shots', 'shots_target', 'corners', 'fouls', 'yellows', 'reds']
    feature_lists = {metric: {'home' : [], 'away': []} for metric in metrics}
    metric_map = {
        'shots': ('HS', 'AS'),
        'shots_target' : ('HST', 'AST'),
        'corners': ('HC', 'AC'),
        'fouls': ('HF', 'AF'),
        'yellows' : ('HY', 'AY'),
        'reds' : ('HR', 'AR')
    }
    names = {
        'shots': 'S',
        'shots_target': 'ST',
        'corners': 'C',
        'fouls': 'F',
        'yellows' : 'Y',
        'reds' : 'R'
    }

    # Get seasons 
    seasons = data['Season'].unique()   
    for season in seasons:
        for team in team_stats:
            for metric in metrics:
                team_stats[team][f'last5_{metric}'] = []
                
        data_season = data[data['Season'] == season]
        for _, row in data_season.iterrows():
            # Get team names
            home = row['HomeTeam']
            away = row['AwayTeam']
            
            # For each stat update team_stats and create storage list
            for metric in metrics:
                # Get specific stats
                home_list = team_stats[home][f'last5_{metric}']
                away_list = team_stats[away][f'last5_{metric}']

                # Calculate average values
                home_avg = sum(home_list) / len(home_list) if home_list else 0
                away_avg = sum(away_list) / len(away_list) if away_list else 0
                
                team_stats[home][f'{metric}_avg_last5'] = home_avg
                team_stats[away][f'{metric}_avg_last5'] = away_avg
                
                feature_lists[metric]['home'].append(home_avg)
                feature_lists[metric]['away'].append(away_avg)
                
                # Update last5 lists
                home_val = row[metric_map[metric][0]]
                away_val = row[metric_map[metric][1]]
                
                last5_key = f'last5_{metric}'
                if len(team_stats[home][last5_key]) == 5:
                    team_stats[home][last5_key].pop(0)
                    
                if len(team_stats[away][last5_key]) == 5:
                    team_stats[away][last5_key].pop(0)
                    
                team_stats[home][last5_key].append(home_val)
                team_stats[away][last5_key].append(away_val)
          

    # Add columns to df for each stat
    for metric in metrics:
        name = names[metric]
        data[f'H{name}5'] = feature_lists[metric]['home']
        data[f'A{name}5'] = feature_lists[metric]['away']
        #data[f'{metric.capitalize()}Diff'] = data[f'H{metric.capitalize()}5'] - data[f'A{metric.capitalize()}5']
    
    return data

def add_points_feature(data):
    # Initalize lists for storint points for current season
    points_home_list = []
    points_away_list = []
    
    # Get seasons 
    seasons = data['Season'].unique()
    
    for season in seasons:
        # Reset points before new season start
        for team in team_stats:
            team_stats[team]['season_points'] = 0

        data_season = data[data['Season'] == season]
        for _, row in data_season.iterrows():
            
            home = row['HomeTeam']
            away = row['AwayTeam']
            
            points_home_list.append(team_stats[home]['season_points'])
            points_away_list.append(team_stats[away]['season_points'])
            
            if row['FTR'] == 'H':
                team_stats[home]['season_points'] += 3
            elif row['FTR'] == 'A':
                team_stats[away]['season_points'] += 3
            else:
                team_stats[home]['season_points'] += 1
                team_stats[away]['season_points'] += 1
    
    data['HPoints'] = points_home_list
    data['APoints'] = points_away_list
    #data['PointsDiff'] = data['HomePoints'] - data['AwayPoints']
    
    return data

def add_promotion_feature(data):
    def is_promoted(team, season):
        return 1 if team in promoted_teams.get(season, []) else 0

    data['HIsPromoted'] = data.apply(
        lambda row: is_promoted(row['HomeTeam'], row['Season']),
        axis=1
    )

    data['AIsPromoted'] = data.apply(
        lambda row: is_promoted(row['AwayTeam'], row['Season']),
        axis=1
    )
    
    #data['PromotedDiff'] = data['HomeIsPromoted'] - data['AwayIsPromoted']
    
    return data
    
def add_h2h_feature(data):
    h2h_home_win_rate_list = []
    h2h_draw_rate_list = []
    h2h_away_win_rate_list = []
    
    # Match history per team pair
    h2h_history = {}
    
    for _, row in data.iterrows():
        # Get teams and key for pair
        home = row['HomeTeam']
        away = row['AwayTeam']
        key = tuple(sorted([home, away]))
        
        history = h2h_history.get(key, [])
        
        # If there were no matches in the past - the neutral distribution is given
        if not history:
            h2h_home_win_rate_list.append(1/3)
            h2h_draw_rate_list.append(1/3)
            h2h_away_win_rate_list.append(1/3)

        # Calculate Rates
        else:
            # Set counters
            total = len(history)
            home_wins = 0
            draws = 0
            away_wins = 0
            for past_host, past_result in history:
                
                if past_result == 'D':
                    draws += 1
                elif past_host == home:
                    if past_result == 'H':
                        home_wins += 1
                    else:
                        away_wins += 1
                else:
                    if past_result == 'H':
                        away_wins += 1
                    else:
                        home_wins += 1
            
            h2h_home_win_rate_list.append(home_wins / total)
            h2h_draw_rate_list.append(draws / total)
            h2h_away_win_rate_list.append(away_wins / total)
        
        # Update history
        history.append((home, row['FTR']))
        if len(history) > 10:
            history.pop(0)
        h2h_history[key] = history

    data['H2H_HWR'] = h2h_home_win_rate_list
    data['H2H_DR'] = h2h_draw_rate_list
    data['H2H_AWR'] = h2h_away_win_rate_list
    
    return data


def create_match_features(data):
    data = add_elo_feature(data)
    data = add_goals_feature(data)
    data = add_xG_feature(data)
    data = add_form_feature(data)
    data = add_stats_last5_feature(data)
    data = add_h2h_feature(data)
    data = add_points_feature(data)
    data = add_promotion_feature(data)
    return data

# Create features
data = create_match_features(data)

# Split data to train nad test
test_seasons = ['2023/24', '2024/25']

train_data = data[~data['Season'].isin(test_seasons)].copy()
test_data = data[data['Season'].isin(test_seasons)].copy()

cols_to_drop = ['Season', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HTHG', 'HTAG', 'HTR', 'HS', 'AS', 'HST', 'AST', 'HF', 
                         'AF', 'HC', 'AC','HY', 'AY', 'HR', 'AR', 'xGH', 'xGA']

train_data = train_data.drop(columns=cols_to_drop)
test_data = test_data.drop(columns=cols_to_drop)

train_data.to_csv('data/processed/PL_data_train.csv', index=False)
test_data.to_csv('data/processed/PL_data_test.csv', index=False)