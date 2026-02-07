import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import itertools
from matplotlib import pyplot as plt
import math
import joblib

# Charger le dataset
file_name = 'skikda_unified_dataset.csv'
df = pd.read_csv(file_name)
df = df.drop(columns=['id', 'client_id', 'client_name', 'artisan_id', 'artisan_name', 'city', 'created_at'])
categorial_features = ['service_type', 'commune']
complete = df.copy()
for feature in categorial_features:
    df[feature] = df[feature].astype('category').cat.codes
median_price = df['price'].median()
df['high_price'] = (df['price'] > median_price).astype(int)
T = 'high_price'
target_feature = 'rating'
features_to_adjust = ['service_type', 'commune']
df = df[features_to_adjust + [T, target_feature]]

# Fonctions et entraînement (votre code original)
def evaluate(X, y, extra=""):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    dt = RandomForestRegressor(max_depth=20, random_state=123)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_train)
    print(f'{extra} Train error: {np.mean((y_train - y_pred)**2)}')
    y_pred = dt.predict(X_test)
    print(f'{extra} Test error: {np.mean((y_test - y_pred)**2)}')

def get_data(df, T):
    curr_df = df.copy()
    T_ = curr_df[T]
    treated = curr_df[curr_df[T] == 1]
    control = curr_df[curr_df[T] == 0]
    X = curr_df.drop([T, target_feature], axis='columns')
    y = curr_df[target_feature]
    X_treated = treated.drop([T, target_feature], axis='columns')
    y_treated = treated[target_feature]
    X_control = control.drop([T, target_feature], axis='columns')
    y_control = control[target_feature]
    return X, y, X_treated, y_treated, X_control, y_control, T_

def clean(e, y, treatment):
    remove = np.where(e == treatment)
    e = np.delete(e, remove)
    y = y.to_numpy()
    y = np.delete(y, remove)
    return e, y

# Entraînement IPW RF
X, y, X_treated, y_treated, X_control, y_control, T_ = get_data(df, T)
n = len(X)
rf = RandomForestClassifier(max_depth=20, random_state=123)
rf.fit(X, T_)
e_t = rf.predict_proba(X_treated)[:, 1]
e_c = rf.predict_proba(X_control)[:, 1]
e_t, y_treated = clean(e_t, y_treated, 0)
e_c, y_control = clean(e_c, y_control, 1)
first = np.sum(y_treated / e_t) / n
second = np.sum(y_control / (1 - e_c)) / n
IPW_ATE = round(first - second, 4)

# Entraînement IPW DT
dtc = DecisionTreeClassifier(random_state=123)
dtc.fit(X, T_)
e_t = dtc.predict_proba(X_treated)[:, 1]
e_c = dtc.predict_proba(X_control)[:, 1]
e_t, y_treated = clean(e_t, y_treated, 0)
e_c, y_control = clean(e_c, y_control, 1)
first = np.sum(y_treated / e_t) / n
second = np.sum(y_control / (1 - e_c)) / n
IPW_ATE_dtc = round(first - second, 4)

# S-Learner RF
X = df.copy()
X = X.drop(target_feature, axis=1)
y = df[target_feature]
dt = RandomForestRegressor(max_depth=20, random_state=123)
dt.fit(X, y)
X_treated = X.copy()
X_treated[T] = 1
y_1 = dt.predict(X_treated)
X_control = X.copy()
X_control[T] = 0
y_0 = dt.predict(X_control)
s_learner_ATE = round(np.mean(y_1 - y_0), 4)

# S-Learner DT
dtc = DecisionTreeRegressor(random_state=123)
dtc.fit(X, y)
X_treated = X.copy()
X_treated[T] = 1
y_1 = dtc.predict(X_treated)
X_control = X.copy()
X_control[T] = 0
y_0 = dtc.predict(X_control)
s_learner_ATE_dtc = round(np.mean(y_1 - y_0), 4)

# T-Learner RF
treated = df[df[T] == 1]
X_1 = treated.drop(target_feature, axis=1)
y = treated[target_feature]
dt1 = RandomForestRegressor(max_depth=20, random_state=123)
dt1.fit(X_1, y)
control = df[df[T] == 0]
X_0 = control.drop(target_feature, axis=1)
y = control[target_feature]
dt0 = RandomForestRegressor(max_depth=20, random_state=123)
dt0.fit(X_0, y)
X = df.copy().drop(columns=[target_feature])
y_1 = dt1.predict(X)
y_0 = dt0.predict(X)
t_learner_ATE = round(np.mean(y_1 - y_0), 4)

# T-Learner DT
dtc1 = DecisionTreeRegressor(random_state=123)
dtc1.fit(X_1, y)
dtc0 = DecisionTreeRegressor(random_state=123)
dtc0.fit(X_0, y)
y_1 = dtc1.predict(X)
y_0 = dtc0.predict(X)
t_learner_ATE_dtc = round(np.mean(y_1 - y_0), 4)

# Matching KNN
X, y, X_treated, y_treated, X_control, y_control, T_ = get_data(df, T)
knn = KNeighborsRegressor(1, metric="hamming")
knn.fit(X_control, y_control)
pred = knn.predict(X_treated)
knn2 = KNeighborsRegressor(1, metric="hamming")
knn2.fit(X_treated, y_treated)
pred2 = knn2.predict(X_control)
ITE1 = y_treated - pred
ITE2 = pred2 - y_control
ITE = pd.concat([ITE1, ITE2])
knn_ATE = round(np.mean(ITE), 4)

# Backdoor Adjustment
X_sub = df.copy()[features_to_adjust + [T, target_feature]]
values = []
for feature in features_to_adjust:
    available_values = list(X_sub[feature].unique())
    values.append(available_values)
size = len(X_sub)
probs = {}
for combo in itertools.product(*values):
    combo_appearances = X_sub[(X_sub[features_to_adjust[0]] == combo[0]) & 
                              (X_sub[features_to_adjust[1]] == combo[1])]
    probs[combo] = {}
    probs[combo]['x'] = len(combo_appearances) / size
    if combo_appearances.empty:
        continue
    treated = combo_appearances[combo_appearances[T] == 1]
    p_treated = len(treated) / len(combo_appearances)
    probs[combo]['T/x'] = [1 - p_treated, p_treated]
    probs[combo]['Y/T,x'] = {}
    control = combo_appearances[combo_appearances[T] == 0]
    y_treated = treated[treated[target_feature] > treated[target_feature].median()]
    y_control = control[control[target_feature] > control[target_feature].median()]
    if not control.empty:
        p_y_control = len(y_control) / len(control)
        probs[combo]['Y/T,x'][0] = [1 - p_y_control, p_y_control]
    else:
        probs[combo]['Y/T,x'][0] = [0, 0]
    if not treated.empty:
        p_y_treated = len(y_treated) / len(treated)
        probs[combo]['Y/T,x'][1] = [1 - p_y_treated, p_y_treated]
    else:
        probs[combo]['Y/T,x'][1] = [0, 0]
treated_out_sum = 0
control_out_sum = 0
for combo in probs.keys():
    if probs[combo]['x'] != 0:
        treated_out_sum += (probs[combo]['Y/T,x'][1][1]) * probs[combo]['x']
        control_out_sum += (probs[combo]['Y/T,x'][0][1]) * probs[combo]['x']
backdoor_adj_ATE = round(treated_out_sum - control_out_sum, 4)

# Sauvegarde des modèles
joblib.dump(rf, '../models/random_forest_classifier.pkl')
joblib.dump(dtc, '../models/decision_tree_classifier.pkl')
joblib.dump(dt, '../models/random_forest_regressor_s_learner.pkl')
joblib.dump(dtc, '../models/decision_tree_regressor_s_learner.pkl')
joblib.dump(dt1, '../models/random_forest_regressor_t1.pkl')
joblib.dump(dt0, '../models/random_forest_regressor_t0.pkl')
joblib.dump(dtc1, '../models/decision_tree_regressor_t1.pkl')
joblib.dump(dtc0, '../models/decision_tree_regressor_t0.pkl')
joblib.dump(knn, '../models/knn_regressor.pkl')

# Sauvegarde des datasets
df.to_csv('../data/processed_df.csv', index=False)
complete.to_csv('../data/complete_df.csv', index=False)

print("Modèles sauvegardés.")