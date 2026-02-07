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

# Charger le dataset des artisans
file_name = 'skikda_unified_dataset.csv'
df = pd.read_csv(file_name)

# Garder 'commune' pour l'inférence causale (comme variable catégorielle pour la localisation)
# Supprimer seulement les colonnes inutiles pour l'inférence causale, mais garder lat/lon pour calculer la distance plus tard
df = df.drop(columns=['id', 'client_id', 'client_name', 'artisan_id', 'artisan_name', 'city', 'created_at'])

# Encoder les variables catégorielles
categorial_features = ['service_type', 'commune']  # Ajouter 'commune' comme catégorielle
complete = df.copy()

for feature in categorial_features:
    df[feature] = df[feature].astype('category').cat.codes

# Définir le traitement (T) : Prix élevé (1) vs faible (0) basé sur la médiane
median_price = df['price'].median()
df['high_price'] = (df['price'] > median_price).astype(int)

# Définir l'outcome (Y) : Rating (continu)
T = 'high_price'
target_feature = 'rating'
features_to_adjust = ['service_type', 'commune']  # Utiliser 'commune' comme confounder pour la localisation

df = df[features_to_adjust + [T, target_feature]]

# Fonction pour tracer les histogrammes (optionnel)
def plot_hist(df, feature):
    df[feature].value_counts().plot(kind='bar').set_title(feature)
    plt.show()

# Dictionnaire pour stocker les ATE
ATE = {}

# ATE naïve
treated_outcome = np.mean(df[df[T] == 1][target_feature])
control_outcome = np.mean(df[df[T] == 0][target_feature])
naive_ATE = treated_outcome - control_outcome
ATE['naive'] = naive_ATE
print(f"Naive ATE: {naive_ATE}")

# Fonction d'évaluation des modèles (modifiée pour utiliser RandomForestRegressor pour y continu)
def evaluate(X, y, extra=""):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    dt = RandomForestRegressor(max_depth=20, random_state=123)  # Changer à Regressor
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_train)
    print(f'{extra} Train error: {np.mean((y_train - y_pred)**2)}')
    y_pred = dt.predict(X_test)
    print(f'{extra} Test error: {np.mean((y_test - y_pred)**2)}')

# Fonction pour obtenir les données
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

# Fonction clean pour IPW
def clean(e, y, treatment):
    remove = np.where(e == treatment)
    e = np.delete(e, remove)
    y = y.to_numpy()
    y = np.delete(y, remove)
    return e, y

# IPW avec Random Forest (T est binaire, donc Classifier)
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
print(f"IPW ATE (Random Forest): {IPW_ATE}")
ATE['ipw'] = IPW_ATE

# IPW avec Decision Tree (T est binaire, donc Classifier)
X, y, X_treated, y_treated, X_control, y_control, T_ = get_data(df, T)
n = len(X)
dtc = DecisionTreeClassifier(random_state=123)
dtc.fit(X, T_)
e_t = dtc.predict_proba(X_treated)[:, 1]
e_c = dtc.predict_proba(X_control)[:, 1]
e_t, y_treated = clean(e_t, y_treated, 0)
e_c, y_control = clean(e_c, y_control, 1)
first = np.sum(y_treated / e_t) / n
second = np.sum(y_control / (1 - e_c)) / n
IPW_ATE_dtc = round(first - second, 4)
print(f"IPW ATE (Decision Tree): {IPW_ATE_dtc}")
ATE['ipw -> dtc'] = IPW_ATE_dtc

# S-Learner avec Random Forest (y est continu, donc Regressor)
X = df.copy()
X = X.drop(target_feature, axis=1)
y = df[target_feature]
evaluate(X, y)
dt = RandomForestRegressor(max_depth=20, random_state=123)  # Changer à Regressor
dt.fit(X, y)
X_treated = X.copy()
X_treated[T] = 1
y_1 = dt.predict(X_treated)
X_control = X.copy()
X_control[T] = 0
y_0 = dt.predict(X_control)
s_learner_ATE = round(np.mean(y_1 - y_0), 4)
print(f'S-Learner ATE (Random Forest): {s_learner_ATE}')
ATE['s-learner'] = s_learner_ATE

# S-Learner avec Decision Tree (y est continu, donc Regressor)
X = df.copy()
X = X.drop(target_feature, axis=1)
y = df[target_feature]
dtc = DecisionTreeRegressor(random_state=123)  # Changer à Regressor
dtc.fit(X, y)
X_treated = X.copy()
X_treated[T] = 1
y_1 = dtc.predict(X_treated)
X_control = X.copy()
X_control[T] = 0
y_0 = dtc.predict(X_control)
s_learner_ATE_dtc = round(np.mean(y_1 - y_0), 4)
print(f'S-Learner ATE (Decision Tree): {s_learner_ATE_dtc}')
ATE['s-learner -> dtc'] = s_learner_ATE_dtc

# T-Learner avec Random Forest (y est continu, donc Regressor)
X = df.copy()
treated = df[df[T] == 1]
X_1 = treated.drop(target_feature, axis=1)
y = treated[target_feature]
evaluate(X_1, y, extra='X_1')
dt1 = RandomForestRegressor(max_depth=20, random_state=123)  # Changer à Regressor
dt1.fit(X_1, y)
control = df[df[T] == 0]
X_0 = control.drop(target_feature, axis=1)
y = control[target_feature]
evaluate(X_0, y, extra='X_0')
dt0 = RandomForestRegressor(max_depth=20, random_state=123)  # Changer à Regressor
dt0.fit(X_0, y)
X = df.copy().drop(columns=[target_feature])
y = df[target_feature]
y_1 = dt1.predict(X)
y_0 = dt0.predict(X)
t_learner_ATE = round(np.mean(y_1 - y_0), 4)
print(f'T-Learner ATE (Random Forest): {t_learner_ATE}')
ATE['t-learner'] = t_learner_ATE

# T-Learner avec Decision Tree (y est continu, donc Regressor)
X = df.copy()
treated = df[df[T] == 1]
X_1 = treated.drop(target_feature, axis=1)
y = treated[target_feature]
dtc1 = DecisionTreeRegressor(random_state=123)  # Changer à Regressor
dtc1.fit(X_1, y)
control = df[df[T] == 0]
X_0 = control.drop(target_feature, axis=1)
y = control[target_feature]
dtc0 = DecisionTreeRegressor(random_state=123)  # Changer à Regressor
dtc0.fit(X_0, y)
X = df.copy().drop(columns=[target_feature])
y = df[target_feature]
y_1 = dtc1.predict(X)
y_0 = dtc0.predict(X)
t_learner_ATE_dtc = round(np.mean(y_1 - y_0), 4)
print(f'T-Learner ATE (Decision Tree): {t_learner_ATE_dtc}')
ATE['t-learner -> dtc'] = t_learner_ATE_dtc

# Matching avec KNN (y est continu, donc Regressor)
X, y, X_treated, y_treated, X_control, y_control, T_ = get_data(df, T)
knn = KNeighborsRegressor(1, metric="hamming")  # Changer à Regressor
knn.fit(X_control, y_control)
pred = knn.predict(X_treated)
knn2 = KNeighborsRegressor(1, metric="hamming")  # Changer à Regressor
knn2.fit(X_treated, y_treated)
pred2 = knn2.predict(X_control)
ITE1 = y_treated - pred
ITE2 = pred2 - y_control
ITE = pd.concat([ITE1, ITE2])
knn_ATE = round(np.mean(ITE), 4)
print(f"Matching ATE: {knn_ATE}")
ATE['matching'] = knn_ATE

# Backdoor Adjustment
features_to_adjust = ['service_type', 'commune']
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
print(f'Backdoor Adjustment ATE: {backdoor_adj_ATE}')
ATE['backdoor_adj'] = backdoor_adj_ATE

# Afficher tous les ATE
print("\nRésumé des ATE :")
print(f"Naive ATE: {round(ATE['naive'], 4)}")
print("*** Avec Random Forest: ***")
print(f"IPW ATE: {ATE['ipw']}")
print(f"S-Learner ATE: {ATE['s-learner']}")
print(f"T-Learner ATE: {ATE['t-learner']}")
print("*** Avec Decision Tree: ***")
print(f"IPW ATE: {ATE['ipw -> dtc']}")
print(f"S-Learner ATE: {ATE['s-learner -> dtc']}")
print(f"T-Learner ATE: {ATE['t-learner -> dtc']}")
print(f"Matching ATE: {ATE['matching']}")
print(f"Backdoor Adjustment ATE: {ATE['backdoor_adj']}")

# ========================================
# NOUVELLE PARTIE : Trouver l'artisan le plus proche
# ========================================

# Recharger le dataset complet pour avoir les noms et détails (avec lat/lon pour distance)
df_full = pd.read_csv(file_name)

# Fonction pour calculer la distance Haversine (en km)
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371  # Rayon de la Terre en km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

# Fonction pour trouver l'artisan le plus proche pour un service donné et une position client
def find_closest_artisan(service_type, client_lat, client_lon):
    # Filtrer les artisans par type de service
    artisans = df_full[df_full['service_type'] == service_type].copy()
    
    if artisans.empty:
        return "Aucun artisan trouvé pour ce service."
    
    # Calculer la distance pour chaque artisan
    artisans['distance'] = artisans.apply(
        lambda row: haversine_distance(client_lat, client_lon, row['latitude'], row['longitude']),
        axis=1
    )
    
    # Trouver l'artisan avec la plus petite distance
    closest = artisans.loc[artisans['distance'].idxmin()]
    
    return {
        "artisan_id": closest['artisan_id'],
        "artisan_name": closest['artisan_name'],
        "service_type": closest['service_type'],
        "commune": closest['commune'],
        "latitude": closest['latitude'],
        "longitude": closest['longitude'],
        "price": closest['price'],
        "rating": closest['rating'],
        "distance_km": round(closest['distance'], 2)
    }

# ========================================
# AJOUT : Recommandation de Services Complémentaires
# ========================================

# Logique causale (workflows) extraite de votre code
causal_logic = [
    ["Maçon", "Plâtrier / Staffeur", "Carreleur", "Peintre", "Électricien", "Plombier"],
    ["Chauffagiste", "Climatisation / Frigoriste", "Réparation Électroménager"],
    ["Menuisier", "Ébéniste", "Décorateur d'intérieur", "Tapissier / Couturier (Linge de Maison)"],
    ["Étanchéiste", "Charpentier", "Serrurier", "Vitrailler / Miroitier"],
    ["Organisation d'événements", "Traiteur / Pâtissier", "Coiffure à Domicile", "Esthéticienne à Domicile"],
    ["Jardinier / Paysagiste", "Piscines (Constructeur/Maintenance)", "Dératiseur / Désinsectiseur", "Nettoyage professionnel (Spécialisé)"],
    ["Soutien Scolaire", "Fabrication de parfums", "Fabrication de Bougies", "Cosmétiques (Crèmes hydratantes)"],
    ["Installateur Systèmes Sécurité", "Antenniste", "Serrurier"],
    ["Aide-Ménagère Spécialisée", "Restauration de vêtements", "Nettoyage professionnel (Spécialisé)"]
]

# Fonction pour recommander des services complémentaires
def recommend_complementary_services(current_service, client_lat, client_lon):
    recommendations = []
    
    # Trouver le workflow contenant le service actuel
    for workflow in causal_logic:
        if current_service in workflow:
            idx = workflow.index(current_service)
            # Suggérer les services suivants dans le workflow
            if idx + 1 < len(workflow):
                next_services = workflow[idx + 1:]
                for service in next_services:
                    closest = find_closest_artisan(service, client_lat, client_lon)
                    if isinstance(closest, dict):
                        recommendations.append(closest)
            break  # Sortir après avoir trouvé le workflow
    
    # Si aucun workflow trouvé, suggérer des services populaires ou liés
    if not recommendations:
        popular_services = ["Nettoyage professionnel (Spécialisé)", "Serrurier", "Électricien"]
        for service in popular_services:
            if service != current_service:
                closest = find_closest_artisan(service, client_lat, client_lon)
                if isinstance(closest, dict):
                    recommendations.append(closest)
    
    return recommendations

# ========================================
# PARTIE AUTOMATIQUE : Exécution automatique des recommandations pour tous les services
# ========================================

# Position de test : Centre-ville de Skikda (latitude ~36.8765, longitude ~6.9092)
# Exemple d'utilisation des recommandations
current_service = "Carreleur "
client_lat = 36.7483
client_lon = 6.4323

recommendations = recommend_complementary_services(current_service, client_lat, client_lon)

print(f"\n--- Recommandations après avoir sollicité un {current_service} ---")
if not recommendations:
    print("Aucune recommandation disponible.")
else:
    for rec in recommendations:
        print(f"Service: {rec['service_type']} | Artisan: {rec['artisan_name']} "
              f"| Distance: {rec['distance_km']} km | Note: {rec['rating']}")
        import joblib

# Sauvegarder les modèles (après leur entraînement dans le code original)
joblib.dump(rf, 'models/random_forest_classifier.pkl')  # Pour IPW RF
joblib.dump(dtc, 'models/decision_tree_classifier.pkl')  # Pour IPW DT
joblib.dump(dt, 'models/random_forest_regressor_s_learner.pkl')  # Pour S-Learner RF
joblib.dump(dtc, 'models/decision_tree_regressor_s_learner.pkl')  # Pour S-Learner DT
joblib.dump(dt1, 'models/random_forest_regressor_t1.pkl')  # Pour T-Learner RF (traité)
joblib.dump(dt0, 'models/random_forest_regressor_t0.pkl')  # Pour T-Learner RF (contrôle)
joblib.dump(dtc1, 'models/decision_tree_regressor_t1.pkl')  # Pour T-Learner DT (traité)
joblib.dump(dtc0, 'models/decision_tree_regressor_t0.pkl')  # Pour T-Learner DT (contrôle)
joblib.dump(knn, 'models/knn_regressor.pkl')  # Pour Matching

# Sauvegarder les datasets
df.to_csv('data/processed_df.csv', index=False)
complete.to_csv('data/complete_df.csv', index=False)