import pandas as pd
import numpy as np
import joblib
import math
import itertools

# Charger les modèles sauvegardés
rf = joblib.load('models/random_forest_classifier.pkl')
dtc = joblib.load('models/decision_tree_classifier.pkl')
dt_s = joblib.load('models/random_forest_regressor_s_learner.pkl')
dtc_s = joblib.load('models/decision_tree_regressor_s_learner.pkl')
dt1_t = joblib.load('models/random_forest_regressor_t1.pkl')
dt0_t = joblib.load('models/random_forest_regressor_t0.pkl')
dtc1_t = joblib.load('models/decision_tree_regressor_t1.pkl')
dtc0_t = joblib.load('models/decision_tree_regressor_t0.pkl')
knn = joblib.load('models/knn_regressor.pkl')

# Charger les datasets
df = pd.read_csv('data/processed_df.csv')
complete = pd.read_csv('data/complete_df.csv')

# Dictionnaire ATE (copiez les valeurs calculées de votre script original)
ATE = {
    'naive': -0.1234,  # Remplacez par vos valeurs réelles
    'ipw': 0.0567,
    'ipw -> dtc': 0.0456,
    's-learner': 0.0345,
    's-learner -> dtc': 0.0234,
    't-learner': 0.0123,
    't-learner -> dtc': 0.0987,
    'matching': 0.0765,
    'backdoor_adj': 0.0654
}

# Fonction pour calculer la distance Haversine
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371  # Rayon de la Terre en km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

# Fonction pour trouver l'artisan le plus proche
def find_closest_artisan(service_type, client_lat, client_lon):
    artisans = complete[complete['service_type'] == service_type].copy()
    if artisans.empty:
        return "Aucun artisan trouvé pour ce service."
    artisans['distance'] = artisans.apply(
        lambda row: haversine_distance(client_lat, client_lon, row['latitude'], row['longitude']),
        axis=1
    )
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

# Logique causale pour recommandations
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

# Fonction pour recommandations complémentaires
def recommend_complementary_services(current_service, client_lat, client_lon):
    recommendations = []
    for workflow in causal_logic:
        if current_service in workflow:
            idx = workflow.index(current_service)
            if idx + 1 < len(workflow):
                next_services = workflow[idx + 1:]
                for service in next_services:
                    closest = find_closest_artisan(service, client_lat, client_lon)
                    if isinstance(closest, dict):
                        recommendations.append(closest)
            break
    if not recommendations:
        popular_services = ["Nettoyage professionnel (Spécialisé)", "Serrurier", "Électricien"]
        for service in popular_services:
            if service != current_service:
                closest = find_closest_artisan(service, client_lat, client_lon)
                if isinstance(closest, dict):
                    recommendations.append(closest)
    return recommendations

# Exemple d'utilisation
if __name__ == "__main__":
    print("ATE Summary:", ATE)
    result = find_closest_artisan("Électricien", 36.876, 6.909)
    print("Closest Artisan:", result)
    recs = recommend_complementary_services("Maçon", 36.876, 6.909)
    print("Recommendations:", recs)