import random
import pandas as pd
import numpy as np
import os

# =======================================================
#               1. CONFIGURATION (Paramètres mis à jour)
# =======================================================
CSV_UNIFIED = "skikda_unified_dataset.csv"
NUM_ARTISANS_TOTAL = 5000  # إجمالي الحرفيين المتاحين
NUM_CLIENTS_TOTAL = 2000  # إجمالي الزبائن
NUM_RECORDS = 8000  # عدد سجلات العمليات (لضمان وجود تاريخ سببي كافٍ)

# القوائم والأسماء (كما هي في كودك الأصلي)
MALE_NAMES = ["Ahmed", "Khaled", "Samir", "Lotfi", "Amine", "Yassine", "Sofiane", "Karim", "Nabil", "Farid", "Ali",
              "Mounir", "Omar", "Rachid", "Hocine", "Fares", "Bilal", "Walid", "Hichem", "Mokhtar", "Salah", "Ilyes",
              "Adel", "Mustapha", "Hakim", "Reda", "Mohamed", "Abderrahmane", "Sami", "Noureddine", "Anis", "Salim",
              "Rayan", "Younes", "Fouad", "Imad", "Tahar", "Farouk", "Aymen", "Kamel", "Zinedine", "Amar", "Brahim",
              "Chafik", "Yacine", "Lounis", "Tarek", "Zaki", "Badr", "Mehdi", "Youssef", "Anouar", "Adem", "Ryad",
              "Nassim", "Hamza", "Fayçal", "Ismail", "Marouane", "Wassim"]
FEMALE_NAMES = ["Fatima", "Sarah", "Amira", "Linda", "Nadia", "Samira", "Malika", "Rima", "Chahinez", "Ines", "Zahra",
                "Wafa", "Souad", "Yasmine", "Houda", "Asma", "Meriem", "Lina", "Sofia", "Manal", "Warda", "Dalila",
                "Ferial", "Chaima", "Nassima", "Racha", "Amal", "Feriel", "Kahina", "Aya", "Nour", "Selma", "Hana",
                "Lila", "Sabrina", "Wissal", "Majda", "Rim", "Yousra", "Lamia", "Siham", "Mounia", "Kenza", "Chiraz",
                "Dina", "Samia", "Zohra", "Djamila", "Fiza", "Hiba"]

MALE_SERVICES = ["Plombier", "Maçon", "Carreleur", "Peintre", "Menuisier", "Soudeur (Ferronnier)",
                 "Plâtrier / Staffeur", "Étanchéiste", "Charpentier", "Électricien", "Chauffagiste",
                 "Climatisation / Frigoriste", "Réparation Électroménager", "Installateur Systèmes Sécurité",
                 "Antenniste", "Serrurier", "Vitrailler / Miroitier", "Ébéniste", "Jardinier / Paysagiste",
                 "Piscines (Constructeur/Maintenance)", "Dératiseur / Désinsectiseur"]

FEMALE_SERVICES = ["Décorateur d'intérieur", "Tapissier / Couturier (Linge de Maison)", "Coiffure à Domicile",
                   "Traiteur / Pâtissier", "Organisation d'événements", "Soutien Scolaire", "Aide-Ménagère Spécialisée",
                   "Fabrication de parfums", "Fabrication de Bougies", "Cosmétiques (Crèmes hydratantes)",
                   "Restauration de vêtements", "Esthéticienne à Domicile", "Nettoyage professionnel (Spécialisé)"]
# المواقع الجغرافية (نفس بياناتك)
SKIKDA_LOCATIONS_NAMES = ["Afensou", "Agna", "Ahmed Salem", "Ain Aghbel", "Ain Bouziane", "Ain Charchar", "Ain Cheraia",
                          "Ain el Hama", "Ain Kechera", "Ain Nechema", "Ain Rouibah", "Ain Slamat", "Ain Tabia",
                          "Ain Zouit", "Aouinet Lebiad", "Arb", "Arb Skikda", "Asla", "Azzaba", "Azzaba Boucida",
                          "Azzaba indépendance", "Bekkouche Lakhdar", "Ben Azouz", "Ben M’hidi esom", "Beni Bechir",
                          "Beni Kadrissene", "Beni Oulbane", "Beni Zid", "Bin el Ouiden", "Bir Stal", "Borza",
                          "Bou Noghra", "Bouchetata Mahmoud", "Boudoukha", "Boufernana", "Bougrina", "Bouhalbes",
                          "Boukerdia", "Boumaiza", "Boumendjel", "Bousatour", "Bousnib", "Boussekine", "Boutamina",
                          "Boutayeb", "Cap de fer", "Chaaba", "Chadi", "Chaoui", "Charba", "Chekaka", "Cheraia",
                          "Chikh Daif", "Cité el Alia", "Col de Besbes", "Collo", "Collo Ain Zida", "Dahaira",
                          "Daoudi Larbi", "Dar el Djedri", "Dar Saifia", "Dem el Begrat", "Demnia", "Diar Lehouadef",
                          "Diar Zitoun", "Djebel Meksen", "Djebel Staiha", "Djendel Saadi Mohamed", "Djouaba",
                          "Douar Dar el Djedri", "Douar el Ghedir", "Douar el Kef", "Douar Elazrieg",
                          "Douar Ras el Haddid", "Ed Douar", "El Azla", "El Azrag", "El Ghedir", "El Ghenzoua",
                          "El Gherazla", "El Hamma", "El Hamri", "El Harrouch", "El Harrouch el Malha", "El Hedaiek",
                          "El Kantour", "El Kebous", "El Kef", "El Khanka", "El Kharfane", "El Koubaa", "El M’sede",
                          "El Magen", "El Malab", "El Marsa", "El Meliani", "El Ouldja", "El Ouldja Boulbalout",
                          "El Ouloudj", "Emjez ed Chich", "Es Sebt", "Faid Enakhal", "Fedj Seris", "Ferfour",
                          "Fil Fila", "Ghezala", "Gourmata", "Grande plage", "Guendoula", "Guenicha", "Guerbes",
                          "Guessaba", "Hadjar Mefrouche", "Hadjeria", "Halem", "Hamadi Krouma", "Hamoudi Hamrouche",
                          "Harbouba", "Hazabra", "Hellala", "Ibeche", "Kabalia", "Kanoua", "Kef Mefrouche", "Kerkera",
                          "Khandek", "Khemakhem", "Kheneg Mayoum", "Khenkha", "La pépinière", "La zaouia", "Lahsahas",
                          "Laouinet", "Lemzara", "M’souna", "Mechta Heloufa", "Medjez Stah", "Mekkassa", "Melila",
                          "Mellab", "Menzel Bendiche", "Menzel el Abtal", "Menzel el Moudjahid", "Mokfeija", "Moktita",
                          "Oued Attar", "Oued Bibi", "Oued Dekhile", "Oued Djebel", "Oued el Biar", "Oued el Kebir",
                          "Oued el Kesba", "Oued Hammime", "Oued Ksob", "Oued Ksob vsa", "Oued Rabah", "Oued Righa",
                          "Oued Selsela", "Oued Soudan", "Oued Zehour", "Ouled Attia", "Ouled Derradj", "Ouled Djema",
                          "Ouled Habeba", "Ouled Hamza", "Ouled M’rabet", "Ouled Messaoud", "Ouled Slimane",
                          "Oum Nehal", "Oum Toub", "Oum Zedioua", "Outaya Aicha", "Pépinière la", "Rakouba",
                          "Ramdane Djamel", "Ramdane Djamel 1er nov", "Ramoul", "Ras el Ma", "Safsaf", "Said Bousbaa",
                          "Saifia", "Sakia", "Salah Bouchaour", "Sattah", "Sebti Maameche", "Settaya", "Sfisfa",
                          "Siaira", "Sidi Abdellah", "Sidi Djaballah", "Sidi Kamber", "Sidi Mezghiche", "Sidi Talha",
                          "Siouane", "Skikda 20 aout 55", "Skikda 8 mai 45", "Skikda Ben M’hidi",
                          "Skikda Didouche Mourad", "Skikda frères Saadi", "Skikda rp", "Souك el Had", "Souk Tleta",
                          "Stora", "Tabalout", "Tadene", "Taghras", "Tahouna", "Tamalous", "Tamanart", "Tarfaya",
                          "Tengout", "Tobeiga", "Tokla Hadjria", "Toumiettes", "Viaduc", "Zerdazas", "Zitouna",
                          "Zitouna htiti"]
SKIKDA_LONGITUDES = [6.4605, 6.4772, 6.6095, 6.8220, 6.8220, 7.2175, 6.8779, 6.8333, 6.4323, 6.8779, 6.4323, 6.8779,
                     6.8482, 6.7854, 6.7207, 6.6357, 7.1053, 6.8779, 7.1053, 6.8220, 6.8363, 7.3067, 7.2376, 6.8779,
                     6.9333, 6.5572, 6.6357, 6.5500, 6.8482, 6.8333, 6.8779, 6.3433, 6.8482, 6.8220, 7.1053, 6.8333,
                     6.8482, 6.6780, 6.8220, 6.8482, 6.7207, 6.8779, 6.6780, 6.5572, 7.0776, 6.8482, 6.5572, 6.8567,
                     6.7207, 6.4772, 6.8482, 6.5136, 6.6780, 6.8779, 6.8779, 6.5610, 6.6357, 6.8567, 6.8333, 6.8482,
                     6.8779, 7.2330, 6.9110, 6.5572, 7.1053, 6.8567, 6.8482, 6.8220, 6.4605, 6.8482, 6.8482, 6.6357,
                     6.8482, 6.8482, 6.4523, 6.8482, 6.8482, 6.8482, 6.8779, 6.8779, 7.2376, 6.7207, 6.8333, 6.6357,
                     6.8829, 6.8220, 6.8779, 6.6357, 6.7207, 6.8779, 6.6357, 6.6780, 6.8779, 6.8482, 6.8779, 7.0776,
                     6.3805, 6.8482, 6.4788, 6.6357, 7.0776, 36.8567, 7.0776, 7.1053, 6.8779, 7.0776, 6.6357, 6.8779,
                     7.0776, 6.8779, 7.2330, 6.6780, 7.0186, 6.5856, 6.8779, 6.8926, 6.9485, 6.8779, 6.8779, 6.4605,
                     6.7207, 6.6780, 6.4000, 6.6780, 6.5856, 6.8779, 6.8779, 7.0186, 6.7207, 6.9110, 7.0186, 6.8220,
                     6.3805, 7.2376, 7.1053, 7.1053, 7.0186, 7.2175, 6.8779, 6.8779, 7.1559, 7.1053, 6.7207, 6.7207,
                     6.8333, 6.9485, 6.8779, 6.8779, 6.3981, 6.5203, 7.2854, 6.8779, 7.1053, 7.0186, 7.0186, 6.5572,
                     6.8779, 6.8482, 6.8220, 6.8779, 6.3805, 6.8779, 6.5572, 6.8779, 6.8779, 6.8779, 6.4605, 6.5856,
                     7.0776, 6.5720, 6.5572, 6.5856, 6.9110, 7.0110, 6.8954, 6.6095, 7.0110, 7.0110, 6.8926, 6.8779,
                     7.1053, 6.8482, 6.8567, 6.8567, 7.0110, 6.6357, 7.1053, 6.8567, 6.6780, 6.6780, 6.5819, 6.7207,
                     6.8482, 6.4000, 6.6095, 6.6095, 6.8779, 6.6095, 6.6095, 6.8363, 6.5544, 6.7207, 6.8779, 6.4605,
                     6.8779, 6.5572, 7.0110, 6.6402, 6.5136, 6.6780, 6.8779, 7.2376, 6.5856, 7.0110, 6.6780, 6.8779,
                     6.4605, 6.4605]
SKIKDA_LATITUDES = [36.9897, 36.8990, 36.7399, 36.8668, 36.8668, 36.7314, 36.9025, 36.6667, 36.7483, 36.9025, 36.7483,
                    36.9025, 36.8757, 36.8880, 36.6794, 36.8847, 36.7394, 36.9025, 36.7394, 36.8668, 36.8038, 36.6986,
                    36.7797, 36.9025, 36.7833, 36.7015, 36.8847, 36.8176, 36.8757, 36.6667, 36.9025, 36.9928, 36.8757,
                    36.8668, 36.7394, 36.6667, 36.8757, 36.8729, 36.8668, 36.8757, 36.6794, 36.9025, 36.8729, 36.7015,
                    36.6638, 36.8757, 36.7015, 36.7039, 36.6794, 36.8990, 36.8757, 37.0017, 36.8729, 36.9025, 36.9025,
                    37.7200, 36.8847, 36.7039, 36.6667, 36.8757, 36.9025, 36.8464, 36.8633, 36.7015, 36.7394, 36.7039,
                    36.8757, 36.8668, 36.9897, 36.8757, 36.8757, 36.8847, 36.8757, 36.8757, 36.9469, 36.8757, 36.8757,
                    36.8757, 36.9025, 36.9025, 36.7797, 36.6794, 36.6667, 36.8847, 36.8310, 36.8668, 36.9025, 36.8847,
                    36.6794, 36.9025, 36.8847, 36.8729, 36.9025, 36.8757, 36.9025, 36.6638, 36.9821, 36.8757, 36.9325,
                    36.8847, 36.6638, 36.7039, 36.6638, 36.7394, 36.9025, 36.6638, 36.9025, 36.8464, 36.8729, 36.8478,
                    36.9292, 36.9025, 36.8374, 36.8446, 36.9025, 36.9025, 36.9897, 36.6794, 36.8729, 37.0500, 36.8729,
                    36.9292, 36.9025, 36.9025, 36.8478, 36.6794, 36.8633, 36.8478, 36.8668, 36.9821, 36.7797, 36.7394,
                    36.7394, 36.8478, 36.7314, 36.9025, 36.9025, 36.7397, 36.7394, 36.6794, 36.6794, 36.6667, 36.8446,
                    36.9025, 36.9025, 37.0036, 36.7378, 36.7553, 36.9025, 36.7394, 36.8478, 36.8478, 36.7015, 36.9025,
                    36.8757, 36.8668, 36.9025, 36.9821, 36.9025, 36.7015, 36.9025, 36.9025, 36.9025, 36.9897, 36.9292,
                    36.6638, 36.6888, 36.7015, 36.9292, 36.8633, 36.6969, 36.7561, 36.7399, 36.6969, 36.6969, 36.8374,
                    36.9025, 36.7394, 36.8757, 36.7039, 36.8729, 36.7126, 36.6794, 36.8757, 36.9500, 36.7399, 36.7399,
                    36.9025, 36.7399, 36.7399, 36.8038, 36.6669, 36.6794, 36.9025, 36.9897, 36.9025, 36.7015, 36.6969,
                    36.8376, 37.0017, 36.8729, 36.9025, 36.7797, 36.9292, 36.6969, 36.8729, 36.9025, 36.9897, 36.9897]

SKIKDA_LOCATIONS = list(zip(SKIKDA_LOCATIONS_NAMES, SKIKDA_LATITUDES, SKIKDA_LONGITUDES))


# =======================================================
#               2. GENERATION DE LA DATASET
# =======================================================
def generate_skikda_unified_dataset():
    # المنطق السببي (Workflow)
    causal_logic = [
        ["Maçon", "Plâtrier / Staffeur", "Carreleur", "Peintre", "Électricien", "Plombier"],
        ["Chauffagiste", "Climatisation / Frigoriste", "Réparation Électroménager"],
        ["Menuisier", "Ébéniste", "Décorateur d'intérieur", "Tapissier / Couturier (Linge de Maison)"],
        ["Étanchéiste", "Charpentier", "Serrurier", "Vitrailler / Miroitier"],
        ["Organisation d'événements", "Traiteur / Pâtissier", "Coiffure à Domicile", "Esthéticienne à Domicile"],
        ["Jardinier / Paysagiste", "Piscines (Constructeur/Maintenance)", "Dératiseur / Désinsectiseur",
         "Nettoyage professionnel (Spécialisé)"],
        ["Soutien Scolaire", "Fabrication de parfums", "Fabrication de Bougies", "Cosmétiques (Crèmes hydratantes)"],
        ["Installateur Systèmes Sécurité", "Antenniste", "Serrurier"],
        ["Aide-Ménagère Spécialisée", "Restauration de vêtements", "Nettoyage professionnel (Spécialisé)"]
    ]

    # إنشاء قائمة الـ 5000 حرفي أولاً كمرجع
    artisans_pool = []
    for i in range(1, NUM_ARTISANS_TOTAL + 1):
        is_female = random.random() < 0.45
        service = random.choice(FEMALE_SERVICES if is_female else MALE_SERVICES)
        loc_name, lat, lon = random.choice(SKIKDA_LOCATIONS)
        artisans_pool.append({
            "artisan_id": i,
            "artisan_name": f"{random.choice(FEMALE_NAMES if is_female else MALE_NAMES)}_{i}",
            "service_type": service,
            "commune": loc_name,  # تم التغيير إلى commune
            "latitude": lat,
            "longitude": lon,
            "price": random.randint(1500, 15000),
            "rating": round(random.uniform(3.0, 5.0), 1)
        })
    df_artisans = pd.DataFrame(artisans_pool)

    # إنشاء قائمة الـ 2000 زبون
    clients = [f"CL-{i:04d}" for i in range(1, NUM_CLIENTS_TOTAL + 1)]

    data = []
    for i in range(1, NUM_RECORDS + 1):
        client_id = random.choice(clients)

        # اختيار منطق سببي عشوائي لهذا الزبون
        path = random.choice(causal_logic)
        service_type = random.choice(path)

        # البحث عن حرفي من الـ 5000 يقدم هذه الخدمة
        potential_artisans = df_artisans[df_artisans['service_type'] == service_type]
        artisan = potential_artisans.sample(1).iloc[0]

        data.append({
            "id": i,
            "client_id": client_id,
            "client_name": f"User_{client_id[-4:]}",
            "artisan_id": artisan['artisan_id'],
            "artisan_name": artisan['artisan_name'],
            "service_type": service_type,
            "price": artisan['price'],
            "rating": artisan['rating'],
            "city": "Skikda",
            "commune": artisan['commune'],  # الحقل المطلوب
            "latitude": artisan['latitude'],
            "longitude": artisan['longitude'],
            "created_at": f"2024-{random.randint(1, 12):02d}-{random.randint(1, 28):02d} 10:00:00"
        })

    df = pd.DataFrame(data)
    df.to_csv(CSV_UNIFIED, index=False, encoding="utf-8-sig")
    print(f"✅ Terminé ! Dataset avec {NUM_ARTISANS_TOTAL} artisans et {NUM_CLIENTS_TOTAL} clients générée.")
    print(f"✅ Nom du fichier : {CSV_UNIFIED}")
    return df


if __name__ == "__main__":
    generate_skikda_unified_dataset()