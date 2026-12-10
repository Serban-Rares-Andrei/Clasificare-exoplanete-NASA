import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# ==============================================================================
# LECȚIA 1: Tipuri de date standard în Python (liste, dicționare, booleeni)
# ==============================================================================
config_proiect = {
    "nume_proiect": "Clasificare Exoplanete NASA Kepler",
    "test_size": 0.2,
    "random_state": 42,
    "salvare_csv": True,
}

# Listă cu caracteristicile fizice relevante (features)
features = [
    "koi_period",     # Perioada orbitală (zile)
    "koi_time0bk",    # Epoca tranzitului
    "koi_impact",     # Parametrul de impact
    "koi_duration",   # Durata tranzitului (ore)
    "koi_depth",      # Adâncimea tranzitului (ppm)
    "koi_prad",       # Raza planetei (raze terestre)
    "koi_teq",        # Temperatura de echilibru (K)
    "koi_insol",      # Fluxul de insolație
    "koi_model_snr",  # Raportul semnal-zgomot
    "koi_steff",      # Temperatura stelei (K)
    "koi_slogg",      # Gravitația stelei
    "koi_srad",       # Raza stelei
    "koi_kepmag",     # Magnitudinea Kepler
]

# ==============================================================================
# LECȚIA 2: Încărcarea, explorarea, curățarea și vizualizarea datelor
# ==============================================================================
url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+cumulative&format=csv"
print(f"--- {config_proiect['nume_proiect']} ---")
print("1. Se descarcă datele de la NASA Exoplanet Archive...")
df = pd.read_csv(url)

# Explorare inițială (Lecția 2)
print(f"Dimensiune tabel (rânduri, coloane): {df.shape}")
print("\nPrimele 3 rânduri:")
print(df[["kepoi_name", "koi_disposition", "koi_period", "koi_prad"]].head(3))
print("\nStatistici descriptive (primele 4 caracteristici):")
print(df[features[:4]].describe().round(2))

# Separarea datelor cunoscute de candidați
known = df[df["koi_disposition"] != "CANDIDATE"].copy()
cand = df[df["koi_disposition"] == "CANDIDATE"].copy()

# Verificarea și tratarea valorilor lipsă (NaN) pentru modelele din Lecția 3 (k-NN, Regresie)
print("\nValori lipsă înainte de curățare (top 3 coloane):")
print(known[features].isnull().sum().sort_values(ascending=False).head(3))

# Completăm valorile lipsă cu mediana (mai puțin sensibilă la valori extreme, ca în Lecția 2)
for col in features:
    mediana = known[col].median()
    known[col] = known[col].fillna(mediana)
    cand[col] = cand[col].fillna(mediana)

# Matricea de corelație (Lecția 2)
corelatii = known[["koi_period", "koi_prad", "koi_teq", "koi_depth", "koi_model_snr"]].corr(numeric_only=True)

# Normalizare (MinMaxScaler) și Standardizare (StandardScaler) - Lecția 2 & 4
minmax_scaler = MinMaxScaler()
X_norm_exemplu = minmax_scaler.fit_transform(known[features])
print(f"\nVerificare Normalizare [min, max]: [{X_norm_exemplu.min():.1f}, {X_norm_exemplu.max():.1f}]")

# ==============================================================================
# LECȚIA 3 & 4: Împărțire Train/Test, Standardizare și Modele ML
# ==============================================================================
X = known[features]
y = (known["koi_disposition"] == "CONFIRMED").astype(int)

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=config_proiect["test_size"], random_state=config_proiect["random_state"], stratify=y
)

# Standardizare (media 0, deviația standard 1) - esențială pentru k-NN
scaler = StandardScaler()
Xtr_scaled = scaler.fit_transform(Xtr)
Xte_scaled = scaler.transform(Xte)

# --- Model A: Regresie Liniară (Lecția 3) ---
# Prezicem temperatura planetei (koi_teq) în funcție de fluxul de insolație (koi_insol)
reg_model = LinearRegression()
reg_model.fit(Xtr[["koi_insol"]], Xtr["koi_teq"])
print(f"\n[Regresie Liniară] Coeficient insolație -> temperatură: {reg_model.coef_[0]:.4f}")

# --- Model B: k-Nearest Neighbors / k-NN (Lecția 3 & 4) ---
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(Xtr_scaled, ytr)
y_pred_knn = knn.predict(Xte_scaled)

# --- Model C: HistGradientBoostingClassifier (Modelul principal) ---
hgb = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
y_pred_hgb = hgb.predict(Xte)
test_probs_hgb = hgb.predict_proba(Xte)[:, 1]

# ==============================================================================
# LECȚIA 3 & 4: Evaluarea performanței (Acuratețe, Matrice de confuzie, ROC AUC)
# ==============================================================================
print("\n=== EVALUAREA MODELELOR PE SETUL DE TESTARE ===")
print(f"Acuratețe k-NN (k=5):              {accuracy_score(yte, y_pred_knn):.3f}")
print(f"Acuratețe HistGradientBoosting:    {accuracy_score(yte, y_pred_hgb):.3f}")
print(f"ROC AUC HistGradientBoosting:      {roc_auc_score(yte, test_probs_hgb):.3f}")

cm = confusion_matrix(yte, y_pred_hgb)
print("\nMatricea de confuzie (HistGradientBoosting):")
print(cm)

# Predicții pe candidați
cand_probs = hgb.predict_proba(cand[features])[:, 1]
cand["planet_prob"] = cand_probs
high_conf_candidates = (cand_probs > 0.9).sum()
print(f"\nCandidați cu probabilitate >90%: {high_conf_candidates} din {len(cand)}")

if config_proiect["salvare_csv"]:
    cand[["kepoi_name", "koi_period", "koi_prad", "planet_prob"]].to_csv(
        "candidati_kepler.csv", index=False
    )

# ==============================================================================
# LECȚIA 5: Salvarea modelului și a scaler-ului pentru aplicația web Flask
# ==============================================================================
pachet_ml = {
    "model": knn,          # Salvăm k-NN (sau hgb)
    "model_avansat": hgb,  # Salvăm și modelul Gradient Boosting
    "scaler": scaler,
    "features": features,
}
joblib.dump(pachet_ml, "model_kepler.pkl")
print("Modelul a fost salvat în 'model_kepler.pkl' pentru aplicația Flask.")

# ==============================================================================
# VIZUALIZARE COMPLETA (Lecția 2 + Graficele inițiale)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Grafic dispersie (Scatter) Kepler
false_alarms = known[known["koi_disposition"] == "FALSE POSITIVE"]
confirmed = known[known["koi_disposition"] == "CONFIRMED"]
axes[0, 0].scatter(false_alarms["koi_period"], false_alarms["koi_prad"], c="#CCCCCC", alpha=0.4, s=8, label="Alarmă falsă")
axes[0, 0].scatter(confirmed["koi_period"], confirmed["koi_prad"], c="#E65100", alpha=0.5, s=8, label="Planetă confirmată")
axes[0, 0].set_xscale("log")
axes[0, 0].set_yscale("log")
axes[0, 0].set_xlim(0.2, 2000)
axes[0, 0].set_ylim(0.3, 100)
axes[0, 0].set_xlabel("Perioada orbitală (zile)")
axes[0, 0].set_ylabel("Raza (Raze Terestre)")
axes[0, 0].set_title("1. NASA Kepler - Semnale cunoscute")
axes[0, 0].legend(frameon=False)

# 2. Histograma probabilităților candidaților
bins = np.linspace(0, 1, 11)
_, _, patches = axes[0, 1].hist(cand_probs, bins=bins, color="#CCCCCC", edgecolor="white")
patches[-1].set_facecolor("#E65100")
axes[0, 1].set_xlabel("Probabilitate de a fi planetă")
axes[0, 1].set_title(f"2. Candidați ({len(cand):,}) · {high_conf_candidates} > 90%")

# 3. Heatmap de corelații (Seaborn - Lecția 2)
sns.heatmap(corelatii, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1, 0])
axes[1, 0].set_title("3. Matricea de corelație (Seaborn)")

# 4. Matricea de confuzie vizualizată (Lecția 3)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Alarmă Falsă", "Planetă"], yticklabels=["Alarmă Falsă", "Planetă"], ax=axes[1, 1])
axes[1, 1].set_xlabel("Prezis")
axes[1, 1].set_ylabel("Real")
axes[1, 1].set_title("4. Matricea de confuzie (Test)")

plt.tight_layout()
plt.show()