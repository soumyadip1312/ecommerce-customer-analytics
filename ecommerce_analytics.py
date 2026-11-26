"""
E-Commerce Customer Analytics  |  SEC D  |  Data Science Project
=====================================================================
Pipeline:
 1. Collect data        (synthetic customers, products, purchases, browsing, ratings)
 2. Preprocess data     (missing values, duplicates, encoding, feature engineering)
 3. Analyse data        (statistics + visualisations)
 4. Build ML models     (Linear Reg, Logistic Reg, KNN recommender, K-Means)
 5. Optimise models     (GridSearchCV + 5-fold cross-validation)
 6. Display results     (predicted spend, purchase probability, segments, recommendations)

Run:  python ecommerce_analytics.py                  # generate synthetic data + run everything
      python ecommerce_analytics.py --use-existing   # use the CSV files already in data/raw/
Note: To use a REAL dataset, put CSV files with the same column names in data/raw/
      and run with --use-existing.
"""
import argparse
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error, accuracy_score,
                             precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve, silhouette_score)

warnings.filterwarnings("ignore")
SEED = 42
rng = np.random.default_rng(SEED)
BASE = os.path.dirname(os.path.abspath(__file__))
RAW, OUT = os.path.join(BASE, "data", "raw"), os.path.join(BASE, "outputs")
os.makedirs(RAW, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
_parser = argparse.ArgumentParser(description="E-Commerce Customer Analytics pipeline")
_parser.add_argument("--use-existing", action="store_true", help="read CSVs from data/raw/ instead of generating synthetic data")
USE_EXISTING_CSV = _parser.parse_args().use_existing


def banner(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ----------------------------------------------------------------------
# 1. COLLECT DATA
# ----------------------------------------------------------------------
def generate_data(n_cust=1500, n_prod=60):
    """Creates realistic synthetic e-commerce data.
    History period : 2025-01-01 -> 2025-12-31  (used to build features)
    Future period  : 2026-01-01 -> 2026-06-30  (used as prediction targets)
    """
    cats = ["Electronics", "Fashion", "Home", "Beauty", "Sports", "Books"]
    base_price = {"Electronics": 9000, "Fashion": 1800, "Home": 2500,
                  "Beauty": 700, "Sports": 2000, "Books": 400}
    products = pd.DataFrame({
        "product_id": np.arange(1, n_prod + 1),
        "category": [cats[i % len(cats)] for i in range(n_prod)],
    })
    products["product_name"] = products["category"] + " Item " + products["product_id"].astype(str)
    products["price"] = [round(base_price[c] * rng.uniform(0.5, 1.6), 2) for c in products["category"]]

    age = rng.integers(18, 66, n_cust)
    income = np.round(rng.lognormal(10.9, 0.5, n_cust), 0)           # annual income (Rs.)
    z_inc = (np.log(income) - np.log(income).mean()) / np.log(income).std()
    engagement = 1 / (1 + np.exp(-(0.9 * z_inc + rng.normal(0, 0.9, n_cust))))   # latent 0-1
    customers = pd.DataFrame({
        "customer_id": np.arange(1, n_cust + 1),
        "age": age,
        "gender": rng.choice(["Male", "Female"], n_cust),
        "city_tier": rng.choice(["Tier1", "Tier2", "Tier3"], n_cust, p=[0.4, 0.35, 0.25]),
        "annual_income": income,
    })

    pref_cat = rng.integers(0, len(cats), n_cust)
    prod_by_cat = {c: products.index[products.category == c].to_numpy() for c in cats}
    hist_start, hist_days, fut_days = pd.Timestamp("2025-01-01"), 365, 180
    purchases, ratings, browsing = [], [], []
    oid = 1
    for i in range(n_cust):
        cid = i + 1
        rate = 1 + 8 * engagement[i]
        for period, mult, start, span in [("hist", 1.0, hist_start, hist_days),
                                          ("future", 0.5, hist_start + pd.Timedelta(days=hist_days), fut_days)]:
            for _ in range(rng.poisson(rate * mult)):
                if rng.random() < 0.65:
                    p_idx = rng.choice(prod_by_cat[cats[pref_cat[i]]])
                else:
                    p_idx = rng.integers(0, n_prod)
                qty = int(rng.choice([1, 1, 1, 2, 3]))
                disc = rng.uniform(0.85, 1.0)
                amount = round(products.price[p_idx] * qty * disc, 2)
                date = start + pd.Timedelta(days=int(rng.integers(0, span)))
                purchases.append((oid, cid, int(products.product_id[p_idx]), qty, amount, date, period))
                if period == "hist" and rng.random() < 0.8:
                    base = 3.2 + 1.3 * (cats[pref_cat[i]] == products.category[p_idx]) + rng.normal(0, 0.7)
                    ratings.append((cid, int(products.product_id[p_idx]), int(np.clip(round(base), 1, 5))))
                oid += 1
        n_events = rng.poisson(8 + 35 * engagement[i])
        for _ in range(n_events):
            p_idx = rng.choice(prod_by_cat[cats[pref_cat[i]]]) if rng.random() < 0.6 else rng.integers(0, n_prod)
            ev = rng.choice(["view", "add_to_cart", "wishlist"], p=[0.75, 0.17, 0.08])
            browsing.append((cid, int(products.product_id[p_idx]), ev))

    purchases = pd.DataFrame(purchases, columns=["order_id", "customer_id", "product_id", "quantity",
                                                  "amount", "order_date", "period"])
    ratings = pd.DataFrame(ratings, columns=["customer_id", "product_id", "rating"]).drop_duplicates(
        ["customer_id", "product_id"])
    browsing = pd.DataFrame(browsing, columns=["customer_id", "product_id", "event"])

    # --- inject realistic "dirty data" so that preprocessing has a purpose
    customers.loc[rng.choice(n_cust, 60, replace=False), "age"] = np.nan
    customers.loc[rng.choice(n_cust, 50, replace=False), "annual_income"] = np.nan
    customers.loc[rng.choice(n_cust, 40, replace=False), "city_tier"] = np.nan
    customers.loc[rng.choice(n_cust, 30, replace=False), "gender"] = customers.gender.str.lower()
    customers = pd.concat([customers, customers.sample(25, random_state=SEED)], ignore_index=True)  # duplicates
    return customers, products, purchases, ratings, browsing


banner("STEP 1: COLLECT DATA")
if USE_EXISTING_CSV:
    customers = pd.read_csv(f"{RAW}/customers.csv")
    products = pd.read_csv(f"{RAW}/products.csv")
    purchases = pd.read_csv(f"{RAW}/purchases.csv", parse_dates=["order_date"])
    ratings = pd.read_csv(f"{RAW}/ratings.csv")
    browsing = pd.read_csv(f"{RAW}/browsing.csv")
else:
    customers, products, purchases, ratings, browsing = generate_data()
    for name, df in [("customers", customers), ("products", products), ("purchases", purchases),
                     ("ratings", ratings), ("browsing", browsing)]:
        df.to_csv(f"{RAW}/{name}.csv", index=False)
for name, df in [("customers", customers), ("products", products), ("purchases", purchases),
                 ("ratings", ratings), ("browsing", browsing)]:
    print(f"{name:10s} -> {df.shape[0]:6d} rows x {df.shape[1]} cols")

# ----------------------------------------------------------------------
# 2. PREPROCESS DATA
# ----------------------------------------------------------------------
banner("STEP 2: PREPROCESS DATA")
print("Missing values BEFORE cleaning:\n", customers.isna().sum()[lambda s: s > 0].to_string())
print("Duplicate customer rows BEFORE:", customers.duplicated().sum())

customers = customers.drop_duplicates().reset_index(drop=True)                  # remove duplicates
customers["gender"] = customers["gender"].str.capitalize()                      # fix inconsistent text
customers["age"] = customers["age"].fillna(customers["age"].median())           # numeric -> median
customers["annual_income"] = customers["annual_income"].fillna(customers["annual_income"].median())
customers["city_tier"] = customers["city_tier"].fillna(customers["city_tier"].mode()[0])  # categorical -> mode
print("Missing after cleaning:", int(customers.isna().sum().sum()), "| duplicates after:", int(customers.duplicated().sum()))

hist = purchases[purchases.period == "hist"]
future = purchases[purchases.period == "future"]
snapshot = pd.Timestamp("2026-01-01")

# --- feature engineering (ONLY from history -> no data leakage)
f = customers.set_index("customer_id")[["age", "annual_income", "gender", "city_tier"]].copy()
agg = hist.groupby("customer_id").agg(n_orders=("order_id", "count"), total_spent=("amount", "sum"),
                                      avg_order_value=("amount", "mean"), last_order=("order_date", "max"),
                                      n_items=("quantity", "sum"))
agg["days_since_last"] = (snapshot - agg["last_order"]).dt.days
f = f.join(agg.drop(columns="last_order"))
b = browsing.pivot_table(index="customer_id", columns="event", values="product_id", aggfunc="count", fill_value=0)
b.columns = [f"n_{c}" for c in b.columns]
f = f.join(b)
f["avg_rating"] = ratings.groupby("customer_id")["rating"].mean()
f["n_categories"] = hist.merge(products[["product_id", "category"]], on="product_id").groupby("customer_id")["category"].nunique()
f = f.fillna({"n_orders": 0, "total_spent": 0, "avg_order_value": 0, "n_items": 0, "days_since_last": 365,
              "n_view": 0, "n_add_to_cart": 0, "n_wishlist": 0, "n_categories": 0})
f["avg_rating"] = f["avg_rating"].fillna(f["avg_rating"].mean())
f["cart_rate"] = f["n_add_to_cart"] / (f["n_view"] + 1)

# --- encode categorical variables
f["gender_Male"] = (f["gender"] == "Male").astype(int)
f = pd.concat([f, pd.get_dummies(f["city_tier"], prefix="city", drop_first=True).astype(int)], axis=1)

# --- targets (come from the FUTURE period)
f["future_spend"] = future.groupby("customer_id")["amount"].sum().reindex(f.index).fillna(0)
f["will_purchase"] = (f["future_spend"] > 0).astype(int)

FEATURES = ["age", "annual_income", "gender_Male", "city_Tier2", "city_Tier3", "n_orders", "total_spent",
            "avg_order_value", "n_items", "days_since_last", "n_view", "n_add_to_cart", "n_wishlist",
            "avg_rating", "n_categories", "cart_rate"]
f.to_csv(f"{OUT}/customer_features.csv")
print(f"\nFinal customer-level dataset: {f.shape[0]} customers, {len(FEATURES)} features")
print(f"Customers who purchase in future period: {f.will_purchase.mean():.1%}")

# ----------------------------------------------------------------------
# 3. ANALYSE DATA
# ----------------------------------------------------------------------
banner("STEP 3: ANALYSE DATA")
print(f[["age", "annual_income", "n_orders", "total_spent", "avg_order_value", "future_spend"]].describe().round(1).to_string())
pm = hist.merge(products, on="product_id")
pm["month"] = pm["order_date"].dt.to_period("M").astype(str)

fig, ax = plt.subplots(2, 3, figsize=(17, 9))
fig.suptitle("E-Commerce Customer Analytics - Exploratory Data Analysis", fontsize=15, fontweight="bold")
pm.groupby("month")["amount"].sum().plot(ax=ax[0, 0], marker="o", color="#2a6fdb")
ax[0, 0].set_title("Monthly Sales Trend"); ax[0, 0].set_ylabel("Revenue (Rs.)"); ax[0, 0].tick_params(axis="x", rotation=45)
pm.groupby("category")["amount"].sum().sort_values().plot.barh(ax=ax[0, 1], color="#e07b39")
ax[0, 1].set_title("Revenue by Category")
pm["product_name"].value_counts().head(10).sort_values().plot.barh(ax=ax[0, 2], color="#3aa17e")
ax[0, 2].set_title("Top 10 Popular Products (orders)")
ax[1, 0].hist(f["total_spent"], bins=40, color="#8e5bd0", edgecolor="white")
ax[1, 0].set_title("Distribution of Customer Total Spend"); ax[1, 0].set_xlabel("Rs.")
ax[1, 1].scatter(f["annual_income"], f["total_spent"], s=8, alpha=0.4, color="#d04a4a")
ax[1, 1].set_title("Income vs Total Spend"); ax[1, 1].set_xlabel("Annual income"); ax[1, 1].set_ylabel("Total spend")
corr = f[FEATURES + ["future_spend"]].corr()
im = ax[1, 2].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax[1, 2].set_xticks(range(len(corr))); ax[1, 2].set_xticklabels(corr.columns, rotation=90, fontsize=6)
ax[1, 2].set_yticks(range(len(corr))); ax[1, 2].set_yticklabels(corr.columns, fontsize=6)
ax[1, 2].set_title("Correlation Heatmap"); plt.colorbar(im, ax=ax[1, 2], fraction=0.046)
plt.tight_layout(); plt.savefig(f"{OUT}/01_eda.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
f.groupby("city_tier")["total_spent"].mean().plot.bar(ax=ax[0], color="#2a6fdb"); ax[0].set_title("Avg Spend by City Tier")
f.groupby("gender")["total_spent"].mean().plot.bar(ax=ax[1], color="#e07b39"); ax[1].set_title("Avg Spend by Gender")
f.groupby(pd.cut(f.age, [17, 25, 35, 45, 55, 65]))["total_spent"].mean().plot.bar(ax=ax[2], color="#3aa17e"); ax[2].set_title("Avg Spend by Age Group")
plt.tight_layout(); plt.savefig(f"{OUT}/02_demographics.png", dpi=130); plt.close()
print("Saved: outputs/01_eda.png, outputs/02_demographics.png")

# ----------------------------------------------------------------------
# 4 + 5. BUILD & OPTIMISE MODELS
# ----------------------------------------------------------------------
X, y_reg, y_clf = f[FEATURES], f["future_spend"], f["will_purchase"]
Xtr, Xte, ytr_r, yte_r, ytr_c, yte_c = train_test_split(X, y_reg, y_clf, test_size=0.2, random_state=SEED, stratify=y_clf)
kf = KFold(5, shuffle=True, random_state=SEED)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)

# ---------- 4a. LINEAR REGRESSION : predict future spending ----------
banner("STEP 4a: LINEAR REGRESSION - Predict Future Spending")
lin = Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]).fit(Xtr, ytr_r)
p = lin.predict(Xte)
print(f"Baseline Linear Reg : R2={r2_score(yte_r, p):.3f}  RMSE={np.sqrt(mean_squared_error(yte_r, p)):,.0f}  MAE={mean_absolute_error(yte_r, p):,.0f}")
print(f"5-fold CV R2 (baseline): {cross_val_score(lin, Xtr, ytr_r, cv=kf, scoring='r2').mean():.3f}")
gs_r = GridSearchCV(Pipeline([("sc", StandardScaler()), ("m", Ridge())]), {"m__alpha": [0.01, 0.1, 1, 10, 100, 500]},
                    cv=kf, scoring="r2").fit(Xtr, ytr_r)
best_reg = gs_r.best_estimator_
p2 = best_reg.predict(Xte)
print(f"Optimised (Ridge, alpha={gs_r.best_params_['m__alpha']}) : R2={r2_score(yte_r, p2):.3f}  RMSE={np.sqrt(mean_squared_error(yte_r, p2)):,.0f}  CV R2={gs_r.best_score_:.3f}")
reg_metrics = dict(R2=r2_score(yte_r, p2), RMSE=np.sqrt(mean_squared_error(yte_r, p2)), MAE=mean_absolute_error(yte_r, p2), CV_R2=gs_r.best_score_)
coef = pd.Series(best_reg.named_steps["m"].coef_, index=FEATURES).sort_values(key=abs, ascending=False)
print("Top drivers of future spend (standardised coefficients):\n", coef.head(5).round(0).to_string())

# ---------- 4b. LOGISTIC REGRESSION : purchase probability ----------
banner("STEP 4b: LOGISTIC REGRESSION - Will the customer purchase?")
log = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))]).fit(Xtr, ytr_c)
pr = log.predict_proba(Xte)[:, 1]
print(f"Majority-class baseline accuracy: {max(yte_c.mean(), 1-yte_c.mean()):.3f} (model must beat this)")
print(f"Baseline Logistic : Acc={accuracy_score(yte_c, pr > .5):.3f}  AUC={roc_auc_score(yte_c, pr):.3f}")
gs_c = GridSearchCV(Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
                    {"m__C": [0.01, 0.1, 1, 10, 100], "m__penalty": ["l2"]}, cv=skf, scoring="roc_auc").fit(Xtr, ytr_c)
best_clf = gs_c.best_estimator_
pr2 = best_clf.predict_proba(Xte)[:, 1]
pred = (pr2 > 0.5).astype(int)
clf_metrics = dict(Accuracy=accuracy_score(yte_c, pred), Precision=precision_score(yte_c, pred), Recall=recall_score(yte_c, pred),
                   F1=f1_score(yte_c, pred), AUC=roc_auc_score(yte_c, pr2), CV_AUC=gs_c.best_score_)
print(f"Optimised (C={gs_c.best_params_['m__C']}): " + "  ".join(f"{k}={v:.3f}" for k, v in clf_metrics.items()))
print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(yte_c, pred))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].scatter(yte_r, p2, s=10, alpha=.5, color="#2a6fdb"); lim = [0, max(yte_r.max(), p2.max())]
ax[0].plot(lim, lim, "r--"); ax[0].set_title(f"Linear/Ridge: Actual vs Predicted (R2={reg_metrics['R2']:.2f})")
ax[0].set_xlabel("Actual future spend"); ax[0].set_ylabel("Predicted")
fpr, tpr, _ = roc_curve(yte_c, pr2)
ax[1].plot(fpr, tpr, color="#e07b39", label=f"AUC={clf_metrics['AUC']:.3f}"); ax[1].plot([0, 1], [0, 1], "k--")
ax[1].set_title("Logistic Regression ROC Curve"); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].legend()
cm = confusion_matrix(yte_c, pred); ax[2].imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm): ax[2].text(j, i, v, ha="center", va="center", fontsize=14)
ax[2].set_xticks([0, 1]); ax[2].set_yticks([0, 1]); ax[2].set_xlabel("Predicted"); ax[2].set_ylabel("Actual"); ax[2].set_title("Confusion Matrix")
plt.tight_layout(); plt.savefig(f"{OUT}/03_regression_models.png", dpi=130); plt.close()

# ---------- 4c. KNN : product recommendation ----------
banner("STEP 4c: KNN - Recommend Similar Products (item-based collaborative filtering)")
pid_index = {pid: i for i, pid in enumerate(products.product_id)}
cid_index = {cid: i for i, cid in enumerate(f.index)}
n_items, n_users = len(products), len(f)


def build_matrix(purchase_df, rating_df, exclude=None):
    """User x Item matrix: explicit rating if given, else 3 (implicit purchase). 0 = no interaction."""
    M = np.zeros((n_users, n_items))
    rmap = {(r.customer_id, r.product_id): r.rating for r in rating_df.itertuples()}
    for r in purchase_df[["customer_id", "product_id"]].drop_duplicates().itertuples():
        if exclude and (r.customer_id, r.product_id) in exclude:
            continue
        M[cid_index[r.customer_id], pid_index[r.product_id]] = rmap.get((r.customer_id, r.product_id), 3)
    return M


def fit_knn(M, k):
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(M.T)   # items as points
    dist, idx = nn.kneighbors(M.T)
    return dist[:, 1:], idx[:, 1:]


def recommend(user_row, dist, idx, top_n=5):
    scores = np.zeros(n_items)
    for i in np.where(user_row > 0)[0]:
        scores[idx[i]] += (1 - dist[i]) * user_row[i]
    scores[user_row > 0] = -1                                  # do not recommend already-bought items
    return np.argsort(-scores)[:top_n]


# hold out ONE purchased product per customer (with >=3 distinct products) and check if we can retrieve it
full_M = build_matrix(hist, ratings)
held = {}
for u in range(n_users):
    items = np.where(full_M[u] > 0)[0]
    if len(items) >= 3:
        held[u] = rng.choice(items)
excl = {(f.index[u], products.product_id[i]) for u, i in held.items()}
train_M = build_matrix(hist, ratings, exclude=excl)


def hit_rate(k, top_n=5):
    d, ix = fit_knn(train_M, k)
    return np.mean([held[u] in recommend(train_M[u], d, ix, top_n) for u in held])


pop = np.argsort(-(train_M > 0).sum(0))
base_hr = np.mean([held[u] in [i for i in pop if train_M[u, i] == 0][:5] for u in held])
res = {k: hit_rate(k) for k in [3, 5, 10, 15, 20, 30, 40]}
best_k = max(res, key=res.get)
print(f"Evaluated on {len(held)} customers (hit-rate@5 = held-out item appears in top-5 recommendations)")
print(f"Popularity baseline hit-rate@5 : {base_hr:.3f}")
for k, v in res.items(): print(f"  KNN k={k:<3d} hit-rate@5 = {v:.3f}" + ("   <-- best" if k == best_k else ""))
print(f"Optimised KNN recommender (k={best_k}) improves over baseline by {(res[best_k]-base_hr)*100:.1f} percentage points")
knn_metrics = dict(best_k=best_k, hit_rate_at_5=res[best_k], baseline_hit_rate=base_hr)

plt.figure(figsize=(6, 4)); plt.plot(list(res), list(res.values()), "o-", color="#2a6fdb")
plt.axhline(base_hr, color="r", ls="--", label="Popularity baseline"); plt.xlabel("k (neighbours)"); plt.ylabel("Hit-rate@5")
plt.title("KNN Recommender: Tuning k"); plt.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/04_knn_tuning.png", dpi=130); plt.close()

dist_f, idx_f = fit_knn(full_M, best_k)                       # final model on all data
recs = {f.index[u]: [products.product_name[i] for i in recommend(full_M[u], dist_f, idx_f)] for u in range(n_users)}

# ---------- 4d. K-MEANS : customer segmentation ----------
banner("STEP 4d: K-MEANS - Customer Segmentation")
SEG_FEATURES = ["total_spent", "n_orders", "avg_order_value", "days_since_last", "n_view"]
Z = StandardScaler().fit_transform(f[SEG_FEATURES])
inertia, sil = {}, {}
for k in range(2, 8):
    km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
    inertia[k], sil[k] = km.inertia_, silhouette_score(Z, km.labels_)
print("k : inertia / silhouette")
for k in inertia: print(f"{k} : {inertia[k]:9.0f} / {sil[k]:.3f}")
km = KMeans(3, n_init=20, random_state=SEED).fit(Z)          # 3 segments as required
f["cluster"] = km.labels_
order = f.groupby("cluster")["total_spent"].mean().sort_values(ascending=False).index
label_map = dict(zip(order, ["Premium", "Regular", "Occasional"]))
f["segment"] = f["cluster"].map(label_map)
seg = f.groupby("segment")[["total_spent", "n_orders", "avg_order_value", "days_since_last", "future_spend"]].mean().round(0)
seg["customers"] = f["segment"].value_counts()
print("\nSegment profile (averages):\n", seg.loc[["Premium", "Regular", "Occasional"]].to_string())

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].plot(list(inertia), list(inertia.values()), "o-"); ax[0].set_title("Elbow Method"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia")
ax[1].plot(list(sil), list(sil.values()), "s-", color="g"); ax[1].set_title("Silhouette Score"); ax[1].set_xlabel("k")
cols = {"Premium": "#d4a017", "Regular": "#2a6fdb", "Occasional": "#999999"}
for s, c in cols.items():
    d = f[f.segment == s]; ax[2].scatter(d["n_orders"], d["total_spent"], s=10, alpha=.5, color=c, label=s)
ax[2].set_xlabel("Number of orders"); ax[2].set_ylabel("Total spend"); ax[2].set_title("Customer Segments"); ax[2].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/05_kmeans_segments.png", dpi=130); plt.close()

# ----------------------------------------------------------------------
# 6. DISPLAY RESULTS / FINAL OUTPUT
# ----------------------------------------------------------------------
banner("STEP 6: FINAL OUTPUT")
final = pd.DataFrame({
    "customer_id": f.index,
    "predicted_future_spend": np.maximum(best_reg.predict(X), 0).round(2),
    "purchase_probability": best_clf.predict_proba(X)[:, 1].round(3),
    "segment": f["segment"].values,
})
final["top5_recommendations"] = final["customer_id"].map(lambda c: " | ".join(recs[c]))
final.to_csv(f"{OUT}/final_customer_results.csv", index=False)

pd.set_option("display.width", 200, "display.max_colwidth", 80)
print("Sample of final output (first 8 customers):\n")
print(final.head(8).to_string(index=False))

summary = pd.DataFrame({
    "Model": ["Linear/Ridge Regression", "Logistic Regression", "KNN Recommender", "K-Means"],
    "Purpose": ["Predict future spend", "Predict purchase likelihood", "Recommend similar products", "Segment customers"],
    "Key result": [f"R2={reg_metrics['R2']:.2f}, RMSE={reg_metrics['RMSE']:,.0f}",
                   f"Acc={clf_metrics['Accuracy']:.2f}, AUC={clf_metrics['AUC']:.2f}",
                   f"Hit-rate@5={knn_metrics['hit_rate_at_5']:.2f} (baseline {knn_metrics['baseline_hit_rate']:.2f})",
                   f"3 segments, silhouette={sil[3]:.2f}"]})
print("\nMODEL SUMMARY\n", summary.to_string(index=False))
summary.to_csv(f"{OUT}/model_summary.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
f["segment"].value_counts().reindex(["Premium", "Regular", "Occasional"]).plot.bar(ax=ax[0], color=list(cols.values())); ax[0].set_title("Customers per Segment")
ax[1].hist(final["purchase_probability"], bins=25, color="#e07b39", edgecolor="white"); ax[1].set_title("Purchase Probability Distribution")
final.groupby("segment")["predicted_future_spend"].mean().reindex(["Premium", "Regular", "Occasional"]).plot.bar(ax=ax[2], color=list(cols.values()))
ax[2].set_title("Avg Predicted Future Spend by Segment")
plt.tight_layout(); plt.savefig(f"{OUT}/06_final_dashboard.png", dpi=130); plt.close()
print("\nAll outputs saved in:", OUT)
