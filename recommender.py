
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import pandas as pd
import tensorflow as tf
import tensorflow_recommenders as tfrs
from math import radians, sin, cos, sqrt, atan2

# DataFrames filled from main.py
users = None
preferences = None
interactions = None
services = None

model = None
model_ready = False


class RankingModel(tf.keras.Model):
    def __init__(self, user_model, item_model, rating_model):
        super().__init__()
        self.user_model = user_model
        self.item_model = item_model
        self.rating_model = rating_model

    def call(self, features):
        user_emb = self.user_model(features["user_id"])
        item_emb = self.item_model(features["item_id"])
        return self.rating_model([user_emb, item_emb])


class TFRSRanking(tfrs.models.Model):
    def __init__(self, ranking_model):
        super().__init__()
        self.ranking_model = ranking_model
        self.task = tfrs.tasks.Ranking(
            loss=tf.keras.losses.MeanSquaredError(),
            metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")]
        )

    def compute_loss(self, features, training=False):
        preds = self.ranking_model({
            "user_id": features["user_id"],
            "item_id": features["item_id"]
        })
        return self.task(labels=features["interaction"], predictions=preds)
def build_model():
    global model, model_ready

    import tensorflow as tf
    import tensorflow_recommenders as tfrs
    import json

    # vocab
    with open("user_vocab.json") as f:
        user_vocab = json.load(f)

    with open("item_vocab.json") as f:
        item_vocab = json.load(f)

    EMB_DIM = 64

    user_model = tf.keras.Sequential([
        tf.keras.layers.StringLookup(vocabulary=user_vocab, mask_token=None),
        tf.keras.layers.Embedding(len(user_vocab) + 1, EMB_DIM)
    ])

    item_model = tf.keras.Sequential([
        tf.keras.layers.StringLookup(vocabulary=item_vocab, mask_token=None),
        tf.keras.layers.Embedding(len(item_vocab) + 1, EMB_DIM)
    ])

    rating_model = tf.keras.Sequential([
        tf.keras.layers.Concatenate(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1)
    ])

    # 🔥 نفس الكولاب
    class RankingModel(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.user_model = user_model
            self.item_model = item_model
            self.rating_model = rating_model

        def call(self, features):
            u = self.user_model(features["user_id"])
            i = self.item_model(features["item_id"])
            return self.rating_model([u, i])

    class TFRSRanking(tfrs.models.Model):
        def __init__(self, ranking_model):
            super().__init__()
            self.ranking_model = ranking_model
            self.task = tfrs.tasks.Ranking(
                loss=tf.keras.losses.MeanSquaredError()
            )

        def compute_loss(self, features, training=False):
            preds = self.ranking_model({
                "user_id": features["user_id"],
                "item_id": features["item_id"]
            })
            return self.task(labels=features["interaction"], predictions=preds)

    ranking = RankingModel()
    model = TFRSRanking(ranking)

    # build
    dummy_batch = {
        "user_id": tf.constant(["1"]),
        "item_id": tf.constant(["1"]),
        "interaction": tf.constant([1.0])
    }

    _ = model.compute_loss(dummy_batch, training=False)

    # 🔥 تحميل الويتس (بدون error)
    model.load_weights("ckpt.weights.h5")

    model_ready = True
    print("🔥 Model loaded correctly (same as Colab)")
    print(len(item_vocab))
    print(item_vocab[:10])
    print(services[services["service_id"] == "322"])
    print(services.head())
    print(len(interactions["service_id"].unique()))

def predict_score(user_id, item_id):
    global model, model_ready

    # 🔥 أهم سطر
    if not model_ready:
        build_model()

    score = model.ranking_model({
        "user_id": tf.constant([str(user_id)]),
        "item_id": tf.constant([str(item_id)])
    })

    return float(score.numpy()[0][0])

def get_user_profile(user_id):
    user_id = int(user_id)

    user_row = users[users["user_id"].astype(int) == user_id]
    pref_row = preferences[preferences["user_id"].astype(int) == user_id]

    if len(user_row) == 0:
        return None

    has_preferences = len(pref_row) > 0
    has_history = len(interactions[interactions["user_id"].astype(int) == user_id]) > 0

    profile = {
        "user_id": user_id,
        "has_history": has_history,
        "has_preferences": has_preferences
    }

    if not has_preferences:
        profile.update({
            "distance_preference": "flexible",
            "food_preference": "unknown",
            "preferred_event_types": "unknown",
            "preferred_places": "unknown",
            "accommodation_type": "unknown",
            "budget_preference": "medium"
        })
    else:
        pref = pref_row.iloc[0]
        profile.update({
            "distance_preference": str(pref.get("distance_preference", "flexible")).lower().strip(),
            "food_preference": str(pref.get("food_preference", "unknown")).lower().strip(),
            "preferred_event_types": str(pref.get("preferred_event_types", "unknown")).lower().strip(),
            "preferred_places": str(pref.get("preferred_places", "unknown")).lower().strip(),
            "accommodation_type": str(pref.get("accommodation_type", "unknown")).lower().strip(),
            "budget_preference": str(pref.get("budget_preference", "medium")).lower().strip()
        })

    return profile

def merge_popularity(recs):
    service_popularity = get_service_popularity()
    recs["service_id"] = recs["service_id"].astype(str)
    recs = recs.merge(service_popularity, on="service_id", how="left")
    recs["popularity"] = recs["popularity"].fillna(0)
    return recs


def normalize_features(recs):
    recs["distance_norm"] = recs["distance_km"] / recs["distance_km"].max() if recs["distance_km"].max() > 0 else 0
    recs["rating_norm"] = recs["rating"] / recs["rating"].max() if recs["rating"].max() > 0 else 0
    recs["popularity_norm"] = recs["popularity"] / recs["popularity"].max() if recs["popularity"].max() > 0 else 0

    if "predicted_score" in recs.columns:
        recs["predicted_norm"] = (
            recs["predicted_score"] - recs["predicted_score"].min()
        ) / (
            recs["predicted_score"].max() - recs["predicted_score"].min() + 1e-8
        )
    return recs


def apply_distance_filter(profile, recs, max_distance_km):
    if profile["distance_preference"] == "nearby":
        filtered = recs[recs["distance_km"] <= max_distance_km]
        if len(filtered) > 10:
            return filtered

    elif profile["distance_preference"] == "moderate":
        filtered = recs[recs["distance_km"] <= max_distance_km * 1.5]
        if len(filtered) > 10:
            return filtered

    return recs
def score_services(user_id, df):
    df = df.copy()
    df["service_id"] = df["service_id"].astype(str)
    df["predicted_score"] = df["service_id"].apply(lambda x: predict_score(user_id, x))
    return df


def add_distance(user_id, df):
    df = df.copy()

    user = users[users["user_id"].astype(int) == int(user_id)]
    if len(user) == 0:
        df["distance_km"] = 9999.0
        return df

    user = user.iloc[0]
    user_lat = float(user["latitude"])
    user_lon = float(user["longitude"])

    def haversine(lat1, lon1, lat2, lon2):
        R = 6371.0
        dlat = radians(lat2 - lat1)
        dlon = radians(lon2 - lon1)
        a = (
            sin(dlat / 2) ** 2
            + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
        )
        c = 2 * atan2(sqrt(a), sqrt(1 - a))
        return R * c

    distances = []
    for _, row in df.iterrows():
        try:
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            distances.append(haversine(user_lat, user_lon, lat, lon))
        except Exception:
            distances.append(9999.0)

    df["distance_km"] = distances
    return df


def get_service_popularity():
    pop = interactions.copy()
    pop["service_id"] = pop["service_id"].astype(str)
    pop = pop.groupby("service_id").size().reset_index(name="popularity")
    return pop


def add_preference_match_features(profile, recs):
    recs = recs.copy()

    def normalize_token(token):
        token = str(token).lower().strip()
        mapping = {
            "arabic": "saudi",
            "restaurants": "restaurant",
            "restaurant": "restaurant",
            "cafes": "cafe",
            "cafe": "cafe",
            "stadiums": "stadium",
            "stadium": "stadium",
            "football matches": "sports",
            "football match": "sports",
            "sports events": "sports",
            "cultural events": "cultural",
            "cultural event": "cultural",
        }
        return mapping.get(token, token)

    food_pref = str(profile.get("food_preference", "unknown")).lower().strip()
    food_tokens = [
        normalize_token(x)
        for x in food_pref.split(";")
        if x.strip() and x.strip() != "unknown"
    ]

    recs["food_match"] = recs.apply(
        lambda row: 1.0 if food_tokens and any(
            token in str(row.get("cuisine_type", "")).lower()
            for token in food_tokens
        )
        else 0.5 if food_tokens and any(
            token in str(row.get("tags", "")).lower()
            for token in food_tokens
        )
        else 0.0,
        axis=1
    )

    budget_pref = str(profile.get("budget_preference", "unknown")).lower().strip()
    recs["budget_match"] = recs["price_range"].fillna("").astype(str).str.lower().apply(
        lambda x: 1 if budget_pref not in ["", "unknown", "nan"] and budget_pref in x else 0
    )

    event_pref = str(profile.get("preferred_event_types", "unknown")).lower().strip()
    event_tokens = [
        normalize_token(x)
        for x in event_pref.split(";")
        if x.strip() and x.strip() != "unknown"
    ]

    if "event_type" in recs.columns:
        recs["event_match"] = recs["event_type"].fillna("").astype(str).str.lower().apply(
            lambda x: 1 if event_tokens and any(
                token in x or (token == "cultural" and x in ["festival", "exhibition"])
                for token in event_tokens
            ) else 0
        )
    else:
        recs["event_match"] = 0

    place_pref = str(profile.get("preferred_places", "unknown")).lower().strip()
    place_tokens = [
        normalize_token(x)
        for x in place_pref.split(";")
        if x.strip() and x.strip() != "unknown"
    ]

    recs["place_match"] = recs.apply(
        lambda row: 1 if place_tokens and any(
            token in str(row.get("tags", "")).lower()
            or token in str(row.get("service_category", "")).lower()
            for token in place_tokens
        ) else 0,
        axis=1
    )

    if "family_friendly" in recs.columns:
        recs["family_match"] = recs["family_friendly"].apply(
            lambda x: 1 if str(x).lower() == "yes" else 0
        )
    else:
        recs["family_match"] = 0

    return recs


def get_dynamic_weights(profile):
    w_pred = 0.70
    w_rating = 0.20
    w_pop = 0.10

    dist_pref = profile.get("distance_preference", "flexible")

    if dist_pref == "nearby":
        w_dist = 0.08
    elif dist_pref == "moderate":
        w_dist = 0.04
    else:
        w_dist = 0.01

    return w_pred, w_rating, w_pop, w_dist

def add_context_and_rerank(profile, recs, max_distance_km=10):
    recs = add_distance(profile["user_id"], recs)

    if len(recs) == 0:
        return recs

    # 🔥 بدل التكرار
    recs = apply_distance_filter(profile, recs, max_distance_km)

    recs = merge_popularity(recs)
    recs = add_preference_match_features(profile, recs)
    recs = normalize_features(recs)

    w_pred, w_rating, w_pop, w_dist = get_dynamic_weights(profile)

    recs["final_score"] = (
        w_pred * recs["predicted_norm"] +
        w_rating * recs["rating_norm"] +
        w_pop * recs["popularity_norm"] -
        w_dist * recs["distance_norm"] +
        0.10 * recs["food_match"] +
        0.05 * recs["budget_match"] +
        0.05 * recs["event_match"] +
        0.05 * recs["place_match"] +
        0.03 * recs["family_match"]
    )

    return recs.sort_values("final_score", ascending=False)
def recommend(user_id):
    print("TEST SCORE:", predict_score(user_id, "322"))
    
    print("INTERACTIONS COUNT:",
          len(interactions["service_id"].astype(str).unique()))

    print("SERVICES COUNT:", len(services))

    profile = get_user_profile(user_id)

    if profile is None:
        recs = popular_baseline(k=50, max_distance_km=None, user_id=None)
        recs = recs.sort_values("baseline_score", ascending=False)

        return {
            "for_you": clean_records(recs.head(15)),
            "all": clean_records(recs)
        }

    has_preferences = profile.get("has_preferences", False)
    has_history = profile.get("has_history", False)

    # 🔥 الحالة الأساسية (Hybrid)
    if has_preferences and has_history:

        # ✅ 1. نفس الكولاب: فقط items اللي في interactions
        valid_items = interactions["service_id"].astype(str).unique()

        filtered_services = services[
            services["service_id"].astype(str).isin(valid_items)
        ].copy()

        # ✅ 2. حساب predicted_score
        recs = score_services(user_id, filtered_services)

        # 🔥🔥 أهم خطوة (كانت ناقصة عندك)
        # نفس سلوك الكولاب قبل أي معالجة
        recs = recs.sort_values("predicted_score", ascending=False)

        # ✅ 3. hybrid reranking
        recs = add_context_and_rerank(profile, recs, max_distance_km=10)

        # ✅ 4. الترتيب النهائي
        recs = recs.sort_values("final_score", ascending=False)

        # 🔥 For You (متنوع)
        hotels = recs[recs["service_category"] == "hotel"].head(5)
        restaurants = recs[recs["service_category"] == "restaurant"].head(5)
        events = recs[recs["service_category"] == "event"].head(5)

        balanced = pd.concat([hotels, restaurants, events])
        balanced = balanced.sort_values("final_score", ascending=False)

        return {
            "for_you": clean_records(balanced[[
                "service_id", "service_name", "service_category",
                "predicted_score", "predicted_norm", "final_score",
                "rating", "city", "price_range"
            ]]),

            "all": clean_records(recs[[
                "service_id", "service_name", "service_category",
                "predicted_score", "predicted_norm", "final_score",
                "rating", "city", "price_range"
            ]])
        }

    # 🟡 preferences only
    elif has_preferences and not has_history:
        recs = recommend_preferences_only(profile, max_distance_km=10)
        recs = recs.sort_values("final_score", ascending=False)

        return {
            "for_you": clean_records(recs.head(15)),
            "all": clean_records(recs)
        }

    # 🔵 interactions only
    elif not has_preferences and has_history:
        recs = recommend_interactions_only(profile)
        recs = recs.sort_values("final_score", ascending=False)

        return {
            "for_you": clean_records(recs.head(15)),
            "all": clean_records(recs)
        }

    # ⚪ cold start
    else:
        recs = popular_baseline(k=50, max_distance_km=10, user_id=user_id)
        recs = recs.sort_values("baseline_score", ascending=False)

        return {
            "for_you": clean_records(recs.head(15)),
            "all": clean_records(recs)
        }
def popular_baseline(k=50, max_distance_km=None, user_id=None):
    recs = services.copy()
    recs["service_id"] = recs["service_id"].astype(str)

    service_popularity = get_service_popularity()
    recs = recs.merge(service_popularity, on="service_id", how="left")
    recs["popularity"] = recs["popularity"].fillna(0)

    recs["rating_norm"] = recs["rating"] / recs["rating"].max() if recs["rating"].max() > 0 else 0
    recs["popularity_norm"] = recs["popularity"] / recs["popularity"].max() if recs["popularity"].max() > 0 else 0

    recs["baseline_score"] = 0.6 * recs["rating_norm"] + 0.4 * recs["popularity_norm"]

    if user_id is not None:
        recs = add_distance(user_id, recs)
        if max_distance_km is not None:
            filtered = recs[recs["distance_km"] <= max_distance_km].copy()
            if len(filtered) > 10:
                recs = filtered

    return recs.sort_values("baseline_score", ascending=False).head(k)


def recommend_preferences_only(profile, max_distance_km=10):
    recs = services.copy()
    recs = add_distance(profile["user_id"], recs)

    if len(recs) == 0:
        return recs

    recs = apply_distance_filter(profile, recs, max_distance_km)
    recs = merge_popularity(recs)
    recs = add_preference_match_features(profile, recs)
    recs = normalize_features(recs)

    dist_pref = profile.get("distance_preference", "flexible")
    w_dist = 0.08 if dist_pref == "nearby" else 0.04 if dist_pref == "moderate" else 0.01

    recs["final_score"] = (
        0.35 * recs["rating_norm"] +
        0.20 * recs["popularity_norm"] -
        w_dist * recs["distance_norm"] +
        0.20 * recs["food_match"] +
        0.10 * recs["budget_match"] +
        0.05 * recs["event_match"] +
        0.07 * recs["place_match"] +
        0.03 * recs["family_match"]
    )

    return recs.sort_values("final_score", ascending=False)
def recommend_interactions_only(profile):
    recs = score_services(profile["user_id"], services)
    recs = merge_popularity(recs)
    recs = normalize_features(recs)

    recs["final_score"] = (
        0.75 * recs["predicted_norm"] +
        0.15 * recs["rating_norm"] +
        0.10 * recs["popularity_norm"]
    )

    return recs.sort_values("final_score", ascending=False)

def clean_records(df):
    df = df.copy()
    df = df.replace({float("inf"): None, float("-inf"): None})
    df = df.where(pd.notnull(df), None)
    return df.to_dict(orient="records")


# import os
# os.environ["TF_USE_LEGACY_KERAS"] = "1"
# os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# import pandas as pd
# import tensorflow as tf
# import tensorflow_recommenders as tfrs

# # هذه المتغيرات سيتم تعبئتها من main.py
# users = None
# preferences = None
# interactions = None
# services = None

# # مودل عالمي
# model = None
# model_ready = False


# # --------------------------------
# # Model classes
# # --------------------------------
# class RankingModel(tf.keras.Model):
#     def __init__(self, user_model, item_model, rating_model):
#         super().__init__()
#         self.user_model = user_model
#         self.item_model = item_model
#         self.rating_model = rating_model

#     def call(self, features):
#         user_emb = self.user_model(features["user_id"])
#         item_emb = self.item_model(features["item_id"])
#         return self.rating_model([user_emb, item_emb])


# class TFRSRanking(tfrs.models.Model):
#     def __init__(self, ranking_model):
#         super().__init__()
#         self.ranking_model = ranking_model
#         self.task = tfrs.tasks.Ranking(
#             loss=tf.keras.losses.MeanSquaredError(),
#             metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")]
#         )

#     def compute_loss(self, features, training=False):
#         preds = self.ranking_model({
#             "user_id": features["user_id"],
#             "item_id": features["item_id"]
#         })
#         return self.task(labels=features["interaction"], predictions=preds)


# # --------------------------------
# # Build + load model
# # --------------------------------
# def build_model():
#     global model, model_ready

#     if interactions is None or services is None:
#         raise ValueError("Data must be loaded before building the model.")

#     # استخدمي نفس داتا Supabase
#     ft_df = interactions.copy()

#     event_weight = {
#         "viewed": 1.0,
#         "clicked": 2.0,
#         "visited": 2.5,
#         "bookmarked": 3.0,
#         "reviewed": 5.0
#     }

#     ft_df["interaction"] = ft_df["interaction_type"].map(event_weight).astype("float32")
#     ft_df["user_id"] = ft_df["user_id"].astype(str)
#     ft_df["item_id"] = ft_df["service_id"].astype(str)

#     # vocab من الداتا الحالية
#     import json

#     with open("user_vocab.json") as f:
#       user_vocab = json.load(f)

#     with open("item_vocab.json") as f:
#       item_vocab = json.load(f)

#     print("🔥 API users:", len(user_vocab))
#     print("🔥 API items:", len(item_vocab))

#     EMB_DIM = 64

#     # 🔥 دعم المستخدمين/العناصر الجدد (OOV)
#     user_lookup = tf.keras.layers.StringLookup(
#         vocabulary=user_vocab, mask_token=None, oov_token="[UNK]", name="user_lookup"
#     )
#     item_lookup = tf.keras.layers.StringLookup(
#         vocabulary=item_vocab, mask_token=None, oov_token="[UNK]", name="item_lookup"
#     )

#     user_embedding = tf.keras.layers.Embedding(
#         user_lookup.vocabulary_size(), EMB_DIM, name="user_embedding"
#     )
#     item_embedding = tf.keras.layers.Embedding(
#         item_lookup.vocabulary_size(), EMB_DIM, name="item_embedding"
#     )

#     user_model = tf.keras.Sequential([user_lookup, user_embedding], name="user_model")
#     item_model = tf.keras.Sequential([item_lookup, item_embedding], name="item_model")

#     rating_model = tf.keras.Sequential([
#         tf.keras.layers.Concatenate(),
#         tf.keras.layers.Dense(128, activation="relu", name="dense_128"),
#         tf.keras.layers.Dense(64, activation="relu", name="dense_64"),
#         tf.keras.layers.Dense(1, name="score")
#     ], name="rating_model")

#     ranking = RankingModel(user_model, item_model, rating_model)
#     model = TFRSRanking(ranking)

#     # build once
#     sample_ds = tf.data.Dataset.from_tensor_slices({
#         "user_id": ft_df["user_id"].values[:1],
#         "item_id": ft_df["item_id"].values[:1],
#         "interaction": [1.0],
#     }).batch(1)

#     for batch in sample_ds.take(1):
#         _ = model.compute_loss(batch, training=False)

#     # ❗ جرّبي تحميل الويتس، وإذا ما طابقت تجاهليه بدون ما يطيح
#     try:
#         model.load_weights("interaction_model_v3_best.weights.h5")
#         print("✅ Weights loaded successfully")
#     except Exception as e:
#         print("⚠️ Could not load weights, using fresh model:", e)

#     model_ready = True
# # --------------------------------
# # User Profile
# # --------------------------------
# def get_user_profile(user_id):
#     user_row = users[users["user_id"] == user_id]
#     pref_row = preferences[preferences["user_id"] == user_id]

#     if len(user_row) == 0:
#         return None

#     user_row = user_row.iloc[0]
#     has_preferences = len(pref_row) > 0
#     has_history = len(interactions[interactions["user_id"] == user_id]) > 0

#     profile = {
#         "user_id": user_id,
#         "has_history": has_history,
#         "has_preferences": has_preferences
#     }

#     if not has_preferences:
#         profile.update({
#             "distance_preference": "flexible",
#             "food_preference": "unknown",
#             "preferred_event_types": "unknown",
#             "preferred_places": "unknown",
#             "accommodation_type": "unknown",
#             "budget_preference": "medium"
#         })
#     else:
#         pref_row = pref_row.iloc[0]
#         profile.update({
#             "distance_preference": str(pref_row.get("distance_preference", "flexible")).lower().strip(),
#             "food_preference": str(pref_row.get("food_preference", "unknown")).lower().strip(),
#             "preferred_event_types": str(pref_row.get("preferred_event_types", "unknown")).lower().strip(),
#             "preferred_places": str(pref_row.get("preferred_places", "unknown")).lower().strip(),
#             "accommodation_type": str(pref_row.get("accommodation_type", "unknown")).lower().strip(),
#             "budget_preference": str(pref_row.get("budget_preference", "medium")).lower().strip()
#         })

#     return profile

# # --------------------------------
# # Real TensorFlow score
# # --------------------------------
# def predict_score(user_id, service_id):
#     if not model_ready:
#         build_model()

#     score = model.ranking_model({
#         "user_id": tf.constant([str(user_id)]),
#         "item_id": tf.constant([str(service_id)])
#     })
#     return float(score.numpy()[0][0])

# def has_user_history(user_id):
#     return len(interactions[interactions["user_id"] == user_id]) > 0


# def popular_baseline(k=10, max_distance_km=None, user_id=None):
#     recs = services.copy()

#     service_popularity = get_service_popularity()
#     recs = recs.merge(service_popularity, on="service_id", how="left")
#     recs["popularity"] = recs["popularity"].fillna(0)

#     if recs["rating"].max() > 0:
#         recs["rating_norm"] = recs["rating"] / recs["rating"].max()
#     else:
#         recs["rating_norm"] = 0

#     if recs["popularity"].max() > 0:
#         recs["popularity_norm"] = recs["popularity"] / recs["popularity"].max()
#     else:
#         recs["popularity_norm"] = 0

#     recs["baseline_score"] = 0.6 * recs["rating_norm"] + 0.4 * recs["popularity_norm"]

#     if user_id is not None:
#         recs = add_distance(user_id, recs)
#         if max_distance_km is not None:
#             filtered = recs[recs["distance_km"] <= max_distance_km].copy()
#             if len(filtered) > 0:
#                 recs = filtered

#     return recs.sort_values("baseline_score", ascending=False).head(k)

# # --------------------------------
# # Score services
# # --------------------------------
# def score_services(user_id, df):
#     df = df.copy()
#     df["predicted_score"] = df["service_id"].apply(
#         lambda x: predict_score(user_id, x)
#     )
#     return df

# from math import radians, sin, cos, sqrt, atan2


# def add_distance(user_id, df):
#     df = df.copy()

#     user = users[users["user_id"] == user_id]
#     if len(user) == 0:
#         df["distance_km"] = 9999.0
#         return df

#     user = user.iloc[0]
#     user_lat = float(user["latitude"])
#     user_lon = float(user["longitude"])

#     def haversine(lat1, lon1, lat2, lon2):
#         R = 6371.0
#         dlat = radians(lat2 - lat1)
#         dlon = radians(lon2 - lon1)
#         a = (
#             sin(dlat / 2) ** 2
#             + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
#         )
#         c = 2 * atan2(sqrt(a), sqrt(1 - a))
#         return R * c

#     distances = []
#     for _, row in df.iterrows():
#         lat = float(row["latitude"])
#         lon = float(row["longitude"])
#         distances.append(haversine(user_lat, user_lon, lat, lon))

#     df["distance_km"] = distances
#     return df


# def get_service_popularity():
#     pop = interactions.groupby("service_id").size().reset_index(name="popularity")
#     pop["service_id"] = pop["service_id"].astype(str)
#     return pop


# def add_preference_match_features(profile, recs):
#     recs = recs.copy()

#     def normalize_token(token):
#         token = str(token).lower().strip()
#         mapping = {
#             "arabic": "saudi",
#             "restaurants": "restaurant",
#             "restaurant": "restaurant",
#             "cafes": "cafe",
#             "cafe": "cafe",
#             "stadiums": "stadium",
#             "stadium": "stadium",
#             "football matches": "sports",
#             "football match": "sports",
#             "sports events": "sports",
#             "cultural events": "cultural",
#             "cultural event": "cultural",
#         }
#         return mapping.get(token, token)

#     # food
#     food_pref = str(profile.get("food_preference", "unknown")).lower().strip()
#     food_tokens = [normalize_token(x) for x in food_pref.split(";") if x.strip() and x.strip() != "unknown"]

#     recs["food_match"] = recs.apply(
#         lambda row: 1.0 if food_tokens and any(
#             token in str(row.get("cuisine_type", "")).lower()
#             for token in food_tokens
#         )
#         else 0.5 if food_tokens and any(
#             token in str(row.get("tags", "")).lower()
#             for token in food_tokens
#         )
#         else 0.0,
#         axis=1
#     )

#     # budget
#     budget_pref = str(profile.get("budget_preference", "unknown")).lower().strip()
#     recs["budget_match"] = recs["price_range"].fillna("").astype(str).str.lower().apply(
#         lambda x: 1 if budget_pref not in ["", "unknown", "nan"] and budget_pref in x else 0
#     )
#     # event
#     event_pref = str(profile.get("preferred_event_types", "unknown")).lower().strip()
#     event_tokens = [normalize_token(x) for x in event_pref.split(";") if x.strip() and x.strip() != "unknown"]

#     if "event_type" in recs.columns:
#         recs["event_match"] = recs["event_type"].fillna("").astype(str).str.lower().apply(
#             lambda x: 1 if event_tokens and any(
#                 token in x or (token == "cultural" and x in ["festival", "exhibition"])
#                 for token in event_tokens
#             ) else 0
#         )
#     else:
#         recs["event_match"] = 0

#     # places
#     place_pref = str(profile.get("preferred_places", "unknown")).lower().strip()
#     place_tokens = [normalize_token(x) for x in place_pref.split(";") if x.strip() and x.strip() != "unknown"]

#     recs["place_match"] = recs.apply(
#         lambda row: 1 if place_tokens and any(
#             token in str(row.get("tags", "")).lower() or
#             token in str(row.get("service_category", "")).lower()
#             for token in place_tokens
#         ) else 0,
#         axis=1
#     )

#     # family
#     if "family_friendly" in recs.columns:
#         recs["family_match"] = recs["family_friendly"].apply(
#             lambda x: 1 if str(x).lower() == "yes" else 0
#         )
#     else:
#         recs["family_match"] = 0

#     return recs

# def get_dynamic_weights(profile):
#     w_pred = 0.70
#     w_rating = 0.20
#     w_pop = 0.10

#     dist_pref = profile.get("distance_preference", "flexible")

#     if dist_pref == "nearby":
#         w_dist = 0.08
#     elif dist_pref == "moderate":
#         w_dist = 0.04
#     else:
#         w_dist = 0.01

#     return w_pred, w_rating, w_pop, w_dist


# def add_context_and_rerank(profile, recs, max_distance_km=10):
#     recs = add_distance(profile["user_id"], recs)

#     if len(recs) == 0:
#         return recs

#     current_category = ""
#     if "service_category" in recs.columns and len(recs) > 0:
#         current_category = str(recs["service_category"].iloc[0]).lower().strip()

#     if current_category != "event":
#         filtered = recs.copy()

#         if profile.get("distance_preference") == "nearby":
#             filtered = recs[recs["distance_km"] <= max_distance_km].copy()
#         elif profile.get("distance_preference") == "moderate":
#             filtered = recs[recs["distance_km"] <= (max_distance_km * 1.5)].copy()

#         if len(filtered) > 0:
#             recs = filtered

#     service_popularity = get_service_popularity()
#     recs = recs.merge(service_popularity, on="service_id", how="left")
#     recs["popularity"] = recs["popularity"].fillna(0)

#     recs = add_preference_match_features(profile, recs)

#     if recs["distance_km"].max() > 0:
#         recs["distance_norm"] = recs["distance_km"] / recs["distance_km"].max()
#     else:
#         recs["distance_norm"] = 0

#     if recs["rating"].max() > 0:
#         recs["rating_norm"] = recs["rating"] / recs["rating"].max()
#     else:
#         recs["rating_norm"] = 0

#     if recs["popularity"].max() > 0:
#         recs["popularity_norm"] = recs["popularity"] / recs["popularity"].max()
#     else:
#         recs["popularity_norm"] = 0

#     w_pred, w_rating, w_pop, w_dist = get_dynamic_weights(profile)

#     recs["final_score"] = (
#         w_pred * recs["predicted_score"] +
#         w_rating * recs["rating_norm"] +
#         0.05 * recs["popularity_norm"] -
#         w_dist * recs["distance_norm"] +
#         0.10 * recs["food_match"] +
#         0.05 * recs["budget_match"] +
#         0.05 * recs["event_match"] +
#         0.05 * recs["place_match"] +
#         0.03 * recs["family_match"]
#     )

#     return recs.sort_values("final_score", ascending=False)
# # --------------------------------
# # Final API function
# # --------------------------------
# def recommend(user_id):
#     profile = get_user_profile(user_id)

#     # حالة: المستخدم غير موجود
#     if profile is None:
#         recs = popular_baseline(k=len(services), max_distance_km=None, user_id=None)
#         return recs[
#             [
#                 "service_id",
#                 "service_name",
#                 "service_category",
#                 "rating",
#                 "city",
#                 "price_range",
#                 "baseline_score"
#             ]
#         ].to_dict(orient="records")

#     has_preferences = profile.get("has_preferences", False)
#     has_history = profile.get("has_history", False)

#     # 1) preferences + interactions -> hybrid full
#     if has_preferences and has_history:
#         recs = score_services(user_id, services)
#         recs = add_context_and_rerank(profile, recs, max_distance_km=10)

#         if recs is None or len(recs) == 0:
#             recs = popular_baseline(k=len(services), max_distance_km=10, user_id=user_id)
#             return recs[
#                 [
#                     "service_id",
#                     "service_name",
#                     "service_category",
#                     "rating",
#                     "city",
#                     "price_range",
#                     "baseline_score"
#                 ]
#             ].to_dict(orient="records")

#         return recs[
#             [
#                 "service_id",
#                 "service_name",
#                 "service_category",
#                 "predicted_score",
#                 "final_score",
#                 "rating",
#                 "city",
#                 "price_range"
#             ]
#         ].to_dict(orient="records")

#     # 2) preferences only
#     elif has_preferences and not has_history:
#         recs = recommend_preferences_only(profile, max_distance_km=10)

#         if recs is None or len(recs) == 0:
#             recs = popular_baseline(k=len(services), max_distance_km=10, user_id=user_id)
#             return recs[
#                 [
#                     "service_id",
#                     "service_name",
#                     "service_category",
#                     "rating",
#                     "city",
#                     "price_range",
#                     "baseline_score"
#                 ]
#             ].to_dict(orient="records")

#         return recs[
#             [
#                 "service_id",
#                 "service_name",
#                 "service_category",
#                 "final_score",
#                 "rating",
#                 "city",
#                 "price_range"
#             ]
#         ].to_dict(orient="records")

#     # 3) interactions only
#     elif not has_preferences and has_history:
#         recs = recommend_interactions_only(profile)

#         if recs is None or len(recs) == 0:
#             recs = popular_baseline(k=len(services), max_distance_km=10, user_id=user_id)
#             return recs[
#                 [
#                     "service_id",
#                     "service_name",
#                     "service_category",
#                     "rating",
#                     "city",
#                     "price_range",
#                     "baseline_score"
#                 ]
#             ].to_dict(orient="records")

#         return recs[
#             [
#                 "service_id",
#                 "service_name",
#                 "service_category",
#                 "predicted_score",
#                 "final_score",
#                 "rating",
#                 "city",
#                 "price_range"
#             ]
#         ].to_dict(orient="records")

#     # 4) no preferences + no interactions
#     else:
#         recs = popular_baseline(k=len(services), max_distance_km=10, user_id=user_id)
#         return recs[
#             [
#                 "service_id",
#                 "service_name",
#                 "service_category",
#                 "rating",
#                 "city",
#                 "price_range",
#                 "baseline_score"
#             ]
#         ].to_dict(orient="records")
    
    
# def recommend_preferences_only(profile, max_distance_km=10):
#     recs = services.copy()

#     recs = add_distance(profile["user_id"], recs)

#     if len(recs) == 0:
#         return recs

#     # filter by distance preference
#     filtered = recs.copy()

#     if profile.get("distance_preference") == "nearby":
#         filtered = recs[recs["distance_km"] <= max_distance_km].copy()
#     elif profile.get("distance_preference") == "moderate":
#         filtered = recs[recs["distance_km"] <= (max_distance_km * 1.5)].copy()

#     if len(filtered) > 0:
#         recs = filtered

#     service_popularity = get_service_popularity()
#     recs = recs.merge(service_popularity, on="service_id", how="left")
#     recs["popularity"] = recs["popularity"].fillna(0)

#     recs = add_preference_match_features(profile, recs)

#     if recs["distance_km"].max() > 0:
#         recs["distance_norm"] = recs["distance_km"] / recs["distance_km"].max()
#     else:
#         recs["distance_norm"] = 0

#     if recs["rating"].max() > 0:
#         recs["rating_norm"] = recs["rating"] / recs["rating"].max()
#     else:
#         recs["rating_norm"] = 0

#     if recs["popularity"].max() > 0:
#         recs["popularity_norm"] = recs["popularity"] / recs["popularity"].max()
#     else:
#         recs["popularity_norm"] = 0

#     # preference-based score (بدون predicted_score)
#     dist_pref = profile.get("distance_preference", "flexible")
#     if dist_pref == "nearby":
#         w_dist = 0.08
#     elif dist_pref == "moderate":
#         w_dist = 0.04
#     else:
#         w_dist = 0.01

#     recs["final_score"] = (
#         0.35 * recs["rating_norm"] +
#         0.20 * recs["popularity_norm"] -
#         w_dist * recs["distance_norm"] +
#         0.20 * recs["food_match"] +
#         0.10 * recs["budget_match"] +
#         0.05 * recs["event_match"] +
#         0.07 * recs["place_match"] +
#         0.03 * recs["family_match"]
#     )

#     return recs.sort_values("final_score", ascending=False)

# def recommend_interactions_only(profile):
#     recs = score_services(profile["user_id"], services)

#     service_popularity = get_service_popularity()
#     recs = recs.merge(service_popularity, on="service_id", how="left")
#     recs["popularity"] = recs["popularity"].fillna(0)

#     if recs["rating"].max() > 0:
#         recs["rating_norm"] = recs["rating"] / recs["rating"].max()
#     else:
#         recs["rating_norm"] = 0

#     if recs["popularity"].max() > 0:
#         recs["popularity_norm"] = recs["popularity"] / recs["popularity"].max()
#     else:
#         recs["popularity_norm"] = 0

#     recs["final_score"] = (
#         0.75 * recs["predicted_score"] +
#         0.15 * recs["rating_norm"] +
#         0.10 * recs["popularity_norm"]
#     )

#     return recs.sort_values("final_score", ascending=False)

# # ########################################################
# import os
# os.environ["TF_USE_LEGACY_KERAS"] = "1"
# os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# import pandas as pd
# import tensorflow as tf
# import tensorflow_recommenders as tfrs

# # يتم تعبئتها من main.py
# users = None
# preferences = None
# interactions = None
# services = None

# model = None
# model_ready = False

# # --------------------------------
# # Model
# # --------------------------------
# class RankingModel(tf.keras.Model):
#     def __init__(self, user_model, item_model, rating_model):
#         super().__init__()
#         self.user_model = user_model
#         self.item_model = item_model
#         self.rating_model = rating_model

#     def call(self, features):
#         user_emb = self.user_model(features["user_id"])
#         item_emb = self.item_model(features["item_id"])
#         return self.rating_model([user_emb, item_emb])


# class TFRSRanking(tfrs.models.Model):
#     def __init__(self, ranking_model):
#         super().__init__()
#         self.ranking_model = ranking_model
#         self.task = tfrs.tasks.Ranking(
#             loss=tf.keras.losses.MeanSquaredError(),
#             metrics=[tf.keras.metrics.RootMeanSquaredError()]
#         )

#     def compute_loss(self, features, training=False):
#         preds = self.ranking_model({
#             "user_id": features["user_id"],
#             "item_id": features["item_id"]
#         })
#         return self.task(labels=features["interaction"], predictions=preds)

# # --------------------------------
# # Build model (UPDATED 🔥)
# # --------------------------------
# def build_model():
#     global model, model_ready

#     if interactions is None:
#         raise ValueError("Interactions not loaded")

#     ft_df = interactions.copy()

#     # تحويل interaction_type → رقم
#     event_weight = {
#         "viewed": 1.0,
#         "clicked": 3.0,
#         "bookmarked": 6.0,
#         "reviewed": 10.0
#     }

#     ft_df["interaction"] = ft_df["interaction_type"].map(event_weight).astype("float32")
#     ft_df["user_id"] = ft_df["user_id"].astype(str)
#     ft_df["item_id"] = ft_df["service_id"].astype(str)

#     user_vocab = sorted(ft_df["user_id"].unique().tolist())
#     item_vocab = sorted(ft_df["item_id"].unique().tolist())

#     EMB_DIM = 64

#     user_model = tf.keras.Sequential([
#         tf.keras.layers.StringLookup(vocabulary=user_vocab, mask_token=None),
#         tf.keras.layers.Embedding(len(user_vocab)+1, EMB_DIM)
#     ])

#     item_model = tf.keras.Sequential([
#         tf.keras.layers.StringLookup(vocabulary=item_vocab, mask_token=None),
#         tf.keras.layers.Embedding(len(item_vocab)+1, EMB_DIM)
#     ])

#     rating_model = tf.keras.Sequential([
#         tf.keras.layers.Concatenate(),
#         tf.keras.layers.Dense(128, activation="relu"),
#         tf.keras.layers.Dense(64, activation="relu"),
#         tf.keras.layers.Dense(1)
#     ])

#     ranking = RankingModel(user_model, item_model, rating_model)
#     model = TFRSRanking(ranking)

#     # build
#     sample = tf.data.Dataset.from_tensor_slices({
#         "user_id": ft_df["user_id"].values[:1],
#         "item_id": ft_df["item_id"].values[:1],
#         "interaction": [1.0],
#     }).batch(1)

#     for b in sample.take(1):
#         model.compute_loss(b)

#     # تحميل weights
#     model.load_weights("interaction_model_v3_best.weights.h5")

#     model_ready = True

# # --------------------------------
# # Predict
# # --------------------------------
# def predict_score(user_id, service_id):
#     if not model_ready:
#         build_model()

#     score = model.ranking_model({
#         "user_id": tf.constant([str(user_id)]),
#         "item_id": tf.constant([str(service_id)])
#     })

#     return float(score.numpy()[0][0])

# # --------------------------------
# # Main recommendation
# # --------------------------------
# def recommend(user_id):

#     # 🚀 fallback
#     if interactions is None or services is None:
#         return []

#     df = services.copy()

#     # حساب السكور
#     df["predicted_score"] = df["service_id"].apply(
#         lambda x: predict_score(user_id, x)
#     )

#     # ترتيب فقط (بدون final_score)
#     df = df.sort_values("predicted_score", ascending=False)

#     return df[
#         ["service_id", "service_name", "service_category", "rating", "city"]
#     ].head(10).to_dict(orient="records")