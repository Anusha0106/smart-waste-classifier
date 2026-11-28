import os, json
import numpy as np
import pandas as pd
import tensorflow as tf

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THRESHOLD = 0.60

def load_assets():
    model = tf.keras.models.load_model(os.path.join(BASE, "models", "waste_model.keras"))
    with open(os.path.join(BASE, "models", "class_names.json")) as f:
        names = json.load(f)
    cats = pd.read_csv(os.path.join(BASE, "docs", "categories.csv")).set_index("class")
    return model, names, cats

def predict(model, names, cats, img):
    img = img.convert("RGB").resize((224, 224))
    x = np.expand_dims(np.array(img, dtype=np.float32), 0)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    label, conf = names[idx], float(probs[idx])
    row = cats.loc[label]
    return {
        "label": label,
        "confidence": conf,
        "category": row["category"],
        "recyclable": row["recyclable"],
        "recommendation": row["recommendation"],
        "uncertain": conf < THRESHOLD,
        "top3": sorted(zip(names, probs), key=lambda t: -t[1])[:3],
    }