import os, sqlite3
from datetime import datetime
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE, "data", "waste.db")

def get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)

def init_db():
    conn = get_conn()
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        image_name TEXT,
        class_name TEXT NOT NULL,
        category TEXT NOT NULL,
        recyclable TEXT,
        confidence REAL NOT NULL,
        uncertain INTEGER NOT NULL)""")
    conn.commit()
    conn.close()

def save_prediction(image_name, r):
    conn = get_conn()
    conn.execute(
        "INSERT INTO predictions (created_at, image_name, class_name, category, recyclable, confidence, uncertain) VALUES (?,?,?,?,?,?,?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), image_name, r["label"], r["category"],
         r["recyclable"], r["confidence"], int(r["uncertain"])))
    conn.commit()
    conn.close()

def get_history():
    conn = get_conn()
    df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
    conn.close()
    return df

def delete_record(record_id):
    conn = get_conn()
    conn.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
    conn.commit()
    conn.close()