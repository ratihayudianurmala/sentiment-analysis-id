import requests
import pandas as pd
import os

url = "https://datasets-server.huggingface.co/rows"
all_rows = []

# ambil dari beberapa offset biar dapat positive & negative
offsets = [0, 100, 200, 12500, 12600, 12700]

for offset in offsets:
    params = {
        "dataset": "stanfordnlp/imdb",
        "config": "plain_text",
        "split": "train",
        "offset": offset,
        "limit": 100
    }
    response = requests.get(url, params=params)
    data = response.json()
    rows = [{"text": row["row"]["text"], "sentiment": row["row"]["label"]} for row in data["rows"]]
    all_rows.extend(rows)

df = pd.DataFrame(all_rows)
df["sentiment"] = df["sentiment"].map({0: "negative", 1: "positive"})

os.makedirs("../data", exist_ok=True)
df.to_csv("../data/raw.csv", index=False)

print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nDistribusi label:\n{df['sentiment'].value_counts()}")