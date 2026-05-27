import requests
import os
import json
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity


def create_embedding(text):

    r = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text
        }
    )

    data = r.json()

    print(data)

    if "embeddings" not in data:
        print("ERROR RESPONSE:", data)
        return None

    return data["embeddings"][0]

jsons = os.listdir("jsons")
print(jsons)

my_dicts = []
chunk_id = 0


for json_file in jsons:

    with open(f"jsons/{json_file}", "r", encoding="utf-8") as f:
        content = json.load(f)

    print(f"Creating embeddings for {json_file}")

    for i, chunk in enumerate(content["chunks"]):

        # CREATE EMBEDDING HERE
        embedding = create_embedding(chunk["text"])

        if embedding is None:
            continue

        chunk["chunk_id"] = chunk_id
        chunk["embedding"] = embedding

        my_dicts.append(chunk)

        chunk_id += 1

        # if i == 1:
        #     break


print("DONE")

df = pd.DataFrame.from_records(my_dicts)


print(df.head())

joblib.dump(df,'embeddings.joblib')
# incoming_query = input("Ask a question: ")

# question_embedding = create_embedding(incoming_query)


# similarities = cosine_similarity(
#     np.vstack(df["embedding"].values),
#     [question_embedding]
# ) 
# top_results=3

# max_ind = similarities.flatten().argsort()[::-1][:top_results]
# print(max_ind)


# new_df=df.loc[max_ind]
# print(new_df[["title", "number", "text"]])
# # print("\nBest Matching Chunk:\n")

# # print(df.iloc[best_match]["text"])