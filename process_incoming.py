import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

import numpy as np
import joblib
import requests
def create_embedding(text):

    r = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text
        }
    )

    data = r.json()

    # print(data)

    if "embeddings" not in data:
        print("ERROR RESPONSE:", data)
        return None

    return data["embeddings"][0]
def inference(prompt):
     r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "deepseek-r1",
            "prompt": prompt,
            "stream":False
        }
    )
     response=r.json()
     print(response)
     return response["response"]
     
df=joblib.load('embeddings.joblib')
incoming_query = input("Ask a question: ")

question_embedding = create_embedding(incoming_query)


similarities = cosine_similarity(
    np.vstack(df["embedding"].values),
    [question_embedding]
) 
top_results=5

max_ind = similarities.flatten().argsort()[::-1][:top_results]
# print(max_ind)


new_df=df.iloc[max_ind]
# print(new_df[["title", "number", "text"]])
# print("\nBest Matching Chunk:\n")

# print(df.iloc[best_match]["text"])

prompt=f'''Here are video subtitle chunks containing video title,video number,start time in seconds,end time in seconds,the text at that time 
{new_df[["title","number","start","end","text"]].to_json(orient="records")}
{incoming_query}
User asked this question related to the video chunks,you hav to answer where and how much content
is taught where(in which video and at what timestamp)and guide the user that particular video
If user asks unrelquestion,tellated  him that you can only answer questions related to the course'''


with open("prompt.txt","w")as f:
    f.write(prompt)
response=inference(prompt)
# print(inference(prompt))
# for index,item in new_df.iterrows():
#     print(index,item["title"],item["number"],item["text"],item["start"],item["end"])
print(response)

with open("response.txt","w")as f:
    f.write(response)