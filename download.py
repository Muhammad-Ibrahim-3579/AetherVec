from sentence_transformers import SentenceTransformer

model = SentenceTransformer("ibm-granite/granite-embedding-small-english-r2")
model.save("models/granite-small")
print("Done")