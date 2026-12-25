from sentence_transformers import SentenceTransformer, util

# Step 1: Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Define sample sentences
sentences = [
    "We will pay expenses incurred on Road Ambulance Services.",
    "Does my insurance policy cover ambulance expenses?"
]

# Step 3: Generate embeddings
embeddings = model.encode(
    sentences,
    convert_to_tensor=True
)

# Step 4: Calculate cosine similarity
similarity = util.cos_sim(
    embeddings[0],
    embeddings[1]
)

# Step 5: Display results
print("Embedding shape:", embeddings.shape)

print("\nCosine similarity:")
print(similarity.item())