import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Define Dataset (Items & Metadata Features)
data = {
    'Job_Role': [
        'Data Scientist',
        'DevOps Engineer',
        'Backend Developer',
        'Frontend Developer',
        'AI/ML Engineer',
        'Cloud Architect'
    ],
    'Skills': [
        'Python SQL Machine Learning Data Analysis Statistics Pandas',
        'AWS Docker Kubernetes CI/CD Automation Linux Terraform',
        'Java Python SQL APIs Microservices Node.js PostgreSQL',
        'JavaScript React HTML CSS TypeScript Frontend UI/UX',
        'Python PyTorch TensorFlow Deep Learning Machine Learning NLP',
        'AWS Cloud Security Infrastructure Networking Docker Kubernetes'
    ]
}

df = pd.DataFrame(data)

# Step 2: Vectorization using TF-IDF
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(df['Skills'])

# Step 3: Ingestion (Capture User Inputs)
print("=== Tech Stack & Career Recommender Engine ===")
print("Enter 3 skills/interests (e.g., Python, Machine Learning, SQL):")

input_1 = input("Skill 1: ").strip()
input_2 = input("Skill 2: ").strip()
input_3 = input("Skill 3: ").strip()

user_profile = f"{input_1} {input_2} {input_3}"

# Step 4: Map User Input to TF-IDF Vector Space
user_vector = tfidf.transform([user_profile])

# Step 5: Calculate Cosine Similarity Scores
similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()

# Step 6: Sorting & Filtering (Top 3 Output)
df['Match_Score'] = similarity_scores
ranked_recommendations = df.sort_values(by='Match_Score', ascending=False).head(3)

print("\n--- Top 3 Recommended Tech Stacks / Roles ---")
for index, row in ranked_recommendations.iterrows():
    match_percentage = round(row['Match_Score'] * 100, 2)
    print(f"Role: {row['Job_Role']} | Match Score: {match_percentage}%")
    print(f"Required Stack: {row['Skills']}\n")