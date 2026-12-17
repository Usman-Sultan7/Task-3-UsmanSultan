# 🧭 Tech-Stack & Career Recommender (TF-IDF + Cosine Similarity)

A content-based recommender. You enter three skills or interests, and it ranks 6 tech roles (Data Scientist, DevOps Engineer, Backend, Frontend, AI/ML Engineer, Cloud Architect) by how closely their skill lists match yours. Built as Project 3 of the DecodeLabs AI Engineering internship (2026).

## How it works
1. Each role is described by a list of skills, turned into vectors with **`TfidfVectorizer`**.
2. Your three inputs become a profile, mapped into the same TF-IDF space.
3. **Cosine similarity** scores every role, and the **top 3** are printed with a match percentage and the skills they need.

## Run it
```bash
pip install -r requirements.txt
python recommender.py
```

## Next step
Load roles from a CSV, add more roles, and wrap it in a small Streamlit UI.

## Author
**Usman Sultan** · [LinkedIn](https://www.linkedin.com/in/usman-sultan-b16a53356/) · [Portfolio](https://usman-sultan7.github.io/)
