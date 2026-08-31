# AI Recommendation Logic: Tech Stack Matchmaker (Project 3)

A content-based recommendation engine built as part of the DecodeLabs AI Engineering training program to map user preferences and skills to tech stacks and job roles using vector space modeling.

## Technical Highlights
- **User Ingestion:** Ingests user skill preferences to construct dynamic user state vectors.
- **TF-IDF Weighting:** Applies Term Frequency-Inverse Document Frequency to penalize generic terms and emphasize unique skill features.
- **Cosine Similarity:** Measures angular alignment between multi-dimensional user profile vectors and item attribute vectors.
- **Top-N Filtering:** Truncates scoring outputs to return a ranked Top 3 recommendation list.

## How to Run
```bash
py recommender.py
