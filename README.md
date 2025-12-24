# Netflix-content-recommendation
This project implements a content based recommendation system for Netflix movies and TV shows. Titles are clustered using K-Means with explicit feature weighting to prioritize genre similarity, followed by recommendation ranking based on genre overlap. The system is deployed as an interactive Streamlit application.


Netflix Content-Based Recommendation System

A content-based recommendation system for Netflix titles built using
genre-dominant K-Means clustering and genre overlap ranking.

The system recommends similar movies or TV shows based on:
- Genre similarity (highest priority)
- Rating
- Duration
- Release year (lowest priority)

A  Streamlit web app  is included for interactive usage.

--- Features

- Multi-label genre encoding
- Genre-weighted clustering
- Ranked recommendations (same cluster + most shared genres)
- Clean and intuitive Streamlit interface
- Fully explainable ML pipeline

--- Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

--- Dataset
Netflix Movies and TV Shows  
Provided by Shivam Bansal

- Source: https://www.kaggle.com/datasets/shivamb/netflix-shows
- License: CC0 – Public Domain
- Last Updated: ~4 years ago

> The dataset is included in this repository in accordance with the CC0 license.
> Full credit is given to the original author.


How to Run the App

### 1️)Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # macOS / Linux

2️)Install dependencies
pip install -r requirements.txt

3)Run the Streamlit app
streamlit run app.py

Then open:
http://localhost:8501
