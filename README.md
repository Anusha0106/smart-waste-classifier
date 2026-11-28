# ♻️ Smart Waste Classification & Recycling Recommendation System

We've all stood in front of a bin wondering where something actually goes. Is a battery dry waste? Does a broken bottle count as glass? This project answers that in a few seconds: upload (or snap) a photo of a waste item, and the app tells you what it is, how sure it is, and how to dispose of or recycle it.

It started as our internship project. We trained an image classifier on about 15,000 waste photos and wrapped it in a simple Streamlit web app, with a history page and a dashboard.

## What it does

- Take a photo or upload a JPG/PNG of a waste item
- Predicts the waste type out of 12 classes and maps it to a category (Plastic, Paper, Cardboard, Glass, Metal, Organic, E-Waste, General)
- Shows a confidence score and the top 3 guesses, and warns you when it isn't sure
- Gives a short recycling or disposal tip for each category
- Saves every result to a local database, so you can browse, filter and delete past classifications
- Dashboard with category counts, recyclable share, confidence analysis, trends over time and a CSV download
- A Model Performance page showing how the models compare

## How we built it

1. **Data:** a Kaggle waste image dataset with 12 classes and 15,512 images.
2. **Cleaning:** we checked for corrupted files (none) and removed 19 duplicates using image hashing. That left 15,493 images, all resized to 224x224. The original data was never touched.
3. **Exploration:** charts showed the data is imbalanced (clothes has over 5,000 images, most classes have 600 to 1,000), so we used class weights while training.
4. **Baselines first:** Logistic Regression, Decision Tree and Random Forest on flattened pixels, to see how far simple models could go.
5. **Transfer learning:** MobileNetV2 (pre-trained on ImageNet) with data augmentation and dropout, trained on Google Colab's GPU.
6. **Tuning and validation:** we tried six learning-rate and dropout combinations, and checked stability with 3-fold cross-validation.
7. **App:** a multi-page Streamlit app with a small SQLite backend.

## Results

| Model | Test accuracy |
|---|---|
| Logistic Regression | 47.9% |
| Decision Tree | 46.1% |
| Random Forest | 64.5% |
| **MobileNetV2 (final)** | **93.3%** |

3-fold cross-validation gave a mean accuracy of 92.9% (std 0.0024), so the result is steady and not a lucky split.

## Things we learned along the way

- Flattening images into pixels throws away shape and texture, which is why the basic models struggle. A CNN keeps that information.
- Our first cross-validation run showed 82% because the images were sorted by class and our shuffle was too small. After shuffling properly, it jumped to 92.9%. A good reminder to always check your data pipeline.

## Tech stack

Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, Plotly, Streamlit, SQLite, Jupyter, Google Colab, VS Code

## Project structure

```
├── app/
│   ├── app.py              # main page: upload / camera and prediction
│   ├── predictor.py        # model loading and prediction logic
│   ├── database.py         # SQLite storage for history
│   └── pages/              # History, Dashboard, Model Performance
├── notebooks/              # cleaning, visualisation, split, baselines, CNN tuning
├── models/                 # trained model and class names
├── docs/                   # category and recycling tips (categories.csv)
└── outputs/                # charts, tables and reports
```

## Run it locally

```
git clone https://github.com/Anusha0106/smart-waste-classifier.git
cd smart-waste-classifier
pip install -r requirements.txt
python -m streamlit run app/app.py
```

The dataset is not included because of its size. You can download it from [https://www.kaggle.com/datasets/mostafaabla/garbage-classification] and place it under `data/raw/` to re-run the notebooks.


## What's next

- Add more e-waste classes (laptops, phones, keyboards) and retrain
- User login and a per-user history
- An admin panel to review uncertain predictions
- A separate REST API for the backend

## Team

| Name | Role |
| Anusha ([@Anusha0106](https://github.com/Anusha0106)) | Team lead, project coordination, model training |
| Akalya | Dataset cleaning and resizing |
| Aravindhan | Data visualisation |
| Aswin sai | Baseline models and comparison |
| Bharathavishali | Streamlit app and recommendation logic |