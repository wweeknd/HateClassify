# 🛡️ Hate Classify — Master Project Description
> **Copy-paste this entire document to any AI, PPT generator, or documentation tool to instantly convey the full scope of this project.**

---

## 1. Project Identity

| Field | Value |
|-------|-------|
| **Project Name** | Hate Classify |
| **Full Title** | A Service Framework for Hate Speech Identification on Social Media Using Machine Learning |
| **Domain** | Natural Language Processing (NLP) / Content Moderation / Social Media Safety |
| **What It Does** | A web application that uses ensemble Machine Learning models to classify any tweet or text message into one of three categories: **Hate Speech**, **Offensive Speech**, or **Non-Offensive Speech** |
| **Who It's For** | Social media platforms, content moderators, researchers, and community managers who need automated toxicity detection |
| **Why It Matters** | Online hate speech is a growing problem. Manual moderation cannot scale. This project provides an automated, AI-powered classification system with an admin analytics dashboard to monitor trends and model performance |

---

## 2. Problem Statement

Social media platforms are flooded with harmful content—including hate speech, cyberbullying, and offensive language—that manual moderation teams cannot process at scale. There is a critical need for an **automated, intelligent system** that can classify text content in real time and assist moderators in keeping online spaces safe. **Hate Classify** addresses this by providing a web-based tool where users can submit any text and receive an instant AI-powered classification, while administrators can monitor trends, retrain models, and export data.

---

## 3. Objectives

1. **Build an NLP pipeline** that preprocesses raw social media text (removing noise, lemmatizing, handling negation) and transforms it into machine-learning-ready features using TF-IDF vectorization.
2. **Train and compare six ML models** (Naive Bayes, SVM, Logistic Regression, Decision Tree, Random Forest, SGD) to determine the most accurate classifiers.
3. **Deploy an ensemble VotingClassifier** that combines the top-performing models for robust, production-grade predictions.
4. **Deliver a web application** with two distinct user roles (End User and Admin) offering real-time tweet classification, analytics dashboards, interactive charts, and data export.
5. **Implement a post-processing rule engine** that catches group-targeting hate speech patterns the ML model might miss.

---

## 4. Technology Stack

### Backend
| Technology | Version | Purpose |
|------------|---------|---------|
| **Python** | 3.x | Core programming language |
| **Django** | 3.0 | Web framework (MVT architecture) |
| **MySQL** | 5.7+ | Relational database |
| **mysqlclient** | — | Python MySQL connector |

### Machine Learning
| Technology | Purpose |
|------------|---------|
| **Scikit-learn** | ML model training, evaluation, and prediction |
| **NLTK** | Natural Language Processing — tokenization, stopword removal, lemmatization |
| **Pandas** | Data manipulation and CSV processing |
| **NumPy** | Numerical operations |
| **Joblib** | Model serialization (saving/loading .pkl files) |

### Frontend
| Technology | Purpose |
|------------|---------|
| **HTML5** | Page structure |
| **CSS / Tailwind CSS** (CDN) | Styling framework |
| **Plus Jakarta Sans + Inter** | Typography (Google Fonts) |
| **Material Symbols Outlined** | Icon system (Google Fonts) |
| **CanvasJS** | Interactive charts (bar, pie, line, spline) |
| **Django Template Engine** | Server-side rendering with `{% %}` tags |

### DevOps / Infrastructure
| Technology | Purpose |
|------------|---------|
| **Django Dev Server** | `python manage.py runserver` for local development |
| **XAMPP / WAMP** | Local MySQL server |
| **xlwt** | Excel file generation for data export |

---

## 5. System Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                        HATE CLASSIFY SYSTEM                        │
├────────────────────────────────────────────────────────────────────┤
│                                                                    │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │ Remote User   │    │  Service     │    │  Django Framework    │  │
│  │ (End User)    │    │  Provider    │    │  (Hate_Classify)     │  │
│  │              │    │  (Admin)     │    │                      │  │
│  │ • Register   │    │ • Login      │    │  • URL Routing       │  │
│  │ • Login      │    │ • Train ML   │    │  • Template Engine   │  │
│  │ • Predict    │    │ • Analytics  │    │  • ORM (MySQL)       │  │
│  │ • Profile    │    │ • Users Mgmt │    │  • Session Mgmt      │  │
│  │              │    │ • Export Data│    │                      │  │
│  └──────┬───────┘    └──────┬───────┘    └──────────┬───────────┘  │
│         │                   │                       │              │
│         └───────────────────┼───────────────────────┘              │
│                             │                                      │
│  ┌──────────────────────────┴──────────────────────────────────┐   │
│  │                    ML PIPELINE                               │   │
│  │                                                              │   │
│  │  Tweet_Datasets.csv ──→ Preprocess ──→ TF-IDF ──→ Train     │   │
│  │                         (NLTK)         Vectorize   6 Models  │   │
│  │                                                    ↓         │   │
│  │  User Tweet ──→ Preprocess ──→ Vectorize ──→ Ensemble Vote   │   │
│  │                                              (VotingClassifier)  │
│  │                                              ↓               │   │
│  │                                   Hate / Offensive / Neutral │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                    │
│  ┌──────────────┐    ┌──────────────────────────────────────────┐  │
│  │   MySQL DB    │    │  saved_models/                           │  │
│  │              │    │  • hate_classifier.pkl (Ensemble Model)  │  │
│  │ • Users      │    │  • tfidf_vectorizer.pkl (TF-IDF Matrix) │  │
│  │ • Predictions│    │                                          │  │
│  │ • Accuracy   │    │  Tweet_Datasets.csv (Training Data)      │  │
│  │ • Ratios     │    │  ~25,000 labeled tweets                  │  │
│  └──────────────┘    └──────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────┘
```

---

## 6. User Roles & Access Control

### Role 1: Remote User (End User)
- **Registration**: Self-registration with username, email, password, phone, country, state, city
- **Authentication**: Username + password login (session-based)
- **Core Action**: Submit any tweet/text → receive AI classification instantly
- **Profile**: View personal account details

### Role 2: Service Provider (Admin)
- **Authentication**: Hardcoded credentials (Username: `Admin`, Password: `Admin`)
- **Core Actions**: Train ML models, view analytics, manage users, export data
- **Dashboard**: Full analytics suite with charts, tables, and data export

---

## 7. Complete Feature List

### 7.1 Remote User Features

| # | Feature | Description |
|---|---------|-------------|
| 1 | **User Registration** | Create account with 7 fields: username, email, password, phone, country, state, city |
| 2 | **User Login** | Authenticate with username + password, session stored server-side |
| 3 | **Tweet Prediction** | Paste any tweet/text → ML model classifies it as Hate Speech, Offensive Speech, or Non-Offensive Speech |
| 4 | **View Profile** | See all personal account details with avatar initial |
| 5 | **Prediction History** | Each prediction is stored in the database for admin review |

### 7.2 Service Provider (Admin) Features

| # | Feature | Description |
|---|---------|-------------|
| 1 | **Admin Login** | Secure admin panel access |
| 2 | **View All Users** | Table of all registered users with their full details |
| 3 | **Train ML Models** | Trigger full training pipeline for 6 models; see accuracy scores for each |
| 4 | **Model Accuracy Charts** | Visualize model performance with Bar, Pie, Line, and Spline charts |
| 5 | **View Predictions** | Browse all predictions ever made by all users (tweet + result) |
| 6 | **Classification Ratios** | See what percentage of predictions are Hate vs. Offensive vs. Non-Offensive |
| 7 | **Ratio Charts** | Visualize classification distribution with Pie, Line, and Spline charts |
| 8 | **Export Data** | Download all prediction data as an Excel (.xls) file |

---

## 8. Machine Learning Pipeline (Detailed)

### 8.1 Training Dataset
- **File**: `Tweet_Datasets.csv`
- **Size**: ~25,000 labeled tweets
- **Labels**: `0` = Hate Speech, `1` = Offensive Speech, `2` = Non-Offensive Speech
- **Columns**: `tweet` (text), `class` (label 0/1/2)

### 8.2 Text Preprocessing Pipeline
1. **Lowercase** all text
2. **Remove** URLs, @mentions, hashtags (#), HTML entities
3. **Remove** special characters (keep only letters, numbers, spaces, `!`, `?`)
4. **Collapse** repeated characters (e.g., "haaate" → "haate")
5. **Lemmatize** all words using WordNet (e.g., "running" → "run")
6. **Remove stopwords** (custom list that KEEPS negation words like "not", "no", "never", "don't")
7. **Remove** single-character words

### 8.3 Feature Extraction
- **Method**: TF-IDF Vectorization (Term Frequency–Inverse Document Frequency)
- **Config**: Bigrams (1,2), max 15,000 features, min document frequency 2, max document frequency 95%, sublinear TF scaling, Unicode accent stripping

### 8.4 The 6 ML Models Trained

| # | Model | Type | Key Hyperparameters |
|---|-------|------|---------------------|
| 1 | **Naive Bayes** | Probabilistic | alpha=0.3 (Laplace smoothing) |
| 2 | **SVM** (Support Vector Machine) | Linear Classifier | LinearSVC, C=1.5, class_weight=balanced, max_iter=3000 |
| 3 | **Logistic Regression** | Linear Classifier | solver=lbfgs, C=1.0, class_weight=balanced, max_iter=1000 |
| 4 | **Decision Tree** | Tree-based | max_depth=20, class_weight=balanced |
| 5 | **Random Forest** | Ensemble (Bagging) | 200 trees, no max_depth, class_weight=balanced, parallel |
| 6 | **SGD Classifier** | Stochastic Gradient Descent | modified_huber loss, L2 penalty, alpha=0.0001 |

### 8.5 Production Prediction Model
- **Type**: `VotingClassifier` (Hard Voting Ensemble)
- **Components**: Naive Bayes + SVM + Logistic Regression + Random Forest
- **Why Ensemble?**: Combines the strengths of multiple models for more robust predictions
- **Persistence**: Saved as `.pkl` files using Joblib for instant loading (no retraining on each prediction)
- **Typical Accuracy**: ~86–90% per model, ensemble typically achieves best overall balance

### 8.6 Post-Processing (Group Targeting Detection)
After the ML model makes a prediction, a rule-based post-processor checks:
- If the model predicts "Offensive" BUT the text contains **group-targeting words** (nationalities, races, religions, slurs) AND **insult words** (kill, destroy, hate, disgusting, etc.)
- Then the prediction is **upgraded to "Hate Speech"**
- This catches cases where the ML model might miss the targeting aspect

### 8.7 Prediction Flow
```
User types tweet → POST to /Predict_TweetClassify_Type/
    → Load pre-trained model from disk (.pkl files)
    → Preprocess tweet (lowercase, remove URLs, lemmatize, etc.)
    → Transform with TF-IDF vectorizer
    → VotingClassifier.predict() → returns 0, 1, or 2
    → Map: 0=Hate Speech, 1=Offensive Speech, 2=Non-Offensive Speech
    → Post-process: Check for group-targeting upgrade
    → Save prediction to database
    → Render result page with highlighted card (red/yellow/green)
```

---

## 9. Database Schema

**Database**: MySQL (`hate_classify`)

### Tables (Django Models)

| Table | Field | Type | Purpose |
|-------|-------|------|---------|
| **ClientRegister_Model** | `username` | CharField(30) | User's display name |
| | `email` | EmailField(30) | User's email address |
| | `password` | CharField(10) | User's password |
| | `phoneno` | CharField(10) | Phone number |
| | `country` | CharField(30) | Country |
| | `state` | CharField(30) | State/Province |
| | `city` | CharField(30) | City |
| **hate_classify_prediction** | `Tweet_Message` | CharField(30000) | The original tweet/text that was classified |
| | `Prediction` | CharField(300) | Result: "Hate Speech" / "Offensive Speech" / "Non Offensive Speech" |
| **detection_accuracy** | `names` | CharField(300) | ML model name (e.g., "Naive Bayes", "SVM") |
| | `ratio` | CharField(300) | Accuracy percentage (e.g., "88.17") |
| **detection_ratio** | `names` | CharField(300) | Classification type (e.g., "Hate Speech") |
| | `ratio` | CharField(300) | Percentage of total predictions |

---

## 10. Page-by-Page Breakdown

### 10.1 User-Facing Pages

| Page | URL | Description |
|------|-----|-------------|
| **Landing + Login** | `/` | Hero section with "Empowering Digital Discourse" headline, login form, capability cards, CTA section. On POST: authenticates user, redirects to profile |
| **Register** | `/Register1/` | Registration form with 7 fields (username, email, password, phone, country, state, city). On POST: creates user in DB |
| **Profile** | `/ViewYourProfile/` | Gradient header card with avatar initial, 6 rows of user info |
| **Predict Tweet** | `/Predict_TweetClassify_Type/` | Large textarea input, "Analyze Tweet" button. On POST: ML prediction, 3 result cards (Hate=red, Offensive=yellow, Neutral=green) light up |

### 10.2 Admin Pages

| Page | URL | Description |
|------|-----|-------------|
| **Admin Login** | `/serviceproviderlogin/` | "Guardian Login" card with admin branding |
| **View Users** | `/View_Remote_Users/` | Table of all registered users with avatar initials and count badge |
| **Train Model** | `/train_model/` | Triggers full ML training pipeline (~30-60 sec), shows accuracy table with progress bars for all 6 models |
| **Accuracy Charts** | `/likeschart/bar/`, `/charts1/{type}/` | CanvasJS charts (bar, pie, line, spline) comparing model accuracies |
| **View Predictions** | `/View_Prediction_Of_TweetClassify_Type/` | Table of all predictions with color-coded result badges (red/yellow/green) |
| **Classification Ratios** | `/View_TweetClassify_Type_Ratio/` | Classification distribution table with progress bars |
| **Ratio Charts** | `/charts/{type}/` | CanvasJS chart (pie, line, spline) of Hate/Offensive/Neutral distribution |
| **Download Data** | `/Download_Trained_DataSets/` | Download card; triggers .xls file download of all prediction data |

---

## 11. Navigation Structure

### User Navbar (top, horizontal)
```
[Hate Classify logo]    [PREDICT TWEET]  [PROFILE]    [Logout button]
```

### Admin Sidebar (left, vertical)
```
┌────────────────────┐
│  Guardian Admin     │
│  🧠 Model Training  │
│  📊 Analytics       │
│  👁 Predictions     │
│  🥧 Ratios          │
│  👥 Users           │
│  📥 Download        │
│  🚪 Logout          │
└────────────────────┘
```

---

## 12. Project File Structure

```
Hate_Classify/                          # Project root
├── manage.py                           # Django entry point
├── Tweet_Datasets.csv                  # Training dataset (~25K tweets)
├── Processed_data.csv                  # Generated after training
│
├── hate_classify/                      # Django project config
│   ├── settings.py                     # Database, template dirs, static files config
│   ├── urls.py                         # All URL routing (14 routes)
│   ├── wsgi.py                         # WSGI application
│   └── __init__.py
│
├── Remote_User/                        # Django app: End user functionality
│   ├── models.py                       # 4 database models
│   ├── views.py                        # Login, register, predict, profile views
│   └── migrations/
│
├── Service_Provider/                   # Django app: Admin functionality
│   ├── views.py                        # Train, analytics, users, export views
│   └── migrations/
│
├── Template/                           # Frontend assets
│   ├── htmls/                          # Django template files
│   │   ├── RUser/                      # User-facing templates (4 files)
│   │   └── SProvider/                  # Admin templates (9 files)
│   └── images/
│
├── saved_models/                       # Persisted ML models
│   ├── hate_classifier.pkl             # VotingClassifier ensemble
│   └── tfidf_vectorizer.pkl            # TF-IDF vectorizer
│
├── Database/                           # Database SQL export (backup)
└── venv/                               # Python virtual environment
```

---

## 13. How to Run the Project

### Prerequisites
- Python 3.x installed
- MySQL server running (XAMPP/WAMP)
- Create a MySQL database named `hate_classify`

### Steps
```bash
# 1. Navigate to project root
cd Hate_Classify/

# 2. Activate virtual environment
venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install django==3.0 mysqlclient pandas scikit-learn nltk joblib xlwt

# 4. Run migrations
python manage.py makemigrations
python manage.py migrate

# 5. Start the server
python manage.py runserver
# Open: http://127.0.0.1:8000/
```

---

## 14. Key Technical Decisions

| Decision | Rationale |
|----------|-----------|
| **Ensemble VotingClassifier** | Combines 4 models (NB, SVM, LR, RF) for more robust predictions than any single model |
| **Model Persistence (.pkl)** | Train once, load instantly — avoids 60-second wait on every prediction |
| **TF-IDF over Word2Vec** | Simpler, faster, well-suited for text classification with smaller datasets |
| **Custom Stopwords** | Standard NLTK stopwords remove negation words ("not", "don't") which are critical for sentiment — we keep them |
| **Post-processing rules** | Rule-based group-targeting detection catches hate speech the ML model might miss |
| **CanvasJS** | Lightweight chart library, easy to integrate with Django template variables |
| **Session-based auth** | Simple auth for demo/academic purposes, no token management needed |

---

## 15. Classification Output Examples

| Input Tweet | Prediction | Why |
|-------------|------------|-----|
| "What a beautiful sunny day!" | ✅ **Non-Offensive Speech** | No harmful content detected |
| "You're an absolute idiot, shut up" | ⚠️ **Offensive Speech** | Contains insults but doesn't target a protected group |
| "All [ethnic group] should be deported" | 🚫 **Hate Speech** | Targets a specific group with discriminatory intent |
| "I disagree with this policy completely" | ✅ **Non-Offensive Speech** | Critical opinion without toxicity |
| "These people are disgusting parasites" | 🚫 **Hate Speech** | Dehumanizing language targeting a group |

---

## 16. Project Summary (One Paragraph)

**Hate Classify** is a full-stack Django web application that uses an ensemble of six machine learning models (Naive Bayes, SVM, Logistic Regression, Decision Tree, Random Forest, and SGD Classifier) to automatically classify tweets and text messages as Hate Speech, Offensive Speech, or Non-Offensive Speech. The system features two user roles: **Remote Users** who register, log in, and submit tweets for instant AI classification, and **Service Providers (Admins)** who can trigger model training, compare accuracy benchmarks across all six models, visualize classification distributions through interactive charts (bar, pie, line, spline), review all historical predictions, and export data as Excel files. The ML pipeline uses TF-IDF vectorization with bigrams, custom stopword handling that preserves negation words, WordNet lemmatization, and a post-processing rule engine that detects group-targeting hate speech patterns. Built with Django 3.0, MySQL, Scikit-learn, and a modern frontend using Tailwind CSS, Plus Jakarta Sans typography, and CanvasJS charts, the application serves as both a practical content moderation tool and a demonstration of applied NLP and ensemble machine learning techniques.

---

## 17. Scope for Future Enhancement

1. **Deep Learning Models** — Replace or augment the ML ensemble with BERT, RoBERTa, or other transformer-based models for higher accuracy.
2. **Multi-Language Support** — Extend hate speech classification beyond English to support regional languages.
3. **Real-Time API** — Expose a REST API endpoint so external applications/platforms can integrate classification.
4. **Browser Extension** — Build a Chrome/Firefox extension that highlights toxic content in real time while browsing social media.
5. **User Feedback Loop** — Allow users to flag incorrect predictions, feeding corrected labels back into the training pipeline.
6. **Enhanced Dashboard** — Add time-series analysis, geographic heatmaps, and trending slur/keyword detection.
7. **Authentication Upgrade** — Replace plain-text passwords with hashed passwords and add OAuth/social login.
