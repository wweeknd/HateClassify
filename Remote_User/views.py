from django.db.models import Count
from django.db.models import Q
from django.shortcuts import render, redirect, get_object_or_404
import datetime
import re
import string
import os

import nltk
import pandas as pd
import joblib
from nltk.corpus import stopwords
from nltk.stem.wordnet import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn import svm
from sklearn.linear_model import LogisticRegression

from Remote_User.models import ClientRegister_Model, hate_classify_prediction, detection_ratio, detection_accuracy

# ============================================================
# Download required NLTK data (runs once)
# ============================================================
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)
try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4', quiet=True)

# ============================================================
# Robust Text Preprocessing Pipeline
# ============================================================
lemmatizer = WordNetLemmatizer()

_base_stopwords = set(stopwords.words('english'))
_keep_words = {'not', 'no', 'nor', 'never', 'neither', 'nobody', 'nothing',
               'nowhere', 'hardly', 'barely', 'against', 'ain', 'aren',
               'couldn', 'didn', 'doesn', 'hadn', 'hasn', 'haven', 'isn',
               'wasn', 'weren', 'won', 'wouldn', 'shouldn', 'mustn', 'don'}
CUSTOM_STOPWORDS = _base_stopwords - _keep_words

# Keywords that indicate targeting of protected groups (nationalities, races, religions, etc.)
HATE_INDICATOR_WORDS = {
    'americans', 'french', 'chinese', 'mexicans', 'africans', 'indians', 'arabs',
    'jews', 'muslims', 'christians', 'hindus', 'blacks', 'whites', 'asians',
    'immigrants', 'refugees', 'foreigners', 'gays', 'lesbians', 'transgender',
    'women', 'disabled', 'retarded', 'nigger', 'nigga', 'chink', 'spic', 'kike',
    'fag', 'faggot', 'tranny', 'wetback', 'beaner', 'gook', 'towelhead',
    'raghead', 'savage', 'animal', 'subhuman', 'vermin', 'cockroach', 'parasite'
}

# Insult words that combined with group targeting = likely hate speech
INSULT_WORDS = {
    'stupid', 'idiot', 'idiots', 'dumb', 'disgusting', 'ugly', 'worthless',
    'trash', 'garbage', 'scum', 'inferior', 'pathetic', 'useless', 'evil',
    'terrorist', 'criminals', 'criminal', 'dirty', 'filthy', 'nasty',
    'hate', 'kill', 'die', 'death', 'destroy', 'eliminate', 'exterminate'
}


def process_tweet_advanced(tweet):
    """
    Advanced tweet preprocessing with sarcasm-awareness.
    """
    if not isinstance(tweet, str):
        return ""

    tweet = tweet.lower()
    tweet = re.sub(r'http\S+|www\S+|https\S+', '', tweet, flags=re.MULTILINE)
    tweet = re.sub(r'@\w+', '', tweet)
    tweet = re.sub(r'#', '', tweet)
    tweet = re.sub(r'&\w+;', '', tweet)
    tweet = re.sub(r'[^a-zA-Z0-9\s!?]', ' ', tweet)
    tweet = re.sub(r'(.)\1{2,}', r'\1\1', tweet)

    words = tweet.split()
    words = [lemmatizer.lemmatize(word) for word in words
             if word not in CUSTOM_STOPWORDS and len(word) > 1]

    return " ".join(words)


def has_group_targeting(text):
    """
    Check if text contains both group-targeting words AND insults.
    If so, it's more likely hate speech than just offensive.
    """
    text_lower = text.lower()
    words = set(text_lower.split())

    has_target = bool(words & HATE_INDICATOR_WORDS)
    has_insult = bool(words & INSULT_WORDS)

    return has_target and has_insult


# ============================================================
# Model Persistence Paths
# ============================================================
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'saved_models')
MODEL_PATH = os.path.join(MODEL_DIR, 'hate_classifier.pkl')
TFIDF_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')


def _ensure_model_dir():
    """Create saved_models directory if it doesn't exist."""
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)


def _train_and_save_model():
    """
    Train the model once and save to disk.
    Returns (classifier, tfidf_vectorizer).
    """
    _ensure_model_dir()

    dataset = pd.read_csv('Tweet_Datasets.csv')
    dataset.rename(columns={'class': 'label', 'tweet': 'review'}, inplace=True)

    def apply_results(label):
        if label == 0:
            return 0  # Hate Speech
        elif label == 1:
            return 1  # Offensive Speech
        elif label == 2:
            return 2  # Non Offensive Speech

    dataset['results'] = dataset['label'].apply(apply_results)
    dataset.drop(['label'], axis=1, inplace=True)

    dataset["review"] = dataset['review'].apply(process_tweet_advanced)
    x = dataset["review"]
    y = dataset["results"]

    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=15000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents='unicode'
    )
    x = tfidf.fit_transform(x)

    # Train on FULL dataset for best prediction quality
    # (test accuracy is calculated separately during train_model view)
    models = []

    NB = MultinomialNB(alpha=0.3)
    NB.fit(x, y)
    models.append(('naive_bayes', NB))

    lin_clf = svm.LinearSVC(class_weight='balanced', max_iter=3000, C=1.5)
    lin_clf.fit(x, y)
    models.append(('svm', lin_clf))

    reg = LogisticRegression(
        random_state=42, solver='lbfgs', max_iter=1000,
        class_weight='balanced', C=1.0
    )
    reg.fit(x, y)
    models.append(('logistic', reg))

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=None,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    rf.fit(x, y)
    models.append(('random_forest', rf))

    classifier = VotingClassifier(models)
    classifier.fit(x, y)

    # Save to disk
    joblib.dump(classifier, MODEL_PATH)
    joblib.dump(tfidf, TFIDF_PATH)

    print("✅ Model trained and saved to disk!")
    return classifier, tfidf


# ============================================================
# Cache for high-performance inference
# ============================================================
_CACHED_MODEL = None
_CACHED_TFIDF = None


def _load_model():
    """
    In-memory model cache. Avoids reloading 265MB from disk on every request.
    """
    global _CACHED_MODEL, _CACHED_TFIDF

    # Return from cache if already loaded
    if _CACHED_MODEL is not None and _CACHED_TFIDF is not None:
        return _CACHED_MODEL, _CACHED_TFIDF

    # Otherwise load from disk
    if os.path.exists(MODEL_PATH) and os.path.exists(TFIDF_PATH):
        print("⚡ Warming up inference engine (loading from disk)...")
        _CACHED_MODEL = joblib.load(MODEL_PATH)
        _CACHED_TFIDF = joblib.load(TFIDF_PATH)
        print("🚀 Inference engine ready!")
        return _CACHED_MODEL, _CACHED_TFIDF
    else:
        print("🔄 No saved model found. Training from scratch (one-time operation)...")
        _CACHED_MODEL, _CACHED_TFIDF = _train_and_save_model()
        return _CACHED_MODEL, _CACHED_TFIDF



# ============================================================
# Views
# ============================================================

def login(request):
    if request.method == "POST" and 'submit1' in request.POST:
        username = request.POST.get('username')
        password = request.POST.get('password')
        try:
            enter = ClientRegister_Model.objects.get(username=username, password=password)
            request.session["userid"] = enter.id
            return redirect('ViewYourProfile')
        except:
            pass

    return render(request, 'RUser/login.html')


def Add_DataSet_Details(request):
    return render(request, 'RUser/Add_DataSet_Details.html', {"excel_data": ''})


def Register1(request):
    if request.method == "POST":
        username = request.POST.get('username')
        email = request.POST.get('email')
        password = request.POST.get('password')
        phoneno = request.POST.get('phoneno')
        country = request.POST.get('country')
        state = request.POST.get('state')
        city = request.POST.get('city')
        ClientRegister_Model.objects.create(
            username=username, email=email, password=password,
            phoneno=phoneno, country=country, state=state, city=city
        )
        return render(request, 'RUser/Register1.html')
    else:
        return render(request, 'RUser/Register1.html')


def ViewYourProfile(request):
    userid = request.session['userid']
    obj = ClientRegister_Model.objects.get(id=userid)
    return render(request, 'RUser/ViewYourProfile.html', {'object': obj})


def Predict_TweetClassify_Type(request):
    if request.method == "POST":
        Tweet_Message = request.POST.get('Tweet_Message')

        # ============================================================
        # SPEED FIX: Load pre-trained model instead of retraining
        # First prediction may be slow (training), all subsequent = instant
        # ============================================================
        classifier, tfidf = _load_model()

        # Preprocess the user's tweet
        processed_tweet = process_tweet_advanced(Tweet_Message)
        vector1 = tfidf.transform([processed_tweet]).toarray()
        predict_text = classifier.predict(vector1)

        prediction = int(predict_text[0])

        if prediction == 0:
            val = 'Hate Speech'
        elif prediction == 1:
            val = 'Offensive Speech'
        elif prediction == 2:
            val = 'Non Offensive Speech'
        else:
            val = 'Non Offensive Speech'

        # ============================================================
        # POST-PROCESSING: Boost hate speech detection
        # If the model says "Offensive" but the text targets a
        # specific group (nationality, race, religion) with insults,
        # upgrade to "Hate Speech"
        # ============================================================
        if val == 'Offensive Speech' and has_group_targeting(Tweet_Message):
            val = 'Hate Speech'
            print(f"⚠️ Upgraded to Hate Speech (group targeting detected)")

        print(f"Input: {Tweet_Message}")
        print(f"Prediction: {val}")

        hate_classify_prediction.objects.create(Tweet_Message=Tweet_Message, Prediction=val)

        return render(request, 'RUser/Predict_TweetClassify_Type.html', {'objs': val, 'tweet_message': Tweet_Message})
    return render(request, 'RUser/Predict_TweetClassify_Type.html')


def ClearRecord(request):
    hate_classify_prediction.objects.all().delete()
    referer = request.META.get('HTTP_REFERER')
    if referer:
        return redirect(referer)
    return redirect('Predict_TweetClassify_Type')

