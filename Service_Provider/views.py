from django.db.models import Count, Avg
from django.shortcuts import render, redirect
from django.db.models import Q
import datetime
import re
import string
import os

import xlwt
from django.http import HttpResponse
import numpy as np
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
from sklearn.linear_model import LogisticRegression, SGDClassifier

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
# Robust Text Preprocessing Pipeline (same as Remote_User)
# ============================================================
lemmatizer = WordNetLemmatizer()

_base_stopwords = set(stopwords.words('english'))
_keep_words = {'not', 'no', 'nor', 'never', 'neither', 'nobody', 'nothing',
               'nowhere', 'hardly', 'barely', 'against', 'ain', 'aren',
               'couldn', 'didn', 'doesn', 'hadn', 'hasn', 'haven', 'isn',
               'wasn', 'weren', 'won', 'wouldn', 'shouldn', 'mustn', 'don'}
CUSTOM_STOPWORDS = _base_stopwords - _keep_words


def process_tweet_advanced(tweet):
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


# ============================================================
# Model Persistence Paths (shared with Remote_User)
# ============================================================
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'saved_models')
MODEL_PATH = os.path.join(MODEL_DIR, 'hate_classifier.pkl')
TFIDF_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')


def _ensure_model_dir():
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)


# ============================================================
# Views
# ============================================================

def serviceproviderlogin(request):
    if request.method == "POST":
        admin = request.POST.get('username')
        password = request.POST.get('password')
        if admin == "Admin" and password == "Admin":
            detection_accuracy.objects.all().delete()
            return redirect('View_Remote_Users')

    return render(request, 'SProvider/serviceproviderlogin.html')


def View_TweetClassify_Type_Ratio(request):
    """
    BUG FIXED: Non-Offensive was using wrong filter variable.
    Added division-by-zero protection.
    """
    detection_ratio.objects.all().delete()

    total_count = hate_classify_prediction.objects.all().count()

    if total_count == 0:
        obj = detection_ratio.objects.all()
        return render(request, 'SProvider/View_TweetClassify_Type_Ratio.html', {'objs': obj})

    # --- Hate Speech Ratio ---
    kword = 'Hate Speech'
    count = hate_classify_prediction.objects.filter(Prediction=kword).count()
    ratio = (count / total_count) * 100
    if ratio != 0:
        detection_ratio.objects.create(names=kword, ratio=round(ratio, 2))

    # --- Offensive Speech Ratio ---
    kword1 = 'Offensive Speech'
    count1 = hate_classify_prediction.objects.filter(Prediction=kword1).count()
    ratio1 = (count1 / total_count) * 100
    if ratio1 != 0:
        detection_ratio.objects.create(names=kword1, ratio=round(ratio1, 2))

    # --- Non Offensive Speech Ratio (BUG FIXED) ---
    kword1a = 'Non Offensive Speech'
    count1a = hate_classify_prediction.objects.filter(Prediction=kword1a).count()
    ratio1a = (count1a / total_count) * 100
    if ratio1a != 0:
        detection_ratio.objects.create(names=kword1a, ratio=round(ratio1a, 2))

    obj = detection_ratio.objects.all()
    return render(request, 'SProvider/View_TweetClassify_Type_Ratio.html', {'objs': obj})


def View_Remote_Users(request):
    obj = ClientRegister_Model.objects.all()
    return render(request, 'SProvider/View_Remote_Users.html', {'objects': obj})


def ViewTrendings(request):
    topic = hate_classify_prediction.objects.values('topics').annotate(dcount=Count('topics')).order_by('-dcount')
    return render(request, 'SProvider/ViewTrendings.html', {'objects': topic})


def charts(request, chart_type):
    chart1 = detection_ratio.objects.values('names').annotate(dcount=Avg('ratio'))
    return render(request, "SProvider/charts.html", {'form': chart1, 'chart_type': chart_type})


def charts1(request, chart_type):
    chart1 = detection_accuracy.objects.values('names').annotate(dcount=Avg('ratio'))
    return render(request, "SProvider/charts1.html", {'form': chart1, 'chart_type': chart_type})


def View_Prediction_Of_TweetClassify_Type(request):
    obj = hate_classify_prediction.objects.all()
    return render(request, 'SProvider/View_Prediction_Of_TweetClassify_Type.html', {'list_objects': obj})


def likeschart(request, like_chart):
    charts = detection_accuracy.objects.values('names').annotate(dcount=Avg('ratio'))
    return render(request, "SProvider/likeschart.html", {'form': charts, 'like_chart': like_chart})


def Download_Trained_DataSets(request):
    response = HttpResponse(content_type='application/ms-excel')
    response['Content-Disposition'] = 'attachment; filename="Predicted_Data.xls"'

    wb = xlwt.Workbook(encoding='utf-8')
    ws = wb.add_sheet("sheet1")

    header_style = xlwt.XFStyle()
    header_style.font.bold = True
    ws.write(0, 0, "Tweet Message", header_style)
    ws.write(0, 1, "Prediction", header_style)

    obj = hate_classify_prediction.objects.all()
    row_num = 0
    font_style = xlwt.XFStyle()
    for my_row in obj:
        row_num += 1
        ws.write(row_num, 0, my_row.Tweet_Message, font_style)
        ws.write(row_num, 1, my_row.Prediction, font_style)

    wb.save(response)
    return response


def train_model(request):
    """
    Trains all models, records accuracy, AND saves the best ensemble
    to disk so the Remote_User prediction view is instant.
    """
    _ensure_model_dir()
    detection_accuracy.objects.all().delete()
    dataset = pd.read_csv('Tweet_Datasets.csv')

    dataset.rename(columns={'class': 'label', 'tweet': 'review'}, inplace=True)

    def apply_results(label):
        if label == 0:
            return 0
        elif label == 1:
            return 1
        elif label == 2:
            return 2

    dataset['results'] = dataset['label'].apply(apply_results)
    dataset.drop(['label'], axis=1, inplace=True)

    dataset["review"] = dataset['review'].apply(process_tweet_advanced)
    x_text = dataset["review"]
    y = dataset["results"]

    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=15000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents='unicode'
    )
    x = tfidf.fit_transform(x_text)
    print(f"Feature matrix shape: {x.shape}")

    # Split for accuracy measurement
    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )

    # ---- 1. Naive Bayes ----
    print("=== Naive Bayes ===")
    NB = MultinomialNB(alpha=0.3)
    NB.fit(X_train, y_train)
    predict_nb = NB.predict(X_test)
    naivebayes = accuracy_score(y_test, predict_nb) * 100
    print(f"Accuracy: {naivebayes:.2f}%")
    print(classification_report(y_test, predict_nb))
    detection_accuracy.objects.create(names="Naive Bayes", ratio=round(naivebayes, 2))

    # ---- 2. SVM ----
    print("=== SVM ===")
    lin_clf = svm.LinearSVC(class_weight='balanced', max_iter=3000, C=1.5)
    lin_clf.fit(X_train, y_train)
    predict_svm = lin_clf.predict(X_test)
    svm_acc = accuracy_score(y_test, predict_svm) * 100
    print(f"Accuracy: {svm_acc:.2f}%")
    print(classification_report(y_test, predict_svm))
    detection_accuracy.objects.create(names="SVM", ratio=round(svm_acc, 2))

    # ---- 3. Logistic Regression ----
    print("=== Logistic Regression ===")
    reg = LogisticRegression(
        random_state=42, solver='lbfgs', max_iter=1000,
        class_weight='balanced', C=1.0
    )
    reg.fit(X_train, y_train)
    y_pred_lr = reg.predict(X_test)
    lr_acc = accuracy_score(y_test, y_pred_lr) * 100
    print(f"Accuracy: {lr_acc:.2f}%")
    print(classification_report(y_test, y_pred_lr))
    detection_accuracy.objects.create(names="Logistic Regression", ratio=round(lr_acc, 2))

    # ---- 4. Decision Tree ----
    print("=== Decision Tree Classifier ===")
    dtc = DecisionTreeClassifier(max_depth=20, class_weight='balanced', random_state=42)
    dtc.fit(X_train, y_train)
    dtcpredict = dtc.predict(X_test)
    dtc_acc = accuracy_score(y_test, dtcpredict) * 100
    print(f"Accuracy: {dtc_acc:.2f}%")
    print(classification_report(y_test, dtcpredict))
    detection_accuracy.objects.create(names="Decision Tree", ratio=round(dtc_acc, 2))

    # ---- 5. Random Forest ----
    print("=== Random Forest ===")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=None,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    predict_rf = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, predict_rf) * 100
    print(f"Accuracy: {rf_acc:.2f}%")
    print(classification_report(y_test, predict_rf))
    detection_accuracy.objects.create(names="Random Forest", ratio=round(rf_acc, 2))

    # ---- 6. SGD Classifier ----
    print("=== SGD Classifier ===")
    sgd_clf = SGDClassifier(
        loss='modified_huber', penalty='l2', alpha=0.0001,
        class_weight='balanced', random_state=42, max_iter=1000
    )
    sgd_clf.fit(X_train, y_train)
    sgdpredict = sgd_clf.predict(X_test)
    sgd_acc = accuracy_score(y_test, sgdpredict) * 100
    print(f"Accuracy: {sgd_acc:.2f}%")
    print(classification_report(y_test, sgdpredict))
    detection_accuracy.objects.create(names="SGD Classifier", ratio=round(sgd_acc, 2))

    # ============================================================
    # NOW retrain on FULL dataset and save for instant predictions
    # ============================================================
    print("=== Saving production model (full dataset) ===")
    models_full = []

    NB_full = MultinomialNB(alpha=0.3)
    NB_full.fit(x, y)
    models_full.append(('naive_bayes', NB_full))

    lin_clf_full = svm.LinearSVC(class_weight='balanced', max_iter=3000, C=1.5)
    lin_clf_full.fit(x, y)
    models_full.append(('svm', lin_clf_full))

    reg_full = LogisticRegression(
        random_state=42, solver='lbfgs', max_iter=1000,
        class_weight='balanced', C=1.0
    )
    reg_full.fit(x, y)
    models_full.append(('logistic', reg_full))

    rf_full = RandomForestClassifier(
        n_estimators=200, max_depth=None,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    rf_full.fit(x, y)
    models_full.append(('random_forest', rf_full))

    classifier_full = VotingClassifier(models_full)
    classifier_full.fit(x, y)

    joblib.dump(classifier_full, MODEL_PATH)
    joblib.dump(tfidf, TFIDF_PATH)
    
    # ============================================================
    # CACHE RESET: Clear Remote_User's in-memory cache so it loads
    # the newly trained model on the next prediction request.
    # ============================================================
    try:
        from Remote_User import views as ru_views
        ru_views._CACHED_MODEL = None
        ru_views._CACHED_TFIDF = None
        print("🧹 Remote_User inference cache cleared.")
    except ImportError:
        pass

    print("✅ Production model saved! Predictions will now be instant.")

    # Save processed dataset
    dataset.to_csv('Processed_data.csv', index=False)

    obj = detection_accuracy.objects.all()
    return render(request, 'SProvider/train_model.html', {'objs': obj})