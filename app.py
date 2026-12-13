import re

from fastapi import FastAPI, Request

from fastapi.responses import HTMLResponse

from fastapi.templating import Jinja2Templates

from pydantic import BaseModel

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from data import REAL_NEWS, FAKE_NEWS


app = FastAPI(title="Fake News Detector")
templates = Jinja2Templates(directory="templates")

def clean(text:str) -> str:

    text = text.lower()

    text = re.sub(r"http\S+|www\S+"," ", text)

    text = re.sub(r"[^a-z0-9\s]", " ", text)
    
    return re.sub(r"\s+"," ", text).strip()


texts = [clean(text) for text in REAL_NEWS + FAKE_NEWS]
labels = [1] * len(REAL_NEWS) + [0] * len(FAKE_NEWS)

vectorizer = TfidfVectorizer(max_features=5000,ngram_range=(1,2), stop_words="english")
X = vectorizer.fit_transform(texts)


model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X, labels)



SUSPICIOUS_WORDS = ["clickbait", "shocking", "unbelievable", "fake", "hoax", "scam", "conspiracy", "propaganda", "you won't believe", "breaking news",
                     "exclusive", "sensational", "outrageous", "ridiculous", "outrageous claim", "fake news", "misinformation", "disinformation", 
                     "manipulated", "fabricated", "false information", "cover-up", "hidden truth", "secret agenda", "exposed", "revealed", "shocking truth", "uncovered", "controversial",
                     "outrageous claim", "unbelievable story", "fake report", "misleading information", "false narrative", "conspiracy theory", "propaganda piece", "manipulated content",
                     "fabricated story", "false claim", "cover-up story", "hidden agenda", "secret plot", "exposed scandal", "revealed deception", "shocking revelation", "uncovered truth", "controversial claim"]



class NewsRequest(BaseModel):

    text: str

@app.get("/", response_class=HTMLResponse)

def home(request: Request):

    return templates.TemplateResponse(request, "index.html")   


@app.post("/predict")

def predict(payload: NewsRequest):

    raw = payload.text.strip()

    if len(raw) < 10:

        return {"error": "Please enter at least 10 characters of text."}



    vec = vectorizer.transform([clean(raw)])

    proba = model.predict_proba(vec)[0]

    fake_score = float(proba[0]) * 100


    flags = list(dict.fromkeys(word for word in SUSPICIOUS_WORDS if word in raw.lower()))

    fake_score = min(99.0, fake_score + len(flags) * 4)

    real_score = max(1.0, 100 - fake_score)


    verdict = "FAKE" if fake_score > real_score else "REAL"


    return {
        "verdict": verdict,

        "confidence": round(max(fake_score, real_score), 1),

        "fake_score": round(fake_score, 1),

        "real_score": round(real_score, 1),

        "flags": flags[:5],

        "word_count": len(raw.split()),
    }