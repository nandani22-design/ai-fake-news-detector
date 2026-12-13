# AI Fake News Detector

A machine learning web app that checks a news headline or paragraph and tells you whether it looks **Real** or **Fake**. Built with Python, FastAPI and scikit-learn.

> Course project: BCA (AI/ML), Lovely Professional University | Course Code: CAB103
> Made by **Nandani Kumari**

## Screenshots

| Home page | Real news result | Fake news result |
|---|---|---|
| ![Home](screenshots/home.png) | ![Real](screenshots/real-result.png) | ![Fake](screenshots/fake-result.png) |

## Features

- Real or Fake verdict with a confidence percentage
- Separate Real and Fake score bars
- Red flags list that shows why a text looks suspicious
- "Try a real example" and "Try a fake example" buttons for quick testing
- Character counter, error messages and a clear dark interface

## How it works

1. **Text cleaning:** the text is converted to lowercase, and links and special characters are removed.
2. **TF-IDF:** the cleaned text is converted into numbers that the model can understand.
3. **Logistic Regression:** the model gives a probability for Real and for Fake.
4. **Red flag check:** about 45 suspicious words and phrases (like *shocking, hoax, scam, cover-up*) are searched in the text. Each flag adds 4 points to the fake score.
5. **Result:** the page shows the verdict, confidence, score bars and up to 5 red flags.

## Tech stack

| Technology | Used for |
|---|---|
| Python | Main language |
| FastAPI + Uvicorn | Backend and server |
| scikit-learn | TF-IDF and Logistic Regression |
| Pydantic, Jinja2 | Input checking and HTML template |
| HTML, Tailwind CSS, JavaScript | Frontend |

## Project structure

```
project/
├── app.py              # model training, red flags, routes (/ and /predict)
├── data.py             # training data: REAL_NEWS and FAKE_NEWS
├── requirements.txt    # Python libraries
├── screenshots/        # images used in this README
└── templates/
    └── index.html      # web page
```

## How to run

1. Install Python 3.9 or newer.
2. Download or clone this repository:
   ```
   git clone https://github.com/YOUR-USERNAME/ai-fake-news-detector.git
   cd ai-fake-news-detector
   ```
3. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
4. Start the app:
   ```
   uvicorn app:app --reload
   ```
   If this does not work, try `python -m uvicorn app:app --reload`.
5. Open **http://127.0.0.1:8000** in your browser.

Paste a news headline or paragraph (not a link), then click **Analyze news**.

## Sample texts to test

**Real style**
```
The state government announced a new scholarship scheme for students on Monday, and officials said applications will open next week on the education department website.
```

**Fake style**
```
SHOCKING truth exposed! Doctors are hiding this miracle cure, forward this message to everyone before it gets deleted!!!
```

## Limitations

- The model is trained on a small dataset (about 40 headlines), so accuracy is limited.
- It checks the style of the language, not the actual facts.
- It cannot read a news link, so you need to paste the text.
- Always verify important news with trusted sources.

## Future scope

- Train on a large public dataset for better accuracy
- Add Hindi and other Indian language support
- Read the article automatically from a news URL
- Show a "Not sure" result when confidence is low
- Compare claims with trusted sources using a fact-check API

## Author

**Nandani Kumari**, BCA (AI/ML), Lovely Professional University
