# Query Intent & Concept Analyzer Dashboard

A Streamlit-based web dashboard for analyzing query intent and extracting concepts with sentiment analysis.

## Features

- **Single Query Analysis**: Analyze individual queries in real-time
- **Batch Processing**: Process multiple queries at once with CSV export
- **Concept Extraction**: Extract key concepts using NER, noun phrases, and tech patterns
- **Sentiment Analysis**: Color-coded sentiment (positive/negative/neutral) with confidence scores
- **Intent Detection**: Classify queries as learning, debugging, comparison, etc.
- **Pain Level Detection**: Identify frustration signals in queries
- **Enthusiasm Detection**: Spot positive engagement signals

## Screenshots

The dashboard features:
- 🎯 Intent badges with confidence scores
- 😤 Pain level indicators (None → Critical)
- 🌟 Enthusiasm meters
- 💡 Color-coded concept badges
- 📊 Detailed analysis with confidence bars

## Installation

```bash
# Clone/navigate to the directory
cd intent-dashboard

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python3 -m spacy download en_core_web_sm

# Download NLTK data
python3 -c "import nltk; nltk.download('vader_lexicon')"
```

## Usage

```bash
# Run the dashboard
streamlit run app.py

# The dashboard will open at http://localhost:8501
```

## Sentiment Methods

The dashboard supports three sentiment analysis methods:

1. **Combined** (default): Weighted combination of rules and VADER
2. **Rules**: Fast pattern-based detection for tech contexts
3. **VADER**: Lexicon-based sentiment analysis

## Example Queries

Try these to see the dashboard in action:

- "I love using React, it's the best framework!"
- "DON'T USE MongoDB in production, it's terrible"
- "How do I fix this Django error with migrations?"
- "We're switching from Java to Kotlin, finally!"
- "Python is amazing but JavaScript sucks for backend"

## Tech Stack

- **Streamlit**: Web framework
- **spaCy**: NLP (NER, noun phrases)
- **NLTK**: VADER sentiment analysis
- **pandas**: Data handling for batch processing

## Project Structure

```
intent-dashboard/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── utils/
│   └── extractor.py    # Core extraction logic
└── README.md           # This file
```

## Related

This dashboard uses extraction logic from the topic-classifier prototype. See `../topic-classifier/` for the underlying algorithms.
