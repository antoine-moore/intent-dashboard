"""
Concept & Intent Extractor - Adapted from topic-classifier.

Provides:
- Concept extraction with sentiment
- Intent detection with pain/enthusiasm levels
"""

import re
import time
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import Counter
from enum import Enum

# ============================================================================
# Lazy Loading
# ============================================================================

_nlp = None
_vader = None


def get_nlp():
    """Lazy load spaCy model."""
    global _nlp
    if _nlp is None:
        import spacy
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spaCy model...")
            import subprocess
            subprocess.run(["python3", "-m", "spacy", "download", "en_core_web_sm"])
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


def get_vader():
    """Lazy load VADER sentiment analyzer."""
    global _vader
    if _vader is None:
        try:
            from nltk.sentiment.vader import SentimentIntensityAnalyzer
            import nltk
            try:
                _vader = SentimentIntensityAnalyzer()
            except LookupError:
                nltk.download('vader_lexicon', quiet=True)
                _vader = SentimentIntensityAnalyzer()
        except ImportError:
            return None
    return _vader


# ============================================================================
# Tech & Sentiment Patterns
# ============================================================================

KNOWN_TECH = {
    # Languages
    "python", "javascript", "typescript", "java", "rust", "go", "golang", "ruby",
    "php", "swift", "kotlin", "scala", "c++", "c#", "csharp",
    # Frontend
    "react", "vue", "angular", "svelte", "nextjs", "next.js", "nuxt", "gatsby",
    "html", "css", "sass", "tailwind", "bootstrap",
    # Backend
    "fastapi", "django", "flask", "express", "nestjs", "spring", "rails",
    "node", "nodejs", "deno", "bun",
    # Databases
    "postgresql", "postgres", "mysql", "mongodb", "redis", "elasticsearch",
    "sqlite", "dynamodb", "cassandra", "neo4j", "graphql",
    # Cloud/Infra
    "aws", "gcp", "azure", "docker", "kubernetes", "k8s", "terraform",
    "lambda", "ec2", "s3", "ecs", "eks", "fargate",
    # Tools
    "git", "github", "gitlab", "jenkins", "circleci", "datadog", "grafana",
    "nginx", "apache", "webpack", "vite", "babel",
    # Concepts
    "api", "rest", "grpc", "websocket", "microservices", "serverless",
    "ci/cd", "devops", "mlops", "machine learning", "deep learning",
}

TECH_PATTERNS = [
    r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b',  # CamelCase: FastAPI, PostgreSQL
    r'\b[A-Z]{2,}[a-z]*\b',               # Acronyms: AWS, API, SQL
    r'\b\w+\.js\b',                        # JS frameworks: Next.js, Vue.js
    r'\b\w+(?:DB|SQL|MQ|API|ML|AI)\b',    # Common suffixes
]

NEGATIVE_PATTERNS = [
    r"(?:don'?t|do\s+not|never|avoid|stop|quit|hate|dislike)\s+(?:use|using|want|like|recommend)?\s*",
    r"(?:terrible|awful|bad|broken|deprecated|outdated|legacy|nightmare|pain|sucks?|worst)\s+",
    r"(?:switch|migrate|mov(?:e|ing)|get\s+away)\s+(?:from|off)\s+",
    r"(?:instead\s+of|rather\s+than|over)\s+",
    r"(?:dump(?:ed|ing)?|abandon(?:ed|ing)?|drop(?:ped|ping)?)\s+",
    r"(?:frustrat|annoy|disappoint|hate|detest)",
]

POSITIVE_PATTERNS = [
    r"(?:love|prefer|recommend|enjoy|like|embrace)\s+(?:using\s+)?",
    r"(?:is\s+)?(?:great|awesome|amazing|excellent|fantastic|best|perfect|solid|reliable)\s*",
    r"(?:chose|chosen|picked|adopted)\s+",
    r"(?:finally|happily|glad(?:ly)?)\s+(?:using|switched\s+to|moved\s+to)\s+",
]

NEUTRAL_VERBS = ['fix', 'debug', 'error', 'issue', 'problem', 'help', 'how', 'what', 'why', 'when']


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class ConceptWithSentiment:
    """A concept with its sentiment/polarity."""
    concept: str
    polarity: float  # -1 (negative) to +1 (positive), 0 = neutral
    confidence: float
    method: str
    context: str
    signals: List[str] = field(default_factory=list)

    @property
    def sentiment_label(self) -> str:
        if self.polarity > 0.2:
            return "positive"
        elif self.polarity < -0.2:
            return "negative"
        return "neutral"


class Intent(Enum):
    LEARNING = "learning"
    IMPLEMENTATION = "implementation"
    DEBUGGING = "debugging"
    COMPARISON = "comparison"
    OPTIMIZATION = "optimization"
    MIGRATION = "migration"
    EXPLORATION = "exploration"
    UNKNOWN = "unknown"


class PainLevel(Enum):
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class EnthusiasmLevel(Enum):
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    PASSIONATE = 4


@dataclass
class IntentResult:
    """Result of intent detection."""
    primary_intent: Intent
    confidence: float
    secondary_intents: List[Intent]
    pain_level: PainLevel
    pain_signals: List[str]
    enthusiasm_level: EnthusiasmLevel
    enthusiasm_signals: List[str]


# ============================================================================
# Intent Patterns
# ============================================================================

INTENT_PATTERNS = {
    Intent.LEARNING: [
        r'\b(tutorial|learn|beginner|getting\s+started|introduction|basics)\b',
        r'\b(how\s+to|how\s+do\s+i|what\s+is|explain|understand)\b',
        r'\b(course|guide|documentation|docs|example|sample)\b',
        r'\b(new\s+to|first\s+time|never\s+used)\b',
    ],
    Intent.IMPLEMENTATION: [
        r'\b(setup|set\s+up|install|configure|integrate|implement)\b',
        r'\b(create|build|make|deploy|add|connect)\b',
        r'\b(step\s+by\s+step|walkthrough)\b',
    ],
    Intent.DEBUGGING: [
        r'\b(error|exception|bug|issue|problem|broken)\b',
        r'\b(not\s+working|doesn\'?t\s+work|won\'?t\s+work|failed|failing)\b',
        r'\b(fix|solve|resolve|debug|troubleshoot)\b',
        r'\b(why\s+is|why\s+does|why\s+won\'?t|why\s+can\'?t)\b',
        r'\b(crash|hang|freeze|timeout|memory\s+leak)\b',
    ],
    Intent.COMPARISON: [
        r'\b(vs|versus|compared?\s+to|difference\s+between)\b',
        r'\b(better|best|alternative|instead\s+of|or)\b',
        r'\b(which\s+is|should\s+i\s+use|pros?\s+and\s+cons?)\b',
    ],
    Intent.OPTIMIZATION: [
        r'\b(performance|optimize|optimization|faster|speed\s+up)\b',
        r'\b(slow|bottleneck|improve|efficient|scale|scaling)\b',
        r'\b(memory|cpu|latency|throughput|cache)\b',
    ],
    Intent.MIGRATION: [
        r'\b(migrate|migration|upgrade|update|switch\s+from)\b',
        r'\b(move\s+to|moving\s+from|transition|convert)\b',
        r'\b(from\s+\w+\s+to\s+\w+)\b',
        r'\b(replace|replacing|deprecated)\b',
    ],
    Intent.EXPLORATION: [
        r'\b(what\s+are|any\s+good|recommend|suggestions?)\b',
        r'\b(looking\s+for|trying\s+to\s+find|options?)\b',
        r'\b(popular|trending|modern|latest)\b',
    ],
}

FRUSTRATION_PATTERNS = [
    (r'\b(hate|terrible|awful|nightmare|pain|sucks?|worst)\b', 3),
    (r'\b(frustrated?|frustrating|annoying|annoyed)\b', 3),
    (r'\b(spent\s+hours?|been\s+trying|can\'?t\s+figure)\b', 2),
    (r'\b(nothing\s+works?|everything\s+is\s+broken)\b', 3),
    (r'\b(give\s+up|giving\s+up|about\s+to\s+quit)\b', 4),
    (r'\bplease\s+help\b', 2),
    (r'\b(desperate|desperately)\b', 3),
]

ENTHUSIASM_PATTERNS = [
    (r'\b(love|loving|loved)\s+\w+', 3),
    (r'\b(amazing|awesome|incredible|fantastic|brilliant)\b', 2),
    (r'\b(best\s+thing|game\s+changer|life\s+saver)\b', 3),
    (r'\b(so\s+good|really\s+good|very\s+good)\b', 2),
    (r'\b(excited|exciting|can\'?t\s+wait)\b', 2),
]


# ============================================================================
# Extraction Functions
# ============================================================================

def clean_concept(text: str) -> str:
    """Normalize a concept string."""
    text = re.sub(r'^(a|an|the|my|your|this|that)\s+', '', text.lower().strip())
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def is_meaningful(concept: str) -> bool:
    """Filter out low-value concepts."""
    concept = concept.lower().strip()
    
    if len(concept) < 2:
        return False
    
    stopwords = {
        'i', 'me', 'my', 'we', 'our', 'you', 'your', 'it', 'its', 'this', 'that',
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'must', 'can', 'need', 'want', 'use', 'used',
        'get', 'got', 'make', 'made', 'try', 'tried', 'using', 'getting',
        'to', 'from', 'for', 'with', 'in', 'on', 'at', 'by', 'of', 'as',
        'and', 'or', 'but', 'so', 'if', 'then', 'than', 'when', 'where',
        'way', 'thing', 'something', 'anything', 'everything', 'nothing',
        'problem', 'issue', 'error', 'question', 'answer', 'help', 'thanks',
        'example', 'code', 'file', 'data', 'value', 'result', 'output', 'input',
        'time', 'work', 'working', 'trying', 'looking',
        'love', 'hate', 'like', 'prefer', 'best', 'worst', 'good', 'bad',
        'great', 'terrible', 'awesome', 'awful', 'amazing', 'sucks',
        'how', 'what', 'why', 'who', 'which', 'where', 'when',
        're', 'don', 't', 's', 've', 'll', 'd',
    }
    
    if concept in stopwords:
        return False
    
    if re.match(r'^[\d\.\-\+]+$', concept):
        return False
    
    return True


def get_context_window(text: str, concept: str, window_size: int = 50) -> str:
    """Get text around a concept mention."""
    text_lower = text.lower()
    concept_lower = concept.lower()
    
    pos = text_lower.find(concept_lower)
    if pos == -1:
        for word in concept_lower.split():
            pos = text_lower.find(word)
            if pos != -1:
                break
    
    if pos == -1:
        return text[:100]
    
    start = max(0, pos - window_size)
    end = min(len(text), pos + len(concept) + window_size)
    return text[start:end]


def detect_sentiment_rules(text: str, concept: str) -> Tuple[float, List[str]]:
    """Rule-based sentiment detection."""
    text_lower = text.lower()
    concept_lower = concept.lower()
    signals = []
    
    # Use a tight window to avoid sentiment bleeding from other concepts
    concept_window = get_context_window(text_lower, concept_lower, window_size=25)
    
    # Check negative patterns - use tight proximity (0-15 chars)
    for pattern in NEGATIVE_PATTERNS:
        full_pattern = pattern + r".{0,15}" + re.escape(concept_lower)
        if re.search(full_pattern, concept_window, re.IGNORECASE):
            signals.append(f"neg_before:{pattern[:15]}")
        full_pattern = re.escape(concept_lower) + r".{0,15}" + pattern
        if re.search(full_pattern, concept_window, re.IGNORECASE):
            signals.append(f"neg_after:{pattern[:15]}")
    
    # Check positive patterns - use tight proximity (0-15 chars)
    for pattern in POSITIVE_PATTERNS:
        full_pattern = pattern + r".{0,15}" + re.escape(concept_lower)
        if re.search(full_pattern, concept_window, re.IGNORECASE):
            signals.append(f"pos_before:{pattern[:15]}")
        full_pattern = re.escape(concept_lower) + r".{0,15}" + pattern
        if re.search(full_pattern, concept_window, re.IGNORECASE):
            signals.append(f"pos_after:{pattern[:15]}")
    
    # Direct love/hate detection with very tight proximity
    if re.search(r'\blove\s+(?:using\s+)?' + re.escape(concept_lower), concept_window):
        signals.append("direct_love")
    if re.search(r'\bhate\s+(?:using\s+)?' + re.escape(concept_lower), concept_window):
        signals.append("direct_hate")
    
    # Switch from/to patterns
    from_to_match = re.search(
        r"(?:switch(?:ing)?|migrat(?:e|ing)|mov(?:e|ing))?\s*from\s+(\w+)\s+to\s+(\w+)",
        text_lower
    )
    
    if from_to_match:
        from_tech = from_to_match.group(1)
        to_tech = from_to_match.group(2)
        if concept_lower == from_tech or concept_lower in from_tech:
            signals.append("switch_source")
        if concept_lower == to_tech or concept_lower in to_tech:
            signals.append("switch_target")
    
    # Calculate polarity
    score = 0.0
    for signal in signals:
        if signal.startswith('neg_'):
            score -= 0.4
        elif signal.startswith('pos_'):
            score += 0.4
        elif signal in ('switch_source', 'instead_of', 'avoid'):
            score -= 0.8
        elif signal in ('switch_target', 'prefer'):
            score += 0.8
        elif signal == 'direct_love':
            score += 0.9
        elif signal == 'direct_hate':
            score -= 0.9
    
    polarity = max(-1.0, min(1.0, score))
    return polarity, signals


def detect_sentiment_vader(text: str, concept: str) -> Tuple[float, float]:
    """VADER sentiment on context window."""
    vader = get_vader()
    if vader is None:
        return 0.0, 0.0
    
    # Use tight window to avoid sentiment bleeding
    window = get_context_window(text, concept, window_size=30)
    scores = vader.polarity_scores(window)
    polarity = scores['compound']
    confidence = abs(polarity)
    return polarity, confidence


def extract_concepts(text: str) -> List[str]:
    """Extract concepts using NER, noun phrases, and tech patterns."""
    nlp = get_nlp()
    doc = nlp(text)
    
    concepts = set()
    
    # Named entities
    for ent in doc.ents:
        cleaned = clean_concept(ent.text)
        if is_meaningful(cleaned):
            concepts.add(cleaned)
    
    # Noun phrases
    for chunk in doc.noun_chunks:
        cleaned = clean_concept(chunk.text)
        if is_meaningful(cleaned):
            concepts.add(cleaned)
    
    # Tech patterns
    for pattern in TECH_PATTERNS:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            cleaned = match.lower().strip()
            if is_meaningful(cleaned):
                concepts.add(cleaned)
    
    # Known tech terms
    words = re.findall(r'\b\w+(?:\.\w+)?\b', text.lower())
    for word in words:
        if word in KNOWN_TECH:
            concepts.add(word)
    
    return list(concepts)


def extract_with_sentiment(text: str, method: str = "combined") -> List[ConceptWithSentiment]:
    """Extract concepts with sentiment analysis."""
    concepts = extract_concepts(text)
    output = []
    
    for concept in concepts:
        context = get_context_window(text, concept)
        
        if method == "rules":
            polarity, signals = detect_sentiment_rules(text, concept)
            confidence = 0.7 if signals else 0.3
        elif method == "vader":
            polarity, confidence = detect_sentiment_vader(text, concept)
            signals = [f"vader:{polarity:.2f}"]
        elif method == "combined":
            rule_pol, rule_signals = detect_sentiment_rules(text, concept)
            vader_pol, vader_conf = detect_sentiment_vader(text, concept)
            
            # Strong signals (direct love/hate, switch) should dominate
            has_strong_signal = any(s in ('direct_love', 'direct_hate', 'switch_source', 'switch_target') 
                                    for s in rule_signals)
            
            if has_strong_signal:
                # Rules dominate when strong signal detected
                weights = [(rule_pol, 0.85), (vader_pol, 0.15)]
            else:
                weights = [
                    (rule_pol, 0.6 if rule_signals else 0.2),
                    (vader_pol, 0.4),
                ]
            total_weight = sum(w for _, w in weights)
            polarity = sum(p * w for p, w in weights) / total_weight if total_weight > 0 else 0
            
            signals = rule_signals + [f"vader:{vader_pol:.2f}"]
            confidence = min(0.9, (len(rule_signals) * 0.25 + vader_conf))
        else:
            raise ValueError(f"Unknown method: {method}")
        
        output.append(ConceptWithSentiment(
            concept=concept,
            polarity=round(polarity, 2),
            confidence=round(confidence, 2),
            method=method,
            context=context,
            signals=signals,
        ))
    
    # Sort by confidence descending
    output.sort(key=lambda x: -x.confidence)
    return output


def detect_intent(text: str) -> IntentResult:
    """Detect primary intent and pain/enthusiasm levels."""
    text_lower = text.lower()
    
    # Score each intent
    intent_scores = {}
    for intent, patterns in INTENT_PATTERNS.items():
        score = 0
        for pattern in patterns:
            matches = re.findall(pattern, text_lower)
            score += len(matches)
        intent_scores[intent] = score
    
    # Determine primary intent
    if all(s == 0 for s in intent_scores.values()):
        primary = Intent.UNKNOWN
        confidence = 0.0
    else:
        primary = max(intent_scores, key=intent_scores.get)
        max_score = intent_scores[primary]
        total_score = sum(intent_scores.values())
        confidence = max_score / total_score if total_score > 0 else 0.0
    
    # Secondary intents
    secondary = [
        intent for intent, score in intent_scores.items()
        if score > 0 and intent != primary
    ]
    
    # Pain level
    pain_score = 0
    pain_signals = []
    for pattern, weight in FRUSTRATION_PATTERNS:
        if re.search(pattern, text_lower):
            pain_score += weight
            pain_signals.append(pattern[:25])
    
    if pain_score == 0:
        pain_level = PainLevel.NONE
    elif pain_score <= 2:
        pain_level = PainLevel.LOW
    elif pain_score <= 4:
        pain_level = PainLevel.MEDIUM
    elif pain_score <= 6:
        pain_level = PainLevel.HIGH
    else:
        pain_level = PainLevel.CRITICAL
    
    # Enthusiasm level
    enthusiasm_score = 0
    enthusiasm_signals = []
    for pattern, weight in ENTHUSIASM_PATTERNS:
        if re.search(pattern, text_lower):
            enthusiasm_score += weight
            enthusiasm_signals.append(pattern[:25])
    
    if enthusiasm_score == 0:
        enthusiasm_level = EnthusiasmLevel.NONE
    elif enthusiasm_score <= 2:
        enthusiasm_level = EnthusiasmLevel.LOW
    elif enthusiasm_score <= 4:
        enthusiasm_level = EnthusiasmLevel.MEDIUM
    elif enthusiasm_score <= 6:
        enthusiasm_level = EnthusiasmLevel.HIGH
    else:
        enthusiasm_level = EnthusiasmLevel.PASSIONATE
    
    return IntentResult(
        primary_intent=primary,
        confidence=round(confidence, 2),
        secondary_intents=secondary,
        pain_level=pain_level,
        pain_signals=pain_signals,
        enthusiasm_level=enthusiasm_level,
        enthusiasm_signals=enthusiasm_signals,
    )


# ============================================================================
# Batch Processing
# ============================================================================

def process_batch(queries: List[str], sentiment_method: str = "combined") -> List[Dict]:
    """Process multiple queries and return results."""
    results = []
    for query in queries:
        concepts = extract_with_sentiment(query, method=sentiment_method)
        intent = detect_intent(query)
        
        results.append({
            "query": query,
            "concepts": concepts,
            "intent": intent,
        })
    
    return results
