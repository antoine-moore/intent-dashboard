"""
Intent & Concept Extraction Dashboard

A Streamlit dashboard for analyzing query intent and extracting concepts
with sentiment analysis.
"""

import streamlit as st
import pandas as pd
from utils.extractor import (
    extract_with_sentiment,
    detect_intent,
    process_batch,
    Intent,
    PainLevel,
    EnthusiasmLevel,
)

# ============================================================================
# Page Config
# ============================================================================

st.set_page_config(
    page_title="Query Intent Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .sentiment-positive {
        background-color: #d4edda;
        color: #155724;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        font-size: 0.85rem;
        font-weight: 500;
        display: inline-block;
        margin: 0.1rem;
    }
    .sentiment-negative {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        font-size: 0.85rem;
        font-weight: 500;
        display: inline-block;
        margin: 0.1rem;
    }
    .sentiment-neutral {
        background-color: #e9ecef;
        color: #495057;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        font-size: 0.85rem;
        font-weight: 500;
        display: inline-block;
        margin: 0.1rem;
    }
    .intent-badge {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.4rem 1rem;
        border-radius: 0.5rem;
        font-size: 1rem;
        font-weight: 600;
        display: inline-block;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 0.75rem;
        padding: 1.25rem;
        margin-bottom: 1rem;
        border-left: 4px solid #667eea;
    }
    .pain-none { border-left-color: #28a745; }
    .pain-low { border-left-color: #ffc107; }
    .pain-medium { border-left-color: #fd7e14; }
    .pain-high { border-left-color: #dc3545; }
    .pain-critical { border-left-color: #721c24; }
    .concept-card {
        background: white;
        border: 1px solid #e9ecef;
        border-radius: 0.5rem;
        padding: 1rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .confidence-bar {
        height: 6px;
        background: #e9ecef;
        border-radius: 3px;
        overflow: hidden;
        margin-top: 0.5rem;
    }
    .confidence-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 3px;
    }
    .example-query {
        background: #f0f4ff;
        border: 1px solid #c3d0ff;
        border-radius: 0.5rem;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        cursor: pointer;
        transition: all 0.2s;
    }
    .example-query:hover {
        background: #e0e8ff;
        border-color: #a3b5ff;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# Sidebar
# ============================================================================

with st.sidebar:
    st.markdown("## ⚙️ Options")
    
    sentiment_method = st.selectbox(
        "Sentiment Method",
        ["combined", "rules", "vader"],
        help="Method for sentiment analysis"
    )
    
    st.markdown("---")
    
    st.markdown("## 📚 Example Queries")
    st.markdown("Click to try:")
    
    examples = [
        "I love using React, it's the best framework!",
        "DON'T USE MongoDB in production, it's terrible",
        "How do I fix this Django error with migrations?",
        "We're switching from Java to Kotlin, finally!",
        "Python is amazing but JavaScript sucks for backend",
        "Avoid using MySQL, prefer PostgreSQL instead",
        "React vs Vue vs Angular - which is best?",
        "HELP!! Production is down, nothing works",
        "Looking for advanced Kubernetes deep dive",
        "Setup Next.js with TypeScript and Prisma",
    ]
    
    selected_example = None
    for ex in examples:
        if st.button(ex[:40] + "..." if len(ex) > 40 else ex, key=ex, use_container_width=True):
            selected_example = ex
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This dashboard analyzes text queries to extract:
    - **Concepts** with sentiment (positive/negative/neutral)
    - **Intent** classification (learning, debugging, etc.)
    - **Pain level** detection
    - **Enthusiasm** signals
    """)


# ============================================================================
# Main Content
# ============================================================================

st.markdown('<p class="main-header">🔍 Query Intent Analyzer</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Extract concepts, sentiment, and intent from text queries</p>', unsafe_allow_html=True)

# Input tabs
tab1, tab2 = st.tabs(["Single Query", "Batch Processing"])

with tab1:
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Use selected example if any
        default_text = selected_example or ""
        query = st.text_area(
            "Enter your query",
            value=default_text,
            height=100,
            placeholder="e.g., I love using React for building UIs, but hate CSS debugging",
            key="single_query"
        )
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        analyze_btn = st.button("🚀 Analyze", type="primary", use_container_width=True)

    if analyze_btn and query.strip():
        with st.spinner("Analyzing..."):
            # Extract concepts
            concepts = extract_with_sentiment(query, method=sentiment_method)
            intent_result = detect_intent(query)
        
        # Results layout
        st.markdown("---")
        
        # Intent & Signals Row
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 🎯 Intent")
            intent_name = intent_result.primary_intent.value.upper()
            confidence_pct = int(intent_result.confidence * 100)
            st.markdown(f'<span class="intent-badge">{intent_name}</span> <span style="color:#666">({confidence_pct}%)</span>', unsafe_allow_html=True)
            
            if intent_result.secondary_intents:
                secondary = [i.value for i in intent_result.secondary_intents[:2]]
                st.caption(f"Also: {', '.join(secondary)}")
        
        with col2:
            st.markdown("### 😤 Pain Level")
            pain_emoji = {
                PainLevel.NONE: "😊",
                PainLevel.LOW: "😐",
                PainLevel.MEDIUM: "😕",
                PainLevel.HIGH: "😤",
                PainLevel.CRITICAL: "🔥",
            }
            pain_colors = {
                PainLevel.NONE: "#28a745",
                PainLevel.LOW: "#ffc107",
                PainLevel.MEDIUM: "#fd7e14",
                PainLevel.HIGH: "#dc3545",
                PainLevel.CRITICAL: "#721c24",
            }
            emoji = pain_emoji[intent_result.pain_level]
            color = pain_colors[intent_result.pain_level]
            st.markdown(f'<span style="font-size:2rem">{emoji}</span> <span style="color:{color};font-weight:600">{intent_result.pain_level.name}</span>', unsafe_allow_html=True)
            
            if intent_result.pain_signals:
                st.caption(f"Signals: {len(intent_result.pain_signals)}")
        
        with col3:
            st.markdown("### 🌟 Enthusiasm")
            enth_emoji = {
                EnthusiasmLevel.NONE: "😐",
                EnthusiasmLevel.LOW: "🙂",
                EnthusiasmLevel.MEDIUM: "😀",
                EnthusiasmLevel.HIGH: "🤩",
                EnthusiasmLevel.PASSIONATE: "💖",
            }
            enth_colors = {
                EnthusiasmLevel.NONE: "#666",
                EnthusiasmLevel.LOW: "#28a745",
                EnthusiasmLevel.MEDIUM: "#20c997",
                EnthusiasmLevel.HIGH: "#6f42c1",
                EnthusiasmLevel.PASSIONATE: "#e83e8c",
            }
            emoji = enth_emoji[intent_result.enthusiasm_level]
            color = enth_colors[intent_result.enthusiasm_level]
            st.markdown(f'<span style="font-size:2rem">{emoji}</span> <span style="color:{color};font-weight:600">{intent_result.enthusiasm_level.name}</span>', unsafe_allow_html=True)
            
            if intent_result.enthusiasm_signals:
                st.caption(f"Signals: {len(intent_result.enthusiasm_signals)}")
        
        st.markdown("---")
        
        # Concepts
        st.markdown("### 💡 Extracted Concepts")
        
        if concepts:
            # Summary badges at top
            positive = [c for c in concepts if c.sentiment_label == "positive"]
            negative = [c for c in concepts if c.sentiment_label == "negative"]
            neutral = [c for c in concepts if c.sentiment_label == "neutral"]
            
            badge_html = ""
            for c in positive:
                badge_html += f'<span class="sentiment-positive">✓ {c.concept}</span> '
            for c in negative:
                badge_html += f'<span class="sentiment-negative">✗ {c.concept}</span> '
            for c in neutral:
                badge_html += f'<span class="sentiment-neutral">• {c.concept}</span> '
            
            st.markdown(badge_html, unsafe_allow_html=True)
            
            # Detailed cards
            st.markdown("<br>", unsafe_allow_html=True)
            
            with st.expander("📊 Detailed Analysis", expanded=True):
                for concept in concepts:
                    sentiment_class = f"sentiment-{concept.sentiment_label}"
                    polarity_display = f"+{concept.polarity:.2f}" if concept.polarity > 0 else f"{concept.polarity:.2f}"
                    
                    col1, col2, col3 = st.columns([2, 1, 1])
                    
                    with col1:
                        st.markdown(f"**{concept.concept}**")
                        st.caption(f'Context: "...{concept.context[:60]}..."')
                    
                    with col2:
                        st.markdown(f'<span class="{sentiment_class}">{concept.sentiment_label.upper()}</span>', unsafe_allow_html=True)
                        st.caption(f"Polarity: {polarity_display}")
                    
                    with col3:
                        st.progress(concept.confidence)
                        st.caption(f"Confidence: {int(concept.confidence * 100)}%")
                    
                    st.markdown("---")
        else:
            st.info("No concepts extracted. Try a more detailed query.")


with tab2:
    st.markdown("### Batch Processing")
    st.markdown("Enter multiple queries, one per line:")
    
    batch_input = st.text_area(
        "Queries",
        height=200,
        placeholder="How to learn React?\nDjango vs FastAPI which is better?\nFix MongoDB connection timeout error",
        key="batch_input"
    )
    
    if st.button("🚀 Analyze All", type="primary"):
        queries = [q.strip() for q in batch_input.strip().split('\n') if q.strip()]
        
        if queries:
            with st.spinner(f"Analyzing {len(queries)} queries..."):
                results = process_batch(queries, sentiment_method=sentiment_method)
            
            st.markdown(f"### Results ({len(results)} queries)")
            
            # Summary table
            table_data = []
            for r in results:
                intent = r["intent"]
                concepts = r["concepts"]
                
                pos_concepts = [c.concept for c in concepts if c.sentiment_label == "positive"]
                neg_concepts = [c.concept for c in concepts if c.sentiment_label == "negative"]
                
                table_data.append({
                    "Query": r["query"][:50] + "..." if len(r["query"]) > 50 else r["query"],
                    "Intent": intent.primary_intent.value,
                    "Pain": intent.pain_level.name,
                    "Enthusiasm": intent.enthusiasm_level.name,
                    "Positive": ", ".join(pos_concepts[:3]) or "-",
                    "Negative": ", ".join(neg_concepts[:3]) or "-",
                    "Total Concepts": len(concepts),
                })
            
            df = pd.DataFrame(table_data)
            st.dataframe(df, use_container_width=True)
            
            # Download option
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name="query_analysis.csv",
                mime="text/csv",
            )
            
            # Expandable details
            with st.expander("🔍 Detailed Results"):
                for i, r in enumerate(results):
                    st.markdown(f"#### Query {i+1}: {r['query'][:60]}...")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"**Intent:** {r['intent'].primary_intent.value}")
                        st.markdown(f"**Pain:** {r['intent'].pain_level.name}")
                    with col2:
                        st.markdown(f"**Enthusiasm:** {r['intent'].enthusiasm_level.name}")
                        st.markdown(f"**Concepts:** {len(r['concepts'])}")
                    
                    if r['concepts']:
                        badges = ""
                        for c in r['concepts']:
                            css_class = f"sentiment-{c.sentiment_label}"
                            badges += f'<span class="{css_class}">{c.concept}</span> '
                        st.markdown(badges, unsafe_allow_html=True)
                    
                    st.markdown("---")
        else:
            st.warning("Please enter at least one query.")


# Footer
st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#666;font-size:0.9rem">'
    'Built with Streamlit • Concept extraction powered by spaCy & NLTK'
    '</p>',
    unsafe_allow_html=True
)
