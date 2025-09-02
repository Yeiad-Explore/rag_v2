import streamlit as st
import requests
import json
import time
from datetime import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List

# FastAPI backend URL
API_URL = "http://localhost:8000"

# Page config
st.set_page_config(
    page_title="🧠 Advanced RAG Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .intent-badge {
        background-color: #e3f2fd;
        color: #1565c0;
        padding: 0.25rem 0.5rem;
        border-radius: 15px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .citation-card {
        background-color: #f8f9fa;
        border-left: 4px solid #007bff;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
    }
    .processing-step {
        background-color: #e8f5e8;
        color: #2e7d32;
        padding: 0.25rem 0.5rem;
        margin: 0.25rem;
        border-radius: 5px;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# Title with gradient background
st.markdown("""
<div class="main-header">
    <h1>🧠 Advanced RAG Agent</h1>
    <p>Powered by LangGraph with Hybrid Search, Re-ranking & Smart Routing</p>
</div>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'llm_options' not in st.session_state:
    st.session_state.llm_options = {}
if 'processing_analytics' not in st.session_state:
    st.session_state.processing_analytics = []

# Load LLM options
@st.cache_data(ttl=300)
def load_llm_options():
    try:
        response = requests.get(f"{API_URL}/llm-options", timeout=5)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return {
        "providers": {
            "openai": {"models": ["gpt-4o", "gpt-4o-mini"], "default": "gpt-4o-mini"},
            "groq": {"models": ["deepseek-r1-distill-llama-70b"], "default": "deepseek-r1-distill-llama-70b"},
            "gemini": {"models": ["gemini-1.5-pro", "gemini-1.5-flash"], "default": "gemini-1.5-flash"}
        }
    }

# Sidebar
with st.sidebar:
    st.header("🔧 System Control")
    
    # System Status
    try:
        response = requests.get(f"{API_URL}/status", timeout=5)
        if response.status_code == 200:
            status_data = response.json()
            if status_data["status"] == "ready":
                st.success("✅ Advanced RAG System Ready")
                if "current_llm" in status_data:
                    current_llm = status_data["current_llm"]
                    st.info(f"🤖 Current LLM: {current_llm['provider']} ({current_llm['model']})")
            else:
                st.warning("⚠️ System Initializing")
        else:
            st.error("❌ API Connection Error")
    except:
        st.error("❌ Cannot connect to backend")
        st.error("Ensure FastAPI server is running on localhost:8000")
    
    st.markdown("---")
    
    # LLM Configuration
    st.header("🤖 LLM Settings")
    llm_options = load_llm_options()
    st.session_state.llm_options = llm_options
    
    providers = list(llm_options["providers"].keys())
    selected_provider = st.selectbox("Provider:", providers, key="provider_select")
    
    if selected_provider in llm_options["providers"]:
        models = llm_options["providers"][selected_provider]["models"]
        default_model = llm_options["providers"][selected_provider]["default"]
        selected_model = st.selectbox(
            "Model:",
            models,
            index=models.index(default_model) if default_model in models else 0,
            key="model_select"
        )
    
    # Advanced Settings
    st.markdown("---")
    st.header("⚙️ Advanced Settings")
    use_citations = st.checkbox("Enable Citations", value=True)
    max_citations = st.slider("Max Citations", 1, 10, 5)
    
    # Analytics Toggle
    show_analytics = st.checkbox("Show Processing Analytics", value=False)
    
    st.markdown("---")
    st.markdown("**📁 Supported Files:**")
    st.markdown("- PDF documents")
    st.markdown("- Excel files (.xlsx, .xls)")
    st.markdown("- Place files in `pdfs` folder")

# Main interface
col1, col2 = st.columns([2, 1])

with col1:
    st.header("💭 Ask Your Question")
    
    # Question input with examples
    example_questions = [
        "What are the key findings in the research documents?",
        "Analyze the sales data trends from the spreadsheet",
        "Compare the performance metrics across different quarters",
        "Summarize the main conclusions from all documents"
    ]
    
    selected_example = st.selectbox("💡 Example Questions:", [""] + example_questions)
    
    question = st.text_area(
        "Your Question:",
        value=selected_example,
        placeholder="Ask anything about your documents and data...",
        height=100,
        key="question_input"
    )
    
    # Submit button
    col_submit, col_clear = st.columns([1, 1])
    with col_submit:
        submitted = st.button("🚀 Ask Question", type="primary", use_container_width=True)
    with col_clear:
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.processing_analytics = []
            st.rerun()

with col2:
    st.header("📊 Query Insights")
    
    if st.session_state.chat_history:
        # Intent distribution
        intents = [chat.get("intent", "unknown") for chat in st.session_state.chat_history]
        intent_counts = pd.Series(intents).value_counts()
        
        fig_intent = px.pie(
            values=intent_counts.values,
            names=intent_counts.index,
            title="Query Intent Distribution"
        )
        fig_intent.update_layout(height=300)
        st.plotly_chart(fig_intent, use_container_width=True)
        
        # Confidence scores
        if len(st.session_state.chat_history) >= 3:
            confidence_scores = [chat.get("confidence_score", 0) for chat in st.session_state.chat_history[-10:]]
            fig_confidence = px.line(
                y=confidence_scores,
                title="Recent Confidence Scores",
                labels={"y": "Confidence", "index": "Query #"}
            )
            fig_confidence.update_layout(height=200)
            st.plotly_chart(fig_confidence, use_container_width=True)
    else:
        st.info("Ask questions to see analytics!")

# Process question
if submitted and question.strip():
    with st.spinner("🧠 Processing with Advanced RAG..."):
        start_time = time.time()
        
        try:
            # Prepare request
            payload = {
                "question": question,
                "llm_provider": selected_provider,
                "model_name": selected_model,
                "use_citations": use_citations,
                "max_citations": max_citations
            }
            
            # Make API call
            response = requests.post(
                f"{API_URL}/ask",
                json=payload,
                timeout=90
            )
            
            processing_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                
                # Add to chat history
                chat_entry = {
                    "question": question,
                    "answer": result["answer"],
                    "intent": result["intent"],
                    "citations": result.get("citations", []),
                    "confidence_score": result.get("confidence_score", 0),
                    "processing_steps": result.get("processing_steps", []),
                    "llm_used": result["llm_used"],
                    "query_expansions": result.get("query_expansions", []),
                    "processing_time": processing_time,
                    "timestamp": datetime.now()
                }
                
                st.session_state.chat_history.append(chat_entry)
                
                # Add to analytics
                st.session_state.processing_analytics.append({
                    "timestamp": datetime.now(),
                    "intent": result["intent"],
                    "confidence": result.get("confidence_score", 0),
                    "processing_time": processing_time,
                    "num_citations": len(result.get("citations", [])),
                    "num_steps": len(result.get("processing_steps", []))
                })
                
                st.success(f"✅ Answer generated in {processing_time:.2f}s using {result['llm_used']}")
                
            else:
                st.error(f"❌ API Error: {response.status_code}")
                if response.text:
                    st.error(response.text)
                    
        except requests.exceptions.Timeout:
            st.error("⏱️ Request timed out. The model might be processing a complex query.")
        except Exception as e:
            st.error(f"💥 Error: {str(e)}")

elif submitted and not question.strip():
    st.warning("⚠️ Please enter a question!")

# Display chat history with enhanced formatting
if st.session_state.chat_history:
    st.markdown("---")
    st.header("💬 Conversation History")
    
    for i, chat in enumerate(reversed(st.session_state.chat_history)):
        with st.container():
            # Question header with timestamp
            col_q, col_time = st.columns([3, 1])
            with col_q:
                st.markdown(f"**❓ Question {len(st.session_state.chat_history) - i}:**")
            with col_time:
                st.markdown(f"*{chat['timestamp'].strftime('%H:%M:%S')}*")
            
            st.markdown(f"*{chat['question']}*")
            
            # Intent and confidence
            col_intent, col_conf = st.columns([2, 1])
            with col_intent:
                st.markdown(f'<span class="intent-badge">{chat["intent"].upper()}</span>', 
                           unsafe_allow_html=True)
            with col_conf:
                confidence_pct = int(chat.get("confidence_score", 0) * 100)
                st.markdown(f"**Confidence:** {confidence_pct}%")
            
            # Answer
            st.markdown("**🤖 Answer:**")
            st.markdown(chat["answer"])
            
            # Processing steps (if analytics enabled)
            if show_analytics and chat.get("processing_steps"):
                with st.expander("🔍 Processing Steps"):
                    for step in chat["processing_steps"]:
                        st.markdown(f'<div class="processing-step">{step}</div>', 
                                  unsafe_allow_html=True)
                    
                    if chat.get("query_expansions"):
                        st.markdown("**Query Expansions:**")
                        for exp in chat["query_expansions"]:
                            st.markdown(f"• {exp}")
            
            # Citations
            if chat.get("citations") and use_citations:
                with st.expander(f"📚 Citations ({len(chat['citations'])})"):
                    for j, citation in enumerate(chat["citations"]):
                        st.markdown(f"""
                        <div class="citation-card">
                            <strong>📄 {citation['source']}</strong>
                            {f" (Page {citation['page']})" if citation.get('page') else ""}
                            {f" - Sheet: {citation['sheet']}" if citation.get('sheet') else ""}
                            <br>
                            <em>Relevance: {citation['relevance_score']:.3f}</em>
                            <br>
                            <small>{citation['content_preview']}</small>
                        </div>
                        """, unsafe_allow_html=True)
            
            # Performance info
            if show_analytics:
                col_perf1, col_perf2 = st.columns(2)
                with col_perf1:
                    st.markdown(f"**⚡ Processing Time:** {chat.get('processing_time', 0):.2f}s")
                with col_perf2:
                    st.markdown(f"**🤖 Model:** {chat.get('llm_used', 'Unknown')}")
            
            st.markdown("---")

# Analytics Dashboard
if show_analytics and st.session_state.processing_analytics:
    st.markdown("---")
    st.header("📈 Processing Analytics")
    
    analytics_df = pd.DataFrame(st.session_state.processing_analytics)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_time = analytics_df['processing_time'].mean()
        st.metric("Avg Processing Time", f"{avg_time:.2f}s")
    
    with col2:
        avg_confidence = analytics_df['confidence'].mean()
        st.metric("Avg Confidence", f"{avg_confidence:.2f}")
    
    with col3:
        total_queries = len(analytics_df)
        st.metric("Total Queries", total_queries)
    
    with col4:
        avg_citations = analytics_df['num_citations'].mean()
        st.metric("Avg Citations", f"{avg_citations:.1f}")
    
    # Processing time trend
    if len(analytics_df) > 1:
        fig_time = px.line(
            analytics_df, 
            y='processing_time',
            title="Processing Time Trend",
            labels={"processing_time": "Time (s)", "index": "Query #"}
        )
        st.plotly_chart(fig_time, use_container_width=True)
    
    # Intent vs Performance
    if len(analytics_df) >= 5:
        fig_scatter = px.scatter(
            analytics_df,
            x='confidence',
            y='processing_time',
            color='intent',
            size='num_citations',
            title="Confidence vs Processing Time by Intent",
            labels={
                "confidence": "Confidence Score",
                "processing_time": "Processing Time (s)"
            }
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

# Footer with system info
st.markdown("---")
col_footer1, col_footer2, col_footer3 = st.columns(3)

with col_footer1:
    st.markdown("**🔧 Features:**")
    st.markdown("✅ Hybrid Search (Semantic + Keyword)")
    st.markdown("✅ Cross-encoder Re-ranking")
    st.markdown("✅ Smart Query Expansion")

with col_footer2:
    st.markdown("**📁 File Support:**")
    st.markdown("📄 PDF Documents")
    st.markdown("📊 Excel Spreadsheets")
    st.markdown("🔄 Multi-format Processing")

with col_footer3:
    st.markdown("**🤖 AI Models:**")
    st.markdown("🧠 OpenAI GPT Series")
    st.markdown("⚡ Groq (DeepSeek/Llama)")
    st.markdown("🌟 Google Gemini")

st.markdown("---")
st.markdown(
    "**💡 Tip:** This advanced RAG system uses LangGraph for intelligent routing, "
    "hybrid search for better retrieval, and cross-encoder re-ranking for improved relevance!"
)