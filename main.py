from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from typing import Optional, Literal, List, Dict, Any, Annotated
import os
import asyncio
from pathlib import Path
import json
import uuid
from datetime import datetime

# Document processing
import PyPDF2
import pandas as pd
from openpyxl import load_workbook

# LangChain & LangGraph
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.documents import Document

# LangGraph components
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from typing_extensions import TypedDict

# Advanced RAG components
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re

# Download NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

app = FastAPI(title="Advanced RAG Agent", description="LangGraph-powered RAG system with routing and advanced features")

# Pydantic models
class QueryIntent(BaseModel):
    intent: Literal["document_qa", "data_analysis", "summarization", "comparison", "general_chat"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    requires_citation: bool = True

class Citation(BaseModel):
    source: str
    page: Optional[int] = None
    sheet: Optional[str] = None
    chunk_id: str
    relevance_score: float
    content_preview: str

class EnhancedResponse(BaseModel):
    answer: str
    intent: str
    citations: List[Citation]
    confidence_score: float
    processing_steps: List[str]
    llm_used: str
    query_expansions: List[str] = []

class QueryRequest(BaseModel):
    question: str
    llm_provider: Literal["openai", "groq", "gemini"] = "openai"
    model_name: Optional[str] = None
    use_citations: bool = True
    max_citations: int = 5

# State definition for LangGraph
class AgentState(TypedDict):
    query: str
    intent: QueryIntent
    original_query: str
    expanded_queries: List[str]
    retrieved_docs: List[Document]
    reranked_docs: List[Document]
    hybrid_results: List[Dict[str, Any]]
    final_answer: str
    citations: List[Citation]
    processing_steps: List[str]
    llm_provider: str
    model_name: Optional[str]
    confidence_score: float

# Global storage
document_store = {}  # {doc_id: {metadata, content, chunks}}
vector_store = None
bm25_index = None
cross_encoder = None
current_llm_config = {"provider": "openai", "model": "gpt-4o-mini"}

class AdvancedRAGAgent:
    def __init__(self):
        self.setup_models()
        self.build_graph()
    
    def setup_models(self):
        """Initialize models and indexes"""
        global cross_encoder
        # Initialize cross-encoder for re-ranking
        cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    def build_graph(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("intent_classification", self.classify_intent)
        workflow.add_node("query_expansion", self.expand_query)
        workflow.add_node("hybrid_retrieval", self.hybrid_retrieval)
        workflow.add_node("rerank_documents", self.rerank_documents)
        workflow.add_node("generate_answer", self.generate_answer)
        workflow.add_node("extract_citations", self.extract_citations)
        
        # Define edges
        workflow.add_edge(START, "intent_classification")
        workflow.add_edge("intent_classification", "query_expansion")
        workflow.add_edge("query_expansion", "hybrid_retrieval")
        workflow.add_edge("hybrid_retrieval", "rerank_documents")
        workflow.add_edge("rerank_documents", "generate_answer")
        workflow.add_edge("generate_answer", "extract_citations")
        workflow.add_edge("extract_citations", END)
        
        self.graph = workflow.compile()
    
    async def classify_intent(self, state: AgentState) -> AgentState:
        """Classify user query intent"""
        query = state["query"]
        
        # Intent classification prompt
        intent_prompt = ChatPromptTemplate.from_template("""
        Analyze the following query and classify its intent:
        
        Query: {query}
        
        Choose from these intents:
        - document_qa: Questions about specific information in documents
        - data_analysis: Analysis of data, trends, calculations from spreadsheets
        - summarization: Requests to summarize content
        - comparison: Comparing information across documents/data
        - general_chat: General conversation not requiring document search
        
        Provide your response as JSON with:
        - intent: the classification
        - confidence: 0.0-1.0
        - reasoning: brief explanation
        - requires_citation: boolean
        
        Response format: {{"intent": "document_qa", "confidence": 0.95, "reasoning": "User asks specific question about document content", "requires_citation": true}}
        """)
        
        llm, _ = get_llm(state.get("llm_provider", "openai"), state.get("model_name"))
        chain = intent_prompt | llm | StrOutputParser()
        
        try:
            response = await chain.ainvoke({"query": query})
            intent_data = json.loads(response)
            intent = QueryIntent(**intent_data)
        except:
            # Fallback classification
            intent = QueryIntent(
                intent="document_qa",
                confidence=0.5,
                reasoning="Fallback classification",
                requires_citation=True
            )
        
        state["intent"] = intent
        state["processing_steps"] = ["Intent classified"]
        return state
    
    async def expand_query(self, state: AgentState) -> AgentState:
        """Expand query for better retrieval"""
        original_query = state["query"]
        intent = state["intent"]
        
        if intent.intent in ["document_qa", "data_analysis", "comparison"]:
            expansion_prompt = ChatPromptTemplate.from_template("""
            Generate 2-3 alternative phrasings of this query to improve document retrieval:
            
            Original query: {query}
            Intent: {intent}
            
            Provide variations that:
            1. Use synonyms and related terms
            2. Rephrase in different ways
            3. Include domain-specific terminology
            
            Return as JSON list: ["query1", "query2", "query3"]
            """)
            
            llm, _ = get_llm(state.get("llm_provider", "openai"), state.get("model_name"))
            chain = expansion_prompt | llm | StrOutputParser()
            
            try:
                response = await chain.ainvoke({
                    "query": original_query, 
                    "intent": intent.intent
                })
                expanded = json.loads(response)
            except:
                expanded = [original_query]
        else:
            expanded = [original_query]
        
        state["expanded_queries"] = expanded
        state["processing_steps"].append("Query expanded")
        return state
    
    async def hybrid_retrieval(self, state: AgentState) -> AgentState:
        """Perform hybrid search (semantic + keyword)"""
        global vector_store, bm25_index
        
        expanded_queries = state["expanded_queries"]
        all_results = []
        
        for query in expanded_queries:
            # Semantic search
            if vector_store:
                semantic_docs = vector_store.similarity_search_with_score(query, k=10)
                for doc, score in semantic_docs:
                    all_results.append({
                        "document": doc,
                        "semantic_score": 1 - score,  # Convert distance to similarity
                        "keyword_score": 0,
                        "query": query,
                        "source": "semantic"
                    })
            
            # Keyword search (BM25)
            if bm25_index and hasattr(bm25_index, 'corpus'):
                tokenized_query = word_tokenize(query.lower())
                bm25_scores = bm25_index.get_scores(tokenized_query)
                
                for idx, score in enumerate(bm25_scores):
                    if idx < len(bm25_index.corpus_docs) and score > 0:
                        doc = bm25_index.corpus_docs[idx]
                        all_results.append({
                            "document": doc,
                            "semantic_score": 0,
                            "keyword_score": score,
                            "query": query,
                            "source": "keyword"
                        })
        
        # Combine and deduplicate results
        unique_results = {}
        for result in all_results:
            doc_id = result["document"].metadata.get("chunk_id", "")
            if doc_id in unique_results:
                # Combine scores
                existing = unique_results[doc_id]
                existing["semantic_score"] = max(existing["semantic_score"], result["semantic_score"])
                existing["keyword_score"] = max(existing["keyword_score"], result["keyword_score"])
            else:
                unique_results[doc_id] = result
        
        # Calculate hybrid scores
        hybrid_results = []
        for result in unique_results.values():
            hybrid_score = 0.7 * result["semantic_score"] + 0.3 * result["keyword_score"]
            result["hybrid_score"] = hybrid_score
            hybrid_results.append(result)
        
        # Sort by hybrid score
        hybrid_results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        
        state["hybrid_results"] = hybrid_results[:15]  # Top 15 for reranking
        state["processing_steps"].append("Hybrid retrieval completed")
        return state
    
    async def rerank_documents(self, state: AgentState) -> AgentState:
        """Re-rank documents using cross-encoder"""
        global cross_encoder
        
        query = state["query"]
        hybrid_results = state["hybrid_results"]
        
        if not hybrid_results or not cross_encoder:
            state["reranked_docs"] = [r["document"] for r in hybrid_results[:10]]
            state["processing_steps"].append("No reranking applied")
            return state
        
        # Prepare pairs for cross-encoder
        pairs = []
        for result in hybrid_results:
            doc_text = result["document"].page_content[:500]  # Truncate for efficiency
            pairs.append([query, doc_text])
        
        try:
            # Get cross-encoder scores
            cross_scores = cross_encoder.predict(pairs)
            
            # Update results with cross-encoder scores
            for i, result in enumerate(hybrid_results):
                result["cross_encoder_score"] = float(cross_scores[i])
                # Final combined score
                result["final_score"] = (
                    0.5 * result["hybrid_score"] + 
                    0.5 * result["cross_encoder_score"]
                )
            
            # Re-sort by final score
            hybrid_results.sort(key=lambda x: x["final_score"], reverse=True)
            
        except Exception as e:
            print(f"Cross-encoder error: {e}")
            # Fallback to hybrid scores
            for result in hybrid_results:
                result["final_score"] = result["hybrid_score"]
        
        state["reranked_docs"] = [r["document"] for r in hybrid_results[:8]]
        state["processing_steps"].append("Documents reranked")
        return state
    
    async def generate_answer(self, state: AgentState) -> AgentState:
        """Generate final answer"""
        query = state["query"]
        intent = state["intent"]
        docs = state["reranked_docs"]
        
        # Prepare context
        context = "\n\n".join([
            f"Source: {doc.metadata.get('source', 'Unknown')} (Page: {doc.metadata.get('page', 'N/A')})\n{doc.page_content}"
            for doc in docs
        ])
        
        # Choose prompt based on intent
        if intent.intent == "data_analysis":
            system_prompt = """You are a data analyst. Analyze the provided data and answer the question with specific insights, trends, and numbers. Always cite your sources."""
        elif intent.intent == "summarization":
            system_prompt = """You are a summarization expert. Provide a comprehensive yet concise summary of the relevant information."""
        elif intent.intent == "comparison":
            system_prompt = """You are a comparison analyst. Compare the relevant information across sources and highlight similarities, differences, and insights."""
        else:
            system_prompt = """You are a helpful assistant. Answer the question based on the provided context. Be accurate and cite your sources."""
        
        answer_prompt = ChatPromptTemplate.from_template(f"""
        {system_prompt}
        
        Context:
        {context}
        
        Question: {{query}}
        
        Instructions:
        - Answer in the same language as the question (English or Bangla)
        - Be comprehensive and accurate
        - Include specific details and numbers when available
        - Mention source documents when making claims
        - If information is insufficient, say so clearly
        
        Answer:
        """)
        
        llm, llm_name = get_llm(state.get("llm_provider", "openai"), state.get("model_name"))
        chain = answer_prompt | llm | StrOutputParser()
        
        answer = await chain.ainvoke({"query": query})
        
        state["final_answer"] = answer
        state["processing_steps"].append("Answer generated")
        return state
    
    async def extract_citations(self, state: AgentState) -> AgentState:
        """Extract and format citations"""
        docs = state["reranked_docs"]
        hybrid_results = state["hybrid_results"]
        
        citations = []
        for i, doc in enumerate(docs[:state.get("max_citations", 5)]):
            # Find corresponding result for score
            doc_result = next(
                (r for r in hybrid_results if r["document"].metadata.get("chunk_id") == doc.metadata.get("chunk_id")),
                None
            )
            
            citation = Citation(
                source=doc.metadata.get("source", "Unknown"),
                page=doc.metadata.get("page"),
                sheet=doc.metadata.get("sheet"),
                chunk_id=doc.metadata.get("chunk_id", f"chunk_{i}"),
                relevance_score=doc_result["final_score"] if doc_result else 0.0,
                content_preview=doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            )
            citations.append(citation)
        
        state["citations"] = citations
        state["processing_steps"].append("Citations extracted")
        return state

# Initialize agent
rag_agent = AdvancedRAGAgent()

def get_llm(provider: str, model_name: Optional[str] = None):
    """Get the appropriate LLM based on provider and model"""
    
    if provider == "openai":
        model = model_name or "gpt-4o-mini"
        return ChatOpenAI(model=model, temperature=0.2), f"OpenAI ({model})"
    
    elif provider == "groq":
        model = model_name or "deepseek-r1-distill-llama-70b"
        return ChatGroq(model=model, temperature=0.2), f"Groq ({model})"
    
    elif provider == "gemini":
        model = model_name or "gemini-pro"
        return ChatGoogleGenerativeAI(model=model, temperature=0.2), f"Gemini ({model})"
    
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

def extract_text_from_pdf(pdf_path: str) -> List[Document]:
    """Extract text from PDF with metadata"""
    documents = []
    filename = Path(pdf_path).name
    
    with open(pdf_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        for page_num, page in enumerate(pdf_reader.pages):
            text = page.extract_text().strip()
            if text:
                doc = Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page": page_num + 1,
                        "file_type": "pdf"
                    }
                )
                documents.append(doc)
    
    return documents

def extract_text_from_xlsx(xlsx_path: str) -> List[Document]:
    """Extract text from XLSX with metadata"""
    documents = []
    filename = Path(xlsx_path).name
    
    try:
        workbook = load_workbook(xlsx_path, read_only=True)
        
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            
            # Convert sheet to DataFrame
            data = []
            for row in sheet.iter_rows(values_only=True):
                if any(cell is not None for cell in row):  # Skip empty rows
                    data.append(row)
            
            if data:
                df = pd.DataFrame(data[1:], columns=data[0])  # First row as headers
                
                # Create document from DataFrame
                content = f"Sheet: {sheet_name}\n"
                content += f"Columns: {', '.join(str(col) for col in df.columns)}\n"
                content += f"Rows: {len(df)}\n\n"
                content += df.to_string(max_rows=50)  # Limit for chunk size
                
                doc = Document(
                    page_content=content,
                    metadata={
                        "source": filename,
                        "sheet": sheet_name,
                        "file_type": "xlsx",
                        "rows": len(df),
                        "columns": len(df.columns)
                    }
                )
                documents.append(doc)
    
    except Exception as e:
        print(f"Error processing {xlsx_path}: {e}")
    
    return documents

async def initialize_rag_system(folder_path: str):
    """Initialize the enhanced RAG system"""
    global vector_store, bm25_index
    
    all_documents = []
    processed_files = []
    
    # Process all files in the folder
    folder = Path(folder_path)
    for file_path in folder.iterdir():
        if file_path.suffix.lower() == '.pdf':
            docs = extract_text_from_pdf(str(file_path))
            all_documents.extend(docs)
            processed_files.append(f"PDF: {file_path.name}")
            
        elif file_path.suffix.lower() in ['.xlsx', '.xls']:
            docs = extract_text_from_xlsx(str(file_path))
            all_documents.extend(docs)
            processed_files.append(f"Excel: {file_path.name}")
    
    if not all_documents:
        raise Exception("No supported files found in the specified folder")
    
    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = []
    
    for doc in all_documents:
        doc_chunks = splitter.split_documents([doc])
        for i, chunk in enumerate(doc_chunks):
            chunk.metadata["chunk_id"] = f"{chunk.metadata['source']}_{i}"
            chunks.append(chunk)
    
    # Create vector store
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Create BM25 index
    tokenized_chunks = []
    chunk_docs = []
    stop_words = set(stopwords.words('english'))
    
    for chunk in chunks:
        tokens = word_tokenize(chunk.page_content.lower())
        tokens = [token for token in tokens if token.isalnum() and token not in stop_words]
        tokenized_chunks.append(tokens)
        chunk_docs.append(chunk)
    
    bm25_index = BM25Okapi(tokenized_chunks)
    bm25_index.corpus_docs = chunk_docs  # Store docs for retrieval
    
    return len(processed_files), len(chunks)

@app.on_event("startup")
async def startup_event():
    """Initialize system on startup"""
    try:
        folder = "pdfs"
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f"Created {folder} folder. Add PDF and XLSX files there.")
            return
        
        num_files, num_chunks = await initialize_rag_system(folder)
        print(f"Advanced RAG system initialized with {num_files} files and {num_chunks} chunks")
        
    except Exception as e:
        print(f"Error initializing system: {e}")

@app.get("/")
async def root():
    return {"message": "Advanced RAG Agent with LangGraph", "status": "healthy"}

@app.post("/ask", response_model=EnhancedResponse)
async def ask_question(request: QueryRequest):
    """Ask a question using the advanced RAG agent"""
    if vector_store is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        # Prepare initial state
        initial_state = AgentState(
            query=request.question,
            original_query=request.question,
            expanded_queries=[],
            retrieved_docs=[],
            reranked_docs=[],
            hybrid_results=[],
            final_answer="",
            citations=[],
            processing_steps=[],
            llm_provider=request.llm_provider,
            model_name=request.model_name,
            confidence_score=0.0,
            intent=QueryIntent(intent="document_qa", confidence=0.0, reasoning="", requires_citation=True)
        )
        
        # Run the agent
        final_state = await rag_agent.graph.ainvoke(initial_state)
        
        # Get LLM description
        _, llm_description = get_llm(request.llm_provider, request.model_name)
        
        return EnhancedResponse(
            answer=final_state["final_answer"],
            intent=final_state["intent"].intent,
            citations=final_state["citations"] if request.use_citations else [],
            confidence_score=final_state["intent"].confidence,
            processing_steps=final_state["processing_steps"],
            llm_used=llm_description,
            query_expansions=final_state["expanded_queries"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)