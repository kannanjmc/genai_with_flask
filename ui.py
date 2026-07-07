import streamlit as st
import requests
from pathlib import Path

# Configuration
API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="GenAI Document Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("🤖 GenAI Document Assistant")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    st.markdown(f"**API Endpoint:** {API_BASE_URL}")
    
    st.markdown("---")
    st.markdown("### Features")
    st.markdown("""
    - 📄 Upload documents (PDF, TXT, CSV, Excel, JSON, YAML)
    - 🔍 Intelligent document search
    - 🧠 RAG-based responses
    - 🤖 Agent-based reasoning
    - 📊 Vector store management
    """)

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Document Upload")
    
    uploaded_file = st.file_uploader(
        "Upload a document",
        type=['pdf', 'txt', 'csv', 'xlsx', 'xls', 'json', 'yaml', 'yml'],
        help="Supported formats: PDF, TXT, CSV, Excel, JSON, YAML"
    )
    
    if uploaded_file:
        if st.button("Upload Document", use_container_width=True):
            with st.spinner("Processing document..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                    response = requests.post(f"{API_BASE_URL}/upload-document", files=files)
                    
                    if response.status_code == 200:
                        result = response.json()
                        st.success(f"✅ {result['message']}")
                        st.info(f"Chunks created: {result['chunks_created']}")
                    else:
                        st.error(f"❌ Upload failed: {response.json()}")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    
    st.markdown("---")
    st.subheader("📁 Directory Ingestion")
    
    directory_path = st.text_input("Directory path", value="./data")
    
    if st.button("Ingest Directory", use_container_width=True, key="ingest_dir_button"):
        with st.spinner("Ingesting directory..."):
            try:
                payload = {"directory_path": directory_path}
                st.info(f"Sending request with: {payload}")
                
                response = requests.post(
                    f"{API_BASE_URL}/ingest-directory",
                    json=payload,
                    headers={"Content-Type": "application/json"}
                )
                
                st.info(f"Response status: {response.status_code}")
                
                if response.status_code == 200:
                    result = response.json()
                    st.success(f"✅ {result['message']}")
                    st.info(f"Files processed: {result['files_processed']}")
                    st.info(f"Chunks created: {result['chunks_created']}")
                else:
                    st.error(f"❌ Ingestion failed: {response.json()}")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

with col2:
    st.subheader("❓ Ask Questions")
    
    query = st.text_area(
        "Enter your question",
        height=100,
        placeholder="Ask a question about your uploaded documents..."
    )
    
    use_agent = st.checkbox("Use Agent-Based Reasoning", value=False)
    
    if st.button("Ask Question", use_container_width=True):
        if not query.strip():
            st.warning("⚠️ Please enter a question")
        else:
            with st.spinner("Generating response..."):
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/ask-question",
                        json={"query": query, "use_agent": use_agent}
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        st.info(f"Debug: Received result keys: {list(result.keys())}")
                        
                        if 'error' in result:
                            st.error(f"❌ Agent Error: {result['error']}")
                        
                        if use_agent:
                            st.success("✅ Agent Response Generated")
                            
                            st.markdown("### 📋 Planned Steps")
                            steps = result.get('steps_planned', [])
                            if steps:
                                for i, step in enumerate(steps, 1):
                                    st.markdown(f"{i}. {step}")
                            else:
                                st.warning("No steps planned")
                            
                            st.markdown("### 🧠 Reasoning")
                            reasoning = result.get('reasoning', '')
                            if reasoning:
                                st.text_area("Analysis", reasoning, height=150)
                            else:
                                st.warning("No reasoning provided")
                            
                            st.markdown("### 💡 Final Answer")
                            final_answer = result.get('final_answer', '')
                            if final_answer:
                                st.markdown(final_answer)
                            else:
                                st.warning("No final answer provided")
                            
                            if 'context_retrieved' in result:
                                with st.expander("View Retrieved Context"):
                                    st.text(result['context_retrieved'])
                        else:
                            st.success("✅ RAG Response Generated")
                            
                            st.markdown("### 💡 Answer")
                            st.markdown(result.get('answer', ''))
                            
                            if result.get('sources'):
                                st.markdown("### 📚 Sources")
                                for source in result['sources']:
                                    st.markdown(f"- {source}")
                            
                            st.info(f"Context chunks used: {result.get('context_used', 0)}")
                        
                        if result.get('warning'):
                            st.warning(f"⚠️ {result['warning']}")
                    else:
                        st.error(f"❌ Query failed: {response.json()}")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

# Vector Store Management
st.markdown("---")
st.subheader("🗄️ Vector Store Management")

col3, col4, col5 = st.columns(3)

with col3:
    if st.button("Get Statistics", use_container_width=True):
        try:
            response = requests.get(f"{API_BASE_URL}/vector-store-stats")
            if response.status_code == 200:
                stats = response.json()
                st.json(stats)
            else:
                st.error("Failed to get statistics")
        except Exception as e:
            st.error(f"Error: {str(e)}")

with col4:
    if st.button("Health Check", use_container_width=True):
        try:
            response = requests.get(f"{API_BASE_URL}/health-check")
            if response.status_code == 200:
                result = response.json()
                st.success(f"✅ {result['status']}")
                st.info(result['message'])
            else:
                st.error("Health check failed")
        except Exception as e:
            st.error(f"Error: {str(e)}")

with col5:
    if st.button("Reset Vector Store", use_container_width=True, key="reset_button"):
        st.warning("⚠️ This will delete all documents from the vector store.")
        if st.button("Confirm Reset", key="confirm_reset"):
            try:
                response = requests.delete(f"{API_BASE_URL}/reset-vector-store")
                if response.status_code == 200:
                    st.success("✅ Vector store reset successfully")
                else:
                    st.error("Failed to reset vector store")
            except Exception as e:
                st.error(f"Error: {str(e)}")

# Instructions
st.markdown("---")
st.markdown("### 📖 Instructions")
st.markdown("""
1. **Upload Documents**: Use the file uploader to add documents (PDF, TXT, CSV, Excel, JSON, YAML)
2. **Ingest Directory**: Or specify a directory path to batch process multiple files
3. **Ask Questions**: Enter questions about your documents
4. **Choose Mode**: 
   - Standard RAG: Fast, context-aware responses
   - Agent Reasoning: Multi-step analysis with planning
5. **Manage Store**: View statistics, check health, or reset the vector store
""")
