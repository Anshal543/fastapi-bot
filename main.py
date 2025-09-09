# main.py
from fastapi import FastAPI, HTTPException, Depends, status, UploadFile, File
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from pinecone import Pinecone
import os
from dotenv import load_dotenv
import hashlib
from datetime import datetime
from typing import List, Optional
import pandas as pd
import logging
import secrets

load_dotenv()
# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Chatbot API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js default
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBasic()

# Load environment variables
openai_api_key = os.getenv("OPENAI_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")
pinecone_index_name = os.getenv("PINECONE_INDEX_NAME", "rag-index")
app_password = os.getenv("APP_PASSWORD")

# Initialize clients
openai_client = OpenAI(api_key=openai_api_key)
pc = Pinecone(api_key=pinecone_api_key)
index = pc.Index(pinecone_index_name)


# Pydantic models
class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str
    contexts: List[dict] = []


class Context(BaseModel):
    text: str
    source: str
    score: float


class DocumentRequest(BaseModel):
    question: str
    answer: str
    source: str
    source_file: str


class StatsResponse(BaseModel):
    total_vector_count: int


# Authentication
def authenticate(credentials: HTTPBasicCredentials = Depends(security)):
    correct_username = secrets.compare_digest(credentials.username, "admin")
    correct_password = secrets.compare_digest(credentials.password, app_password)
    if not (correct_username and correct_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


# Utility functions
def create_embedding(text):
    """Create OpenAI embedding"""
    try:
        response = openai_client.embeddings.create(
            input=text, model="text-embedding-3-small"
        )
        logger.info("Embeddings created...")
        return response.data[0].embedding
    except Exception as e:
        logger.error(f"Error creating embedding: {e}")
        return None


def create_vector_id(text):
    """Create a md5 id for the vector"""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


# API endpoints
@app.get("/")
async def root():
    return {"message": "RAG Chatbot API"}


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get database statistics"""
    try:
        stats = index.describe_index_stats()
        return {"total_vector_count": stats.get("total_vector_count", 0)}
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail="Error fetching statistics")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Handle chat messages"""
    try:
        # Search for relevant documents
        query = request.message
        logger.info(f"Searching for: {query[:50]}...")

        query_embedding = create_embedding(query)
        if not query_embedding:
            raise HTTPException(status_code=500, detail="Error creating embedding")

        results = index.query(vector=query_embedding, top_k=5, include_metadata=True)

        contexts = []
        for match in results["matches"]:
            if match["score"] >= 0.60:
                contexts.append(
                    {
                        "text": match["metadata"]["embed_text"],
                        "source": match["metadata"]["source"],
                        "score": round(match["score"], 3),
                    }
                )

        # Generate answer
        if contexts:
            context_text = "\n\n".join([f"{ctx['text']}\n" for ctx in contexts])
            prompt = f"""Answer the question based on the context below. 
                If the context doesn't contain the answer, say so.
                
                # Context:
                # {context_text}

                # Question: {query}
                # Answer:"""
        else:
            prompt = f"I don't have relevant information to answer: {query}."

        completion = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            stream=False,
            temperature=0.8,
            max_tokens=400,
        )

        return {"answer": completion.choices[0].message.content, "contexts": contexts}

    except Exception as e:
        logger.error(f"Error in chat: {e}")
        raise HTTPException(status_code=500, detail="Error processing chat message")


# @app.post("/upload-csv")
# async def upload_csv(file: UploadFile = File(...), username: str = Depends(authenticate)):
#     """Upload CSV file with FAQs"""
#     try:
#         # Read and process CSV
#         contents = await file.read()
#         df = pd.read_csv(contents)

#         success_count = 0
#         for idx, row in df.iterrows():
#             q_text_content = str(row["q"]).strip()
#             a_text_content = str(row["a"]).strip()
#             source_faq = f"FAQ #{idx + 1}"
#             combined_text_content = f"Question: {q_text_content} Answer: {a_text_content}"

#             # Create embedding and add to index
#             embedding = create_embedding(combined_text_content)
#             if not embedding:
#                 continue

#             doc_id = create_vector_id(text=combined_text_content)

#             index.upsert(
#                 vectors=[
#                     {
#                         "id": doc_id,
#                         "values": embedding,
#                         "metadata": {
#                             "source": source_faq,
#                             "embed_text": combined_text_content,
#                             "source_file": file.filename,
#                             "upload_timestamp": datetime.now().isoformat()
#                         }
#                     },
#                 ]
#             )
#             success_count += 1

#         return {"message": f"Successfully uploaded {success_count}/{len(df)} FAQs"}

#     except Exception as e:
#         logger.error(f"Error uploading CSV: {e}")
#         raise HTTPException(status_code=500, detail="Error processing CSV file")


@app.post("/upload-csv")
async def upload_csv(
    file: UploadFile = File(...),
):
    """Upload CSV file with FAQs"""
    try:
        # Check file type
        if not file.filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only CSV files are allowed")

        # Read and process CSV
        from io import BytesIO

        contents = await file.read()

        # Convert bytes to file-like object for pandas
        file_like_object = BytesIO(contents)
        df = pd.read_csv(file_like_object)

        # Validate required columns
        required_columns = ["q", "a"]
        if not all(col in df.columns for col in required_columns):
            raise HTTPException(
                status_code=400, detail=f"CSV must contain columns: {required_columns}"
            )

        success_count = 0
        for idx, row in df.iterrows():
            q_text_content = str(row["q"]).strip()
            a_text_content = str(row["a"]).strip()

            # Skip empty rows
            if not q_text_content or not a_text_content:
                continue

            source_faq = f"FAQ #{idx + 1}"
            combined_text_content = (
                f"Question: {q_text_content} Answer: {a_text_content}"
            )

            # Create embedding and add to index
            embedding = create_embedding(combined_text_content)
            if not embedding:
                continue

            doc_id = create_vector_id(text=combined_text_content)

            index.upsert(
                vectors=[
                    {
                        "id": doc_id,
                        "values": embedding,
                        "metadata": {
                            "source": source_faq,
                            "embed_text": combined_text_content,
                            "source_file": file.filename,
                            "upload_timestamp": datetime.now().isoformat(),
                        },
                    },
                ]
            )
            success_count += 1

        return {"message": f"Successfully uploaded {success_count}/{len(df)} FAQs"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading CSV: {e}")
        raise HTTPException(status_code=500, detail="Error processing CSV file")


@app.delete("/wipe-database")
async def wipe_database():
    """Wipe all documents from the database"""
    try:
        index.delete(delete_all=True)
        logger.warning("Database wiped successfully")
        return {"message": "Database wiped successfully"}
    except Exception as e:
        logger.error(f"Error wiping database: {e}")
        raise HTTPException(status_code=500, detail="Error wiping database")


@app.post("/add-document")
async def add_document(
    document: DocumentRequest, username: str = Depends(authenticate)
):
    """Add a single document to the knowledge base"""
    try:
        combined_text = f"Question: {document.question} Answer: {document.answer}"
        embedding = create_embedding(combined_text)
        if not embedding:
            raise HTTPException(status_code=500, detail="Error creating embedding")

        doc_id = create_vector_id(text=combined_text)

        index.upsert(
            vectors=[
                {
                    "id": doc_id,
                    "values": embedding,
                    "metadata": {
                        "source": document.source,
                        "embed_text": combined_text,
                        "source_file": document.source_file,
                        "upload_timestamp": datetime.now().isoformat(),
                    },
                },
            ]
        )

        return {"message": "Document added successfully"}

    except Exception as e:
        logger.error(f"Error adding document: {e}")
        raise HTTPException(status_code=500, detail="Error adding document")
