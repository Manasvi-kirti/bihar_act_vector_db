from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from PyPDF2 import PdfReader
import re

# =========================
# LOAD PDF
# =========================
pdf_path = "2011Bihar12.pdf"

reader = PdfReader(pdf_path)

full_text = ""
for page in reader.pages:
    text = page.extract_text()
    if text:
        full_text += "\n" + text

# =========================
# HEADINGS
# =========================
headings = [
    "Preamble-",
    "Short title, extent and commencement",
    "Definition",
    "Constitution of an Adhoc committee for Elementary Schools.–",
    "Secretary of the Adhoc committee.–",
    "Chairman of the Adhoc Committee",
    "Meeting of the Adhoc Committee",
    "Registration of the Adhoc Committee.–",
    "Term of the Adhoc Committee",
    "Power and Function of the Adhoc Committee.–",
    "Constitution of School Education Committees",
    "Powers of the Government to Remove Deficulties",
    "Repeal and Savings.–"
]

# =========================
# CLEAN TEXT
# =========================
text = re.sub(r'\s+', ' ', full_text)

# =========================
# EXTRACT CONTENT UNDER EACH HEADING
# =========================
documents = []

for i in range(len(headings)):

    current_heading = headings[i]

    if i < len(headings) - 1:
        next_heading = headings[i + 1]

        pattern = re.escape(current_heading) + r"(.*?)" + re.escape(next_heading)

    else:
        pattern = re.escape(current_heading) + r"(.*)"

    match = re.search(pattern, text, re.IGNORECASE)

    if match:
        content = match.group(1).strip()

        doc = Document(
            page_content=content,
            metadata={
                "heading": current_heading
            }
        )

        documents.append(doc)

# =========================
# OPTIONAL CHUNKING
# =========================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

split_docs = splitter.split_documents(documents)

# =========================
# EMBEDDINGS
# =========================
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# CREATE VECTOR DATABASE
# =========================
vector_db = FAISS.from_documents(
    split_docs,
    embeddings
)

# =========================
# SAVE VECTOR DATABASE
# =========================
vector_db.save_local("bihar_act_vector_db")

print("Vector Database Created Successfully!")

# =========================
# TEST SEARCH
# =========================
query = "What are the powers of adhoc committee?"

results = vector_db.similarity_search(query, k=3)

for i, res in enumerate(results):
    print("\n====================")
    print(f"Result {i+1}")
    print("====================")
    print("Heading:", res.metadata["heading"])
    print("Content:", res.page_content[:500])