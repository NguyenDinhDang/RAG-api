# RAG Pipeline with LangChain & FAISS

Hệ thống **Retrieval-Augmented Generation (RAG)** xây dựng bằng **LangChain**, **OpenAI** và **FAISS**, cho phép nạp tài liệu từ thư mục `data/`, lập chỉ mục vector và truy vấn hỏi đáp dựa trên ngữ cảnh thực tế của tài liệu.

---

## Kiến trúc hệ thống

```text
[1. Indexing Pipeline]
Tài liệu (data/*.pdf)
   ──► Document Loader (PyPDFLoader)
   ──► Text Splitter (Chunks)
   ──► Embedding Model (OpenAI Embeddings)
   ──► Vector Store (FAISS)

[2. Retrieval & Generation Pipeline]
Câu hỏi người dùng (Query)
   ──► Embedding Model ──► Vector truy vấn
   ──► Tìm kiếm tương đồng trong FAISS ──► Top-K Context
   ──► Prompt (Context + Query) ──► LLM (OpenAI) ──► Câu trả lời
```

---

## Công nghệ sử dụng

| Thành phần | Thư viện / Dịch vụ |
| --- | --- |
| Framework RAG | `langchain-core`, `langchain-community`, `langchain-text-splitters` |
| LLM & Embeddings | `langchain-openai`, `openai`, `tiktoken` |
| Vector Database | `faiss-cpu` |
| Đọc tài liệu PDF | `pypdf` |
| Quản lý biến môi trường | `python-dotenv` |

---

## Cấu trúc thư mục

```text
RAG/
├── data/                # Thư mục chứa tài liệu nguồn (.pdf)
├── chatbot.py           # Mã nguồn chính của pipeline RAG
├── requirements.txt     # Danh sách thư viện Python cần thiết
├── .env                 # Biến môi trường (không commit lên Git)
└── README.md            # Tài liệu hướng dẫn dự án
```

---

## Cài đặt

### 1. Tạo và kích hoạt môi trường ảo

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### 3. Cấu hình biến môi trường

Tạo file `.env` ở thư mục gốc dự án và thêm API key của bạn:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

---

## Sử dụng

1. Đặt các file tài liệu `.pdf` cần tra cứu vào thư mục `data/`.
2. Chạy chương trình:

```bash
python chatbot.py
```

---

## Các bước phát triển tiếp theo

- [ ] Chuyển `UnstructuredFileLoader` sang `PyPDFLoader` (hoặc cài `unstructured[pdf]`) trong `chatbot.py`
- [ ] Tách văn bản thành các đoạn nhỏ với `RecursiveCharacterTextSplitter`
- [ ] Tạo vector embedding và lưu index xuống local bằng `FAISS.save_local()`
- [ ] Xây dựng chuỗi RetrievalQA / LCEL với prompt template và LLM
- [ ] Bổ sung API endpoint (FastAPI) để phục vụ truy vấn qua HTTP
