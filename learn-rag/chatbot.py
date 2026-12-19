import dotenv

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_community.vectorstores import FAISS

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings, embeddings, ChatOpenAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv
from pprint import pprint

load_dotenv()

loader = DirectoryLoader(
    path="./data",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    show_progress=True,
    use_multithreading=True,
)

docs = loader.load()

MARKDOWN_SEPARATORS = [ # Các dấu phân cách cho văn bản Markdown
    "\n#{1,6} ",  # H1-H6 headers
    "\n---\n",  # Horizontal rules
    "\n",  # Newlines
    "\n___\n",  # Horizontal rules
    "",
    " ",
    "\n\\*\\*\\*+\n",
    "```\n",
]

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200, # số lượng ký tự trong mỗi chunk
    chunk_overlap=200, # số lượng ký tự trùng lặp giữa các chunk
    add_start_index = True,
    strip_whitespace=True,
    separators=MARKDOWN_SEPARATORS
)

splits = text_splitter.split_documents(docs)
# pprint(splits)
# print(f"Loaded {len(docs)} documents and split into {len(splits)} chunks.")

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large"
)

vector = embeddings.embed_query("Lý do ra đời của SDN") # có tiền mới dùng được nhé 
# print(vector)

vectorstores = FAISS.from_documents(
    document=splits, 
    embedding=embeddings,
    distance_strategy=DistanceStrategy.COSINE # Dùng công thức cosine để tính khoảng cách giữa các vector embeddings
)

retrievar = vectorstores.as_retriever(
    search_type="similarity", # Tìm kiếm theo độ tương đồng
    search_kwargs={"k": 3} # Lấy ra 3 kết quả tương đồng
)

SYSTEM_PROMPT = (
    "Role: Trợ lý AI",
    "Style: Trả lời ngắn gọn, súc tích, dễ hiểu",
    "Rule: Không được bịa đặt thông tin, nếu không biết thì trả lời 'Xin lỗi, tôi không biết'"
    "Context: {context}" # Ngữ cảnh sẽ được truyền vào đây
    "Question: {question}"  # Câu hỏi của người dùng sẽ được truyền vào đây       
)

prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)

llm = ChatOpenAI(
    model="gpt-6.3-astra",
    temperature=0.2,
    max_tokens=500, # max token trả về, nếu câu trả lời dài hơn thì sẽ bị cắt bớt
    streaming=True,
    callbacks=[StreamingStdOutCallbackHandler()],
)


"""
    Pipeline RAG Chain
    ------------------
    1. Nhận câu hỏi từ người dùng sau đó thông qua retriever nhét vào context, còn câu hỏi thì nhét vào question
    2. Kết hợp ngữ cảnh và câu hỏi để tạo prompt
    3. Gửi prompt đến LLM để nhận câu trả lời
    4. Trả về câu trả lời cho người dùng bằng StrOutputParser để parse ra chuỗi văn bản thay vì json 
"""
pipeline_rag_chain = (
    {
        "context": retrievar, 
        "question": RunnablePassthrough()
    }
    | prompt 
    | llm 
    | StrOutputParser()
)

question = input("Nhập câu hỏi của bạn: ")
answer = pipeline_rag_chain.invoke({"question": question})
print(f"Câu trả lời: {answer}")
