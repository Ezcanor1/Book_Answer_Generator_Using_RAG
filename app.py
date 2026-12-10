import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.messages import HumanMessage, SystemMessage
import pymupdf

st.title("Textbook Question Answering")
uploaded_file=st.file_uploader("Upload your textbook", type="pdf")
Query=st.text_input("Ask a question")
if not uploaded_file or not Query:
    st.stop()
# embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embedding_model=HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")
# embedding_model=HuggingFaceEmbeddings(
#     model_name="Qwen/Qwen3-Embedding-0.6B",
#     model_kwargs={"model_kwargs": {"dtype": "float32"}},
#     show_progress=True
# )
pdf_data=""

data=pymupdf.open(stream=uploaded_file.getvalue(), filetype="pdf")
for page in data:
    pdf_data+=page.get_text()
# print(len(pdf_data))

chunks=[]
# start=0
# chunk_size=800
# chunk_overlap=100
# while start<len(pdf_data):
#     end=start+chunk_size
#     chunks.append(pdf_data[start:end])
#     start+=chunk_size-chunk_overlap

paragraph=pdf_data.split("\n\n")
for i in paragraph:
    if i.strip():
        chunks.append(i.strip())

# Embd_Query=embedding_model.embed_query(Query)
# print(Embd_Query)

vectorstore=Chroma.from_texts(texts=chunks,
                  embedding=embedding_model,
                  persist_directory="./chroma_db"
                  )

results=vectorstore.similarity_search(query=Query,k=2)

context="".join([doc.page_content for doc in results])

model=r"D:\models\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
llm=ChatLlamaCpp(
                 model_path=model
                 )


generated_output=llm.invoke(f"Content: Below is the Query\n{Query}\nReference: Now below is the Reference which you can use to generate the Valid Answer\n{context}")
st.write(generated_output.content)
