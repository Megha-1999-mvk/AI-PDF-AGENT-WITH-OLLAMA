import streamlit as st
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS

from langchain_ollama import OllamaLLM
from langchain_ollama import OllamaEmbeddings

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory




st.set_page_config(page_title="AI PDF Agent", layout="wide")

st.title("AI PDF Agent with Ollama")
st.write("Upload a PDF and chat with it")

llm = OllamaLLM(model="tinyllama")





def calculator_tool(expression):

    try:
        expression = expression.replace(" ", "")

        result = eval(expression)

        return str(result)

    except ZeroDivisionError:
        return "Cannot divide by zero"

    except Exception:
        return "Invalid mathematical expression"




memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)



uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)




if uploaded_file is not None:

    try:

        # Save PDF temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp_file:

            tmp_file.write(uploaded_file.read())
            pdf_path = tmp_file.name

        st.success("PDF uploaded successfully!")


       

        loader = PyPDFLoader(pdf_path)
        documents = loader.load()


        

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        texts = text_splitter.split_documents(documents)


        

        embeddings = OllamaEmbeddings(
            model="tinyllama"
        )


       

        vectorstore = FAISS.from_documents(
            texts,
            embeddings
        )

        retriever = vectorstore.as_retriever()


        

        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever,
            memory=memory
        )
    except Exception as e:
        st.error(f"Error processing pdf:{e}")


if "messages" not in st.session_state:
    st.session_state.messages = []


# Display old messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])
user_question = st.chat_input("Ask a question")



if user_question:

    # Show user message
    st.chat_message("user").write(user_question)

    # Save user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    try:

       

        if any(op in user_question for op in ["+", "-", "*", "/"]):

            response = calculator_tool(user_question)

        

        else:

            result = qa_chain.invoke(
                {"question": user_question}
            )

            response = result["answer"]


        # Show AI response
        st.chat_message("assistant").write(response)

        # Save AI response
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response
            }
        )

    except Exception as e:

        st.error(f"Error generating response: {e}")


        

       