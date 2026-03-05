from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models import ChatOllama
import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()


os.environ['LANGSMITH_API_KEY']=os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_TRACING_V2"] = "true"
os.environ['LANGSMITH_PROJECT']="Simple Q&A Chatbot with OLLAMA"


##Prompt Template
prompt=ChatPromptTemplate.from_messages(
    [
        ("sytsem","you are a helpful assistant .please answer the following questions"),
        ("user","Question:{question}")

    ]
)

def generate_response(question,llm,temperature,maz_tokens):
    llm=ChatOllama(model=llm)
    output_parser=StrOutputParser()
    chain=prompt|llm|output_parser
    answer=chain.invoke({'question':question})
    return answer


##Title of the app
st.title("Enhanced Q&A Chatbot with OpenAI")
st.sidebar.title("Settings")


##Dropdown to select to select various open AI models
llm=st.sidebar.selectbox("Select an Open AI model",["mistral"])

temperature=st.sidebar.slider("Temperature",min_value=0.0,max_value=1.0,value=0.7)
max_tokens=st.sidebar.slider("Max Tokens",min_value=50,max_value=300,value=150)    

##Main Interface for user input
st.write("Go ahead and ask any question")
user_input=st.text_input("You:")

if user_input:
    response=generate_response(user_input,llm,temperature,max_tokens)
    st.write(response)
else:
    st.write("Please provide the query")