from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core_openAI import ChatOpenAI

load_dotenv()

model = ChatOpenAI()


# 1st Prompt -> Detailed Report
template1 = PromptTemplate(
    template="Write a detailed report on the {topic}",
    input_variables=["topic"],
)

# 2nd Prompt -> Summary
template2 = PromptTemplate(
    template="Write a 5 line summary on the /n {text}"
    input_variables=["text"],
)

Parser = StrOutputParser()


chain = template1 | model | Parser | template2 |model | Parser

result = chain.invoke({'topic':'Black hole'})

print(result)