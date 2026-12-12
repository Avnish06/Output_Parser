from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core_openAI import ChatOpenAI
from 

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation"
)

model =ChatHuggingFace(llm = llm)

parser = JsonOutputParser()

template = PromptTemplate(
    template="Give me the namee of the city and of th etemples their please right now \n{format_instruction}",
    input_variables=[],
    partial_variables={'format_instructions':parser.get_format_instructions()}
)

chain = template | model | parser 

result = chain.invoke({})

print(result)





