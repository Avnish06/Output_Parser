from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import StructuredOutputParser, ResponseSchema 

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    task="text-generation"
)

model = ChatHuggingFace(llm = llm)


schema = [
    ResponseSchema(name='fact-1', description1='Fact 1 about the topic')
    ResponseSchema(name='fact-2', description1='Fact 2 about the topic')
    ResponseSchema(name='fact-3', description1='Fact 3 about the topic')
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PrompatTemplate(
    template="Give 3 fact about the {topic} \n {format_instruction}",
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instruction()}
)

prompt = template.invoke({'topic':"Black_hole"})

result = model.invoke(prompt)

final_result = parser.parse(result.content)



