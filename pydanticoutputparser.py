from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from lanchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    task="text-generation"
)

model = ChatHuggingFace(llm = llm)

class Person(BaseModel):

    name : str = Field(description="Name of the Person")
    age: int = Field(gt=18, description:"Age of the Person")
    city: str = Field(description="City of the People")

    parse = PydanticOutputParser(pydantic_object=Person)

    template= PromptTemplate( 
        template='Generate the name, age, place and city of a fictional {place} Person \n {format_instruction}',
        input_variables={place},
        partial_variables={'format_instruction':parser.get_format_instructions()}
    )

    prompt = template.invoke({'place':"Kolkata"})

    result = model.invoke( prompt)

    final_result = parser.parse(result.content)

    print(final_result)




