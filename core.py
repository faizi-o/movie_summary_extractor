from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

class movie(BaseModel):
    movie_name : str 
    genre : List[str]
    release_year : int
    director : Optional[str]
    cast : Optional[List[str]]
    rating : Optional[float]
    summary : str

parser = PydanticOutputParser(pydantic_object=movie)    





model = ChatMistralAI(model = "mistral-small-2603")

prompt = ChatPromptTemplate.from_messages(
    [
        ("""system", "extract information from the paragraph.
         {format_instructions}
         """
        ),
         
        ("human", "{paragraph}")
    ]





)
para = input ("plzz enter the paragraph : ")

final_prompt = prompt.invoke(
    {'paragraph': para, 'format_instructions': parser.get_format_instructions()}
)

responce = model.invoke(final_prompt)
parsed_response = parser.parse(responce.content)
print(parsed_response)