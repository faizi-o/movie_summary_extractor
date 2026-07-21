import streamlit as st
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

# Load Environment Variables
load_dotenv()

# Pydantic Model
class Movie(BaseModel):
    movie_name: str
    genre: List[str]
    release_year: int
    director: Optional[str] = None
    cast: Optional[List[str]] = None
    rating: Optional[float] = None
    summary: str

# Parser
parser = PydanticOutputParser(pydantic_object=Movie)

# Model
model = ChatMistralAI(model="mistral-small-2603")

# Prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
Extract information from the paragraph.

{format_instructions}
"""
        ),
        ("human", "{paragraph}")
    ]
)

# Streamlit UI
st.title("Movie Information Extractor")

paragraph = st.text_area("Enter Movie Paragraph")

if st.button("Extract Information"):

    if paragraph:

        final_prompt = prompt.invoke(
            {
                "paragraph": paragraph,
                "format_instructions": parser.get_format_instructions()
            }
        )

        response = model.invoke(final_prompt)

        parsed_response = parser.parse(response.content)

        st.subheader("Extracted Information")

        st.write(f"Movie Name: {parsed_response.movie_name}")
        st.write(f"Genre: {parsed_response.genre}")
        st.write(f"Release Year: {parsed_response.release_year}")
        st.write(f"Director: {parsed_response.director}")
        st.write(f"Cast: {parsed_response.cast}")
        st.write(f"Rating: {parsed_response.rating}")
        st.write(f"Summary: {parsed_response.summary}")

    else:
        st.warning("Please enter a paragraph.")