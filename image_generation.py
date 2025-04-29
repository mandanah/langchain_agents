from langchain.prompts import (
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
    ChatPromptTemplate,
)
from langchain_openai import ChatOpenAI
from langchain_community.utilities.dalle_image_generator import DallEAPIWrapper
from skimage import io
import matplotlib.pyplot as plt
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field


class TextOutput(BaseModel):
    description: str = Field(description="text describing a product")


prompt_sys_msg = SystemMessagePromptTemplate.from_template(
    """you are a fashion designres that create a prompt detailing a clothing using the provided product attributes by the user for an llm to generate an image based on the prompt. The picture should be on a model """
)
prompt_user_msg = HumanMessagePromptTemplate.from_template(
    """create a propmt describing item below: {att}"""
)

text_prompt = ChatPromptTemplate.from_messages([prompt_sys_msg, prompt_user_msg])

####IMAGE
img_sys_msg = SystemMessagePromptTemplate.from_template(
    "you are an fashion artist that creates images relevant to the provided prompt"
)
img_user_msg = HumanMessagePromptTemplate.from_template(
    "create an image using given description: {description}"
)

image_prompt = ChatPromptTemplate.from_messages([img_sys_msg, img_user_msg])
####LLMS
text_llm = ChatOpenAI(model="gpt-4o-mini")

image_llm = DallEAPIWrapper()


chain_input = {
    "product_attributes": {
        "age": "adult",
        "gender": "male",
        "type": "pants",
        "fit": "skinny",
        "color": "black",
        "length": "calf length",
        "fabric": "leather",
    }
}


def generate_image(description):
    print("description: ", description, "\n\n")
    image_url = image_llm.run(description)
    return image_url


# generate_image = RunnableLambda(generate_image)
chain = (
    {"att": lambda x: x["product_attributes"]}
    | text_prompt
    | text_llm
    | (lambda x: x.content)
    | generate_image
)
print(chain.invoke(chain_input))
