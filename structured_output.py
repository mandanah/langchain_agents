from langchain.prompts import (
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
    ChatPromptTemplate,
)
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
##############################################
###creating structured output
#############################################
# MAKE SURE TO USE ChatOpenAI TO USE with_structured_output

###parameters
model_name = "gpt-4o-mini"
temperature = 0.1


class OutputSchema(BaseModel):
    original_prompt: str = Field(description="original propmpt passed to the model")
    modified_prompt: str = Field(description="modified prompt by the llm")
    improvement_notes: str = Field(description="what are th epossible improvements")


###llm
llm = ChatOpenAI(model=model_name, temperature=temperature)
structured_llm = llm.with_structured_output(OutputSchema)

system_message = SystemMessagePromptTemplate.from_template(
    "you are a helpful fashion assistant that are helping with find correct words and terms and modify the input text to be appropriate for a fashion website."
)
human_message = HumanMessagePromptTemplate.from_template(
    "checkout our newest item. this cute shirt has have buttons half way and has pockets sown on it and {neck_type}"
)
prompt = ChatPromptTemplate.from_messages([system_message, human_message])
chain = {"neck_type": lambda x: x["neck"]} | prompt | structured_llm
# print(chain.invoke({"neck": "deep u shape neck"}))

# OR
chain = (
    {"neck_type": lambda x: x["neck"]}
    | prompt
    | structured_llm
    | {
        "original_input": lambda x: x.original_prompt,
        "ai_output": lambda x: x.modified_prompt,
        "improvements": lambda x: x.improvement_notes,
    }
)
print(chain.invoke({"neck": "deep v shape neckline"}))
