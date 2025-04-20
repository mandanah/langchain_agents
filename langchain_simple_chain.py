####################
### CREATE  A BASIC CHAIN
####################
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.prompts import (
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    ChatPromptTemplate,
)

# load data
paper = (
    PyPDFLoader("docs/NIPS-2017-attention-is-all-you-need-Paper.pdf")
    .load()[0]
    .page_content
)

# create llm
model_name = "gpt-4o-mini"
llm_simple = ChatOpenAI(temperature=0, model=model_name)
llm_creative = ChatOpenAI(temperature=0.9, model=model_name)

# create prompts
system_prompt = SystemMessagePromptTemplate.from_template(
    "you are an assistant helping with understand and writing a paper and generating title"
)
user_prompt = HumanMessagePromptTemplate.from_template(
    """choose a different name for the provided article below.\n\narticle: {paper}\n\n. 
    The name should be related to the content and appropriate for a scientific paper. 
    Output only the name and nothing else"""
)
prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])
messages = prompt.format_messages(paper=paper)

answer = llm_simple.invoke(messages)
print(answer.content)


########################################
# USEING PIPE
########################################
"""
This is a mapping step:
	•	Takes an input dict like:
    {"paper": "...", "param2": "something else"}
    •	Pulls specific fields (like 'paper') and formats them for the prompt.
    You can think of it like preprocessing input into the expected prompt variables.


    ####USING chain
chain = {
    "human": lambda x: x["human_input"],
    "ai": lambda x: x["ai_input"],
} | prompt
print(
    "using chain\n",
    chain.invoke({"human_input": "hhhhhhhhhh", "ai_input": "iiiiiiiii"}),
)

"""
llm = ChatOpenAI(model="gpt-4o-mini")

prompt = ChatPromptTemplate.from_template("Summarize this: {text}")

chain = (
    {"text": lambda x: x["paper"]}
    | prompt
    | llm
    | {
        "summary": lambda x: x.content  # x is AIMessage
    }
)

result = chain.invoke({"paper": "This paper presents the Transformer architecture..."})
print(result)
