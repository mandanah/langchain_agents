from langchain.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain_openai import ChatOpenAI


llm = ChatOpenAI(model="gpt-4o-mini")
system_msg = SystemMessagePromptTemplate.from_template(
    "without providing any extra information provide the final answer. No extra thinking or text"
)
user_msg = HumanMessagePromptTemplate.from_template("how many syllabus is in {word} ")
prompt_template = ChatPromptTemplate.from_messages([system_msg, user_msg])
prompt = prompt_template.format_messages(word="strawberry")
print(prompt_template.format)
print(prompt)

chain = prompt_template | llm
print("#" * 10)
print(chain.invoke({"word": "fields"}).content)

###################################
######### with reasoning ##########
print("*" * 10)

system_msg_cot = SystemMessagePromptTemplate.from_template(
    "think through the steps and show work. break the problem to smaller problems and solve step by step"
)
prompt_template_cot = ChatPromptTemplate.from_messages([system_msg_cot, user_msg])
chain_cot = prompt_template_cot | llm
print(chain_cot.invoke({"word": "fields"}).content)
