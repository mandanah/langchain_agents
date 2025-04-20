from langchain.prompts import (
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate,
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
)

s_msg = SystemMessagePromptTemplate.from_template("system message\n\n")

h_msg = HumanMessagePromptTemplate.from_template(
    "thsi is an example user prompt: {human}\n", input_variables=["human"]
)
ai_msg = AIMessagePromptTemplate.from_template("this is an AI message: {ai}\n")
prompt = ChatPromptTemplate.from_messages([s_msg, h_msg, ai_msg])
print("format: \n", prompt.format(human="hhhhhhh", ai="aiiiiiii"), "\n\n")

"""
	•	Replaces variables in your prompt template ({foo}, {bar} etc.)
	•	Returns a list of messages (e.g. SystemMessage, HumanMessage, etc.)
"""
print(
    "format_messages:\n",
    prompt.format_messages(**{"human": "hhhhhhh", "ai": "aiiiiiii"}),
    "\n\n",
)

"""
	•	Returns a PromptValue object, which has methods like .to_messages() and .to_string()
	•	Useful when you want to inspect, delay, or store the prompt before invoking the LLM
"""
print("format_prompt:\n", prompt.format_prompt(human="hhhhhhh", ai="aiiiiiii"), "\n\n")

####USING chain
chain = {
    "human": lambda x: x["human_input"],
    "ai": lambda x: x["ai_input"],
} | prompt
print(
    "using chain\n",
    chain.invoke({"human_input": "hhhhhhhhhh", "ai_input": "iiiiiiiii"}),
)
