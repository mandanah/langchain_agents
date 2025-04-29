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


####USING ChatPromptTemplate
print("*" * 100)
system_prompt = "you are a helpful {assistant_type} assistant"
prompt_template = ChatPromptTemplate.from_messages(
    [("system", system_prompt), ("user", "{user_query}")]
)
print(prompt_template.input_variables)
print(prompt_template.messages)

# or

prompt_template = ChatPromptTemplate.from_messages(
    [
        HumanMessagePromptTemplate.from_template("query"),
        SystemMessagePromptTemplate.from_template(system_prompt),
    ]
)
print(prompt_template.input_variables)
print(prompt_template.messages)


##############################
##### FEW SHOT ###############
from langchain.prompts import FewShotChatMessagePromptTemplate
from langchain_core.prompts import FewShotChatMessagePromptTemplate, ChatPromptTemplate

examples = [
    {"input": "2+2", "output": "4"},
    {"input": "2+3", "output": "5"},
]

example_prompt = ChatPromptTemplate.from_messages(
    [("human", "What is {input}?"), ("ai", "{output}")]
)

few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=examples,
    # This is a prompt template used to format each individual example.
    example_prompt=example_prompt,
)

final_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful AI Assistant"),
        few_shot_prompt,
        ("human", "{input}"),
    ]
)
final_prompt.format(input="What is 4+4?")

# Prompt template with dynamically selected examples:


from langchain_core.prompts import SemanticSimilarityExampleSelector
from langchain_core.embeddings import OpenAIEmbeddings
from langchain_core.vectorstores import Chroma

# you could update these example depend on what you ar emaking prediction for
# fore example if you are doing summation in 1 call and completing a sentence in another one you could pass different set of examples
# so example prompt will remain th esame but the examples are changing
examples = [
    {"input": "2+2", "output": "4"},
    {"input": "2+3", "output": "5"},
    {"input": "2+4", "output": "6"},
    # ...
]

to_vectorize = [" ".join(example.values()) for example in examples]
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_texts(to_vectorize, embeddings, metadatas=examples)
example_selector = SemanticSimilarityExampleSelector(vectorstore=vectorstore)

from langchain_core import SystemMessage
from langchain_core.prompts import HumanMessagePromptTemplate
from langchain_core.prompts.few_shot import FewShotChatMessagePromptTemplate

few_shot_prompt = FewShotChatMessagePromptTemplate(
    # Which variable(s) will be passed to the example selector.
    input_variables=["input"],
    example_selector=example_selector,
    # Define how each example will be formatted.
    # In this case, each example will become 2 messages:
    # 1 human, and 1 AI
    example_prompt=(
        HumanMessagePromptTemplate.from_template("{input}")
        + AIMessagePromptTemplate.from_template("{output}")
    ),
)
# Define the overall prompt.
final_prompt = (
    SystemMessagePromptTemplate.from_template("You are a helpful AI Assistant")
    + few_shot_prompt
    + HumanMessagePromptTemplate.from_template("{input}")
)
# Show the prompt
print(final_prompt.format_messages(input="What's 3+3?"))  # noqa: T201

# Use within an LLM
from langchain_core.chat_models import ChatAnthropic

chain = final_prompt | ChatAnthropic(model="claude-3-haiku-20240307")
chain.invoke({"input": "What's 3+3?"})
