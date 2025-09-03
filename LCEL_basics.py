# traditional chain: takes prompt -> feed to LLM -> optionally parse response
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.schema.output_parser import StrOutputParser
from langchain.chains import LLMChain


# 1. Create a prompt template
# 2. Create an LLM
# 3. Create a chain
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
prompt = PromptTemplate(
    input_variables=["word"], template="what is one synonym to the given word: {word}"
)
"""
######### OLD Deprecated Way ###########
chain = LLMChain(
    llm=llm,
    prompt=prompt,
    output_parser=StrOutputParser(),
    verbose=True,
)
# print(chain.invoke({"word": "shy"}))
######### END OLD Deprecated Way ###########
"""


################################## chain ###################################
# pipe operator gets the output of the previous step (left side) and passes it to the next step
lcel_chain = prompt | llm | StrOutputParser()
# print(lcel_chain.invoke({"word": "shy"}))


################### Creating Chain Behaviour In Python ###################
class Runnable:
    def __init__(self, func):
        self.func = func

    def __or__(self, other):
        def wrapper(*args, **kwargs):
            intermediate_result = self.func(*args, **kwargs)
            return other.invoke(*intermediate_result)

        return Runnable(wrapper)

    def invoke(self, *args, **kwargs):
        return self.func(*args, **kwargs)


def add_numbers(a, b):
    return a + b, a


def subtract_numbers(a, b):
    return a - b


run1 = Runnable(add_numbers)
run2 = Runnable(subtract_numbers)
print(run1.__or__(run2).invoke(1, 2))

# or
chain = run1 | run2
print(chain.invoke(1, 2))
# __or__(Runnable(subtract_numbers))
"""
Instead of approach above to create a Runnable form any given function you could use 
RunnableLambda which is a wrapper around a function that allows it to be used as a Runnable.

"""
from langchain_core.runnables import RunnableLambda


def add_numbers(a):
    return a + 5


def subtract_numbers(a):
    return a - 5


add_runnable = RunnableLambda(add_numbers)
subtract_runnable = RunnableLambda(subtract_numbers)
chain = add_runnable | subtract_runnable
# Pass a dictionary as input:
