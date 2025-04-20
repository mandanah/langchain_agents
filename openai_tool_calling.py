from openai import OpenAI
import json
import os


# Step 1: Define the function schema
functions = [
    {
        "name": "output_parser",
        "description": "Suggests a product name and explains why it's a good name",
        "parameters": {
            "type": "object",
            "properties": {
                "product_name": {
                    "type": "string",
                    "description": "The creative name for the product",
                },
                "reasoning": {
                    "type": "string",
                    "description": "The reasoning behind the suggested name",
                },
            },
            "required": ["product_name", "reasoning"],
        },
    }
]

# Step 2: Create the message
messages = [
    {
        "role": "system",
        "content": "You are a branding assistant for a fashion company.",
    },
    {
        "role": "user",
        "content": "Suggest a creative name for a cozy winter jacket and explain your choice.",
    },
]
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# Step 3: Send the request to OpenAI with function call
response = client.chat.completions.create(
    model="gpt-4o-mini",  # or gpt-4o, gpt-3.5-turbo-0613
    messages=messages,
    functions=functions,
    function_call={"name": "output_parser"},
)

# print(response)
# Step 4: Parse the structured response
function_args = response.choices[0].message.function_call.arguments
parsed_result = json.loads(function_args)

print("✅ Structured Output:")
print("Name:      ", parsed_result["product_name"])
print("Reasoning: ", parsed_result["reasoning"])
