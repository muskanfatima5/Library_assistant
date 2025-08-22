from agents import Agent, AsyncOpenAI, RunConfig, OpenAIChatCompletionsModel, Runner, function_tool, RunContextWrapper, input_guardrail, GuardrailFunctionOutput, enable_verbose_stdout_logging, ModelSettings
from dotenv import load_dotenv
from pydantic import BaseModel
import os

load_dotenv()

enable_verbose_stdout_logging()

gemini_api_key = os.getenv("GEMINI_API_KEY")

external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

config = RunConfig(
    model=model,
    model_provider=external_client,
)


class User_info(BaseModel):
    name: str
    id: int

class Guardrail_output(BaseModel):
    is_book_available: bool


guardrail_agent = Agent(
    name="Guardrail Agent",
    instructions="check if the user is asking you about books.",
    output_type=Guardrail_output,
    model=model,
    model_settings=ModelSettings(temperature=0.0)  
)


@input_guardrail
async def check_book_availability(ctx: RunContextWrapper[None], agent: Agent, input: str) -> GuardrailFunctionOutput:
    result = await Runner.run(guardrail_agent, input, context=ctx.context, run_config=config)
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_book_available
    )


def always_enabled(run_ctx: RunContextWrapper[None], agent: Agent) -> bool:
    return True


@function_tool(is_enabled=always_enabled)
def search_books(query: str) -> str:
    """
    Search for books based on the query.

    Returns a string indicating the number of books found or if no books were found.
    """
    if query.lower() == "python programming":
        return "Found 5 books on Python programming."
    else:
        return "No books found."

@function_tool(is_enabled=always_enabled)
def search_books(query: str) -> str:
    """
    Search for books based on the query.

    Returns a string indicating the number of books found or if no books were found.
    """
    return f"Found 3 books on {query}."
    

def dynamic_instruction(ctx: RunContextWrapper[None], agent: Agent) -> str:
    name = getattr(ctx.context, "name", "unknown topic")
    return f"User is searching for books on {name}. Please assist them."

@function_tool(is_enabled=always_enabled)
def check_copies_availability(book_title: str) -> str:
    """
    Check the availability of copies for a given book title.

    Returns a string indicating the number of available copies.
    """
    # Dummy implementation for demonstration
    if book_title.lower() == "python programming":
        return "There are 2 copies of 'Python Programming' available."
    else:
        return f"No copies of '{book_title}' are currently available."


library_agent = Agent(
    name="Library Agent",
    instructions=dynamic_instruction,
    tools=[search_books, check_copies_availability],
    input_guardrails=[check_book_availability],
    model=model,
    model_settings=ModelSettings(
        temperature=0.2,
        tool_choice='auto',
        max_tokens=1000,
        parallel_tool_calls=None,
    ),
    reset_tool_choice=False,
    tool_use_behavior='run_llm_again'
)


user_context = User_info(name="Muskan", id=1234)

result = Runner.run_sync(library_agent, "Can you help me find books of social studies?", context=user_context, run_config=config)
print(result.final_output)