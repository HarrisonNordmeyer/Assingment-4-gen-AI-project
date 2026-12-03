
import os
import warnings
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

from prompts import agent_system_prompt, triage_system_prompt, triage_user_prompt

# Load API tokens

_ = load_dotenv(Path(__file__).with_name(".env"))

if not os.environ.get("OPENAI_API_KEY"):
    raise SystemExit(
        "OPENAI_API_KEY is not set. Open the .env file next to code.py, "
        "paste your OpenAI key after OPENAI_API_KEY=, save it and run again."
    )

# Profile

profile = {
    "name": "Harrison",
    "full_name": "Harrison Nordmeyer",
    "user_profile_background": (
        "Student in DSC 565 - Building Generative AI Applications. "
        "Works with a project team on generative AI applications."
    ),
}

prompt_instructions = {
    "triage_rules": {
        "ignore": (
            "Spam emails, marketing newsletters, advertisements, "
            "paid AI essay writer subscriptions, discounted LLM API credits, "
            "and mass promotional announcements."
        ),
        "notify": (
            "Important information that does not require a response, "
            "including a DSC 565 project team member reporting that they are sick "
            "and will miss the next team meeting."
        ),
        "respond": (
            "Direct questions from classmates or project team members, "
            "meeting requests, and messages requiring a direct reply."
        ),
        "Prompt Engineering": (
            "Emails about designing system prompts, prompt structure, "
            "few-shot examples, zero-shot prompting, and improving LLM outputs."
        ),
        "RAG": (
            "Emails about Retrieval-Augmented Generation, document chunking, "
            "embeddings, vector databases, retrieval methods, and knowledge retrieval."
        ),
        "AI Agents": (
            "Emails about AI agents, tool calling, agent workflows, "
            "LangGraph, autonomous agents, and multi-agent systems."
        ),
    },
    "agent_instructions": (
        "You are assisting Harrison Nordmeyer, a student in DSC 565 - "
        "Building Generative AI Applications. Help manage his emails and schedule."
    ),
}

# Example incoming emails

emails = [
    {
        "from": "AI Writer Promotions <offers@aiwriter.example>",
        "to": "Harrison Nordmeyer <harrison@example.com>",
        "subject": "50% OFF! Subscribe to our AI Essay Writer Today!",
        "body": """
Hi Harrison,

Write your entire college essay in seconds with our powerful AI Essay Writer!

Subscribe today and receive 50% off your first year.
We also offer discounted LLM API credits for students.

Click here to purchase your subscription today!

Best,
The AI Writer Promotions Team
""",
        "expected": "ignore",
    },
    {
        "from": "Alex Smith <alex@example.com>",
        "to": "Harrison Nordmeyer <harrison@example.com>",
        "subject": "Unable to Attend Our Next DSC 565 Meeting",
        "body": """
Hi Harrison,

I wanted to let you know that I am sick and will not be able
to attend our next DSC 565 project team meeting.

I will catch up on anything I miss and check with the team
for updates.

Thanks,
Alex
""",
        "expected": "notify",
    },
    {
        "from": "Jordan Lee <jordan@example.com>",
        "to": "Harrison Nordmeyer <harrison@example.com>",
        "subject": "Question About Few-Shot Prompting",
        "body": """
Hi Harrison,

For our DSC 565 project, I am working on improving our system prompt.

Do you think including three or four few-shot examples would help
the model produce more consistent responses?

I am also wondering whether we should separate the system instructions
from the user prompt.

Thanks,
Jordan
""",
        "expected": "Prompt Engineering",
    },
    {
        "from": "Taylor Brown <taylor@example.com>",
        "to": "Harrison Nordmeyer <harrison@example.com>",
        "subject": "DSC 565 RAG Question About Chunking and Embeddings",
        "body": """
Hi Harrison,

I am working on the RAG portion of our DSC 565 project.

What chunk size do you think we should use when splitting documents
before generating embeddings?

Should we store the embeddings in a vector database such as ChromaDB
to improve document retrieval?

Thanks,
Taylor
""",
        "expected": "RAG",
    },
    {
        "from": "Morgan Davis <morgan@example.com>",
        "to": "Harrison Nordmeyer <harrison@example.com>",
        "subject": "Question About AI Agents and Tool Calling",
        "body": """
Hi Harrison,

For our DSC 565 project, I have been researching AI agents.

How should we implement tool calling so that an agent can decide
when to use an external tool?

Would using a LangGraph workflow help manage the different agent steps?

Thanks,
Morgan
""",
        "expected": "AI Agents",
    },
]

# Triage setup

llm = init_chat_model("openai:gpt-4o-mini")


class Router(BaseModel):
    """Analyze an incoming email and classify it."""

    reasoning: str = Field(
        description="Brief explanation for the email classification."
    )

    classification: Literal[
        "ignore",
        "respond",
        "notify",
        "Prompt Engineering",
        "RAG",
        "AI Agents",
    ] = Field(
        description=(
            "Classify the email as ignore, respond, notify, "
            "Prompt Engineering, RAG, or AI Agents."
        )
    )


llm_router = llm.with_structured_output(Router)

system_prompt = triage_system_prompt.format(
    full_name=profile["full_name"],
    name=profile["name"],
    examples=None,
    user_profile_background=profile["user_profile_background"],
    triage_no=prompt_instructions["triage_rules"]["ignore"],
    triage_notify=prompt_instructions["triage_rules"]["notify"],
    triage_email=prompt_instructions["triage_rules"]["respond"],
    triage_prompt_engineering=prompt_instructions["triage_rules"]["Prompt Engineering"],
    triage_rag=prompt_instructions["triage_rules"]["RAG"],
    triage_ai_agents=prompt_instructions["triage_rules"]["AI Agents"],
)

# Run all five email classification tests

print("\n========== EMAIL TRIAGE TESTS ==========")

for number, email in enumerate(emails, start=1):

    user_prompt = triage_user_prompt.format(
        author=email["from"],
        to=email["to"],
        subject=email["subject"],
        email_thread=email["body"],
    )

    result = llm_router.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )

    print(f"\n--- Test {number}: {email['subject']} ---")
    print(f"Expected: {email['expected']}")
    print(f"Actual:   {result.classification}")
    print(f"Reason:   {result.reasoning}")

    if result.classification == email["expected"]:
        print("Result:   PASS")
    else:
        print("Result:   FAIL")


# Main agent tools

@tool
def write_email(to: str, subject: str, content: str) -> str:
    """Write and send an email."""
    return f"Email sent to {to} with subject '{subject}'"


@tool
def schedule_meeting(
    attendees: list[str],
    subject: str,
    duration_minutes: int,
    preferred_day: str
) -> str:
    """Schedule a calendar meeting."""
    return (
        f"Meeting '{subject}' scheduled for {preferred_day} "
        f"with {len(attendees)} attendees"
    )


@tool
def check_calendar_availability(day: str) -> str:
    """Check calendar availability for a given day."""
    return f"Available times on {day}: 9:00 AM, 2:00 PM, 4:00 PM"


# Main agent prompt

def create_prompt(state):
    return [
        {
            "role": "system",
            "content": agent_system_prompt.format(
                instructions=prompt_instructions["agent_instructions"],
                **profile
            )
        }
    ] + state["messages"]


print("\n--- agent_system_prompt ---")
print(agent_system_prompt)

tools = [write_email, schedule_meeting, check_calendar_availability]

warnings.filterwarnings(
    "ignore",
    message="create_react_agent has been moved"
)

agent = create_react_agent(
    "openai:gpt-4o",
    tools=tools,
    prompt=create_prompt,
)

response = agent.invoke(
    {
        "messages": [{
            "role": "user",
            "content": "What is my availability for Tuesday?"
        }]
    }
)

print("\n--- Main agent: Tuesday availability ---")
response["messages"][-1].pretty_print()
