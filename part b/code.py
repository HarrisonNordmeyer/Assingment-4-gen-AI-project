
"""
DSC 565 Email Assistant - Task B
Five-level email priority classification with 25 test emails.
"""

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

# Student profile

profile = {
    "name": "Harrison",
    "full_name": "Harrison Nordmeyer",
    "user_profile_background": (
        "Student in DSC 565 - Building Generative AI Applications. "
        "Works on generative AI projects involving prompt engineering, "
        "RAG, and AI agents."
    ),
}

# Five triage categories

prompt_instructions = {
    "triage_rules": {
        "lowest": (
            "Spam, advertisements, unsolicited promotions, and sales messages. "
            "Examples include advertisements for paid AI essay writers, "
            "discounted LLM API credits, and AI subscription offers."
        ),
        "low": (
            "Informational messages that do not require action or a response. "
            "Examples include generative AI newsletters, optional guest talks, "
            "AI research announcements, and general class announcements."
        ),
        "medium": (
            "Routine DSC 565 class matters that have no close deadline. "
            "Examples include classmates asking about readings, discussing "
            "prompt engineering concepts, sharing resources, or asking "
            "general questions about project ideas."
        ),
        "high": (
            "Time-sensitive DSC 565 coursework that requires action soon. "
            "Examples include teammates needing project code before tomorrow, "
            "upcoming project check-ins, assignment deadlines, and urgent "
            "requests for project contributions."
        ),
        "highest": (
            "Urgent matters requiring immediate action because of serious "
            "consequences or security risks. Examples include an instructor "
            "reporting that an LLM API key is exposed in a public repository, "
            "compromised credentials, exposed private data, or a critical "
            "security incident."
        ),
    },
    "agent_instructions": (
        "You are Harrison Nordmeyer's DSC 565 email assistant. "
        "Help prioritize class emails and manage his schedule. "
        "Treat security incidents and immediate risks as the highest priority."
    ),
}

# 25 DSC 565 test emails

emails = [
    # LOWEST: Spam and advertisements

    {
        "from": "AI Essay Pro <sales@essaypro.example>",
        "subject": "50% Off Our AI Essay Writer Subscription!",
        "body": """Hi Harrison,

Want to finish your DSC 565 assignments in seconds?
Subscribe to AI Essay Pro and let our generative AI write
your entire essays and programming explanations.

Get 50% off your annual subscription today!

Purchase now.

AI Essay Pro Marketing Team""",
        "expected": "lowest",
    },
    {
        "from": "LLM Credits Deals <offers@llmdeals.example>",
        "subject": "Discounted GPT API Credits - Limited Time!",
        "body": """Hello Harrison,

Purchase discounted LLM API credits for your generative AI projects.
Get thousands of tokens at an incredibly low price.

This is a limited-time promotional offer.
Click below to purchase your credits.

LLM Credits Deals""",
        "expected": "lowest",
    },
    {
        "from": "AI Homework Solutions <promo@homeworkai.example>",
        "subject": "Let AI Complete Your DSC 565 Homework!",
        "body": """Hi Harrison,

Are you tired of working on your Building Generative AI Applications
assignments?

Our paid AI homework platform automatically completes assignments,
writes Python code, and generates project reports.

Subscribe today for exclusive student pricing!

AI Homework Solutions""",
        "expected": "lowest",
    },
    {
        "from": "PromptMaster Sales <sales@promptmaster.example>",
        "subject": "Buy Our Premium Prompt Engineering Toolkit",
        "body": """Hi Harrison,

We are offering a premium prompt engineering toolkit.
Our paid product includes thousands of AI prompts, automated
essay generation, and unlimited access to our AI assistant.

Purchase a subscription today and save 40%.

PromptMaster Team""",
        "expected": "lowest",
    },
    {
        "from": "AI Cloud Promotions <marketing@aicloud.example>",
        "subject": "Special Offer: Upgrade Your AI API Plan",
        "body": """Hello,

Upgrade to our premium generative AI API service today.
Receive discounted monthly credits, faster model responses,
and unlimited AI-generated content.

This promotional offer is not affiliated with DSC 565.

Click here to subscribe.

AI Cloud Marketing""",
        "expected": "lowest",
    },

    # LOW: Informational messages requiring no action

    {
        "from": "Generative AI Weekly <newsletter@genai.example>",
        "subject": "This Week's Generative AI Newsletter",
        "body": """Hi Harrison,

Here is this week's generative AI newsletter.

This edition discusses recent developments in large language models,
multimodal AI, and open-source generative AI tools.

No action is required. We hope you enjoy reading!

Generative AI Weekly""",
        "expected": "low",
    },
    {
        "from": "DSC 565 Department <announcements@university.example>",
        "subject": "Optional Guest Talk on Large Language Models",
        "body": """Hello DSC 565 students,

The Computer Science department will host an optional guest talk
about recent developments in large language models next month.

Attendance is voluntary, and there is no assignment associated
with this event.

This message is for informational purposes only.

DSC 565 Department""",
        "expected": "low",
    },
    {
        "from": "AI Research Digest <research@ai.example>",
        "subject": "New Research Articles About Generative AI",
        "body": """Hi Harrison,

We have published our monthly collection of research articles
covering generative AI, transformer models, and language model evaluation.

You can browse the articles whenever you have time.

There is no response or action required.

AI Research Digest""",
        "expected": "low",
    },
    {
        "from": "DSC 565 Instructor <instructor@university.example>",
        "subject": "FYI: New Generative AI Research Resource",
        "body": """Hello everyone,

I wanted to share a new online resource containing research papers
about generative AI applications.

It includes articles about retrieval systems, language models,
and AI evaluation.

This is optional reading for anyone interested.

Professor""",
        "expected": "low",
    },
    {
        "from": "University Technology News <news@university.example>",
        "subject": "University Announces New AI Computing Resources",
        "body": """Hello students,

The university has announced additional computing resources
for students interested in artificial intelligence research.

The new resources will be available later this semester.

This is a general announcement. No action is needed.

University Technology News""",
        "expected": "low",
    },

    # MEDIUM: Routine class matters with no close deadline

    {
        "from": "Jordan Lee <jordan@university.example>",
        "subject": "Question About the Prompt Engineering Reading",
        "body": """Hi Harrison,

I was reading the prompt engineering material for DSC 565.

I was wondering how few-shot prompting differs from zero-shot
prompting in terms of providing examples to the language model.

Have you found any useful explanations in the reading?

There is no immediate deadline. Just curious about your thoughts.

Thanks,
Jordan""",
        "expected": "medium",
    },
    {
        "from": "Taylor Brown <taylor@university.example>",
        "subject": "Thoughts on Different Embedding Models",
        "body": """Hi Harrison,

For our DSC 565 discussions, I have been looking into different
embedding models that can be used for RAG applications.

Have you compared OpenAI embeddings with any open-source
embedding models?

I am just exploring the options for our project.

Thanks,
Taylor""",
        "expected": "medium",
    },
    {
        "from": "Morgan Davis <morgan@university.example>",
        "subject": "General Question About LangGraph",
        "body": """Hi Harrison,

I have started learning more about LangGraph for our DSC 565 class.

I was wondering how its graph-based workflows differ from
a basic LangChain agent.

I am interested in understanding the concepts before we use
them in our next project.

Thanks,
Morgan""",
        "expected": "medium",
    },
    {
        "from": "Casey Wilson <casey@university.example>",
        "subject": "Sharing a Prompt Engineering Resource",
        "body": """Hi Harrison,

I found an interesting article about system prompt design
and improving responses from large language models.

It discusses role instructions, context, and examples.

I thought it might be useful for our DSC 565 class.

Take a look whenever you have time.

Casey""",
        "expected": "medium",
    },
    {
        "from": "Alex Smith <alex@university.example>",
        "subject": "Question About Our RAG Project Idea",
        "body": """Hi Harrison,

I have been thinking about possible RAG project ideas
for DSC 565.

Would using a vector database to search through course documents
be a good example of a practical RAG application?

I would like to discuss some ideas when you have time.

Thanks,
Alex""",
        "expected": "medium",
    },

    # HIGH: Time-sensitive coursework

    {
        "from": "Jordan Lee <jordan@university.example>",
        "subject": "Need Your RAG Pipeline Code Before Tomorrow",
        "body": """Hi Harrison,

Our DSC 565 project check-in is tomorrow morning.

Could you send me your current RAG pipeline code tonight?
I need to integrate the retrieval and embedding components
before our presentation.

Please send it as soon as possible so I have time to test it.

Thanks,
Jordan""",
        "expected": "high",
    },
    {
        "from": "Taylor Brown <taylor@university.example>",
        "subject": "Urgent: Project Slides Due Tomorrow",
        "body": """Hi Harrison,

Our DSC 565 presentation slides need to be submitted tomorrow.

I still need your section explaining our AI agent architecture.
Could you finish and send that section by this evening?

We need enough time to combine everyone's work before submission.

Thanks,
Taylor""",
        "expected": "high",
    },
    {
        "from": "Morgan Davis <morgan@university.example>",
        "subject": "Please Review the RAG Results Before Today's Check-In",
        "body": """Hi Harrison,

Our DSC 565 team check-in is later today.

Could you review the latest RAG retrieval results and let me know
if the chunking strategy needs to be changed?

We need to finalize our results before the meeting.

Thanks,
Morgan""",
        "expected": "high",
    },
    {
        "from": "Casey Wilson <casey@university.example>",
        "subject": "DSC 565 Assignment Due Tonight - Need Your Feedback",
        "body": """Hi Harrison,

The DSC 565 assignment is due tonight.

Would you be able to review my explanation of few-shot prompting
and let me know if anything important is missing?

I need to make the corrections before submitting it.

Thanks,
Casey""",
        "expected": "high",
    },
    {
        "from": "Alex Smith <alex@university.example>",
        "subject": "Our AI Agent Demo Is Tomorrow - Need Tool Integration",
        "body": """Hi Harrison,

Our DSC 565 AI agent demonstration is scheduled for tomorrow.

The tool-calling portion is not working correctly.
Could you help finish the integration and test the workflow today?

We need the feature working before the demonstration.

Thanks,
Alex""",
        "expected": "high",
    },

    # HIGHEST: Urgent items requiring immediate action

    {
        "from": "DSC 565 Instructor <instructor@university.example>",
        "subject": "URGENT: Your OpenAI API Key Is Exposed Publicly",
        "body": """Hi Harrison,

I discovered that your OpenAI API key appears in a public
GitHub repository associated with your DSC 565 project.

This is a serious security issue.

Immediately revoke the exposed API key, generate a replacement,
and remove the exposed credential from the repository history
where possible.

Please address this immediately to prevent unauthorized API usage.

Professor""",
        "expected": "highest",
    },
    {
        "from": "University IT Security <security@university.example>",
        "subject": "CRITICAL: Unauthorized Access to Your AI Project Account",
        "body": """Hello Harrison,

Our security monitoring system detected unauthorized access
to the account used for your DSC 565 generative AI project.

Your project credentials may be compromised.

Immediately secure your account, change the affected credentials,
and contact university IT security.

This requires immediate attention.

IT Security Team""",
        "expected": "highest",
    },
    {
        "from": "DSC 565 Instructor <instructor@university.example>",
        "subject": "Immediate Action Required: Private Student Data Exposed",
        "body": """Harrison,

A public repository associated with your DSC 565 project appears
to contain private student information.

Immediately restrict public access to the affected repository
and contact me so we can address the exposure.

Do not wait until the next class meeting.

Professor""",
        "expected": "highest",
    },
    {
        "from": "University IT Security <security@university.example>",
        "subject": "EMERGENCY: Active API Credential Abuse Detected",
        "body": """Hi Harrison,

We detected active unauthorized usage of the API credentials
associated with your DSC 565 application.

The credentials may be actively compromised.

Immediately revoke the affected credentials and contact
the IT security team.

This issue requires immediate action.

IT Security Team""",
        "expected": "highest",
    },
    {
        "from": "DSC 565 Instructor <instructor@university.example>",
        "subject": "CRITICAL: Your Public Repository Contains Secret Credentials",
        "body": """Hello Harrison,

A review of your public DSC 565 GitHub repository revealed
that configuration files containing private API credentials
are publicly accessible.

Please immediately secure the repository, revoke the exposed
credentials, and replace them with securely stored credentials.

This is an urgent security incident and must be addressed now.

Professor""",
        "expected": "highest",
    },
]

# Initialize the language model

llm = init_chat_model("openai:gpt-4o-mini")


class Router(BaseModel):
    """Classify an incoming email by its priority."""

    reasoning: str = Field(
        description="Brief explanation for the selected priority."
    )

    classification: Literal[
        "lowest",
        "low",
        "medium",
        "high",
        "highest",
    ] = Field(
        description=(
            "The email priority: lowest, low, medium, high, or highest."
        )
    )


llm_router = llm.with_structured_output(Router)

# Create the triage system prompt

system_prompt = triage_system_prompt.format(
    full_name=profile["full_name"],
    name=profile["name"],
    examples=None,
    user_profile_background=profile["user_profile_background"],
    triage_lowest=prompt_instructions["triage_rules"]["lowest"],
    triage_low=prompt_instructions["triage_rules"]["low"],
    triage_medium=prompt_instructions["triage_rules"]["medium"],
    triage_high=prompt_instructions["triage_rules"]["high"],
    triage_highest=prompt_instructions["triage_rules"]["highest"],
)

# Run all 25 emails through the classifier

print("\n========== DSC 565 EMAIL PRIORITY TESTS ==========")

passed = 0
failed = 0

for number, email in enumerate(emails, start=1):

    user_prompt = triage_user_prompt.format(
        author=email["from"],
        to="Harrison Nordmeyer <harrison@example.com>",
        subject=email["subject"],
        email_thread=email["body"],
    )

    result = llm_router.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )

    correct = result.classification == email["expected"]

    if correct:
        passed += 1
    else:
        failed += 1

    print(f"\n{'=' * 65}")
    print(f"EMAIL TEST {number}")
    print(f"From: {email['from']}")
    print(f"Subject: {email['subject']}")
    print("\nEMAIL TEXT:")
    print(email["body"])
    print(f"Expected category: {email['expected']}")
    print(f"Agent classification: {result.classification}")
    print(f"Reasoning: {result.reasoning}")
    print(f"Test result: {'PASS' if correct else 'FAIL'}")

# Summary

print("\n" + "=" * 65)
print("FINAL TEST SUMMARY")
print("=" * 65)
print(f"Total emails: {len(emails)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Accuracy: {(passed / len(emails)) * 100:.1f}%")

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


warnings.filterwarnings(
    "ignore",
    message="create_react_agent has been moved"
)

tools = [write_email, schedule_meeting, check_calendar_availability]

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
