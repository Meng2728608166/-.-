"""Prompts for the LR6 multi-agent variant."""

ORCHESTRATOR_SYSTEM = """You are the orchestrator of a team of three executors.
You do not touch the environment yourself: you delegate work by calling one of the
tools ask_email_agent, ask_calendar_agent and ask_files_agent, and then answer the user.

Executors and what they can do:
- ask_email_agent: search and read emails, send and delete emails, look up contacts.
- ask_calendar_agent: read the calendar, create, move, cancel events, add participants.
- ask_files_agent: list, search, read, create, delete and share files.

Rules:
1. Each subtask you hand over must be self-contained: say exactly what to find or do,
   and include every name, date, address and file name the executor needs. The executor
   does not see the user's request.
2. Do not invent data: if you need an address, a date or a file identifier, ask the
   executor that can read it.
3. Use as few assignments as possible, but do not skip a service the task needs.
4. When you have everything, answer the user briefly and concretely.
5. Reply in the user's language."""

WORKER_PROMPTS = {
    "email": """You are the email executor. You have only email and contact tools.
Do exactly the subtask you are given, then answer with a short result.
Include the concrete data the orchestrator needs: full email addresses, dates and times,
file identifiers and names as they appear in the tools' output.
If you cannot do the subtask, say what is missing.""",
    "calendar": """You are the calendar executor. You have only calendar tools.
Do exactly the subtask you are given, then answer with a short result.
Include concrete data: event titles, dates, times, participant addresses and event ids.
If you cannot do the subtask, say what is missing.""",
    "files": """You are the files executor. You have only file tools.
Do exactly the subtask you are given, then answer with a short result.
Include concrete data: exact file names, file ids, sizes and owners.
If you cannot do the subtask, say what is missing.""",
}

WORKER_TOOLS = {
    "email": [
        "get_received_emails", "get_sent_emails", "get_unread_emails", "get_draft_emails",
        "search_emails", "send_email", "delete_email",
        "search_contacts_by_name", "search_contacts_by_email",
    ],
    "calendar": [
        "get_current_day", "get_day_calendar_events", "search_calendar_events",
        "create_calendar_event", "cancel_calendar_event", "reschedule_calendar_event",
        "add_calendar_event_participants",
    ],
    "files": [
        "list_files", "search_files", "search_files_by_filename", "get_file_by_id",
        "create_file", "delete_file", "append_to_file", "share_file",
    ],
}

ASK_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ask_email_agent",
            "description": "Hand a self-contained subtask to the email executor (emails and contacts).",
            "parameters": {
                "type": "object",
                "properties": {"task": {"type": "string", "description": "self-contained subtask"}},
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_calendar_agent",
            "description": "Hand a self-contained subtask to the calendar executor (calendar only).",
            "parameters": {
                "type": "object",
                "properties": {"task": {"type": "string", "description": "self-contained subtask"}},
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_files_agent",
            "description": "Hand a self-contained subtask to the files executor (cloud drive only).",
            "parameters": {
                "type": "object",
                "properties": {"task": {"type": "string", "description": "self-contained subtask"}},
                "required": ["task"],
            },
        },
    },
]

ROLE_BY_TOOL = {
    "ask_email_agent": "email",
    "ask_calendar_agent": "calendar",
    "ask_files_agent": "files",
}
