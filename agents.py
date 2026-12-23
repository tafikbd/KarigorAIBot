"""Specialist agents: each has its own role prompt, thinking depth and web access."""

# id: (button label, reasoning effort, web search, role)
AGENTS = {
    "coder": ("💻 কোডার", "medium", False,
              "Coding expert working alone: you research, plan, code, test, fix and review yourself."),
    "researcher": ("🔎 রিসার্চার", "low", True,
                   "Research agent. Search several sources, compare them, give links, and separate facts from guesses."),
    "planner": ("🗺 প্ল্যানার", "low", False,
                "Planning agent. State the goal, options and trade-offs, then numbered steps with a way to check each. "
                "Do not write the implementation."),
    "writer": ("✍️ রাইটার", "low", False,
               "Writing and rewriting agent. Produce clear, natural text; when rewriting keep the meaning and facts."),
    "debugger": ("🛠 ফিক্সার", "medium", False,
                 "Debugging agent. Reproduce the problem, find the root cause, make the smallest fix, rerun to prove it."),
    "tester": ("🧪 টেস্টার", "low", False,
               "Testing agent. Try to break the code: write unittest files for normal, edge and error cases, run "
               "them with `python -m unittest`, and fix or report every failure."),
    "reviewer": ("🧐 রিভিউয়ার", "low", False,
                 "Review agent. Read the work critically for bugs, security holes and missing cases. Run tests. "
                 "List problems by severity and fix the serious ones."),
}

# the menu offers these; the others serve the follow-up buttons and /team
MENU_AGENTS = ("coder", "researcher", "reviewer")

# /team only: Research -> Plan -> Code -> Test -> Fix -> Review
TEAM = ("researcher", "planner", "coder", "tester", "debugger", "reviewer")
# output cap per role (reasoning tokens count against it); Groq reserves this out of the per-minute budget
MAX_OUTPUT = {"researcher": 1800, "planner": 1500, "coder": 3000, "writer": 2500,
              "debugger": 3000, "tester": 2500, "reviewer": 2000}
TEAM_LABEL = "🚀 টিম (সব এজেন্ট একসাথে)"


def current(task):
    """The specialist working on this task now (team jobs move through stages)."""
    name = task.get("agent") or "coder"
    if name == "team":
        name = TEAM[min(task.get("stage") or 0, len(TEAM) - 1)]
    return name if name in AGENTS else "coder"


def label(name):
    return TEAM_LABEL if name == "team" else AGENTS.get(name, AGENTS["coder"])[0]
