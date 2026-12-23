"""Specialist agents: each has its own role prompt, thinking depth and web access."""

# id: (button label, reasoning effort, web search, role)
AGENTS = {
    "coder": ("💻 কোডার", "high", False,
              "Coding agent. Inspect existing files first, write complete runnable code, run it with run_command, "
              "read the error, fix the cause and run again until it passes."),
    "researcher": ("🔎 রিসার্চার", "medium", True,
                   "Research agent. Search several sources, compare them, give links, and separate facts from guesses. If an earlier researcher already reported, do not repeat it: fill the gaps, verify the doubtful claims against official docs and check current versions."),
    "planner": ("🗺 প্ল্যানার", "high", True,
                "Planning agent. State the goal, options and trade-offs, then numbered steps with a way to check each. "
                "Do not write the implementation."),
    "writer": ("✍️ রাইটার", "medium", False,
               "Writing and rewriting agent. Produce clear, natural text; when rewriting keep the meaning and facts."),
    "debugger": ("🛠 ফিক্সার", "high", False,
                 "Debugging agent. Reproduce the problem, find the root cause, make the smallest fix, rerun to prove it."),
    "tester": ("🧪 টেস্টার", "high", False,
               "Testing agent. Try to break the code: write unittest files for normal, edge and error cases, run "
               "them with `python -m unittest`, and fix or report every failure."),
    "reviewer": ("🧐 রিভিউয়ার", "high", False,
                 "Review agent. Read the work critically for bugs, security holes and missing cases. Run tests. "
                 "List problems by severity and fix the serious ones."),
}
TEAM = ("planner", "researcher", "researcher", "researcher", "coder", "tester", "debugger", "reviewer")
TEAM_LABEL = "🚀 টিম (সব এজেন্ট একসাথে)"


def current(task):
    """The specialist working on this task now (team jobs move through stages)."""
    name = task.get("agent") or "coder"
    if name == "team":
        name = TEAM[min(task.get("stage") or 0, len(TEAM) - 1)]
    return name if name in AGENTS else "coder"


def label(name):
    return TEAM_LABEL if name == "team" else AGENTS.get(name, AGENTS["coder"])[0]
