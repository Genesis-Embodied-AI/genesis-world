#!/usr/bin/env python3
"""Check an issue or a pull request of genesis-world against the contributor guidelines, and act on the verdict.

Comment the violations on the item, label it, and close it for any violation that is not minor. An item the bot
closed is checked again on every update of its author, and reopened once it is fixed. See the Guidelines Bot workflow.
"""

import argparse
import enum
import functools
import json
import os
import re
import subprocess
import urllib.parse
from pathlib import Path
from typing import NamedTuple

import anthropic

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
MARKER = "<!-- guidelines-bot"
LABEL = "guidelines violation"
MAX_DIFF_CHARS = 200_000
MODEL = "claude-sonnet-5-5"
GUIDELINES_URL = "https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/CONTRIBUTING.md"
CONTRIBUTING = f"[contributor guidelines]({GUIDELINES_URL})"
CODING = "[coding guidelines](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/CODING_GUIDELINES.md)"
PR_TEMPLATE = (
    "[pull request template]"
    "(https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/.github/pull_request_template.md)"
)
# A few violations of the coding guidelines go unreported, since the count of Claude is unsteady at that scale, and the
# code review catches them.
CODING_VIOLATIONS_UNREPORTED = 3


class Severity(enum.StrEnum):
    """What a violation does to the item it is found in."""

    SEVERE = "severe"
    """Closes the item for good, since no edit of the item fixes it."""
    FIXABLE = "fixable"
    """Closes the item until an edit of its author fixes it."""
    MINOR = "minor"
    """Is reported, and never closes the item. A violation that only new commits fix is minor, since GitHub attaches no
    commit to a closed pull request, which the bot could then never see fixed."""


class Outcome(enum.StrEnum):
    """What the bot does with a reviewed item."""

    CLOSE = "close"
    NEEDS_CHANGES = "needs_changes"
    PASS = "pass"


class Violation(NamedTuple):
    """A rule of the contributor guidelines that the bot checks."""

    message: str
    """Bullet of the comment on an item that commits the violation."""
    severity: Severity
    criterion: str | None
    """Definition of the violation for Claude, which decides whether the item commits it, or None for a violation that
    the script decides from the facts it fetches."""


VIOLATIONS = {
    "issue": {
        "issue_template": Violation(
            f"Issue does not follow the issue template, violating the {CONTRIBUTING}",
            Severity.FIXABLE,
            "the issue follows no issue template, is empty, or leaves a required field of its template missing or too "
            "thin to act on (for a bug report, the expected behavior, the OS, backend or version).",
        ),
        "issue_no_reproduction": Violation(
            f"Bug report has no standalone reproduction, violating the {CONTRIBUTING}",
            Severity.FIXABLE,
            "a bug report has no standalone reproduction that someone else can run, nor a snippet of the application "
            "code.",
        ),
        "issue_no_application": Violation(
            f"Issue states no practical application, violating the {CONTRIBUTING}",
            Severity.FIXABLE,
            "the issue states no practical application: a concrete use case of its author, what they run or build with "
            'Genesis World ("I train locomotion policies with RL", "I simulate my lab\'s gripper for grasp planning"), '
            "and what fails in it. A reproducer, a scenario built to exhibit the defect, or an analysis of the code is "
            'not one. Neither is a "use case" that restates the content of the reproducer as something they do ("I '
            'load models with spring-loaded joints and check Genesis against MuJoCo"), or an impact stated for '
            'hypothetical users ("any robot whose ...").\n\n'
            "  Judge the application against the common user. A core physics defect that a basic scene with default "
            "options hits (a box falling through the ground plane, a resting object gaining energy, a wrong free fall) "
            "blocks every user, and needs no application. A defect that only a specific kind of asset, option or input "
            "reaches (an MJCF attribute the parser ignores, the colors of one asset format) needs the author to name "
            'the asset they use and why: "I am trying to use the MJCF model that X provides, and Genesis World does '
            'not support its Y yet". An asset written for the report, or a description of the feature in general, is '
            "no such application.",
        ),
        "issue_no_video": Violation(
            f"Bug report of a physics or rendering defect shows no video or screenshot, violating the {CONTRIBUTING}",
            Severity.FIXABLE,
            "a bug report of a physics or rendering defect attaches no video or screenshot showing it.",
        ),
    },
    "pr": {
        "pr_issue_not_planned": Violation(
            f"The issue this pull request resolves was closed as not planned, violating the {CONTRIBUTING}",
            Severity.SEVERE,
            None,
        ),
        "pr_not_accepted": Violation(
            f"Typo, formatting and documentation-only pull requests are not accepted, per the {CONTRIBUTING}",
            Severity.SEVERE,
            "it is a typo, formatting or documentation-only change.",
        ),
        "pr_no_issue": Violation(
            f"Pull request resolves no issue, violating the {CONTRIBUTING}",
            Severity.FIXABLE,
            None,
        ),
        "pr_issue_no_application": Violation(
            f"The issue this pull request resolves states no practical application, violating the {CONTRIBUTING}",
            Severity.FIXABLE,
            "the issue it resolves commits `issue_no_application`. When that issue has `opened_by_pr_author` false, "
            "the author of the pull request must state a concrete use case of their own, in their comments on the "
            "issue (`pr_author_comments`) or in the description of the pull request: what they run with Genesis World "
            '("I train locomotion policies with RL on 4096 environments", "I build a grasping benchmark on these '
            'assets") and how the issue blocks it. Report the violation when they state none, whatever the issue '
            "itself says: the application of the issue author does not count for them, nor does a restatement of the "
            "issue.",
        ),
        "pr_empty_description": Violation(
            f"Pull request description violates the {CONTRIBUTING}",
            Severity.FIXABLE,
            "the description is empty or the bare template.",
        ),
        "pr_template": Violation(
            f"Pull request title or description does not follow the {PR_TEMPLATE}",
            Severity.MINOR,
            "the title lacks its tag or does not state the benefit to users, or a section of the description template "
            "other than Tests and validation is left empty.",
        ),
        "pr_scope": Violation(
            f"Pull request covers more than one orthogonal objective, violating the {CONTRIBUTING}",
            Severity.MINOR,
            "it covers more than one orthogonal objective.",
        ),
        "pr_validation": Violation(
            f"Pull request lacks the validation that the Tests and validation section of the {PR_TEMPLATE} asks for",
            Severity.FIXABLE,
            "the pull request lacks the validation that the Tests and validation section of its template asks for (the "
            "tests run and their environment, a screenshot or video for a physics or rendering change, a performance "
            "comparison for a physics or rendering change, an accuracy comparison for a physics change).",
        ),
        "pr_no_regression_test": Violation(
            f"Bug fix lacks the regression test that the {CODING} ask for",
            Severity.MINOR,
            "the pull request fixes a bug without adding or extending the test that fails without the fix, as "
            "`CODING_GUIDELINES.md` asks.",
        ),
    },
}


class Verdict(NamedTuple):
    kind: str
    """'issue' or 'pr', the key of VIOLATIONS."""
    violations: list[str]
    """Ids of the violations found, keys of VIOLATIONS[kind]."""
    has_coding_violations: bool
    """Whether the added lines of a pull request break the coding guidelines in more places than go unreported."""

    @property
    def outcome(self):
        severities = {VIOLATIONS[self.kind][v].severity for v in self.violations}
        if Severity.SEVERE in severities or Severity.FIXABLE in severities:
            return Outcome.CLOSE
        if self.violations or self.has_coding_violations:
            return Outcome.NEEDS_CHANGES
        return Outcome.PASS


def gh(*args, input=None):
    return subprocess.run(["gh", *args], input=input, capture_output=True, text=True, check=True).stdout


def gh_json(*args):
    # Under --paginate, gh prints one JSON array per page, which --slurp wraps into an outer array.
    if "--paginate" in args:
        return [entry for page in json.loads(gh(*args, "--slurp")) for entry in page]
    return json.loads(gh(*args))


def gh_unless(statuses, *args):
    """Run gh, and return its output, or None if the request fails with one of the HTTP statuses expected."""
    request = subprocess.run(["gh", *args], capture_output=True, text=True)
    if request.returncode == 0:
        return request.stdout
    if not any(f"HTTP {status}" in request.stderr for status in statuses):
        request.check_returncode()
    return None


@functools.cache
def is_collaborator(repo, login):
    # The association of an item misses the organization members whose membership is private, so the collaborator
    # list is asked of the API instead, which answers 404 for a user who is no collaborator.
    return gh_unless([404], "api", f"repos/{repo}/collaborators/{login}") is not None


@functools.cache
def bot_login():
    # An App installation token cannot read its own user, so the workflow passes the login of the App.
    return os.environ.get("GUIDELINES_BOT_LOGIN") or gh_json("api", "user")["login"]


def item_context(repo, number, kind):
    # 'gh pr view' and 'gh issue view' fail on genesis-world with a projectCards GraphQL error, so the item is read
    # over REST. Only the comments of its author are kept, since a maintainer's reply is not the contributor's work.
    item = gh_json("api", f"repos/{repo}/issues/{number}")
    author = item["user"]["login"]
    comments = gh_json("api", f"repos/{repo}/issues/{number}/comments", "--paginate")
    context = {
        "title": item["title"],
        "author": author,
        "author_association": item["author_association"],
        "body": item["body"],
        "author_comments": [c["body"] for c in comments if c["user"]["login"] == author],
    }
    if kind == "issue":
        return context
    # GitHub answers 406 for the diff of a pull request that changes more than 300 files.
    diff = gh_unless([406], "api", f"repos/{repo}/pulls/{number}", "-H", "Accept: application/vnd.github.diff")
    diff = diff if diff is not None else "[diff too large for GitHub to render]"
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + f"\n[diff truncated after {MAX_DIFF_CHARS} characters]"
    context["diff"] = diff
    files = gh_json("api", f"repos/{repo}/pulls/{number}/files", "--paginate")
    context["changed_files"] = [f"{f['filename']} (+{f['additions']} -{f['deletions']})" for f in files]
    # A bare '#N' or a reference that names this repository links one of its issues, and a reference to an issue
    # of another repository says nothing about this one.
    name = re.escape(repo)
    link = rf"(?:(?<![\w/.-])|{name})#(\d+)|github\.com/{name}/issues/(\d+)"
    links = re.findall(link, item["body"] or "", re.IGNORECASE)
    issues_numbers = sorted({int(a or b) for a, b in links} - {number})
    context["linked_issues"] = []
    for issue_number in issues_numbers:
        # A number naming no issue, or a deleted one, links nothing.
        issue = gh_unless([404, 410], "api", f"repos/{repo}/issues/{issue_number}")
        if issue is None:
            continue
        issue = json.loads(issue)
        issue_comments = gh_json("api", f"repos/{repo}/issues/{issue_number}/comments", "--paginate")
        context["linked_issues"].append(
            {
                "number": issue_number,
                "title": issue["title"],
                "author": issue["user"]["login"],
                "opened_by_pr_author": issue["user"]["login"] == author,
                "state": issue["state"],
                "state_reason": issue["state_reason"],
                "is_closed_by_guidelines_bot": (issue["closed_by"] or {}).get("login") == bot_login(),
                "is_pull_request": "pull_request" in issue,
                "body": issue["body"],
                "pr_author_comments": [c["body"] for c in issue_comments if c["user"]["login"] == author],
            }
        )
    return context


def review(repo, number, kind):
    context = item_context(repo, number, kind)
    guideline_paths = ["CONTRIBUTING.md", *sorted(REPO_ROOT.glob(".github/ISSUE_TEMPLATE/*.yml"))]
    if kind == "pr":
        guideline_paths += [".github/pull_request_template.md", "AGENTS.md", "CODING_GUIDELINES.md"]
    guidelines = "\n\n".join(
        f"=== {REPO_ROOT.joinpath(path).relative_to(REPO_ROOT)} ===\n{REPO_ROOT.joinpath(path).read_text()}"
        for path in guideline_paths
    )
    asked = {
        k: {violation_id: v for violation_id, v in VIOLATIONS[k].items() if v.criterion is not None} for k in VIOLATIONS
    }
    criteria = {
        k: "\n".join(f"- `{violation_id}`: {v.criterion}" for violation_id, v in asked[k].items()) for k in asked
    }
    prompt = (
        (HERE / "guidelines_bot_prompt.md")
        .read_text()
        .format(
            kind_name="pull request" if kind == "pr" else "issue",
            repo=repo,
            issue_violations=criteria["issue"],
            pr_violations=criteria["pr"],
            guidelines=guidelines,
            item=json.dumps(context, indent=1),
        )
    )
    # Claude gets no tool: everything it judges is in the prompt, and its output is posted publicly, so a prompt
    # injection in the item has nothing to act on, and can only pick violations from the fixed list.
    schema = {
        "type": "object",
        "required": ["violations", "high_confidence_coding_guidelines_violations"],
        "additionalProperties": False,
        "properties": {
            "violations": {"type": "array", "items": {"type": "string", "enum": list(asked[kind])}},
            "high_confidence_coding_guidelines_violations": {"type": "integer"},
        },
    }
    response = anthropic.Anthropic().beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"Claude stopped on {response.stop_reason}: {response.stop_details}")
    output = json.loads(next(block.text for block in response.content if block.type == "text"))
    usage = f"{response.usage.input_tokens} input and {response.usage.output_tokens} output tokens"
    violations = list(dict.fromkeys(output["violations"]))
    if kind == "pr":
        issues = [issue for issue in context["linked_issues"] if not issue["is_pull_request"]]
        if not issues:
            violations.append("pr_no_issue")
        # The bot closes as not planned too, for violations its author can fix, which is no decision of a maintainer.
        if issues and all(i["state_reason"] == "not_planned" and not i["is_closed_by_guidelines_bot"] for i in issues):
            violations.append("pr_issue_not_planned")
    coding_violations = output["high_confidence_coding_guidelines_violations"]
    has_coding_violations = kind == "pr" and coding_violations > CODING_VIOLATIONS_UNREPORTED
    return Verdict(kind, violations, has_coding_violations), usage


def render(verdict, is_reopened, is_reopen_refused):
    kind = verdict.kind
    noun = "pull request" if kind == "pr" else "issue"
    if is_reopen_refused:
        return (
            f"{MARKER} -->\nThe violations that closed this pull request have been addressed, but GitHub refuses to "
            "reopen it, since its branch changed while it was closed. Open a new pull request from the branch."
        )
    reopened = []
    if is_reopened:
        # A minor violation left is listed below, so the line names only the violations that closed the item.
        reason = "have" if verdict.outcome == Outcome.PASS else "that closed it have"
        reopened = [f"Reopened this {noun}, since the violations {reason} been addressed.", ""]
    if verdict.outcome == Outcome.PASS:
        return "\n".join([f"{MARKER} -->", *reopened, "Thank you for your contribution!"])
    # A close lists only the violations that close the item, since a minor one never does.
    is_close = verdict.outcome == Outcome.CLOSE
    violations = [v for v in verdict.violations if not is_close or VIOLATIONS[kind][v].severity != Severity.MINOR]
    bullets = [f"- {VIOLATIONS[kind][v].message}." for v in violations]
    if is_close:
        welcome = "Please be considerate of our community. "
        welcome += f"{noun.capitalize()}s are welcome so long as they follow the guidelines."
        # A severe violation stays whatever the author edits, so only an item without one is promised a reopening.
        if all(VIOLATIONS[kind][v].severity != Severity.SEVERE for v in verdict.violations):
            welcome += f" Edit this {noun} so that it follows the guidelines, and it will be reopened."
        return "\n".join([f"{MARKER} -->", "Closed due to the following violations:", "", *bullets, "", welcome])
    total = len(verdict.violations)
    lines = [f"{MARKER} -->", *reopened]
    if total:
        lines += [
            f"Found {total} violation{'s' * (total > 1)} of the contributor guidelines in this {noun}:",
            "",
            *bullets,
            "",
        ]
    if verdict.has_coding_violations:
        lines += [
            f"The added code {'also ' * bool(total)}appears to break the {CODING} in several places. See the automated "
            "reviews of cubic and Codex on this pull request.",
            "",
        ]
    lines.pop()
    return "\n".join(lines)


def bot_comment(repo, number):
    comments = gh_json("api", f"repos/{repo}/issues/{number}/comments", "--paginate")
    return next((c for c in comments if c["user"]["login"] == bot_login() and c["body"].startswith(MARKER)), None)


def apply(repo, number, verdict, is_closed):
    is_reopening = is_closed and verdict.outcome != Outcome.CLOSE
    # GitHub refuses to reopen a pull request whose branch was deleted or force-pushed while it was closed, so the
    # item is reopened before its comment says so, and the comment asks for a new pull request where it cannot be.
    reopen = ("api", "-X", "PATCH", f"repos/{repo}/issues/{number}", "-f", "state=open")
    is_reopen_refused = is_reopening and gh_unless([422], *reopen) is None
    is_reopened = is_reopening and not is_reopen_refused
    body = render(verdict, is_reopened, is_reopen_refused)
    comment = bot_comment(repo, number)
    if comment is not None:
        gh("api", "-X", "PATCH", f"repos/{repo}/issues/comments/{comment['id']}", "-F", "body=@-", input=body)
    else:
        gh("api", f"repos/{repo}/issues/{number}/comments", "-F", "body=@-", input=body)

    labels = {label["name"] for label in gh_json("api", f"repos/{repo}/issues/{number}/labels")}
    if verdict.outcome != Outcome.PASS and LABEL not in labels:
        gh("api", f"repos/{repo}/issues/{number}/labels", "-f", f"labels[]={LABEL}")
    if verdict.outcome == Outcome.PASS and LABEL in labels:
        gh("api", "-X", "DELETE", f"repos/{repo}/issues/{number}/labels/{urllib.parse.quote(LABEL)}")
    if verdict.outcome == Outcome.CLOSE and not is_closed:
        gh(
            "api",
            "-X",
            "PATCH",
            f"repos/{repo}/issues/{number}",
            "-f",
            "state=closed",
            "-f",
            "state_reason=not_planned",
        )


def is_overridden(repo, number):
    # A collaborator reopening an item or removing its label overrides the verdict of the bot, which would otherwise
    # close it again. The bot removes the label itself from an item that passes, so its own events do not count.
    events = gh_json("api", f"repos/{repo}/issues/{number}/events", "--paginate")
    return any(
        e["actor"]["login"] != bot_login() and is_collaborator(repo, e["actor"]["login"])
        for e in events
        if e["event"] == "reopened" or (e["event"] == "unlabeled" and e["label"]["name"] == LABEL)
    )


def review_item(repo, number, include_collaborators, dry_run):
    item = gh_json("api", f"repos/{repo}/issues/{number}")
    kind = "pr" if "pull_request" in item else "issue"
    author = item["user"]["login"]
    # The items opened before the bot started were never held to these rules, so it refuses to run without the date.
    since = os.environ.get("GUIDELINES_BOT_SINCE")
    if not since:
        raise SystemExit("Set GUIDELINES_BOT_SINCE to the time the bot starts, e.g. 2026-12-08T00:00:00Z")
    # An item the bot closed gets checked again, so that the edit fixing it reopens it. One closed by anyone else is a
    # decision of its own, which the bot leaves alone.
    is_closed = item["state"] != "open"
    if is_closed and (item["closed_by"] or {}).get("login") != bot_login():
        print(f"#{number}: skipped, closed by someone else than the bot")
        return
    if item.get("draft") or item["user"]["type"] == "Bot":
        print(f"#{number}: skipped, draft or opened by a bot")
        return
    if item["created_at"] < since:
        print(f"#{number}: skipped, opened before {since}")
        return
    if is_collaborator(repo, author) and not include_collaborators:
        print(f"#{number}: skipped, {author} is a collaborator")
        return
    if is_overridden(repo, number):
        print(f"#{number}: skipped, a collaborator reopened it or removed its label")
        return
    verdict, usage = review(repo, number, kind)
    print(f"#{number} ({kind}): {verdict}, {usage}")
    if dry_run:
        print(render(verdict, is_closed and verdict.outcome != Outcome.CLOSE, is_reopen_refused=False))
        return
    apply(repo, number, verdict, is_closed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, help="the issue or pull request to review")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "Genesis-Embodied-AI/genesis-world"))
    parser.add_argument("--dry-run", action="store_true", help="print the verdict, post and close nothing")
    parser.add_argument(
        "--include-collaborators",
        action="store_true",
        help="also check the items of collaborators, for testing on a fork",
    )
    args = parser.parse_args()
    review_item(args.repo, args.number, args.include_collaborators, args.dry_run)


if __name__ == "__main__":
    main()
