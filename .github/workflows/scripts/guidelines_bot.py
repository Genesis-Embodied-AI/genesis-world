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
import yaml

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
    needs_full_diff: bool
    """Whether the violation is judged from the content of the diff, which the bot skips when it truncates the diff."""


# The rules live in the workflow, beside the rest of the configuration of the bot.
RULES = yaml.safe_load(yaml.safe_load((HERE.parent / "guidelines_bot.yml").read_text())["env"]["GUIDELINES_BOT_RULES"])
VIOLATIONS = {
    kind: {
        violation_id: Violation(
            rule["message"].format(contributing=CONTRIBUTING, coding=CODING, pr_template=PR_TEMPLATE),
            Severity(rule["severity"]),
            rule.get("criterion"),
            rule.get("needs_full_diff", False),
        )
        for violation_id, rule in rules.items()
    }
    for kind, rules in RULES.items()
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
def is_team_member(repo, login):
    # A collaborator of the repository or a member of its organization, including a member without access to the
    # repository. The association of an item misses the members whose membership is private, so both lists are asked of
    # the API instead, which answers 404 for a user absent from the list. Private members are visible to a token with
    # the organization permission Members: read alone.
    org = repo.split("/")[0]
    paths = [f"repos/{repo}/collaborators/{login}", f"orgs/{org}/members/{login}"]
    return any(gh_unless([404], "api", path) is not None for path in paths)


@functools.cache
def repo_full_name(name):
    # The API redirects the name a repository had before a rename to the repository, and answers 404 for no repository.
    repository = gh_unless([404], "api", f"repos/{name}")
    return json.loads(repository)["full_name"] if repository is not None else None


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
    is_diff_truncated = diff is None
    diff = diff if diff is not None else "[diff too large for GitHub to render]"
    # Each file gets an equal share of the budget that the smaller files leave, so that the files sorted first in the
    # diff never hide the others. A file within its share is kept whole.
    files_diffs = re.split(r"(?m)^(?=diff --git )", diff)
    budget, cap = MAX_DIFF_CHARS, None
    for i, size in enumerate(sorted(map(len, files_diffs))):
        share = budget // (len(files_diffs) - i)
        if size > share:
            cap = share
            break
        budget -= size
    if cap is not None:
        truncated = f"\n[diff of this file truncated after {cap} characters]\n"
        diff = "".join(d if len(d) <= cap else d[:cap] + truncated for d in files_diffs)
    context["diff"] = diff
    context["is_diff_truncated"] = is_diff_truncated or cap is not None
    files = gh_json("api", f"repos/{repo}/pulls/{number}/files", "--paginate")
    context["changed_files"] = [f"{f['filename']} ({f['status']}, +{f['additions']} -{f['deletions']})" for f in files]
    context["has_new_engine_module"] = any(
        f["status"] == "added" and f["filename"].startswith("genesis/") and f["filename"].endswith(".py") for f in files
    )
    # A bare '#N' or a reference that names this repository links one of its issues, and a reference to an issue
    # of another repository says nothing about this one. A reference may name the repository before a rename, which
    # keeps its owner, so only the names under that owner are looked up, which bounds the requests a body can cost.
    name = r"([\w.-]+/[\w.-]+)"
    link = rf"(?<![\w/.-]){name}?#(\d+)|github\.com/{name}/issues/(\d+)"
    owner = repo.split("/")[0].lower()
    issues_numbers = set()
    for name_a, a, name_b, b in re.findall(link, item["body"] or "", flags=re.IGNORECASE):
        repo_name = (name_a or name_b or repo).lower()
        if repo_name == repo.lower() or (repo_name.split("/")[0] == owner and repo_full_name(repo_name) == repo):
            issues_numbers.add(int(a or b))
    issues_numbers = sorted(issues_numbers - {number})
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
    # A truncated diff hides part of the change, so a verdict on its content would be a guess.
    is_diff_truncated = kind == "pr" and context["is_diff_truncated"]
    asked = {
        k: {
            violation_id: v
            for violation_id, v in VIOLATIONS[k].items()
            if v.criterion is not None and not (is_diff_truncated and v.needs_full_diff)
        }
        for k in VIOLATIONS
    }
    # A blank line separates the paragraphs of a criterion, each indented under the bullet of its violation.
    criteria = {
        k: "\n".join(
            f"- `{violation_id}`: " + "\n\n  ".join(v.criterion.split("\n")) for violation_id, v in asked[k].items()
        )
        for k in asked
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
    usage = f"{response.model}, {response.usage.input_tokens} input and {response.usage.output_tokens} output tokens"
    violations = list(dict.fromkeys(output["violations"]))
    if kind == "pr":
        # A pull request adding a module to the engine is neither a documentation, formatting or warning-only change
        # nor a check of invalid input, so `pr_not_accepted` on it is a misreading that would close it for good.
        if context["has_new_engine_module"]:
            violations = [v for v in violations if v != "pr_not_accepted"]
        issues = [issue for issue in context["linked_issues"] if not issue["is_pull_request"]]
        if not issues:
            violations.append("pr_no_issue")
        # The bot closes as not planned too, for violations its author can fix, which is no decision of a maintainer.
        decided_issues = [i for i in issues if not i["is_closed_by_guidelines_bot"]]
        if decided_issues and all(i["state_reason"] == "not_planned" for i in decided_issues):
            violations.append("pr_issue_not_planned")
        if is_diff_truncated:
            violations.append("pr_too_large")
    coding_violations = output["high_confidence_coding_guidelines_violations"]
    has_coding_violations = kind == "pr" and not is_diff_truncated and coding_violations > CODING_VIOLATIONS_UNREPORTED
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
    # A team member reopening an item or removing its label overrides the verdict of the bot, which would otherwise
    # close it again. The bot removes the label itself from an item that passes, so its own events do not count.
    events = gh_json("api", f"repos/{repo}/issues/{number}/events", "--paginate")
    return any(
        e["actor"]["login"] != bot_login() and is_team_member(repo, e["actor"]["login"])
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
    if is_team_member(repo, author) and not include_collaborators:
        print(f"#{number}: skipped, {author} is a collaborator or a member of the organization")
        return
    if is_overridden(repo, number):
        print(f"#{number}: skipped, a team member reopened it or removed its label")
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
