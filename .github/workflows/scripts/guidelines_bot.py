#!/usr/bin/env python3
"""Check an issue or a pull request of genesis-world against the contributor guidelines, and act on the verdict.

`review` checks one item, comments on it and labels it, and closes it for a severe violation. `close-overdue` reviews
again the warned items past their deadline and closes those still in violation. See the Guidelines Bot workflow.
"""

import argparse
import collections
import datetime as dt
import enum
import functools
import json
import os
import re
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import NamedTuple

import anthropic

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
MARKER = "<!-- guidelines-bot"
DEADLINE = re.compile(r"<!-- guidelines-bot close-after=(\S+) -->")
API_REPOS = "https://api.github.com/repos/"
LABEL = "guidelines violation"
MAX_DIFF_CHARS = 200_000
MODEL = "claude-sonnet-5-5"
# A pull request gets less time than an issue, since its author can mark it as draft to keep working on it.
GRACE = {"pr": dt.timedelta(hours=1), "issue": dt.timedelta(hours=24)}
GUIDELINES_URL = "https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/CONTRIBUTING.md"
CONTRIBUTING = f"[contributor guidelines]({GUIDELINES_URL})"
CODING = "[coding guidelines](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/CODING_GUIDELINES.md)"
PR_TEMPLATE = (
    "[pull request template]"
    "(https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/.github/pull_request_template.md)"
)
# Fewer violations of the coding guidelines go unreported, and the code review catches them.
CODING_VIOLATIONS_FIXABLE = 3


class Severity(enum.StrEnum):
    """What a violation does to the item it is found in."""

    SEVERE = "severe"
    """Closes the item at once, since no edit of the item fixes it."""
    FIXABLE = "fixable"
    """Warns, then closes the item if it remains once the grace period is over."""
    MINOR = "minor"
    """Is reported, and never closes the item."""


class Outcome(enum.StrEnum):
    """What the bot does with a reviewed item."""

    CLOSE = "close"
    WARN = "warn"
    NEEDS_CHANGES = "needs_changes"
    PASS = "pass"


class Violation(NamedTuple):
    """A rule of the contributor guidelines that the bot checks."""

    message: str
    """Bullet of the comment on an item that commits the violation."""
    severity: Severity
    criterion: str
    """Definition of the violation for Claude, which decides whether the item commits it."""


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
            "the only issue it resolves was closed as not planned.",
        ),
        "pr_not_accepted": Violation(
            f"Typo, formatting and documentation-only pull requests are not accepted, per the {CONTRIBUTING}",
            Severity.SEVERE,
            "it is a typo, formatting or documentation-only change.",
        ),
        "pr_no_issue": Violation(
            f"Pull request resolves no issue, violating the {CONTRIBUTING}",
            Severity.FIXABLE,
            "the pull request resolves no issue.",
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
            Severity.FIXABLE,
            "it covers more than one orthogonal objective.",
        ),
        "pr_validation": Violation(
            f"Pull request lacks the validation that the Tests and validation section of the {PR_TEMPLATE} asks for",
            Severity.FIXABLE,
            "the pull request lacks the validation that the Tests and validation section of its template asks for (the "
            "tests run and their environment, a screenshot or video for a physics or rendering change, a performance "
            "comparison for a physics or rendering change, an accuracy comparison for a physics change), or it fixes a "
            "bug without the regression test that `AGENTS.md` asks for.",
        ),
    },
}


class Verdict(NamedTuple):
    outcome: Outcome
    violations: list[str]
    """Ids of the violations found, keys of VIOLATIONS."""
    coding_violations: int
    """Count of the violations of the coding guidelines in the added lines of a pull request."""


def now():
    return dt.datetime.now(dt.timezone.utc)


def gh(*args, input=None):
    return subprocess.run(["gh", *args], input=input, capture_output=True, text=True, check=True).stdout


def gh_json(*args):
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


def author_profile(login):
    user = gh_json("api", f"users/{login}")
    since = (now() - dt.timedelta(days=30)).strftime("%Y-%m-%d")
    profile = {
        "account_created_at": user["created_at"],
        "public_repos": user["public_repos"],
        "followers": user["followers"],
        "company": user["company"],
        "bio": user["bio"],
    }
    # Only the repositories of others count, since activity in one's own repositories says nothing about drive-by
    # reports.
    for kind in ("issue", "pr"):
        query = f"search/issues?q=author:{login}+-user:{login}+is:{kind}+created:>={since}&sort=created&order=desc&per_page=100"
        # The search API allows 30 requests a minute, so a rate-limited query waits out the window once.
        for i_try in range(2):
            search = subprocess.run(["gh", "api", query], capture_output=True, text=True)
            if search.returncode == 0 or "rate limit" not in search.stderr or i_try == 1:
                break
            time.sleep(61)
        # GitHub refuses to search the activity of an account it has flagged.
        if "cannot be searched" in search.stdout:
            profile["activity_search"] = "refused by GitHub, which hides the activity of flagged accounts"
            return profile
        search.check_returncode()
        found = json.loads(search.stdout)
        profile[f"{kind}s_opened_in_others_repos_last_30_days"] = found["total_count"]
        repos = collections.Counter(i["repository_url"].removeprefix(API_REPOS) for i in found["items"])
        profile[f"others_repos_with_{kind}s_last_30_days"] = len(repos)
        profile[f"top_others_repos_with_{kind}s"] = [f"{name} ({count})" for name, count in repos.most_common(8)]
    return profile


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
        "author_profile": author_profile(author),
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
                "is_pull_request": "pull_request" in issue,
                "body": issue["body"],
                "pr_author_comments": [c["body"] for c in issue_comments if c["user"]["login"] == author],
            }
        )
    return context


def ask_claude(prompt, schema):
    """Return the verdict of Claude on the prompt, and the usage of the request for the log."""
    # Without an API key, a local test runs on the Claude Code login of the developer instead.
    if not os.environ.get("ANTHROPIC_API_KEY"):
        cmd = [
            "claude",
            "-p",
            "--model",
            MODEL,
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(schema),
            "--tools",
            "",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--max-turns",
            "5",
        ]
        claude = subprocess.run(cmd, input=prompt, capture_output=True, text=True, check=True, timeout=900)
        result = json.loads(claude.stdout)
        if result.get("is_error"):
            raise RuntimeError(f"claude failed: {result.get('result')}")
        return result["structured_output"], f"${result['total_cost_usd']:.2f}"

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
    text = next(block.text for block in response.content if block.type == "text")
    return json.loads(text), f"{response.usage.input_tokens} input and {response.usage.output_tokens} output tokens"


def review(repo, number, kind):
    context = item_context(repo, number, kind)
    guideline_paths = ["CONTRIBUTING.md", *sorted(REPO_ROOT.glob(".github/ISSUE_TEMPLATE/*.yml"))]
    if kind == "pr":
        guideline_paths += [".github/pull_request_template.md", "AGENTS.md", "CODING_GUIDELINES.md"]
    guidelines = "\n\n".join(
        f"=== {REPO_ROOT.joinpath(path).relative_to(REPO_ROOT)} ===\n{REPO_ROOT.joinpath(path).read_text()}"
        for path in guideline_paths
    )
    criteria = {
        k: "\n".join(f"- `{violation_id}`: {v.criterion}" for violation_id, v in VIOLATIONS[k].items())
        for k in VIOLATIONS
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
        "required": ["violations", "coding_guidelines_violations"],
        "additionalProperties": False,
        "properties": {
            "violations": {"type": "array", "items": {"type": "string", "enum": list(VIOLATIONS[kind])}},
            "coding_guidelines_violations": {"type": "integer"},
        },
    }
    output, usage = ask_claude(prompt, schema)
    violations = list(dict.fromkeys(output["violations"]))
    coding_violations = output["coding_guidelines_violations"] if kind == "pr" else 0
    severities = {VIOLATIONS[kind][v].severity for v in violations}
    if Severity.SEVERE in severities:
        outcome = Outcome.CLOSE
    elif Severity.FIXABLE in severities or coding_violations >= CODING_VIOLATIONS_FIXABLE:
        outcome = Outcome.WARN
    elif violations:
        outcome = Outcome.NEEDS_CHANGES
    else:
        outcome = Outcome.PASS
    return Verdict(outcome, violations, coding_violations), usage


def render(kind, verdict, deadline):
    noun = "pull request" if kind == "pr" else "issue"
    if verdict.outcome == Outcome.PASS:
        lines = [f"{MARKER} -->", "Thank you for your contribution!", ""]
        return "\n".join([*lines, f"<sub>I am a bot who checks for {CONTRIBUTING} violations.</sub>"])
    # A close lists only the violations that close the item, since a minor one never does.
    is_close = verdict.outcome == Outcome.CLOSE
    violations = [v for v in verdict.violations if not is_close or VIOLATIONS[kind][v].severity != Severity.MINOR]
    bullets = [f"- {VIOLATIONS[kind][v].message}." for v in violations]
    count = verdict.coding_violations if verdict.coding_violations >= CODING_VIOLATIONS_FIXABLE else 0
    if count:
        bullets.append(f"- {count} violations of the {CODING}.")
    if is_close:
        # An item closes for a severe violation, or for fixable ones still there past the deadline of its warning.
        if any(VIOLATIONS[kind][v].severity == Severity.SEVERE for v in verdict.violations):
            headline = f"I'm closing this {noun} due to unfixable violations of contributor guidelines:"
        else:
            headline = (
                f"I'm closing this {noun} due to violations of contributor guidelines that remain past the deadline:"
            )
        footer = f"Please be considerate of our community. {noun.capitalize()}s are welcome as long as they follow the guidelines."
        return "\n".join([f"{MARKER} -->", headline, "", *bullets, "", footer])
    total = len(verdict.violations) + count
    lines = [
        f"{MARKER} -->",
        f"This {noun} has {total} violation{'s' * (total > 1)} of contributor guidelines:",
        "",
        *bullets,
    ]
    if verdict.outcome == Outcome.WARN:
        hours = max(round((deadline - now()).total_seconds() / 3600), 1)
        warning = f"This is a warning that your {noun} will be closed in {hours} hour{'s' * (hours != 1)} if the "
        warning += "violations remain."
        if kind == "pr":
            warning += " A draft pull request is checked once marked ready for review."
        lines[0] = f"{MARKER} close-after={deadline:%Y-%m-%dT%H:%M:%SZ} -->"
        lines += [
            "",
            warning,
            "",
            f"<sub>The automated check will run at {deadline:%Y-%m-%d %H:%M} UTC.</sub>",
        ]
    return "\n".join(lines)


def bot_comment(repo, number):
    comments = gh_json("api", f"repos/{repo}/issues/{number}/comments", "--paginate")
    return next((c for c in comments if c["user"]["login"] == bot_login() and c["body"].startswith(MARKER)), None)


def deadline_of(repo, number, comment, grace):
    # A warning keeps its first deadline while the item keeps failing, so that editing it without fixing it does not
    # buy more time. A pull request marked ready for review after the warning starts a new one, since it was left
    # alone while it was a draft.
    match = DEADLINE.match(comment["body"]) if comment is not None else None
    events = gh_json("api", f"repos/{repo}/issues/{number}/events", "--paginate") if match is not None else []
    if any(e["event"] == "ready_for_review" and e["created_at"] > comment["updated_at"] for e in events):
        match = None
    if match is not None:
        return dt.datetime.strptime(match[1], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    return now() + grace


def apply(repo, number, kind, verdict, grace):
    comment = bot_comment(repo, number)
    deadline = deadline_of(repo, number, comment, grace)
    if verdict.outcome == Outcome.WARN and deadline <= now():
        verdict = verdict._replace(outcome=Outcome.CLOSE)
    body = render(kind, verdict, deadline)
    if comment is not None:
        gh("api", "-X", "PATCH", f"repos/{repo}/issues/comments/{comment['id']}", "-F", "body=@-", input=body)
    else:
        gh("api", f"repos/{repo}/issues/{number}/comments", "-F", "body=@-", input=body)

    labels = {label["name"] for label in gh_json("api", f"repos/{repo}/issues/{number}/labels")}
    if verdict.outcome != Outcome.PASS and LABEL not in labels:
        gh("api", f"repos/{repo}/issues/{number}/labels", "-f", f"labels[]={LABEL}")
    if verdict.outcome == Outcome.PASS and LABEL in labels:
        gh("api", "-X", "DELETE", f"repos/{repo}/issues/{number}/labels/{urllib.parse.quote(LABEL)}")
    if verdict.outcome == Outcome.CLOSE:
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


def review_item(repo, number, include_collaborators, dry_run, grace):
    item = gh_json("api", f"repos/{repo}/issues/{number}")
    kind = "pr" if "pull_request" in item else "issue"
    author = item["user"]["login"]
    since = os.environ.get("GUIDELINES_BOT_SINCE")
    if item["state"] != "open" or item.get("draft") or item["user"]["type"] == "Bot":
        print(f"#{number}: skipped, closed, draft or opened by a bot")
        return
    # The items opened before the bot started were never held to these rules.
    if since and item["created_at"] < since:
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
    grace = grace if grace is not None else GRACE[kind]
    if dry_run:
        print(render(kind, verdict, now() + grace))
        return
    apply(repo, number, kind, verdict, grace)


def close_overdue(repo, dry_run):
    label = urllib.parse.quote(LABEL)
    failed = []
    for item in gh_json("api", f"repos/{repo}/issues?state=open&labels={label}&per_page=100", "--paginate"):
        number = item["number"]
        # A draft is left alone until it is marked ready for review, which gets it a new review and deadline.
        if item.get("draft"):
            continue
        kind = "pr" if "pull_request" in item else "issue"
        comment = bot_comment(repo, number)
        if comment is None or DEADLINE.match(comment["body"]) is None:
            continue
        deadline = deadline_of(repo, number, comment, GRACE[kind])
        if deadline > now() or is_overridden(repo, number):
            continue
        # The item may be fixed without an update of its own, by a comment of its author on the issue it resolves.
        # A failed review leaves the item for the next run, without blocking the others.
        try:
            verdict, usage = review(repo, number, kind)
        except (subprocess.CalledProcessError, RuntimeError, anthropic.APIError) as error:
            print(f"#{number}: review failed, retried on the next run: {error}")
            failed.append(number)
            continue
        # An item updated during the review gets a review of its own from the workflow run of that update.
        if gh_json("api", f"repos/{repo}/issues/{number}")["updated_at"] != item["updated_at"]:
            print(f"#{number}: updated during the review, left to the review of that update")
            continue
        # A warning past its deadline turns into a close in apply.
        print(f"#{number} ({kind}): past its deadline {deadline:%Y-%m-%d %H:%M} UTC, {verdict}, {usage}")
        if not dry_run:
            apply(repo, number, kind, verdict, GRACE[kind])
    if failed:
        raise SystemExit(f"Review failed for {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["review", "close-overdue"])
    parser.add_argument("number", type=int, nargs="?", help="the issue or pull request to review")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "Genesis-Embodied-AI/genesis-world"))
    parser.add_argument("--dry-run", action="store_true", help="print the verdicts, post and close nothing")
    parser.add_argument(
        "--include-collaborators",
        action="store_true",
        help="also check the items of collaborators, for testing on a fork",
    )
    parser.add_argument("--grace-minutes", type=float, help="time a warned item gets before it is closed, for testing")
    args = parser.parse_args()

    if args.command == "close-overdue":
        close_overdue(args.repo, args.dry_run)
        return
    if args.number is None:
        parser.error("review takes the number of an issue or a pull request")
    grace = dt.timedelta(minutes=args.grace_minutes) if args.grace_minutes is not None else None
    review_item(args.repo, args.number, args.include_collaborators, args.dry_run, grace)


if __name__ == "__main__":
    main()
