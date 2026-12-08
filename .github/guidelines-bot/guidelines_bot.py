#!/usr/bin/env python3
"""Check an issue or a pull request of genesis-world against the contributor guidelines, and act on the verdict.

`review` checks one item, comments on it and labels it, and closes it for a severe violation. `close-overdue` reviews
again the warned items past their deadline and closes those still in violation. See the Guidelines Bot workflow.
"""

import argparse
import collections
import datetime as dt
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
REPO_ROOT = HERE.parents[1]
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
# A severe violation closes the item at once, since no edit of the item fixes it. A fixable one closes it once the
# grace period is over, and a minor one never closes it.
SEVERE, FIXABLE, MINOR = "severe", "fixable", "minor"
# Fewer violations of the coding guidelines go unreported, and the code review catches them.
CODING_VIOLATIONS_FIXABLE = 3
VIOLATIONS = {
    "issue": {
        "issue_template": (f"Issue does not follow the issue template, violating the {CONTRIBUTING}", FIXABLE),
        "issue_no_reproduction": (f"Bug report has no standalone reproduction, violating the {CONTRIBUTING}", FIXABLE),
        "issue_no_application": (f"Issue states no practical application, violating the {CONTRIBUTING}", FIXABLE),
        "issue_no_video": (
            f"Bug report of a physics or rendering defect shows no video or screenshot, violating the {CONTRIBUTING}",
            FIXABLE,
        ),
    },
    "pr": {
        "pr_issue_not_planned": (
            f"The issue this pull request resolves was closed as not planned, violating the {CONTRIBUTING}",
            SEVERE,
        ),
        "pr_not_accepted": (
            f"Typo, formatting and documentation-only pull requests are not accepted, per the {CONTRIBUTING}",
            SEVERE,
        ),
        "pr_no_issue": (f"Pull request resolves no issue, violating the {CONTRIBUTING}", FIXABLE),
        "pr_issue_no_application": (
            f"The issue this pull request resolves states no practical application, violating the {CONTRIBUTING}",
            FIXABLE,
        ),
        "pr_empty_description": (f"Pull request description violates the {CONTRIBUTING}", FIXABLE),
        "pr_scope": (
            f"Pull request covers more than one orthogonal objective, violating the {CONTRIBUTING}",
            FIXABLE,
        ),
        "pr_template": (f"Pull request title or description does not follow the {PR_TEMPLATE}", MINOR),
        "pr_validation": (
            f"Pull request lacks the validation that the Tests and validation section of the {PR_TEMPLATE} asks for",
            FIXABLE,
        ),
    },
}


class Verdict(NamedTuple):
    outcome: str
    """'close', 'warn', 'needs_changes' or 'pass'."""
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


@functools.cache
def is_collaborator(repo, login):
    # The association of an item misses the organization members whose membership is private, so the collaborator
    # list is asked of the API instead. It answers 404 for a user who is no collaborator, and any other failure is
    # raised, so that an outage never strips a collaborator of the exemption.
    check = subprocess.run(["gh", "api", f"repos/{repo}/collaborators/{login}"], capture_output=True, text=True)
    if check.returncode != 0 and "HTTP 404" not in check.stderr:
        check.check_returncode()
    return check.returncode == 0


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
    fetch = ["gh", "api", f"repos/{repo}/pulls/{number}", "-H", "Accept: application/vnd.github.diff"]
    diff_request = subprocess.run(fetch, capture_output=True, text=True)
    if diff_request.returncode != 0 and "HTTP 406" not in diff_request.stderr:
        diff_request.check_returncode()
    diff = diff_request.stdout if diff_request.returncode == 0 else "[diff too large for GitHub to render]"
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + f"\n[diff truncated after {MAX_DIFF_CHARS} characters]"
    context["diff"] = diff
    files = gh_json("api", f"repos/{repo}/pulls/{number}/files", "--paginate")
    context["changed_files"] = [f"{f['filename']} (+{f['additions']} -{f['deletions']})" for f in files]
    issues_numbers = sorted({int(n) for n in re.findall(r"(?:#|/issues/)(\d+)", item["body"] or "")} - {number})
    context["linked_issues"] = []
    for issue_number in issues_numbers:
        try:
            issue = gh_json("api", f"repos/{repo}/issues/{issue_number}")
        except subprocess.CalledProcessError:
            continue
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
    """Return the verdict of Claude on the prompt, and the cost of the request in USD."""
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
        return result["structured_output"], result.get("total_cost_usd")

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
    # Sonnet 5.5 costs $2 per million input tokens and $10 per million output tokens.
    cost = (2 * response.usage.input_tokens + 10 * response.usage.output_tokens) / 1e6
    return json.loads(text), cost


def review(repo, number, kind):
    context = item_context(repo, number, kind)
    guideline_paths = ["CONTRIBUTING.md", *sorted(REPO_ROOT.glob(".github/ISSUE_TEMPLATE/*.yml"))]
    if kind == "pr":
        guideline_paths += [".github/pull_request_template.md", "AGENTS.md", "CODING_GUIDELINES.md"]
    guidelines = "\n\n".join(
        f"=== {REPO_ROOT.joinpath(path).relative_to(REPO_ROOT)} ===\n{REPO_ROOT.joinpath(path).read_text()}"
        for path in guideline_paths
    )
    prompt = (
        (HERE / "prompt.md")
        .read_text()
        .format(
            kind_name="pull request" if kind == "pr" else "issue",
            repo=repo,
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
    output, cost = ask_claude(prompt, schema)
    violations = list(dict.fromkeys(output["violations"]))
    coding_violations = output["coding_guidelines_violations"] if kind == "pr" else 0
    severities = {VIOLATIONS[kind][v][1] for v in violations}
    if SEVERE in severities:
        outcome = "close"
    elif FIXABLE in severities or coding_violations >= CODING_VIOLATIONS_FIXABLE:
        outcome = "warn"
    elif violations:
        outcome = "needs_changes"
    else:
        outcome = "pass"
    return Verdict(outcome, violations, coding_violations), cost


def render(kind, verdict, deadline):
    noun = "pull request" if kind == "pr" else "issue"
    if verdict.outcome == "pass":
        lines = [f"{MARKER} -->", "Thank you for your contribution!", ""]
        return "\n".join([*lines, f"<sub>I am a bot who checks for {CONTRIBUTING} violations.</sub>"])
    # A close lists only the violations that close the item, since a minor one never does.
    violations = [v for v in verdict.violations if verdict.outcome != "close" or VIOLATIONS[kind][v][1] != MINOR]
    bullets = [f"- {VIOLATIONS[kind][v][0]}." for v in violations]
    count = verdict.coding_violations if verdict.coding_violations >= CODING_VIOLATIONS_FIXABLE else 0
    if count:
        bullets.append(f"- {count} violations of the {CODING}.")
    if verdict.outcome == "close":
        # An item closes for a severe violation, or for fixable ones still there past the deadline of its warning.
        if any(VIOLATIONS[kind][v][1] == SEVERE for v in verdict.violations):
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
    if verdict.outcome == "warn":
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
    body = render(kind, verdict, deadline_of(repo, number, comment, grace))
    if comment is not None:
        gh("api", "-X", "PATCH", f"repos/{repo}/issues/comments/{comment['id']}", "-F", "body=@-", input=body)
    else:
        gh("api", f"repos/{repo}/issues/{number}/comments", "-F", "body=@-", input=body)

    labels = {label["name"] for label in gh_json("api", f"repos/{repo}/issues/{number}/labels")}
    if verdict.outcome != "pass" and LABEL not in labels:
        gh("api", f"repos/{repo}/issues/{number}/labels", "-f", f"labels[]={LABEL}")
    if verdict.outcome == "pass" and LABEL in labels:
        gh("api", "-X", "DELETE", f"repos/{repo}/issues/{number}/labels/{urllib.parse.quote(LABEL)}")
    if verdict.outcome == "close":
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
    verdict, cost = review(repo, number, kind)
    print(f"#{number} ({kind}): {verdict}, ${cost or 0:.2f}")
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
        comment = bot_comment(repo, number)
        match = DEADLINE.match(comment["body"]) if comment is not None else None
        if match is None or match[1] > now().strftime("%Y-%m-%dT%H:%M:%SZ") or is_overridden(repo, number):
            continue
        # The item may be fixed without an update of its own, by a comment of its author on the issue it resolves.
        kind = "pr" if "pull_request" in item else "issue"
        # A failed review leaves the item for the next run, without blocking the others.
        try:
            verdict, cost = review(repo, number, kind)
        except (subprocess.CalledProcessError, RuntimeError) as error:
            print(f"#{number}: review failed, retried on the next run: {error}")
            failed.append(number)
            continue
        # An item updated during the review gets a review of its own from the workflow run of that update.
        if gh_json("api", f"repos/{repo}/issues/{number}")["updated_at"] != item["updated_at"]:
            print(f"#{number}: updated during the review, left to the review of that update")
            continue
        if verdict.outcome == "warn":
            verdict = verdict._replace(outcome="close")
        print(f"#{number} ({kind}): past its deadline {match[1]}, {verdict}, ${cost or 0:.2f}")
        if not dry_run:
            apply(repo, number, kind, verdict, grace=dt.timedelta(0))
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
        default=os.environ.get("GUIDELINES_BOT_INCLUDE_COLLABORATORS") == "true",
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
