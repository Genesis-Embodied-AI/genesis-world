# Contributing to Genesis World

Genesis World is developed by a small team at [Genesis AI](https://www.genesis.ai/), and the needs of the company set its roadmap. We receive far more issues and pull requests than we can review, so we review external contributions as our capacity allows, and we close the ones that do not fit it. This guide states what we can accept, so that your time goes where it has an effect.

## Conduct

We read every issue and pull request, so treat the time and the opinions of the people who read them with respect.

Examples of behavior that we expect:

- Criticize the work, never the person, and accept technical criticism of your own work in the same way.
- Search the existing issues and discussions before you post, and read the replies before you answer.
- Post only content that you have read, checked and understood yourself. This includes code, issues and comments written with AI tools.
- Respect the decisions of a maintainer to decline or close a request.

Examples of behavior that we do not accept:

- Opening many low-effort issues or pull requests, such as bulk output of an automated tool without any human understanding or use cases someone would realistically run into.
- Personal or political attacks, trolling, and sustained disruption of a discussion.
- Pressure on maintainers to review, merge or prioritize your work: repeated pings, mentions of individual maintainers, or the same request posted in several places.

The maintainers of Genesis World enforce these rules. They can edit, hide or remove a comment, close or lock an issue or a pull request, and block somebody from the project, temporarily or permanently, for any behavior that they consider inappropriate.

## Choose the right channel

- **A question about how to use Genesis World:** ask in [GitHub Discussions](https://github.com/Genesis-Embodied-AI/genesis-world/discussions).
- **A bug:** open an [issue](https://github.com/Genesis-Embodied-AI/genesis-world/issues/new/choose) with the bug report template.
- **A feature request or an improvement:** open an issue with the feature request template.
- **A code change:** read [Contribute code](#contribute-code) before you write any code.

## Report a bug

A good bug report is the most useful contribution you can make. Writing code is rarely what limits us. Validating that a change is correct, and maintaining it afterwards, is. A report with a minimal reproduction lets a maintainer confirm the defect in minutes and fix it in a way that fits the rest of the engine.

- Search the existing issues first. If the bug is already reported, add your case to that issue instead of opening a new one.
- Give a script that runs as written and reproduces the bug. Remove every entity, option and step that the bug does not need, and attach the assets the script loads.
- State what you expected and what happened instead, and paste the full log output.
- Give the Genesis World version or commit, the operating system, the GPU and the backend.
- Describe the use case that led you to the bug. It tells us how much the bug matters and which fix serves you.

## Request a feature

Describe the problem you want to solve and the real use case behind it: what you are building, and what blocks you today. A concrete use case weighs more than a proposed API, because it lets us find the design that also serves other users. We prioritize requests by what the company needs, so a request can stay open for a long time before anybody works on it.

## Contribute code

We accept few external pull requests. A pull request costs a maintainer a full review, and every merged change adds code that we maintain from then on. Follow the steps below, or your pull request may be closed without a review.

1. **Open an issue first, and wait until a maintainer agrees to the change and its scope.** This holds for small fixes too. For a low-priority bug, a good issue helps us more than a pull request.
2. **Check that the change is worth its cost.** Section 1.1 of the [coding guidelines](CODING_GUIDELINES.md#11-when-a-contribution-earns-its-place) states how we weigh a contribution: a gain in speed, in robustness or in ease of use, measured and shown.
3. **Keep one pull request open at a time** until a maintainer has reviewed it.
4. **Follow the [coding guidelines](CODING_GUIDELINES.md).** Most review rounds on this project are about the conventions they describe. The reference docs in [`.github/contributing/`](.github/contributing) cover the architecture, testing, examples and the USD parser in more detail.

### Use of AI tools

You can use AI tools to write code, and we use them too. You stay responsible for every line you submit, exactly as if you had typed it yourself.

- Understand every change in your pull request, and be ready to explain in review how it interacts with the rest of the engine without the help of the tool.
- Run the code and the tests yourself, and check the results before you ask for a review.
- Write the descriptions of your issues and pull requests yourself, and keep them short. Every sentence costs a maintainer time to read.

We close a pull request when its author cannot answer the questions of a review.

### Set up the development environment

Uninstall any `genesis-world` package first, then install the repository in editable mode with the development dependencies:

```bash
git clone https://github.com/Genesis-Embodied-AI/genesis-world.git
cd genesis-world
pip install -e ".[dev]"
```

Run `pip install -e ".[dev]"` again after you move `HEAD`, so that the dependencies and entry points stay up to date.

Install the `pre-commit` hooks. They run the lint and format checks on every commit:

```bash
pre-commit install
```

### Run the tests

Run the tests that the online CI runs before you ask for a review:

```bash
pytest -v --forked -m required ./tests
```

A bug fix includes a regression test that fails before the fix and passes after it, added to the test that already covers the broken capability. The [testing guide](.github/contributing/TESTING.md) describes how to write one.

### Open the pull request

- Fill in every section of the pull request template, and link the issue that the pull request resolves.
- Write the title and the commit messages as [section 13 of the coding guidelines](CODING_GUIDELINES.md#13-git-and-pull-requests) describes. The title carries one of the tags `[BUG FIX]`, `[FEATURE]` or `[MISC]`, preceded by `[CHANGING]` or `[BREAKING]` when that applies, and it ends with a period: `[BUG FIX] Fix contact forces on fixed links.`
- A draft pull request runs the lint and format checks only. The CI tests start on the latest commit once you mark the pull request ready for review, or when somebody with write access comments `/ci` on it. Each commit is tested once: marking the pull request ready again, or commenting `/ci` again, runs only the tests that were skipped. The tests of a pull request from a fork wait until a maintainer approves them.

### Review and merge

A pull request needs the approval of at least one maintainer and a green CI before it merges. A maintainer merges it with `Squash and merge`, so the title of the pull request becomes the commit message on `main` and the entry in the changelog.

## License

Genesis World is licensed under the [Apache License 2.0](LICENSE). As section 5 of the license states, you submit your contribution under the same license.
