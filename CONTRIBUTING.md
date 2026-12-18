# Contributing to Genesis World

Hello, welcome to Genesis World! This is the starting point for making GitHub contributions.
Reading and following these guidelines is required for all contributors, without exception.

## Code of conduct

The maintainers read every issue and pull request. The expectation is to treat their time and opinions with respect, which means putting in your best effort to cross-reference and check what you can before you start or ask something, and communicating thoughtfully.

Examples of behavior that we expect:

- Searching the existing issues and discussions before you post, and reading the replies before you answer.
- Responding professionally to technical criticism and respecting the decisions of maintainers to decline a request.
- Bumping an issue with an explanation of how it is blocking your use case.

Examples of irresponsible and disrespectful behavior:

- Opening many low-effort issues or pull requests, such as bulk output of an automated tool.
- Fabricating a user story. If you find the need to invent a use case to justify your bug fix, the issue is not worth filing.
- Automatically posting content (comments, issues, code) in discussions meant for maintainers or community members without checking or understanding it yourself.
- Pressuring maintainers to review, merge or prioritize your pull request. Repeated pings and mentions, or the same request posted in several places, are not acceptable.
- Closing or abandoning your pull request without follow-up after a maintainer has reviewed it thoughtfully.

### Enforcement of guidelines

We run an automated check on new issues and pull requests from external contributors against these guidelines.
The bot closes the issues and pull requests that violate them, with a comment listing the violations that close them. Minor violations, such as a pull request title that does not follow the template, are commented on without closing.
When you edit or comment on an issue or pull request that the bot closed, the bot checks it again, and reopens it once only minor violations remain. An unfixable violation (e.g. a documentation-only pull request) keeps it closed. Draft pull requests are not checked.
Maintainers may override the automatic check by removing the `guidelines violation` label or reopening the item.

## Reporting a bug

**A good bug report is the most useful contribution you can make.** The limiting factor of progress is not writing code, but understanding where and why we need to make changes, then validating and maintaining it.

A bug is a wrong behavior that a script calling only the public API of Genesis World can trigger.
A defect of internal code that no such script reaches is a limitation of the implementation, not a bug.
Internal functions are only required to behave correctly for the inputs the engine passes them.

- Describe how the bug blocks you in your own practical application of Genesis World: what you are building, and what fails. A script that exhibits the bug is necessary but not sufficient: it is a reproducer, not a proof of a practical application.
- Provide a standalone minimal reproduction script that calls the public API only, and/or a scene trajectory recording (`.gstraj`, zipped so that GitHub accepts the upload). If a standalone script cannot be provided, share the relevant snippet of your application code rather than describing it in sentences. Beware that without a reproducer, the issue is much less likely to be resolved.
- Attach screenshots or a video whenever applicable, e.g. for physics or rendering defects.
- Follow the bug report template.

The more information is missing, the less likely the issue will be worked on.

## Requesting a feature

Describe the problem you want to solve and the real use case behind it: what you are building, and what is blocking you.
Feature requests are prioritized against our internal roadmap, with no commitment on whether or when a given request will be implemented.

## Contributing code

A pull request must resolve an issue that you opened, by fixing a bug as defined above or implementing a feature request.
A partial fix is accepted when it stands on its own merits, e.g. by unblocking some of the use cases or fixing some of the failure cases.
Large pull requests from external contributors are rarely accepted: split a large change into smaller pull requests that each stand on their own.
If the issue was already reported by someone else, do not open a duplicate: post on the existing issue a comment that meets every requirement of a new issue, starting with how it blocks you in your own practical application of Genesis World.

The following kinds of pull requests from external contributors will be **automatically rejected**, as they should stay as issues instead:
- Formatting and documentation changes, like fixing one typo.
- Handling invalid input.
- Adding warnings.

We expect all code contributors to **carefully review and follow the [coding guidelines](CODING_GUIDELINES.md)**.
The reference docs in [`.github/contributing/`](.github/contributing) cover the architecture, testing, examples and the USD parser in more detail.

> [!WARNING]
>
> **You are responsible for every line you submit,** whether or not you use AI tools.
> The expectation for all contributors is that you understand all the code in your pull request.
> If you are not ready to explain your motivations and reasoning behind your changes, you are not ready to contribute code.

### Setting up your development environment

Install the repository in editable mode with the development dependencies:

```bash
git clone https://github.com/Genesis-Embodied-AI/genesis-world.git
cd genesis-world
pip install -e ".[dev]"
```

Install the mandatory `pre-commit` hooks. They run the lint and format checks on every commit:

```bash
pre-commit install
```

Remember to reinstall dependencies `pip install -e ".[dev]"` after pulling new code changes!

### Running tests

Passing the CI tests is required for all pull requests. You can run tests locally with:

```bash
pytest --logical --backend cpu -m 'required and not slow' --forked ./tests
pytest --backend gpu --forked ./tests
```

## License

Genesis World is licensed under the [Apache License 2.0](LICENSE). As section 5 of the license states, you submit your contribution under the same license.
