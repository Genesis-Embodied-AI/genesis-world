# Contributing to Genesis World

Hello, welcome to Genesis World! This project is developed by a small team at [Genesis AI](https://www.genesis.ai/).
We hold every contribution to the same quality bar, since every merged change is code we maintain from then on.
Reading and following these guidelines is required for all contributors, without exception.

## Code of conduct

The maintainers read every issue and pull request. The expectation is to treat their time and opinions with respect,
which means putting in your best effort to cross-reference and check what you can before you start or ask something, and communicating thoughtfully.

Examples of behavior that we expect:

- Search the existing issues and discussions before you post, and read the replies before you answer.
- Post only content that you have read, checked and understood yourself. This includes code, issues and comments written with AI tools.
- Criticize the work, never the person, and accept technical criticism of your own work in the same way.
- Respect the decisions of a maintainer to decline or close a request.

Examples of irresponsible and disrespectful behavior:

- Opening many low-effort issues or pull requests, such as bulk output of an automated tool.
- Pressure on maintainers to review, merge or prioritize your work: repeated pings and mentions, or the same request posted in several places.
- Closing your pull request without follow-up after a maintainer has reviewed it thoughtfully.

## Reporting a bug

**A good bug report is the most useful contribution you can make.** After all, the limiting factor of progress is not writing code, but understanding where and why we need to make changes, then validating and maintaining it.

- Describe the use case that led you to the bug. It tells us how much the bug matters and which fix serves you.
- Provide a standalone minimal reproduction script or scene trajectory recording (`.gstraj`, zipped so that GitHub accepts the upload).
- Follow the bug report template thoughtfully.

The more information is missing, the less likely the issue will be worked on.

## Requesting a feature

Describe the problem you want to solve and the real use case behind it: what you are building, and what is blocking you.
Note that we have many features planned on our own roadmaps, so feature requests may stay open for a while, but it does not mean we aren't aware of it!

## Contributing code

If you would like to open a pull request, we expect you to **carefully review and follow the [coding guidelines](CODING_GUIDELINES.md)**.
The reference docs in [`.github/contributing/`](.github/contributing) cover the architecture, testing, examples and the USD parser in more detail.

> [!WARNING]
>
> **You are responsible for every line you submit.**
> No need to disclose AI usage, but it is obvious when AI is used irresponsibly.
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
