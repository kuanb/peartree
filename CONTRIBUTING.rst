============
Contributing
============

Thanks for your interest in peartree! Contributions are always welcome.

Development
~~~~~~~~~~~

With Python 3.11, 3.12 or 3.13, run the offline suite from the repository
root. Use uv to run the same pinned pre-commit check that runs in CI.

.. code:: console

    MPLBACKEND=Agg uv run --locked --extra test --extra plot python -m pytest
    uv run --locked --only-group lint pre-commit run --all-files

For repositories using the default Git hooks directory, install the hook
with ``uv run --locked --only-group lint pre-commit install``. If your Git
configuration already uses a custom hooks directory, run the pre-commit
command above alongside your existing hooks.

To test the oldest supported core dependencies on Python 3.11, install
``'.[test,plot]'`` with ``python -m pip install -c ci/minimum.txt`` in a
separate environment. The graph-tool tests require a system installation
of graph-tool.

Bug Reports
~~~~~~~~~~~

Report bugs at https://github.com/kuanb/peartree/issues.

When reporting a bug, make sure to include the following in your issue:

* Details about local set up, including OS name, version
* Version of Python being used
* A code snippet and related data to recreate the issue
