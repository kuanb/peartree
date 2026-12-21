============
Contributing
============

Thanks for your interest in peartree! Contributions are always welcome.

Development
~~~~~~~~~~~

With Python 3.11, 3.12 or 3.13, run the offline suite and lint checks from
the repository root.

.. code:: console

    python -m pip install -e '.[test,plot]'
    MPLBACKEND=Agg python -m pytest
    python -m ruff check peartree tests

To test the oldest supported core dependencies on Python 3.11, add
``-c ci/minimum.txt`` to the installation command. The graph-tool tests
require a separate system installation of graph-tool.

Bug Reports
~~~~~~~~~~~

Report bugs at https://github.com/kuanb/peartree/issues.

When reporting a bug, make sure to include the following in your issue:

* Details about local set up, including OS name, version
* Version of Python being used
* A code snippet and related data to recreate the issue
