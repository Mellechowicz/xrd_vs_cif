from setuptools import setup

setup(
        name="xrd-comparator",
        version="1.0.0",
        # List all the python files in your directory (without the .py extension)
        py_modules=[
            "main",
            "__init__",
            "cli",
            "io_utils",
            "scoring",
            "screening",
            "structure_ops",
            "visualization",
            "xrd"
            ],
        # max_tasks_per_child on ProcessPoolExecutor needs 3.11
        python_requires=">=3.11",
        # This is the magic part that creates the bash command
        entry_points={
            "console_scripts": [
                "xrd_comparator=main:main",
                ],
            },
        # Ensure dependencies are installed automatically
        install_requires=[
            "numpy",
            "matplotlib",
            "pymatgen",
            "scipy"
            ],
        )

