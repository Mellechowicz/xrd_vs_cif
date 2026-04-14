from setuptools import setup

setup(
        name="xrd-comparator",
        version="1.0.0",
        # List all the python files in your directory (without the .py extension)
        py_modules=[
            "__main__",
            "__init__",
            "cli",
            "io_utils",
            "structure_ops",
            "visualization",
            "xrd"
            ],
        # This is the magic part that creates the bash command
        entry_points={
            "console_scripts": [
                "xrd_comparator=__main__:main",
                ],
            },
        # Ensure dependencies are installed automatically
        install_requires=[
            "numpy",
            "matplotlib",
            "pymatgen",
            "scipy",
            "scikit-learn"
            ],
        )

