import sys
import os
import pathlib
from setuptools import setup, find_packages

root_dir = os.path.dirname(os.path.realpath(__file__))

HERE = pathlib.Path(__file__).parent

# The text of the README file
README = (HERE / "README.md").read_text()

# Minimum dependencies required prior to installation

# Installation operation
setup(
    name="tdmpc2",
    author="Nicklas Hansen",
    version="0.1.0",
    long_description=README,
    long_description_content_type="text/markdown",
    keywords=["robotics", "rl"],
    include_package_data=True,
    package_dir={"": "tdmpc2"},
    packages=find_packages(
        where="tdmpc2", exclude=["*.tests", "*.tests.*", "tests.*", "tests", "externals"]
    ),
    classifiers=[
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    zip_safe=False,
)

# EOF
