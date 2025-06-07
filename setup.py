"""
Setup script for podgen - Podcast Generator CLI Tool.
"""
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="podgen",
    version="1.0.0",
    author="AI Assistant",
    description="A CLI tool to generate podcasts from scripts using high-quality TTS",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "pydub>=0.25.1",
        "requests>=2.31.0",
        "click>=8.1.0",
        "tqdm>=4.66.0",
        "elevenlabs>=0.2.26",
        "TTS>=0.19.0",
        "bark>=1.0.0",
        "numpy>=1.24.0",
        "librosa>=0.10.0",
        "ffmpeg-python>=0.2.0",
        "mutagen>=1.47.0",
        "python-dotenv>=1.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "mypy>=1.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "podgen=cli:main",
        ],
    },
)