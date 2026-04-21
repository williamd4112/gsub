from setuptools import setup, find_packages

setup(
    name="gpuq",
    version="0.1.0",
    description="Lightweight GCP experiment job manager (Slurm-like CLI)",
    author="gpuq contributors",
    packages=find_packages(),
    package_data={"gpuq": ["vm/entrypoint.sh"]},
    install_requires=[
        "click>=8.0",
        "google-cloud-storage>=2.0",
        "pyyaml>=6.0",
    ],
    entry_points={
        "console_scripts": [
            "gpuq=gpuq.cli:main",
        ],
    },
    python_requires=">=3.9",
)
