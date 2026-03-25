# A Walkthrough of the Triple Helix Data Teams Model Using Pydata Stack and Dash
The code is the practical wlkthrough on two series of posts.
A Compendious Data Engineering, Data Science and BI Walkthrough Using Pydata Stack and Dash and ompendious Triple Helix Data Teams Model Walkthrough.

## Environment Setup
We had setup the environment for running the notebooks. We now need to automate the process.

### Get the project's dependencies (Optional)
```bash
conda env export > environment.yml (recommended)

pip list --format=freeze > requirements.txt For examp)
```
This provides a collection of all the project's dependencies, and writes it as output to a file named environment.yml or requirements.txt.

Using pip, while minimalistic, is not always guaranteed to always work.
For example, for this project to work had to add:
    matplotlib==3.10.1
    scikit-learn==1.6.1

### Setup the project's environment
Activate the environment .ds_de_venv.
Next, set it up by installing the dependencies needed for the code to work.
```bash
pip install -r requirements.txt
```