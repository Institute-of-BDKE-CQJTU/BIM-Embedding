## BIM Embedding

### 1. Requirements

Python 3.11.16 is required. Dependency versions are specified in `requirements.txt`:

```
networkx==3.6.1
nltk==3.10.3
numpy==2.4.6
ordered_set==4.1.0
owlready2==0.51
rdflib==7.6.0
scikit_learn==1.9.1
torch==2.6.0+cu124
tqdm==4.70.1
transformers==4.56.2
```

### 2. Usage

To run all stages in order (`multi_views`, `fine_tune`, `multi_task`), set `step_option` to `all` in `configs/config.json` and run `python bim_embedding.py`.

#### 2.1 Multi-Views

1. Set the `step_option` parameter to `multi_views` in `configs/config.json`.
2. Run `python bim_embedding.py` in the terminal.

#### 2.2 Fine-Tune

1. Set the `step_option` parameter to `fine_tune` in `configs/config.json`.
2. Run `python bim_embedding.py` in the terminal.

#### 2.3 Multi-Task

1. Set the `step_option` parameter to `multi_task` in `configs/config.json`.
2. Run `python bim_embedding.py` in the terminal. 
